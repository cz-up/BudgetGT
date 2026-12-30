"""Distributed Graphormer backbone for full-graph sequence-parallel node classification."""

import math

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch_scatter import scatter

from gt_sp.initialize import (
    get_sequence_parallel_group,
    get_sequence_parallel_world_size,
    sequence_parallel_is_initialized,
)
from gt_sp.layer import DistributedAttentionNoMerge
from gt_sp.multi_tier import _MultiTierResourceManager, apply_tier


def init_params(module, n_layers):
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=0.02 / math.sqrt(n_layers))
        if module.bias is not None:
            module.bias.data.zero_()
    if isinstance(module, nn.Embedding):
        module.weight.data.normal_(mean=0.0, std=0.02)


class FeedForwardNetwork(nn.Module):
    def __init__(self, hidden_size, ffn_size, dropout_rate):
        super().__init__()
        self.layer1 = nn.Linear(hidden_size, ffn_size)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(ffn_size, hidden_size)

    def forward(self, x):
        return self.layer2(self.gelu(self.layer1(x)))


class CoreAttention(nn.Module):
    """Sparse scatter-aggregate attention with node-level normalization."""

    def __init__(self, hidden_size, attention_dropout_rate, num_heads, attn_bias_dim):
        super().__init__()
        seq_parallel_world_size = (
            get_sequence_parallel_world_size() if sequence_parallel_is_initialized() else 1
        )
        self.hidden_size_per_partition = hidden_size // seq_parallel_world_size
        self.hidden_size_per_attention_head = hidden_size // num_heads
        self.num_attention_heads_per_partition = num_heads // seq_parallel_world_size
        self.scale = math.sqrt(self.hidden_size_per_attention_head)
        self.num_heads = num_heads
        self.att_dropout = nn.Dropout(attention_dropout_rate)
        self.attention_dropout_rate = attention_dropout_rate

    def sparse_attention_bias(self, k, q, v, edge_index, attn_bias):
        batch_size, node_num = k.size(0), k.size(1)
        num_heads = q.size(2)
        if isinstance(edge_index, torch.Tensor) and edge_index.dim() == 2 and edge_index.size(0) == 3:
            edge_index = edge_index[:2]

        q = q.view(-1, num_heads, self.hidden_size_per_attention_head)
        k = k.view(-1, num_heads, self.hidden_size_per_attention_head)
        v = v.view(-1, num_heads, self.hidden_size_per_attention_head)

        if attn_bias is not None:
            attn_bias = attn_bias.unsqueeze(2).repeat(1, 1, batch_size, 1, 1)
            attn_bias = attn_bias.view(batch_size * node_num, batch_size * node_num, -1)

        src = k[edge_index[0].to(torch.long)]
        dest = q[edge_index[1].to(torch.long)]
        score = (torch.mul(src, dest) / self.scale).sum(-1, keepdim=True).clamp(-5, 5)
        if attn_bias is not None:
            score = score + attn_bias[edge_index[0].to(torch.long), edge_index[1].to(torch.long), :].unsqueeze(-1)

        # Normalize at the node level (wV / (Z + 1e-6)) to avoid O(N) atomicAdd
        # serialization onto the global virtual token during backward.
        score_f = torch.exp(score.float())
        msg = v[edge_index[0].to(torch.long)].float() * score_f
        wV = msg.new_zeros(v.size(0), num_heads, self.hidden_size_per_attention_head)
        scatter(msg, edge_index[1], dim=0, out=wV, reduce="add")

        Z = score_f.new_zeros(v.size(0), num_heads, 1)
        scatter(score_f, edge_index[1], dim=0, out=Z, reduce="add")
        return (wV / (Z + 1e-6)).to(v.dtype)

    def forward(self, q, k, v, attn_bias=None, edge_index=None, attn_type=None):
        batch_size, s_len = q.size(0), q.size(1)
        x = self.sparse_attention_bias(k, q, v, edge_index, attn_bias)
        return x.view(batch_size, s_len, -1)


class MultiHeadAttention(nn.Module):
    """Distributed multi-head attention with Graphormer virtual-token handling."""

    def __init__(self, hidden_size, attention_dropout_rate, num_heads, attn_bias_dim):
        super().__init__()
        self.num_heads = num_heads
        self.att_size = hidden_size // num_heads
        self.linear_q = nn.Linear(hidden_size, num_heads * self.att_size)
        self.linear_k = nn.Linear(hidden_size, num_heads * self.att_size)
        self.linear_v = nn.Linear(hidden_size, num_heads * self.att_size)

        local_attn = CoreAttention(hidden_size, attention_dropout_rate, num_heads, attn_bias_dim)
        if sequence_parallel_is_initialized():
            self.dist_attn = DistributedAttentionNoMerge(local_attn, get_sequence_parallel_group())
        else:
            self.dist_attn = local_attn
        self.output_layer = nn.Linear(num_heads * self.att_size, hidden_size)

    def forward(self, x, attn_bias=None, edge_index=None, attn_type=None):
        batch_size = x.size(0)
        q = self.linear_q(x).view(batch_size, -1, self.num_heads, self.att_size)
        k = self.linear_k(x).view(batch_size, -1, self.num_heads, self.att_size)
        v = self.linear_v(x).view(batch_size, -1, self.num_heads, self.att_size)
        x = self.dist_attn(q, k, v, attn_bias, edge_index, attn_type)
        return self.output_layer(x)


class EncoderLayer(nn.Module):
    """Pre-norm Transformer encoder layer with keep_mha / retain / recompute hooks."""

    def __init__(
        self,
        hidden_size,
        ffn_size,
        dropout_rate,
        attention_dropout_rate,
        num_heads,
        attn_bias_dim,
    ):
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(hidden_size)
        self.self_attention = MultiHeadAttention(
            hidden_size, attention_dropout_rate, num_heads, attn_bias_dim
        )
        self.self_attention_dropout = nn.Dropout(dropout_rate)
        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.ffn = FeedForwardNetwork(hidden_size, ffn_size, dropout_rate)
        self.ffn_dropout = nn.Dropout(dropout_rate)

    def forward(self, x, attn_bias=None, edge_index=None, attn_type=None):
        y = self.self_attention_dropout(
            self.self_attention(self.self_attention_norm(x), attn_bias, edge_index, attn_type=attn_type)
        )
        x = x + y
        y = self.ffn_dropout(self.ffn(self.ffn_norm(x)))
        return x + y

    def forward_attn_only(self, x, attn_bias=None, edge_index=None, attn_type=None, **kwargs):
        y = self.self_attention_dropout(
            self.self_attention(self.self_attention_norm(x), attn_bias, edge_index, attn_type=attn_type)
        )
        return x + y

    def forward_ffn_checkpointed(self, x):
        def _ffn(h):
            return h + self.ffn_dropout(self.ffn(self.ffn_norm(h)))
        return checkpoint(_ffn, x, use_reentrant=False)


class Graphormer(nn.Module):
    """Distributed Graphormer for node classification with optional virtual global token."""

    def __init__(
        self,
        n_layers,
        num_heads,
        input_dim,
        hidden_dim,
        output_dim,
        attn_bias_dim,
        dropout_rate,
        input_dropout_rate,
        attention_dropout_rate,
        ffn_dim,
        num_global_node,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.node_encoder = nn.Linear(input_dim, hidden_dim)
        self.input_dropout = nn.Dropout(input_dropout_rate)
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    hidden_dim, ffn_dim, dropout_rate, attention_dropout_rate, num_heads, attn_bias_dim
                )
                for _ in range(n_layers)
            ]
        )
        self.n_layers = n_layers
        self.final_ln = nn.LayerNorm(hidden_dim)
        self.downstream_out_proj = nn.Linear(hidden_dim, output_dim)
        self.hidden_dim = hidden_dim
        self.num_global_node = num_global_node

        self.graph_token = nn.Embedding(self.num_global_node, hidden_dim)
        self.graph_token_virtual_distance = nn.Embedding(self.num_global_node, attn_bias_dim)
        self.attn_bias_proj = nn.Linear(attn_bias_dim, num_heads, bias=False)
        self.activation_checkpoint = False
        self.activation_checkpoint_mode = "none"
        self._comm_ckpt = None
        self.apply(lambda module: init_params(module, n_layers=n_layers))

    def set_activation_checkpoint(self, enabled: bool = True, mode: str | None = None, deferred: bool = False) -> None:
        mode_aliases = {None: "none", "none": "none", "all": "layer", "layer": "layer", "multi_tier": "multi_tier"}
        resolved_mode = mode_aliases.get(mode)
        if resolved_mode is None:
            raise ValueError(f"activation_checkpoint_mode must be 'all' or 'multi_tier', got {mode!r}")
        enabled = bool(enabled) and resolved_mode != "none"
        self.activation_checkpoint = enabled
        self.activation_checkpoint_mode = resolved_mode if enabled else "none"
        if self.activation_checkpoint_mode == "multi_tier":
            self._comm_ckpt = _MultiTierResourceManager(len(self.layers), deferred=deferred)
        else:
            self._comm_ckpt = None

    def comm_aware_notify_budget_frozen(self, reuse_deferred_baseline: bool = False) -> None:
        if self._comm_ckpt is not None:
            self._comm_ckpt.notify_budget_frozen(reuse_deferred_baseline=reuse_deferred_baseline)

    def comm_aware_notify_step_end(self, device, t_bwd: float = None, t_fwd: float = None) -> None:
        if self._comm_ckpt is not None:
            self._comm_ckpt.notify_step_end(device, t_bwd=t_bwd, t_fwd=t_fwd)

    def forward(self, x, attn_bias, edge_index, perturb=None, attn_type=None):
        x = x.unsqueeze(0)
        n_graph = x.shape[0]
        node_feature = self.node_encoder(x)
        if perturb is not None:
            node_feature += perturb
        if self.num_global_node > 0:
            global_node_feature = self.graph_token.weight.unsqueeze(0).repeat(n_graph, 1, 1)
            node_feature = torch.cat([global_node_feature, node_feature], dim=1)
        output = self.input_dropout(node_feature)

        graph_attn_bias = None
        if attn_bias is not None:
            attn_bias_proj = self.attn_bias_proj(attn_bias.to(output.device))
            if self.num_global_node > 0:
                vd = self.attn_bias_proj(self.graph_token_virtual_distance.weight)
                sub_s, full_s = attn_bias_proj.size(0), attn_bias_proj.size(1)
                global_row = vd.unsqueeze(1).expand(self.num_global_node, full_s + self.num_global_node, self.num_heads)
                global_col = vd.unsqueeze(0).expand(sub_s, self.num_global_node, self.num_heads)
                graph_attn_bias = torch.cat([global_row, torch.cat([global_col, attn_bias_proj], dim=1)], dim=0).unsqueeze(0)
            else:
                graph_attn_bias = attn_bias_proj.unsqueeze(0)

        use_ckpt = self.activation_checkpoint and self.training and torch.is_grad_enabled()
        ckpt_mode = getattr(self, "activation_checkpoint_mode", "none")
        if use_ckpt and ckpt_mode == "multi_tier" and self._comm_ckpt is not None:
            self._comm_ckpt.plan(output.device)

        for i, enc_layer in enumerate(self.layers):
            if not use_ckpt:
                output = enc_layer(output, attn_bias=graph_attn_bias, edge_index=edge_index, attn_type=attn_type)
                continue
            layer_mode = self._comm_ckpt.mode(i) if (ckpt_mode == "multi_tier" and self._comm_ckpt is not None) else ckpt_mode
            output = apply_tier(
                enc_layer, layer_mode, output, attn_bias=graph_attn_bias, edge_index=edge_index, attn_type=attn_type
            )

        if use_ckpt and ckpt_mode == "multi_tier" and self._comm_ckpt is not None:
            self._comm_ckpt.record_post_forward_memory(output.device)

        output = self.final_ln(output)
        start = int(self.num_global_node)
        return F.log_softmax(self.downstream_out_proj(output[0, start:, :]), dim=1)
