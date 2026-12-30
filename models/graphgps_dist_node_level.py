"""Distributed GraphGPS backbone for full-graph sequence-parallel node classification.

Reference: GraphGPS (Rampasek et al., 2022), https://arxiv.org/abs/2205.12454
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_scatter import scatter

from gt_sp.checkpointing import batchnorm_safe_checkpoint_context_fn
from gt_sp.gt_layer import DistributedAttentionNodeLevel
from gt_sp.initialize import (
    get_sequence_parallel_group,
    get_sequence_parallel_world_size,
    sequence_parallel_is_initialized,
)
from gt_sp.multi_tier import _MultiTierResourceManager, apply_tier
from gt_sp.sp_gnn import build_sp_gnn_layer
from models.exphormer_dist_node_level import PreMPLayer


class GPSCoreAttention(nn.Module):
    """Sparse scatter-aggregate attention with post-softmax dropout."""

    def __init__(self, hidden_size, attention_dropout_rate, num_heads):
        super().__init__()
        seq_parallel_world_size = (
            get_sequence_parallel_world_size() if sequence_parallel_is_initialized() else 1
        )
        self.hidden_size_per_attention_head = hidden_size // num_heads
        self.num_attention_heads_per_partition = num_heads // math.gcd(num_heads, seq_parallel_world_size)
        self.num_heads = num_heads
        self.scale = math.sqrt(self.hidden_size_per_attention_head)
        self.att_dropout = nn.Dropout(attention_dropout_rate)

    def forward(self, q, k, v, attn_bias=None, edge_index=None, attn_type=None):
        batch_size, s_len = q.size(0), q.size(1)
        num_heads = q.size(2)
        head_dim = self.hidden_size_per_attention_head
        if isinstance(edge_index, torch.Tensor) and edge_index.size(0) == 3:
            edge_index = edge_index[:2]

        q_flat = q.view(-1, num_heads, head_dim)
        k_flat = k.view(-1, num_heads, head_dim)
        v_flat = v.view(-1, num_heads, head_dim)

        src = k_flat[edge_index[0].long()]
        dest = q_flat[edge_index[1].long()]
        score = (torch.mul(src, dest) / self.scale).sum(-1, keepdim=True).clamp(-5, 5)
        score_f = torch.exp(score.float())

        Z = score_f.new_zeros(q_flat.size(0), num_heads, 1)
        scatter(score_f, edge_index[1], dim=0, out=Z, reduce="add")
        norm_score = self.att_dropout((score_f / (Z[edge_index[1].long()] + 1e-6)).to(v_flat.dtype))

        msg = v_flat[edge_index[0].long()] * norm_score
        wV = msg.new_zeros(q_flat.shape)
        scatter(msg, edge_index[1], dim=0, out=wV, reduce="add")
        return wV.view(batch_size, s_len, -1)


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, attention_dropout_rate, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.att_size = hidden_size // num_heads
        self.linear_q = nn.Linear(hidden_size, num_heads * self.att_size, bias=False)
        self.linear_k = nn.Linear(hidden_size, num_heads * self.att_size, bias=False)
        self.linear_v = nn.Linear(hidden_size, num_heads * self.att_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        local_attn = GPSCoreAttention(hidden_size, attention_dropout_rate, num_heads)
        if sequence_parallel_is_initialized():
            self.dist_attn = DistributedAttentionNodeLevel(
                local_attn, get_sequence_parallel_group(), num_heads=num_heads
            )
        else:
            self.dist_attn = local_attn

    def forward(self, x, attn_bias=None, edge_index=None, attn_type=None):
        orig_size = x.size()
        batch_size = x.size(0)
        q = self.linear_q(x).view(batch_size, -1, self.num_heads, self.att_size)
        k = self.linear_k(x).view(batch_size, -1, self.num_heads, self.att_size)
        v = self.linear_v(x).view(batch_size, -1, self.num_heads, self.att_size)
        x = self.out_proj(self.dist_attn(q, k, v, attn_bias, edge_index, attn_type))
        assert x.size() == orig_size
        return x


class EncoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size,
        dropout_rate,
        attention_dropout_rate,
        num_heads,
        local_gnn_type="none",
    ):
        super().__init__()
        self.self_attention = MultiHeadAttention(hidden_size, attention_dropout_rate, num_heads)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.norm1 = nn.BatchNorm1d(hidden_size)

        self.local_gnn = build_sp_gnn_layer(local_gnn_type, hidden_size)
        if self.local_gnn is not None:
            self.dropout_local = nn.Dropout(dropout_rate)
            self.norm1_local = nn.BatchNorm1d(hidden_size)
        else:
            self.dropout_local = None
            self.norm1_local = None
        self._gnn_adj_csr = None
        self._gnn_adj_t_csr = None

        self.ffn1 = nn.Linear(hidden_size, hidden_size * 2)
        self.ffn2 = nn.Linear(hidden_size * 2, hidden_size)
        self.ff_dropout1 = nn.Dropout(dropout_rate)
        self.ff_dropout2 = nn.Dropout(dropout_rate)
        self.norm2 = nn.BatchNorm1d(hidden_size)

    def _bn(self, norm, x):
        b, n, c = x.shape
        return norm(x.view(b * n, c)).view(b, n, c)

    def _attn_and_local(self, x, attn_bias=None, edge_index=None, attn_type=None):
        h = self.dropout1(self.self_attention(x, attn_bias, edge_index=edge_index, attn_type=attn_type))
        h_attn = self._bn(self.norm1, x + h)
        if self.local_gnn is None:
            return h_attn
        h_local = self.dropout_local(self.local_gnn(x, self._gnn_adj_csr, self._gnn_adj_t_csr))
        h_local = self._bn(self.norm1_local, x + h_local)
        return h_attn + h_local

    def forward(self, x, attn_bias=None, edge_index=None, attn_type=None):
        x = self._attn_and_local(x, attn_bias, edge_index=edge_index, attn_type=attn_type)
        h = self.ff_dropout2(self.ffn2(self.ff_dropout1(F.relu(self.ffn1(x)))))
        return self._bn(self.norm2, x + h)

    def forward_attn_only(self, x, attn_bias=None, edge_index=None, attn_type=None, **kwargs):
        return self._attn_and_local(x, attn_bias, edge_index=edge_index, attn_type=attn_type)

    def forward_ffn_checkpointed(self, x):
        def _ffn(h):
            out = self.ff_dropout2(self.ffn2(self.ff_dropout1(F.relu(self.ffn1(h)))))
            return self._bn(self.norm2, h + out)
        return checkpoint(
            _ffn,
            x,
            use_reentrant=False,
            context_fn=lambda: batchnorm_safe_checkpoint_context_fn(self.norm2),
        )


class GraphGPS(nn.Module):
    """Distributed GraphGPS backbone with optional parallel local MPNN branch."""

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
        pre_mp_layers=0,
        local_gnn_type="none",
        **kwargs,
    ):
        super().__init__()
        self.local_gnn_type = "none" if local_gnn_type is None else str(local_gnn_type).lower()
        n_pre_mp = int(pre_mp_layers)
        self.node_encoder = nn.Linear(input_dim, hidden_dim) if n_pre_mp == 0 else None

        pre_mp_dims = [input_dim] + [hidden_dim] * n_pre_mp
        self.pre_mp = nn.ModuleList(
            [PreMPLayer(pre_mp_dims[i], pre_mp_dims[i + 1], dropout_rate) for i in range(n_pre_mp)]
        )
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    hidden_dim, dropout_rate, attention_dropout_rate, num_heads, local_gnn_type=self.local_gnn_type
                )
                for _ in range(n_layers)
            ]
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.activation_checkpoint = False
        self.activation_checkpoint_mode = "none"
        self._comm_ckpt = None

    def set_gnn_adj(self, adj_csr, adj_t_csr) -> None:
        for layer in self.layers:
            layer._gnn_adj_csr = adj_csr
            layer._gnn_adj_t_csr = adj_t_csr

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

    def forward(self, x, attn_bias, edge_index, attn_type=None):
        x = x.unsqueeze(0)
        if self.node_encoder is not None:
            x = self.node_encoder(x)
        for pre_mp_layer in self.pre_mp:
            x = pre_mp_layer(x)

        use_ckpt = self.activation_checkpoint and self.training and torch.is_grad_enabled()
        ckpt_mode = getattr(self, "activation_checkpoint_mode", "none")
        if use_ckpt and ckpt_mode == "multi_tier" and self._comm_ckpt is not None:
            self._comm_ckpt.plan(x.device)

        for i, layer in enumerate(self.layers):
            if not use_ckpt:
                x = layer(x, attn_bias, edge_index=edge_index, attn_type=attn_type)
                continue
            layer_mode = self._comm_ckpt.mode(i) if (ckpt_mode == "multi_tier" and self._comm_ckpt is not None) else ckpt_mode
            x = apply_tier(layer, layer_mode, x, attn_bias=attn_bias, edge_index=edge_index, attn_type=attn_type)

        if use_ckpt and ckpt_mode == "multi_tier" and self._comm_ckpt is not None:
            self._comm_ckpt.record_post_forward_memory(x.device)

        return F.log_softmax(self.output_proj(x[0]), dim=1)
