# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch
from typing import Any, Tuple
from torch import Tensor
from torch.nn import Module
import torch.distributed as dist

from gt_sp.comm_profiler import profile_call
from gt_sp.layer import sp_all_to_all
from gt_sp.initialize import (
    get_2d_sp_groups,
    get_sequence_parallel_world_size,
)


class _SeqAllToAll(torch.autograd.Function):

    @staticmethod
    def _run_all_to_all(group: dist.ProcessGroup, input: Tensor, scatter_idx: int, gather_idx: int, tag: str) -> Tensor:
        seq_world_size = dist.get_world_size(group)

        input_list = [t.contiguous() for t in torch.tensor_split(input, seq_world_size, scatter_idx)]
        output_list = [torch.empty_like(input_list[0]) for _ in range(seq_world_size)]
        payload_bytes = int(input.numel() * input.element_size())

        def _collective():
            sp_all_to_all(output_list, input_list, group)
            return torch.cat(output_list, dim=gather_idx).contiguous()

        return profile_call(tag, _collective, device=input.device, payload_bytes=payload_bytes)

    @staticmethod
    def forward(ctx: Any, group: dist.ProcessGroup, input: Tensor, scatter_idx: int, gather_idx: int) -> Tensor:

        ctx.group = group
        ctx.scatter_idx = scatter_idx
        ctx.gather_idx = gather_idx

        return _SeqAllToAll._run_all_to_all(group, input, scatter_idx, gather_idx, "seq_all_to_all_fwd")

    @staticmethod
    def backward(ctx: Any, *grad_output: Tensor) -> Tuple[None, Tensor, None, None]:
        grad_input = _SeqAllToAll._run_all_to_all(
            ctx.group,
            grad_output[0],
            ctx.gather_idx,
            ctx.scatter_idx,
            "seq_all_to_all_bwd",
        )
        return (None, grad_input, None, None)


class _SeqAllGather(torch.autograd.Function):
    """All-gather along dim=1 (sequence) across query-parallel subgroup;
    backward is reduce-scatter (SUM) along dim=1."""

    @staticmethod
    def forward(ctx: Any, group: dist.ProcessGroup, input: Tensor) -> Tensor:
        ctx.group = group
        r = dist.get_world_size(group)
        x = input.contiguous()
        out_list = [torch.empty_like(x) for _ in range(r)]
        payload_bytes = int(x.numel() * x.element_size() * r)

        def _collective():
            dist.all_gather(out_list, x, group=group)
            return torch.cat(out_list, dim=1).contiguous()

        return profile_call("seq_all_gather_fwd", _collective, device=x.device, payload_bytes=payload_bytes)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tuple[None, Tensor]:
        group = ctx.group
        r = dist.get_world_size(group)
        chunks = [c.contiguous() for c in torch.tensor_split(grad_output, r, dim=1)]
        grad_in = torch.empty_like(chunks[0])
        payload_bytes = int(grad_output.numel() * grad_output.element_size())

        def _collective():
            dist.reduce_scatter(grad_in, chunks, op=dist.ReduceOp.SUM, group=group)
            return grad_in

        return None, profile_call("seq_reduce_scatter_bwd", _collective, device=grad_output.device, payload_bytes=payload_bytes)


class DistributedAttentionNodeLevel(torch.nn.Module):
    """Distributed attention for node-level tasks (GT / GraphGPS / Exphormer).

    Supports both 1D Ulysses SP (when num_heads % P == 0) and 2D (u, r)
    Head x Query-Block SP (when P > num_heads or num_heads % P != 0):
      - u = gcd(num_heads, P) partitions heads via all-to-all within head_group
      - r = P // u partitions destination queries; K/V are all-gathered across
        query_group while Q and edge_index are kept strictly local to [dst_start, dst_end).
    """

    def __init__(
        self,
        local_attention: Module,
        sequence_process_group: dist.ProcessGroup,
        scatter_idx: int = 2,  # head
        gather_idx: int = 1,  # s
        num_heads: int = None,
    ) -> None:

        super(DistributedAttentionNodeLevel, self).__init__()
        self.local_attn = local_attention
        self.spg = sequence_process_group
        self.scatter_idx = scatter_idx
        self.gather_idx = gather_idx

        self._u = get_sequence_parallel_world_size()
        self._r = 1
        self._head_group = sequence_process_group
        self._query_group = None
        self._head_rank = 0
        self._query_rank = 0
        if num_heads is not None and self._u > 1:
            (
                self._head_group,
                self._query_group,
                self._u,
                self._r,
                self._head_rank,
                self._query_rank,
            ) = get_2d_sp_groups(num_heads)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, attn_bias: Tensor, edge_index: Tensor, attn_type, *args: Any) -> Tensor:
        if self._r == 1:
            query_layer = _SeqAllToAll.apply(self.spg, query, self.scatter_idx, self.gather_idx)
            key_layer = _SeqAllToAll.apply(self.spg, key, self.scatter_idx, self.gather_idx)
            value_layer = _SeqAllToAll.apply(self.spg, value, self.scatter_idx, self.gather_idx)

            if attn_bias is not None:
                attn_bias_layer = _SeqAllToAll.apply(self.spg, attn_bias, 1, 2)
            else:
                attn_bias_layer = attn_bias

            context_layer = self.local_attn(
                query_layer, key_layer, value_layer,
                attn_bias_layer, edge_index, attn_type, *args,
            )

            output = _SeqAllToAll.apply(self.spg, context_layer, self.gather_idx, self.scatter_idx)
            return output

        # 2D (u, r) Head x Query-Block SP path
        if self._u > 1:
            query_layer = _SeqAllToAll.apply(self._head_group, query, self.scatter_idx, self.gather_idx)
            key_chunk = _SeqAllToAll.apply(self._head_group, key, self.scatter_idx, self.gather_idx)
            value_chunk = _SeqAllToAll.apply(self._head_group, value, self.scatter_idx, self.gather_idx)
        else:
            query_layer = query
            key_chunk = key
            value_chunk = value

        key_layer = _SeqAllGather.apply(self._query_group, key_chunk)
        value_layer = _SeqAllGather.apply(self._query_group, value_chunk)

        if attn_bias is not None:
            raise NotImplementedError("attn_bias is not yet supported with 2D (r > 1) query-block SP.")

        local_edges = edge_index
        if isinstance(edge_index, torch.Tensor) and edge_index.numel() > 0:
            s_q = query_layer.size(1)
            dst_start = self._query_rank * s_q
            dst_end = dst_start + s_q
            dst = edge_index[1]
            mask = (dst >= dst_start) & (dst < dst_end)
            local_edges = edge_index[:, mask]
            local_edges[1] = local_edges[1] - dst_start

        context_layer = self.local_attn(
            query_layer, key_layer, value_layer,
            None, local_edges, attn_type, *args,
        )

        if self._u > 1:
            output = _SeqAllToAll.apply(self._head_group, context_layer, self.gather_idx, self.scatter_idx)
        else:
            output = context_layer
        return output
