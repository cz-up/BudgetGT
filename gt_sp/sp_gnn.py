"""Sequence-Parallel local GNN (MPNN) branches using fused CSR SpMM.

In BudgetGT's SP layout, each rank holds a local node slice x_local of shape
(B, N/P, d). Because GCN and GraphSAGE message aggregation acts independently
across feature channels, we scatter the feature dimension (d -> d/P) and gather
the sequence dimension (N/P -> N) via _SeqAllToAll, run exact sparse matrix
multiplication over the real graph topology with zero O(|E| * d) edge-tensor
materialization, and all-to-all back to (B, N/P, d).

Design notes:
- Uses a custom autograd.Function (_SparseCSRMm) wrapping torch.sparse.mm with
  precomputed (adj_csr, adj_t_csr) so forward and backward both execute fast
  CSR SpMM and remain compatible with PyTorch 2.1 (whose built-in CSR sparse.mm
  lacks autograd backward) as well as bf16/fp16 autocast.
- Adjacency tensors are attached as plain Python attributes (via set_gnn_adj),
  NOT registered as nn.Module buffers, so dist.broadcast in
  sync_params_and_buffers() and state_dict checkpoints are unaffected.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from gt_sp.gt_layer import _SeqAllToAll
from gt_sp.initialize import (
    get_sequence_parallel_group,
    get_sequence_parallel_world_size,
    sequence_parallel_is_initialized,
)


class _SparseCSRMm(torch.autograd.Function):
    """Differentiable CSR SpMM: Y = A_csr @ X, dX = A_csr^T @ dY."""

    @staticmethod
    def forward(ctx, adj_csr: torch.Tensor, adj_t_csr: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        ctx.adj_t_csr = adj_t_csr
        x_in = x if x.dtype == adj_csr.dtype else x.to(adj_csr.dtype)
        out = torch.sparse.mm(adj_csr, x_in)
        return out if out.dtype == x.dtype else out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        adj_t_csr = ctx.adj_t_csr
        g_in = grad_output if grad_output.dtype == adj_t_csr.dtype else grad_output.to(adj_t_csr.dtype)
        grad_x = torch.sparse.mm(adj_t_csr, g_in)
        grad_x = grad_x if grad_x.dtype == grad_output.dtype else grad_x.to(grad_output.dtype)
        return None, None, grad_x


def build_sp_gnn_adj(
    edge_index: torch.Tensor,
    num_nodes: int,
    gnn_type: str = "gcn",
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build normalized (adj_csr, adj_t_csr) of shape (num_nodes, num_nodes).

    Edge convention matches the rest of the repository:
      edge_index[0] = src, edge_index[1] = dst  (message flows src -> dst).
    Therefore A[dst, src] carries the aggregation weight.

    - gcn : D_in^(-1/2) (A + I) D_out^(-1/2), deduplicated binary adjacency + self-loops.
    - sage: D_in^(-1) A, deduplicated binary adjacency without self-loops
            (DistributedSAGEConv adds the self/root linear projection separately).
    """
    gnn_type = str(gnn_type).lower()
    if gnn_type not in ("gcn", "sage"):
        raise ValueError(f"Unsupported local_gnn_type={gnn_type!r}; expected 'gcn' or 'sage'.")

    n = int(num_nodes)
    src = edge_index[0].to(torch.long)
    dst = edge_index[1].to(torch.long)
    valid = (src >= 0) & (src < n) & (dst >= 0) & (dst < n)
    if not bool(valid.all()):
        src = src[valid]
        dst = dst[valid]

    if gnn_type == "gcn":
        self_idx = torch.arange(n, dtype=torch.long, device=src.device)
        row = torch.cat([dst, self_idx], dim=0)
        col = torch.cat([src, self_idx], dim=0)
    else:
        row = dst
        col = src

    # Deduplicate edges via COO coalesce (binary weights).
    ones = torch.ones(row.numel(), dtype=torch.float32, device=row.device)
    coo = torch.sparse_coo_tensor(torch.stack([row, col], dim=0), ones, size=(n, n)).coalesce()
    row_u, col_u = coo.indices()[0], coo.indices()[1]

    if gnn_type == "gcn":
        deg_row = torch.bincount(row_u, minlength=n).to(torch.float32)
        deg_col = torch.bincount(col_u, minlength=n).to(torch.float32)
        denom = deg_row[row_u] * deg_col[col_u]
        val = torch.where(denom > 0, denom.rsqrt(), torch.zeros_like(denom))
    else:
        deg_row = torch.bincount(row_u, minlength=n).to(torch.float32).clamp(min=1.0)
        val = 1.0 / deg_row[row_u]

    adj_csr = (
        torch.sparse_coo_tensor(torch.stack([row_u, col_u], dim=0), val, size=(n, n))
        .coalesce()
        .to_sparse_csr()
    )
    adj_t_csr = (
        torch.sparse_coo_tensor(torch.stack([col_u, row_u], dim=0), val, size=(n, n))
        .coalesce()
        .to_sparse_csr()
    )
    if device is not None:
        adj_csr = adj_csr.to(device)
        adj_t_csr = adj_t_csr.to(device)
    return adj_csr, adj_t_csr


def _sp_propagate(h_local: torch.Tensor, adj_csr: torch.Tensor, adj_t_csr: torch.Tensor) -> torch.Tensor:
    """Propagate h_local (B, N_local, d) over (adj_csr, adj_t_csr) under SP."""
    if adj_csr is None or adj_t_csr is None:
        raise RuntimeError(
            "Local GNN branch is enabled but adjacency tensors were not attached. "
            "Call model.set_gnn_adj(adj_csr, adj_t_csr) before forward()."
        )

    use_sp = sequence_parallel_is_initialized() and get_sequence_parallel_world_size() > 1
    if use_sp:
        sp_world = get_sequence_parallel_world_size()
        if h_local.size(-1) % sp_world != 0:
            raise ValueError(
                f"Distributed local GNN requires hidden_dim ({h_local.size(-1)}) "
                f"to be divisible by sequence_parallel_size ({sp_world})."
            )
        spg = get_sequence_parallel_group()
        h_full = _SeqAllToAll.apply(spg, h_local, 2, 1)  # (B, N, d/P)
    else:
        h_full = h_local

    b, n, c = h_full.shape
    if b == 1:
        out_full = _SparseCSRMm.apply(adj_csr, adj_t_csr, h_full[0]).unsqueeze(0)
    else:
        out_slices = [_SparseCSRMm.apply(adj_csr, adj_t_csr, h_full[i]) for i in range(b)]
        out_full = torch.stack(out_slices, dim=0)

    if use_sp:
        return _SeqAllToAll.apply(spg, out_full, 1, 2)  # (B, N_local, d)
    return out_full


class DistributedGCNConv(nn.Module):
    """Exact full-graph GCN layer under sequence parallelism."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.lin = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, x: torch.Tensor, adj_csr: torch.Tensor, adj_t_csr: torch.Tensor) -> torch.Tensor:
        h = self.lin(x)
        return _sp_propagate(h, adj_csr, adj_t_csr)


class DistributedSAGEConv(nn.Module):
    """Exact full-graph GraphSAGE (mean) layer under sequence parallelism."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.lin_neigh = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_root = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, x: torch.Tensor, adj_csr: torch.Tensor, adj_t_csr: torch.Tensor) -> torch.Tensor:
        h_neigh = _sp_propagate(self.lin_neigh(x), adj_csr, adj_t_csr)
        return h_neigh + self.lin_root(x)


def build_sp_gnn_layer(local_gnn_type: str, hidden_dim: int) -> Optional[nn.Module]:
    kind = "none" if local_gnn_type is None else str(local_gnn_type).lower()
    if kind == "none":
        return None
    if kind == "gcn":
        return DistributedGCNConv(hidden_dim)
    if kind == "sage":
        return DistributedSAGEConv(hidden_dim)
    raise ValueError(f"Unsupported local_gnn_type={local_gnn_type!r}; expected 'none', 'gcn', or 'sage'.")
