"""Exact SP=1 vs SP=P numerical equivalence tests for 2D (u, r) Head x Query-Block SP.

Tests P > num_heads cases (e.g., num_heads=2 on SP=4 giving u=2, r=2,
and num_heads=1 on SP=4 giving u=1, r=4), covering:
  - GT (sparse)
  - GraphGPS (sparse, local_gnn_type=none & gcn)
  - Exphormer (3-row edge_index with edge types 0/1, local_gnn_type=none & gcn)

Usage (on a 4-GPU CUDA machine):
  torchrun --standalone --nproc_per_node=4 scripts/test_2d_sp_equiv.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist

import gt_sp.initialize as sp_init
from gt_sp.initialize import (
    get_sequence_parallel_group,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    initialize_distributed,
)
from gt_sp.sp_gnn import build_sp_gnn_adj
from models.exphormer_dist_node_level import Exphormer
from models.graphgps_dist_node_level import GraphGPS
from models.gt_dist_node_level import GT


def _make_graph(n: int, avg_deg: int = 5, with_edge_type: bool = False, seed: int = 11):
    g = torch.Generator().manual_seed(seed)
    e = n * avg_deg
    src = torch.randint(0, n, (e,), generator=g)
    dst = torch.randint(0, n, (e,), generator=g)
    edge_index = torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], dim=1)
    if with_edge_type:
        etype = torch.randint(0, 2, (edge_index.size(1),), generator=g)
        edge_index = torch.cat([edge_index, etype.unsqueeze(0)], dim=0)
    return edge_index


def _build_ref_and_sp(model_fn, device):
    """Build identical SP=1 reference model and SP=P distributed model."""
    # Temporarily disable SP flag to construct a pure SP=1 reference model.
    saved_grp = sp_init._SEQUENCE_PARALLEL_GROUP
    sp_init._SEQUENCE_PARALLEL_GROUP = None
    try:
        torch.manual_seed(777)
        ref_model = model_fn().to(device)
    finally:
        sp_init._SEQUENCE_PARALLEL_GROUP = saved_grp

    torch.manual_seed(777)
    sp_model = model_fn().to(device)
    sp_keys = set(sp_model.state_dict().keys())
    mapped = {}
    for k, v in ref_model.state_dict().items():
        if k in sp_keys:
            mapped[k] = v
        else:
            k_sp = k.replace(".dist_attn.", ".dist_attn.local_attn.")
            mapped[k_sp] = v
    sp_model.load_state_dict(mapped)
    sp_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(
        sp_model, process_group=get_sequence_parallel_group()
    )
    return ref_model, sp_model


def check_case(name: str, model_fn, n: int, d_in: int, gnn_type, with_edge_type: bool, device):
    sp_world = get_sequence_parallel_world_size()
    sp_rank = get_sequence_parallel_rank()
    n_local = n // sp_world
    s, e = sp_rank * n_local, (sp_rank + 1) * n_local

    edge_index = _make_graph(n, avg_deg=5, with_edge_type=with_edge_type, seed=13).to(device)
    torch.manual_seed(42)
    x_full = torch.randn(n, d_in, device=device, requires_grad=True)
    y_full = torch.randint(0, 4, (n,), device=device)

    ref_model, sp_model = _build_ref_and_sp(model_fn, device)
    if gnn_type is not None:
        adj, adj_t = build_sp_gnn_adj(edge_index[:2], n, gnn_type=gnn_type, device=device)
        ref_model.set_gnn_adj(adj, adj_t)
        sp_model.set_gnn_adj(adj, adj_t)

    # Zero dropout so train-mode BN/SyncBN forward+backward is deterministic.
    ref_model.train()
    sp_model.train()

    # Run ref_model with SP disabled so SP-aware modules (e.g. sp_gnn) run as SP=1.
    saved_grp = sp_init._SEQUENCE_PARALLEL_GROUP
    sp_init._SEQUENCE_PARALLEL_GROUP = None
    try:
        ref_out = ref_model(x_full, None, edge_index, attn_type="sparse")
        ref_loss = torch.nn.functional.nll_loss(ref_out, y_full)
        ref_loss.backward()
    finally:
        sp_init._SEQUENCE_PARALLEL_GROUP = saved_grp
    ref_x_grad = x_full.grad[s:e].detach().clone()
    ref_p_grads = {k: p.grad.detach().clone() for k, p in ref_model.named_parameters() if p.grad is not None}

    x_local = x_full[s:e].detach().clone().requires_grad_(True)
    sp_out = sp_model(x_local, None, edge_index, attn_type="sparse")
    # Match main_node_fullgraph_sp.py global-mean loss scaling: sum / N
    sp_loss = torch.nn.functional.nll_loss(sp_out, y_full[s:e], reduction="sum") / n
    sp_loss.backward()
    for p in sp_model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=get_sequence_parallel_group())

    out_diff = (sp_out - ref_out[s:e]).abs().max().item()
    xgrad_diff = (x_local.grad - ref_x_grad).abs().max().item()
    pgrad_diff = max(
        (p.grad - ref_p_grads[k if k in ref_p_grads else k.replace(".dist_attn.local_attn.", ".dist_attn.")]).abs().max().item()
        for k, p in sp_model.named_parameters()
        if (k in ref_p_grads or k.replace(".dist_attn.local_attn.", ".dist_attn.") in ref_p_grads) and p.grad is not None
    )
    assert out_diff < 1e-4, f"{name}: out_diff={out_diff}"
    assert xgrad_diff < 1e-4, f"{name}: xgrad_diff={xgrad_diff}"
    assert pgrad_diff < 2e-4, f"{name}: pgrad_diff={pgrad_diff}"
    if sp_rank == 0:
        print(f"[PASS] {name}: out={out_diff:.2e}, x_grad={xgrad_diff:.2e}, p_grad={pgrad_diff:.2e}")


def main():
    class _Args:
        distributed_backend = "nccl" if torch.cuda.is_available() else "gloo"
        distributed_timeout_minutes = 5
        sequence_parallel_size = int(os.environ.get("WORLD_SIZE", "1"))
        num_global_node = 0

    args = _Args()
    initialize_distributed(args)
    device = torch.device(f"cuda:{args.local_rank}")
    sp_world = get_sequence_parallel_world_size()
    n = 32 * sp_world
    d_in, d_h = 16, 16

    cases = [
        ("GT_H2_P4", lambda: GT(2, 2, d_in, d_h, 4, 1, 0.0, 0.0, 0.0, d_h * 2, 0), None, False),
        ("GPS_H2_P4_none", lambda: GraphGPS(2, 2, d_in, d_h, 4, 1, 0.0, 0.0, 0.0, d_h * 2, 0, local_gnn_type="none"), None, False),
        ("GPS_H2_P4_gcn", lambda: GraphGPS(2, 2, d_in, d_h, 4, 1, 0.0, 0.0, 0.0, d_h * 2, 0, local_gnn_type="gcn"), "gcn", False),
        ("Exp_H2_P4_etype_none", lambda: Exphormer(2, 2, d_in, d_h, 4, 1, 0.0, 0.0, 0.0, d_h * 2, 0, pre_mp_layers=1, local_gnn_type="none"), None, True),
        ("Exp_H2_P4_etype_gcn", lambda: Exphormer(2, 2, d_in, d_h, 4, 1, 0.0, 0.0, 0.0, d_h * 2, 0, pre_mp_layers=1, local_gnn_type="gcn"), "gcn", True),
        ("Exp_H1_P4_etype_gcn", lambda: Exphormer(2, 1, d_in, d_h, 4, 1, 0.0, 0.0, 0.0, d_h * 2, 0, pre_mp_layers=1, local_gnn_type="gcn"), "gcn", True),
    ]
    for name, fn, gnn_type, with_etype in cases:
        check_case(name, fn, n, d_in, gnn_type, with_etype, device)

    dist.barrier()
    if args.rank == 0:
        print("ALL_2D_SP_TESTS_OK")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
