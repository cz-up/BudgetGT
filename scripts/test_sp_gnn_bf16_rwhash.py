"""Unit tests for:
  1. Disjoint dual-pool sampling & invariants (uniformity, nestedness, disjointness).
  2. FP32 forward/backward across GT, Graphormer, GraphGPS, and Exphormer (+ local GNN).
  3. Exact SP=1 vs SP=P equivalence for DistributedGCNConv / DistributedSAGEConv.

Usage:
  # Single-process tests:
  python -B scripts/test_sp_gnn_bf16_rwhash.py

  # Multi-GPU SP equivalence tests (2 or 4 GPUs):
  torchrun --standalone --nproc_per_node=2 scripts/test_sp_gnn_bf16_rwhash.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist

from gt_sp.initialize import (
    get_sequence_parallel_group,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    initialize_distributed,
)
from gt_sp.sp_gnn import DistributedGCNConv, DistributedSAGEConv, build_sp_gnn_adj
from models.exphormer_dist_node_level import Exphormer
from models.graphgps_dist_node_level import GraphGPS
from models.graphormer_dist_node_level import Graphormer
from models.gt_dist_node_level import GT
from utils.uniform_neighbor_sampler import (
    build_unique_csr,
    csr_contains,
    derive_domain_seed,
    filter_and_build_disjoint_rw_csr,
    sample_from_csr_subset,
    sample_neighbors_uniform,
)


def _make_random_graph(n: int = 32, avg_deg: int = 6, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    e = n * avg_deg
    src = torch.randint(0, n, (e,), generator=g)
    dst = torch.randint(0, n, (e,), generator=g)
    return torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], dim=1)


def validate_disjoint_scope(
    real_edges,
    rw_edges,
    real_ptr,
    real_csr_src,
    real_budget: int,
    rw_budget: int,
    num_nodes: int,
) -> None:
    """Verify disjoint dual-pool invariants: no self-loops, strict pool separation, and budget bounds."""
    n = int(num_nodes)
    real_keys = None
    rw_keys = None
    real_cnt = torch.zeros(n, dtype=torch.long)
    rw_cnt = torch.zeros(n, dtype=torch.long)

    if real_edges is not None and real_edges.numel() > 0:
        r_src = real_edges[0].detach().cpu().to(torch.long)
        r_dst = real_edges[1].detach().cpu().to(torch.long)
        assert not bool((r_src == r_dst).any().item()), "Self-loop found in real_edges"
        assert bool(csr_contains(real_ptr, real_csr_src, r_dst, r_src).all().item()), (
            "real_edges contains an edge outside the real graph"
        )
        real_keys = r_dst * n + r_src
        assert torch.unique(real_keys).numel() == real_keys.numel(), "Duplicate edges in real_edges"
        real_cnt = torch.bincount(r_dst, minlength=n)
        assert int(real_cnt.max().item()) <= int(real_budget), (
            f"real_edges count {int(real_cnt.max().item())} exceeds b_r={real_budget}"
        )

    if rw_edges is not None and rw_edges.numel() > 0:
        w_src = rw_edges[0].detach().cpu().to(torch.long)
        w_dst = rw_edges[1].detach().cpu().to(torch.long)
        assert not bool((w_src == w_dst).any().item()), "Self-loop found in rw_edges"
        assert not bool(csr_contains(real_ptr, real_csr_src, w_dst, w_src).any().item()), (
            "rw_edges overlaps full 1-hop real adjacency N(q)"
        )
        rw_keys = w_dst * n + w_src
        assert torch.unique(rw_keys).numel() == rw_keys.numel(), "Duplicate edges in rw_edges"
        rw_cnt = torch.bincount(w_dst, minlength=n)
        assert int(rw_cnt.max().item()) <= int(rw_budget), (
            f"rw_edges count {int(rw_cnt.max().item())} exceeds b_w={rw_budget}"
        )

    if real_keys is not None and rw_keys is not None:
        both = torch.cat([real_keys, rw_keys], dim=0)
        assert torch.unique(both).numel() == both.numel(), "real_edges and rw_edges overlap"

    tot_max = int((real_cnt + rw_cnt).max().item())
    assert tot_max <= int(real_budget) + int(rw_budget), (
        f"Total count {tot_max} exceeds b_r + b_w = {real_budget + rw_budget}"
    )


def test_uniform_sampler_and_disjoint_invariants():
    # Single destination node with degree d=10, pick k=2 across 5000 seeds.
    d, k = 10, 2
    src = torch.arange(d, dtype=torch.long)
    dst = torch.full((d,), 10, dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)

    counts = torch.zeros(d, dtype=torch.long)
    pair_seen = set()
    for s in range(5000):
        sub2 = sample_neighbors_uniform(edge_index, 2, seed=s)
        sub4 = sample_neighbors_uniform(edge_index, 4, seed=s)
        s2 = set(sub2[0].tolist())
        s4 = set(sub4[0].tolist())
        assert len(s2) == 2 and len(s4) == 4
        assert s2.issubset(s4), f"Not nested at seed {s}: {s2} vs {s4}"
        for u in s2:
            counts[u] += 1
        pair_seen.add(tuple(sorted(s2)))

    assert len(pair_seen) == 45, f"Expected all 45 pairs, got {len(pair_seen)}"
    expected = 5000 * k / d
    rel_err = ((counts.float() - expected).abs() / expected).max().item()
    assert rel_err < 0.08, f"Inclusion freq biased: counts={counts.tolist()}, max rel_err={rel_err:.3f}"

    # Verify disjoint dual-pool invariants on a synthetic graph.
    n = 64
    real_ei = _make_random_graph(n=n, avg_deg=6, seed=19)
    rw_raw = _make_random_graph(n=n, avg_deg=10, seed=23)
    real_ptr, real_csr_src, _ = build_unique_csr(real_ei, num_nodes=n, exclude_self_loops=True)
    rw_ptr, rw_csr_src, _, _ = filter_and_build_disjoint_rw_csr(rw_raw, real_ptr, real_csr_src, n)
    for b_r, b_w in ((8, 0), (6, 2), (4, 4), (2, 6), (0, 8)):
        r_seed = derive_domain_seed(42, "real_sample")
        w_seed = derive_domain_seed(42, "rw_sample")
        real_s = sample_from_csr_subset(real_ptr, real_csr_src, b_r, r_seed)
        rw_s = sample_from_csr_subset(rw_ptr, rw_csr_src, b_w, w_seed)
        validate_disjoint_scope(real_s, rw_s, real_ptr, real_csr_src, b_r, b_w, n)

    print(f"[PASS] uniform_sampler & disjoint invariants: 45/45 pairs, max rel_err={rel_err:.4f}")


def test_fp32_all_models(device: torch.device):
    n, d_in, d_h, n_cls = 32, 16, 16, 4
    edge_index = _make_random_graph(n=n, avg_deg=4, seed=1).to(device)
    x = torch.randn(n, d_in, device=device)
    y = torch.randint(0, n_cls, (n,), device=device)

    specs = [
        ("gt", GT(2, 2, d_in, d_h, n_cls, 1, 0.1, 0.0, 0.0, d_h * 2, 0), None),
        ("graphormer", Graphormer(2, 2, d_in, d_h, n_cls, 1, 0.1, 0.0, 0.1, d_h * 2, 0), None),
        ("graphgps_none", GraphGPS(2, 2, d_in, d_h, n_cls, 1, 0.1, 0.0, 0.1, d_h * 2, 0, local_gnn_type="none"), None),
        ("graphgps_gcn", GraphGPS(2, 2, d_in, d_h, n_cls, 1, 0.1, 0.0, 0.1, d_h * 2, 0, local_gnn_type="gcn"), "gcn"),
        ("graphgps_sage", GraphGPS(2, 2, d_in, d_h, n_cls, 1, 0.1, 0.0, 0.1, d_h * 2, 0, local_gnn_type="sage"), "sage"),
        ("exphormer_gcn", Exphormer(2, 2, d_in, d_h, n_cls, 1, 0.1, 0.0, 0.0, d_h * 2, 0, local_gnn_type="gcn"), "gcn"),
        ("exphormer_sage", Exphormer(2, 2, d_in, d_h, n_cls, 1, 0.1, 0.0, 0.0, d_h * 2, 0, local_gnn_type="sage"), "sage"),
    ]
    for name, model, gnn_type in specs:
        model = model.to(device)
        if gnn_type is not None:
            adj, adj_t = build_sp_gnn_adj(edge_index, n, gnn_type=gnn_type, device=device)
            model.set_gnn_adj(adj, adj_t)
        model.zero_grad()
        out = model(x, None, edge_index)
        loss = torch.nn.functional.nll_loss(out, y)
        loss.backward()
        n_with_grad = 0
        for p_name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"{name}.{p_name} non-finite grad"
                n_with_grad += 1
            elif p_name.startswith("layers.") and "edge_type" not in p_name and "edge_proj" not in p_name:
                raise AssertionError(f"{name}.{p_name} missing grad")
        assert n_with_grad > 0, f"{name} produced no gradients"
        print(f"[PASS] fp32 fwd+bwd: {name} (loss={loss.item():.4f}, grads={n_with_grad})")


def test_sp_gnn_equivalence(device: torch.device):
    sp_world = get_sequence_parallel_world_size()
    sp_rank = get_sequence_parallel_rank()
    n = 32 * sp_world
    d_h = 16
    edge_index = _make_random_graph(n=n, avg_deg=5, seed=7).to(device)
    torch.manual_seed(123)
    x_full = torch.randn(1, n, d_h, device=device, requires_grad=True)
    grad_out_full = torch.randn(1, n, d_h, device=device)

    n_local = n // sp_world
    s, e = sp_rank * n_local, (sp_rank + 1) * n_local

    for gnn_type, cls in [("gcn", DistributedGCNConv), ("sage", DistributedSAGEConv)]:
        adj, adj_t = build_sp_gnn_adj(edge_index, n, gnn_type=gnn_type, device=device)
        torch.manual_seed(999)
        layer = cls(d_h).to(device)

        if gnn_type == "gcn":
            ref_out = torch.sparse.mm(adj, layer.lin(x_full)[0]).unsqueeze(0)
        else:
            ref_out = torch.sparse.mm(adj, layer.lin_neigh(x_full)[0]).unsqueeze(0) + layer.lin_root(x_full)
        ref_out.backward(grad_out_full)
        ref_x_grad = x_full.grad[:, s:e].detach().clone()
        ref_param_grads = {k: p.grad.detach().clone() for k, p in layer.named_parameters()}
        x_full.grad = None
        layer.zero_grad()

        x_local = x_full[:, s:e].detach().clone().requires_grad_(True)
        sp_out = layer(x_local, adj, adj_t)
        sp_out.backward(grad_out_full[:, s:e])
        for p in layer.parameters():
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=get_sequence_parallel_group())

        out_diff = (sp_out - ref_out[:, s:e]).abs().max().item()
        xgrad_diff = (x_local.grad - ref_x_grad).abs().max().item()
        pgrad_diff = max(
            (p.grad - ref_param_grads[k]).abs().max().item()
            for k, p in layer.named_parameters()
        )
        assert out_diff < 1e-5, f"{gnn_type} out_diff={out_diff}"
        assert xgrad_diff < 1e-5, f"{gnn_type} xgrad_diff={xgrad_diff}"
        assert pgrad_diff < 1e-4, f"{gnn_type} pgrad_diff={pgrad_diff}"
        if sp_rank == 0:
            print(
                f"[PASS] SP={sp_world} {gnn_type} equiv: "
                f"out={out_diff:.2e}, x_grad={xgrad_diff:.2e}, p_grad={pgrad_diff:.2e}"
            )


def main():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        class _Args:
            distributed_backend = "nccl" if torch.cuda.is_available() else "gloo"
            distributed_timeout_minutes = 5
            sequence_parallel_size = world_size
            num_global_node = 0

        args = _Args()
        initialize_distributed(args)
        device = torch.device(f"cuda:{args.local_rank}") if torch.cuda.is_available() else torch.device("cpu")
        if args.rank == 0:
            test_uniform_sampler_and_disjoint_invariants()
        test_sp_gnn_equivalence(device)
        dist.barrier()
        if args.rank == 0:
            print("ALL_DISTRIBUTED_TESTS_OK")
        dist.destroy_process_group()
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        test_uniform_sampler_and_disjoint_invariants()
        test_fp32_all_models(device)
        print("ALL_SINGLE_PROCESS_TESTS_OK")


if __name__ == "__main__":
    main()
