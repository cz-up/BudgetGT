#!/usr/bin/env python3
"""Benchmark harness for CoBFormer (2024) on snap-patents.

Imports the unmodified CoBFormer model, training loop, and mini-batch runner
from --repo_dir and evaluates METIS-partitioned training on snap-patents.
"""
import argparse
import ctypes
import os
import random
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch_geometric.utils import remove_self_loops, to_undirected


def fix_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def load_snap_patents(dataset_dir: str, nc_dataset_cls, keep_directed: bool = False):
    droot = os.path.join(dataset_dir, "snap-patents")
    t0 = time.perf_counter()
    x = torch.load(os.path.join(droot, "x.pt"), map_location="cpu").float()
    edge_index = torch.load(os.path.join(droot, "edge_index.pt"), map_location="cpu").long()
    y = torch.load(os.path.join(droot, "y.pt"), map_location="cpu").reshape(-1).long()
    split_idx = torch.load(os.path.join(droot, "split_idx.pt"), map_location="cpu")
    if isinstance(split_idx, (list, tuple)):
        split_idx = split_idx[0]

    num_nodes = int(x.size(0))
    if not keep_directed:
        edge_index = to_undirected(edge_index, num_nodes=num_nodes)

    def _to_mask(v):
        t = v.detach().cpu().view(-1) if isinstance(v, torch.Tensor) else torch.tensor(v).view(-1)
        if t.dtype == torch.bool:
            return t.bool()
        m = torch.zeros(num_nodes, dtype=torch.bool)
        m[t.long()] = True
        return m

    ds = nc_dataset_cls("snap-patents")
    ds.graph = {"edge_index": edge_index, "edge_feat": None, "node_feat": x, "num_nodes": num_nodes}
    ds.label = y
    ds.train_mask = _to_mask(split_idx["train"])
    ds.valid_mask = _to_mask(split_idx.get("valid", split_idx.get("val")))
    ds.test_mask = _to_mask(split_idx["test"])
    print(
        f"[DATA] snap-patents N={num_nodes} E={edge_index.size(1)} F={x.size(1)} "
        f"C={int(y.max().item()) + 1} keep_directed={keep_directed} "
        f"load={time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return ds


def fast_metis_partition(metis_mod, edge_index: torch.Tensor, num_nodes: int, n_patches: int) -> torch.Tensor:
    """Direct CSR-to-METIS graph partitioning into n_patches padded node groups."""
    t0 = time.perf_counter()
    ei, _ = remove_self_loops(edge_index)
    ei = to_undirected(ei, num_nodes=num_nodes)
    row, col = ei[0].numpy(), ei[1].numpy()
    csr = sp.csr_matrix((np.ones(row.shape[0], dtype=np.int8), (row, col)), shape=(num_nodes, num_nodes))
    csr.sum_duplicates()
    csr.sort_indices()
    t_csr = time.perf_counter() - t0

    np_idx_dtype = np.int32 if ctypes.sizeof(metis_mod.idx_t) == 4 else np.int64
    indptr = np.ascontiguousarray(csr.indptr, dtype=np_idx_dtype)
    indices = np.ascontiguousarray(csr.indices, dtype=np_idx_dtype)

    nvtxs = metis_mod.idx_t(num_nodes)
    ncon = metis_mod.idx_t(1)
    xadj = (metis_mod.idx_t * indptr.size).from_buffer(indptr)
    adjncy = (metis_mod.idx_t * indices.size).from_buffer(indices)
    mgraph = metis_mod.METIS_Graph(nvtxs, ncon, xadj, adjncy, None, None, None)

    t1 = time.perf_counter()
    cuts, membership = metis_mod.part_graph(mgraph, n_patches, recursive=True)
    t_metis = time.perf_counter() - t1

    mem = np.asarray(membership[:num_nodes], dtype=np.int64)
    order = np.argsort(mem, kind="stable")
    counts = np.bincount(mem[order], minlength=n_patches)
    max_patch_size = int(counts.max())
    offsets = np.zeros(n_patches + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])

    patch_np = np.full((n_patches, max_patch_size), num_nodes, dtype=np.int64)
    for i in range(n_patches):
        c = counts[i]
        if c > 0:
            patch_np[i, :c] = order[offsets[i] : offsets[i + 1]]

    print(
        f"[METIS] n_patches={n_patches} max_patch_size={max_patch_size} "
        f"edge_cuts={cuts} csr={t_csr:.2f}s metis={t_metis:.2f}s total={time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return torch.from_numpy(patch_np)


def probe_fullgraph_oom(cobformer_cls, data, patch, split_idx, args, device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    num_nodes = data.graph["num_nodes"]
    num_classes = int(data.label.max().item()) + 1
    num_features = int(data.graph["node_feat"].shape[-1])
    model = cobformer_cls(
        num_nodes,
        num_features,
        args.num_hidden,
        num_classes,
        F.relu,
        layers=1,
        gcn_layers=args.gcn_layers,
        gcn_type=args.gcn_type,
        n_head=args.n_head,
        alpha=args.alpha,
        tau=args.tau,
        gcn_use_bn=args.gcn_use_bn,
        use_patch_attn=True,
    ).to(device)
    try:
        pred1, pred2 = model(
            data.graph["node_feat"].to(device), patch.to(device), data.graph["edge_index"].to(device)
        )
        y_oh = F.one_hot(data.label, num_classes).float().to(device)
        loss = model.loss(pred1, pred2, y_oh, split_idx["train"].to(device))
        loss.backward()
        torch.cuda.synchronize(device)
        alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        print(
            f"[FULLGRAPH-PROBE] FITS! peak_alloc={alloc:.1f} MiB peak_res={res:.1f} MiB",
            flush=True,
        )
        return True
    except torch.cuda.OutOfMemoryError as exc:
        print(f"[FULLGRAPH-PROBE] OOM! ({str(exc).splitlines()[0]})", flush=True)
        return False
    finally:
        del model
        torch.cuda.empty_cache()


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="CoBFormer single-GPU benchmark wrapper.")
    parser.add_argument("--repo_dir", type=str, default="./baselines/CoBFormer", help="Path to CoBFormer repo.")
    parser.add_argument("--dataset_dir", type=str, default="./dataset", help="Preprocessed dataset root.")
    parser.add_argument("--dataset", type=str, default="snap-patents", choices=["snap-patents"])
    parser.add_argument("--tag", type=str, default="prodcfg_p8192")
    parser.add_argument("--n_patch", type=int, default=8192)
    parser.add_argument("--batch_size", type=int, default=150000)
    parser.add_argument("--num_hidden", type=int, default=256)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--gcn_type", type=int, default=2)
    parser.add_argument("--gcn_layers", type=int, default=3)
    parser.add_argument("--gcn_use_bn", action="store_true", default=True)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--tau", type=float, default=0.7)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--keep_directed", action="store_true")
    parser.add_argument("--skip_probe", action="store_true")
    parser.add_argument("--force_metis", action="store_true")
    parser.add_argument("--show_details", action="store_true", default=True)
    args = parser.parse_args()

    cob_dir = os.path.abspath(args.repo_dir)
    os.environ.setdefault("METIS_DLL", os.path.join(cob_dir, "libmetis.so"))
    sys.path.insert(0, cob_dir)

    import metis
    from Data.get_data import NCDataset
    from Model.CoBFormer import CoBFormer
    from run_batch import run_batch

    print(f"[CONFIG] {args}", flush=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(device)
    fix_seed(args.seed)

    data = load_snap_patents(args.dataset_dir, NCDataset, keep_directed=args.keep_directed)
    part_dir = os.path.join(cob_dir, "Data", "partition")
    os.makedirs(part_dir, exist_ok=True)
    suffix = "dir" if args.keep_directed else "undir"
    part_path = os.path.join(part_dir, f"snap-patents_{suffix}_partition_{args.n_patch}.pt")
    meta_path = part_path + ".prep_wall"

    prep_t0 = time.perf_counter()
    if os.path.exists(part_path) and not args.force_metis:
        patch = torch.load(part_path)
        prep_wall = float(open(meta_path).read().strip()) if os.path.exists(meta_path) else (time.perf_counter() - prep_t0)
        print(f"[METIS-CACHE] Loaded {part_path} shape={tuple(patch.shape)} prep_wall={prep_wall:.2f}s", flush=True)
    else:
        patch = fast_metis_partition(metis, data.graph["edge_index"], data.graph["num_nodes"], args.n_patch)
        prep_wall = time.perf_counter() - prep_t0
        torch.save(patch, part_path)
        with open(meta_path, "w") as mf:
            mf.write(f"{prep_wall:.4f}\n")

    data.graph["num_nodes"] += 1
    data.graph["node_feat"] = F.pad(data.graph["node_feat"], [0, 0, 0, 1])
    data.label = F.pad(data.label, [0, 1])
    split_idx = {
        "train": F.pad(data.train_mask, [0, 1]),
        "valid": F.pad(data.valid_mask, [0, 1]),
        "test": F.pad(data.test_mask, [0, 1]),
    }

    if not args.skip_probe:
        probe_fullgraph_oom(CoBFormer, data, patch, split_idx, args, device)

    config = {
        "seed": args.seed,
        "num_hidden": args.num_hidden,
        "activation": "relu",
        "base_model": "GCNConv",
        "num_layers": 1,
        "n_head": args.n_head,
        "num_epochs": args.epochs,
        "weight_decay": args.weight_decay,
    }

    gnn_tests, trans_tests, gnn_vals, trans_vals, run_walls = [], [], [], [], []
    peak_alloc_max, peak_res_max = 0.0, 0.0

    for r in range(args.runs):
        fix_seed(args.seed + r)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        res_gnn, res_trans = run_batch(
            args, config, device, data, patch, args.batch_size, split_idx,
            args.alpha, args.tau, f"snap_{args.tag}_r{r}",
        )
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        peak_alloc_max = max(peak_alloc_max, alloc)
        peak_res_max = max(peak_res_max, res)
        run_walls.append(dt)
        gnn_vals.append(float(res_gnn[0]) * 100.0)
        gnn_tests.append(float(res_gnn[1]) * 100.0)
        trans_vals.append(float(res_trans[0]) * 100.0)
        trans_tests.append(float(res_trans[1]) * 100.0)

    mean_wall = float(np.mean(run_walls))
    print("=" * 60, flush=True)
    print(
        f"[SUMMARY] dataset=snap-patents tag={args.tag} mode=mb runs={args.runs} "
        f"prep_wall={prep_wall:.2f}s train_wall={mean_wall:.2f}s ({mean_wall / 3600:.4f}h) "
        f"gnn_test={np.mean(gnn_tests):.2f}±{np.std(gnn_tests):.2f}% "
        f"trans_test={np.mean(trans_tests):.2f}±{np.std(trans_tests):.2f}% "
        f"peak_alloc={peak_alloc_max:.1f} MiB peak_res={peak_res_max:.1f} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
