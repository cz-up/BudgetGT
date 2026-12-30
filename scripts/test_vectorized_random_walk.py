"""Validation for the vectorized _run_random_walk (gt_sp/utils.py).

Run on the server from the repo root:
    OMP_NUM_THREADS=8 python scripts/test_vectorized_random_walk.py [--skip-large]

A  distribution: empirical d-step distributions vs the exact P^d on a small
   graph with dead ends; DGL and torch_cluster measured the same way as a
   reference for the sampling-noise level.
B  determinism: same seed -> same walks; OMP 1 vs 8; CPU vs GPU.
C  cost at amazon scale (N=1,569,960, E=264,339,468, skewed degrees):
   CPU time vs DGL, GPU time and peak memory vs torch_cluster.
D  repo API: compute_hop_buckets_random_walk under a fixed edge seed gives
   the same pool on CPU and GPU.
E  explicit seed: (1) seed=s reproduces, bit for bit, the walks drawn inside
   _fixed_torch_cpu_seed(s) with seed=None (the behaviour before the seed was
   plumbed through), so earlier validation runs stay valid; (2) with seed=s the
   walks do not change while other threads keep reseeding the global CPU RNG.
"""
import threading
import argparse
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
from gt_sp.utils import (  # noqa: E402
    _get_random_walk_graph,
    _run_random_walk,
    clear_random_walk_graph_cache,
    compute_hop_buckets_random_walk,
)
from utils.fullgraph_sp_support import _fixed_torch_cpu_seed  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def csr(row, col, n):
    order = torch.argsort(row * n + col)
    row, col = row[order], col[order]
    rowptr = torch.zeros(n + 1, dtype=torch.long)
    rowptr[1:] = torch.cumsum(torch.bincount(row, minlength=n), 0)
    return row, col, rowptr


def walk_hash(w):
    w = w.to("cpu", torch.long).reshape(-1)
    return int((w * (torch.arange(w.numel()) % 1000003 + 1)).sum().item()) & 0xFFFFFFFFFFFF


# --------------------------------------------------------------------------
def part_a():
    print("A  distribution vs exact P^d (small graph with dead ends)", flush=True)
    g = torch.Generator().manual_seed(0)
    n, L, K = 200, 4, 20000
    deg = (torch.rand(n, generator=g) ** 3 * 30).long()      # skewed, many small
    deg[:10] = 0                                             # 10 dead ends
    row = torch.repeat_interleave(torch.arange(n), deg)
    col = torch.randint(0, n, (row.numel(),), generator=g)
    key = torch.unique(row * n + col)                        # coalesce (no multi-edges)
    row, col = key // n, key % n
    row, col, rowptr = csr(row, col, n)
    P = torch.zeros(n, n, dtype=torch.float64)
    outdeg = rowptr[1:] - rowptr[:-1]
    P[row, col] = 1.0 / outdeg[row].double()
    P[torch.arange(n)[outdeg == 0], torch.arange(n)[outdeg == 0]] = 1.0   # stay on dead end
    starts = torch.arange(n).repeat_interleave(K)

    def tv(walks):
        out = []
        Pd = torch.eye(n, dtype=torch.float64)
        for d in range(1, L + 1):
            Pd = Pd @ P
            emp = torch.zeros(n, n, dtype=torch.float64)
            emp.index_put_((starts, walks[:, d].long()), torch.ones(starts.numel(), dtype=torch.float64), accumulate=True)
            emp /= K
            out.append(0.5 * (emp - Pd).abs().sum(1).mean().item())
        return out

    torch.manual_seed(1)
    ours = _run_random_walk(None, rowptr, col, starts, L)
    check("start column equals starts", torch.equal(ours[:, 0], starts))
    ok_edges = True
    edge_keys = row * n + col
    for d in range(1, L + 1):
        a, b = ours[:, d - 1], ours[:, d]
        moved = a != b
        # a move must follow an existing edge; staying put is legal only on a
        # dead end or via a self-loop edge
        e_ok = torch.isin(a[moved] * n + b[moved], edge_keys).all().item()
        st = a[~moved]
        s_ok = ((outdeg[st] == 0) | torch.isin(st * n + st, edge_keys)).all().item()
        ok_edges &= bool(e_ok) and bool(s_ok)
    check("every step follows an edge; stays only on dead ends/self-loops", ok_edges)
    dead = torch.arange(10).repeat_interleave(K)
    check("dead ends stay put", (ours[: 10 * K, 1:] == dead[:, None]).all().item())

    res = {"vectorized": tv(ours)}
    try:
        import dgl
        gd = dgl.graph((row, col), num_nodes=n)
        dgl.seed(1)
        tr, _ = dgl.sampling.random_walk(gd, starts, length=L)
        for s in range(1, tr.shape[1]):
            dead_s = tr[:, s] < 0
            tr[dead_s, s] = tr[dead_s, s - 1]
        res["dgl"] = tv(tr)
    except Exception as e:  # pragma: no cover
        print("  dgl reference unavailable:", e)
    try:
        from torch_cluster import random_walk
        torch.manual_seed(1)
        res["torch_cluster"] = tv(random_walk(row, col, starts, L))
    except Exception as e:  # pragma: no cover
        print("  torch_cluster reference unavailable:", e)
    for k, v in res.items():
        print(f"    mean TV to exact, steps 1..{L}: {k:13s} " + " ".join(f"{x:.4f}" for x in v))
    ref = max(max(v) for k, v in res.items() if k != "vectorized") if len(res) > 1 else 0.05
    check("vectorized TV within 1.2x of reference samplers", max(res["vectorized"]) <= 1.2 * ref,
          f"max={max(res['vectorized']):.4f} ref_max={ref:.4f}")


# --------------------------------------------------------------------------
def part_b(rowptr, col, starts):
    print("B  determinism", flush=True)
    torch.manual_seed(7)
    w1 = _run_random_walk(None, rowptr, col, starts, 4)
    torch.manual_seed(7)
    w2 = _run_random_walk(None, rowptr, col, starts, 4)
    check("same seed, same process: identical", torch.equal(w1, w2))
    torch.manual_seed(8)
    w3 = _run_random_walk(None, rowptr, col, starts, 4)
    check("different seed: different", not torch.equal(w1, w3))
    if HAS_CUDA:
        torch.manual_seed(7)
        wg = _run_random_walk(None, rowptr.cuda(), col.cuda(), starts.cuda(), 4)
        check("CPU vs GPU: identical", torch.equal(w1, wg.cpu()))
    hashes = {}
    for t in (1, 8):
        out = subprocess.run(
            [sys.executable, __file__, "--hash-only"],
            env={**os.environ, "OMP_NUM_THREADS": str(t)}, capture_output=True, text=True,
        ).stdout.strip().splitlines()
        hashes[t] = out[-1] if out else "?"
    check("OMP 1 vs 8 threads (separate processes): identical", hashes[1] == hashes[8] != "?",
          f"{hashes}")


def hash_only():
    g = torch.Generator().manual_seed(3)
    n, e = 300_000, 3_000_000
    row, col, rowptr = csr(torch.randint(0, n, (e,), generator=g), torch.randint(0, n, (e,), generator=g), n)
    torch.manual_seed(7)
    print(walk_hash(_run_random_walk(None, rowptr, col, torch.arange(n).repeat_interleave(2), 4)))


# --------------------------------------------------------------------------
def big_graph():
    g = torch.Generator().manual_seed(123)
    n, e = 1_569_960, 264_339_468
    row = (torch.rand(e, generator=g) ** 4 * n).long()      # skewed out-degrees
    col = torch.randint(0, n, (e,), generator=g)
    row, col, rowptr = csr(row, col, n)
    return n, row, col, rowptr


def part_c(n, row, col, rowptr):
    print("C  cost at amazon scale", flush=True)
    starts = torch.arange(n).repeat_interleave(2)
    ts = []
    for _ in range(3):
        torch.manual_seed(7)
        t = time.time(); _run_random_walk(None, rowptr, col, starts, 4); ts.append(time.time() - t)
    print(f"    CPU vectorized: {[round(x, 2) for x in ts]} s")
    try:
        import dgl
        gd = dgl.graph((row, col), num_nodes=n)
        td = []
        for _ in range(3):
            dgl.seed(7); t = time.time(); dgl.sampling.random_walk(gd, starts, length=4); td.append(time.time() - t)
        del gd
        print(f"    CPU DGL:        {[round(x, 2) for x in td]} s")
    except Exception as e:
        print("    DGL unavailable:", e)
    if not HAS_CUDA:
        return
    dev = torch.device("cuda:0")
    rowptr_g, col_g, starts_g = rowptr.to(dev), col.to(dev), starts.to(dev)
    torch.cuda.synchronize()

    def gpu_measure(fn):
        torch.cuda.synchronize(); torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        t = time.time(); out = fn(); torch.cuda.synchronize(); dt = time.time() - t
        peak = torch.cuda.max_memory_allocated(dev) - base
        del out
        return dt, peak / 2**20

    res = [gpu_measure(lambda: _run_random_walk(None, rowptr_g, col_g, starts_g, 4)) for _ in range(3)]
    print("    GPU vectorized: time " + str([round(r[0], 3) for r in res]) + " s, extra peak " +
          str([round(r[1]) for r in res]) + " MiB")
    try:
        from torch_cluster import random_walk
        row_g = row.to(dev)
        res_tc = [gpu_measure(lambda: random_walk(row_g, col_g, starts_g, 4)) for _ in range(2)]
        print("    GPU torch_cluster (old GPU path): time " + str([round(r[0], 3) for r in res_tc]) +
              " s, extra peak " + str([round(r[1]) for r in res_tc]) + " MiB (+ row tensor " +
              f"{row_g.numel() * 8 / 2**20:.0f} MiB it needs)")
        del row_g
    except Exception as e:
        print("    torch_cluster GPU unavailable:", e)
    del rowptr_g, col_g, starts_g
    torch.cuda.empty_cache()


def part_d(n, row, col):
    print("D  repo API: compute_hop_buckets_random_walk, CPU vs GPU, fixed edge seed", flush=True)
    ei = torch.stack([row, col])
    pools = {}
    for dev in (["cpu", "cuda:0"] if HAS_CUDA else ["cpu"]):
        clear_random_walk_graph_cache()
        with _fixed_torch_cpu_seed(11):
            b = compute_hop_buckets_random_walk(ei, n, 1, device=dev, walk_length=4, walks_per_node=2)
        pools[dev] = b[0].cpu()
        with _fixed_torch_cpu_seed(11):
            b2 = compute_hop_buckets_random_walk(ei, n, 1, device=dev, walk_length=4, walks_per_node=2)
        check(f"{dev}: same edge seed twice -> identical pool", torch.equal(pools[dev], b2[0].cpu()),
              f"{pools[dev].size(1):,} edges")
    if HAS_CUDA:
        check("CPU pool == GPU pool", torch.equal(pools["cpu"], pools["cuda:0"]))
    clear_random_walk_graph_cache()


# --------------------------------------------------------------------------
def part_e(rowptr, col, starts):
    print("E  explicit seed", flush=True)
    for s in (0, 7, 1000011):
        with _fixed_torch_cpu_seed(s):
            ctx = _run_random_walk(None, rowptr, col, starts, 4)
        torch.manual_seed(12345)  # arbitrary global state: must not matter
        exp = _run_random_walk(None, rowptr, col, starts, 4, seed=s)
        check(f"seed={s}: explicit == inside _fixed_torch_cpu_seed", torch.equal(ctx, exp))

    ref = {s: _run_random_walk(None, rowptr, col, starts, 4, seed=s) for s in range(6)}
    stop = threading.Event()

    def reseed_forever():
        i = 0
        while not stop.is_set():
            torch.manual_seed(i)
            torch.randint(0, 10, (1000,))
            i += 1

    noise = threading.Thread(target=reseed_forever, daemon=True)
    noise.start()
    got, errs = {}, []

    def worker(s):
        try:
            for _ in range(5):
                w = _run_random_walk(None, rowptr, col, starts, 4, seed=s)
                if not torch.equal(w, ref[s]):
                    got[s] = False
                    return
            got[s] = True
        except Exception as e:  # pragma: no cover
            errs.append(repr(e))

    ts = [threading.Thread(target=worker, args=(s,)) for s in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    stop.set()
    noise.join()
    check("6 threads x 5 walks under concurrent global reseeding: all identical",
          not errs and all(got.get(s) for s in range(6)), f"{got} {errs}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hash-only", action="store_true")
    ap.add_argument("--skip-large", action="store_true")
    a = ap.parse_args()
    if a.hash_only:
        hash_only(); sys.exit(0)
    print(f"threads={torch.get_num_threads()} cuda={HAS_CUDA}", flush=True)
    part_a()
    g = torch.Generator().manual_seed(5)
    n0 = 300_000
    _, c0, rp0 = csr(torch.randint(0, n0, (3_000_000,), generator=g), torch.randint(0, n0, (3_000_000,), generator=g), n0)
    part_b(rp0, c0, torch.arange(n0).repeat_interleave(2))
    part_e(rp0, c0, torch.arange(n0).repeat_interleave(2))
    if not a.skip_large:
        n, row, col, rowptr = big_graph()
        part_c(n, row, col, rowptr)
        del rowptr
        part_d(n, row, col)
    print("OVERALL:", "PASS" if not FAILS else f"FAIL {FAILS}")
    if FAILS:
        sys.exit(1)
