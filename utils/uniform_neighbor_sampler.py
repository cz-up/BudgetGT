"""Per-query uniform sampling of real neighbors without replacement.

For each destination node with degree d > b, keep the first b entries of a
seeded random permutation of its neighbors (partial Fisher-Yates); nodes with
d <= b keep every neighbor. The random numbers come from a counter-based hash
of (node, slot, seed), so the sample

- is uniform over b-subsets and independent across seeds,
- is nested in b (the sample for b is a prefix of the sample for b' > b),
- depends only on the node's neighbor multiset and the seed, not on edge order,
  the device, or which rank computes it.

Cost is O(N * b^2) per call after a one-time CSR build, independent of |E|.
"""
import hashlib
import time
import weakref
from collections import OrderedDict
from typing import Optional, Tuple

import torch
import torch.distributed as dist

_M64 = (1 << 64) - 1


def _s64(c: int) -> int:
    """uint64 constant -> signed int64 with the same bits."""
    c &= _M64
    return c - (1 << 64) if c >= (1 << 63) else c


_GAMMA = _s64(0x9E3779B97F4A7C15)
_C1 = _s64(0xBF58476D1CE4E5B9)
_C2 = _s64(0x94D049BB133111EB)


def _srl(x: torch.Tensor, s: int) -> torch.Tensor:
    """Logical right shift of int64 bits."""
    return (x >> s) & ((1 << (64 - s)) - 1)


def _splitmix64(x: torch.Tensor) -> torch.Tensor:
    z = x + _GAMMA
    z = (z ^ _srl(z, 30)) * _C1
    z = (z ^ _srl(z, 27)) * _C2
    return z ^ _srl(z, 31)


def _splitmix64_int(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return _s64(z ^ (z >> 31))


_DOMAIN_TAGS = {
    "real_sample": 0x10000001,
    "rw_paths": 0x20000003,
    "rw_sample": 0x30000007,
}


def derive_domain_seed(base_seed: int, domain: str) -> int:
    """Derive a deterministic 31-bit non-negative seed separated by domain tag.

    Depends only on (base_seed, domain) — never on current split (b_r, b_w) or
    distributed rank.
    """
    tag = _DOMAIN_TAGS.get(domain)
    if tag is None:
        tag = int.from_bytes(hashlib.sha256(domain.encode("utf-8")).digest()[:8], "little")
    mixed = _splitmix64_int((int(base_seed) & _M64) ^ _splitmix64_int(tag))
    return int(mixed & 0x7FFFFFFF)


def _uniform(node: torch.Tensor, slot: int, seed: int) -> torch.Tensor:
    """U[0, 1) in float64 (53 random bits) from (node, slot, seed)."""
    z = _splitmix64(_splitmix64(node * 256 + slot) ^ _splitmix64_int(int(seed)))
    return _srl(z, 11).to(torch.float64) * (2.0 ** -53)


def build_csr(edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(ptr, csr_src): rows by dst, neighbors sorted by src inside each row."""
    src = edge_index[0].to(torch.long)
    dst = edge_index[1].to(torch.long)
    if dst.numel() == 0:
        return torch.zeros(1, dtype=torch.long, device=dst.device), src
    n = int(torch.maximum(src.max(), dst.max()).item()) + 1
    order = torch.argsort(dst * n + src)
    csr_src = src[order]
    del order
    ptr = torch.zeros(n + 1, dtype=torch.long, device=dst.device)
    ptr[1:] = torch.cumsum(torch.bincount(dst, minlength=n), 0)
    if n < (1 << 31):
        csr_src = csr_src.to(torch.int32)
    return ptr, csr_src


def _permutation_prefix(nodes: torch.Tensor, deg: torch.Tensor, b: int, seed: int) -> torch.Tensor:
    """(M, b) positions: first b entries of a seeded permutation of [0, deg)."""
    m = nodes.numel()
    dev = nodes.device
    out = torch.empty((m, b), dtype=torch.long, device=dev)
    # Swaps are kept as overrides of a virtual identity array; slot j records
    # "position t now holds value a". Later rounds read positions >= j + 1 only.
    ov_pos = torch.full((m, b), -1, dtype=torch.long, device=dev)
    ov_val = torch.zeros((m, b), dtype=torch.long, device=dev)
    order = torch.arange(1, b + 1, device=dev)

    def value_at(p: torch.Tensor, j: int) -> torch.Tensor:
        if j == 0:
            return p
        hit = ov_pos[:, :j] == p.unsqueeze(1)
        last = (hit.long() * order[:j]).argmax(1, keepdim=True)
        v = ov_val[:, :j].gather(1, last).squeeze(1)
        return torch.where(hit.any(1), v, p)

    for j in range(b):
        u = _uniform(nodes, j, seed)
        t = j + torch.floor(u * (deg - j).to(torch.float64)).to(torch.long)
        t = torch.minimum(t, deg - 1)
        a = value_at(torch.full_like(t, j), j)
        out[:, j] = value_at(t, j)
        ov_pos[:, j] = t
        ov_val[:, j] = a
    return out


def sample_from_csr(ptr: torch.Tensor, csr_src: torch.Tensor, b: int, seed: int) -> torch.Tensor:
    """[2, sum_v min(d_v, b)] edges (row 0 src, row 1 dst), sorted by dst."""
    dev = ptr.device
    deg = ptr[1:] - ptr[:-1]
    cnt = torch.clamp(deg, max=b)
    nodes = torch.arange(deg.numel(), device=dev)
    dst = torch.repeat_interleave(nodes, cnt)
    out_start = torch.cumsum(cnt, 0) - cnt
    slot = torch.arange(dst.numel(), device=dev) - torch.repeat_interleave(out_start, cnt)

    offset = slot
    heavy = deg > b
    if bool(heavy.any()):
        prefix = _permutation_prefix(nodes[heavy], deg[heavy], b, seed)
        heavy_row = torch.cumsum(heavy.long(), 0) - 1
        on_heavy = heavy[dst]
        offset = slot.clone()
        offset[on_heavy] = prefix[heavy_row[dst[on_heavy]], slot[on_heavy]]
    pos = ptr[dst] + offset
    return torch.stack([csr_src[pos].to(torch.long), dst])


def build_unique_csr(
    edge_index: torch.Tensor,
    num_nodes: Optional[int] = None,
    exclude_self_loops: bool = True,
    edge_attr: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Build a canonical, deduplicated, dst-major CSR with strictly sorted rows.

    Returns (ptr, csr_src, csr_attr). For each dst q, csr_src[ptr[q]:ptr[q+1]]
    contains unique src neighbors sorted ascending (excluding q itself when
    exclude_self_loops=True). If edge_attr is provided, duplicate (src, dst)
    pairs keep the minimum edge_attr value (e.g., tightest walk hop).
    """
    dev = edge_index.device
    src = edge_index[0].to(torch.long)
    dst = edge_index[1].to(torch.long)
    attr = edge_attr.to(device=dev) if edge_attr is not None else None

    if num_nodes is not None:
        n = int(num_nodes)
        if src.numel() > 0:
            n = max(n, int(torch.maximum(src.max(), dst.max()).item()) + 1)
    elif src.numel() > 0:
        n = int(torch.maximum(src.max(), dst.max()).item()) + 1
    else:
        n = 0

    src_dtype = torch.int32 if n < (1 << 31) else torch.long
    if src.numel() == 0:
        empty_attr = attr[:0] if attr is not None else None
        return (
            torch.zeros(n + 1, dtype=torch.long, device=dev),
            torch.empty(0, dtype=src_dtype, device=dev),
            empty_attr,
        )

    if exclude_self_loops:
        keep = src != dst
        if not bool(keep.all().item()):
            src = src[keep]
            dst = dst[keep]
            if attr is not None:
                attr = attr[keep]
        if src.numel() == 0:
            empty_attr = attr[:0] if attr is not None else None
            return (
                torch.zeros(n + 1, dtype=torch.long, device=dev),
                torch.empty(0, dtype=src_dtype, device=dev),
                empty_attr,
            )

    key = dst * n + src
    if attr is None and dev.type == "cuda":
        # Fast GPU path when no per-edge attribute needs min-reduction: CUDA
        # unique() uses fused radix-sort + unique without an extra argsort index.
        key_u = torch.unique(key, sorted=True)
        del key
        dst_u = torch.div(key_u, n, rounding_mode="floor")
        csr_src = (key_u - dst_u * n).to(src_dtype)
        del key_u
        csr_attr = None
    else:
        if attr is not None:
            # Sort by attr ascending, then stably by key so duplicates keep min attr.
            o1 = torch.sort(attr, stable=True).indices
            o2 = torch.sort(key[o1], stable=True).indices
            order = o1[o2]
            del o1, o2
        else:
            # On CPU, torch.argsort is ~10x faster than torch.unique on 100M+ keys.
            order = torch.argsort(key)

        key_s = key[order]
        del key
        if key_s.numel() > 1:
            uniq = torch.empty(key_s.numel(), dtype=torch.bool, device=dev)
            uniq[0] = True
            uniq[1:] = key_s[1:] != key_s[:-1]
            if not bool(uniq.all().item()):
                order = order[uniq]
        del key_s

        csr_src = src[order].to(src_dtype)
        dst_u = dst[order]
        csr_attr = attr[order] if attr is not None else None
        del order

    ptr = torch.zeros(n + 1, dtype=torch.long, device=dev)
    ptr[1:] = torch.cumsum(torch.bincount(dst_u, minlength=n), 0)
    return ptr, csr_src, csr_attr


def csr_contains(
    ptr: torch.Tensor,
    csr_src: torch.Tensor,
    dst: torch.Tensor,
    src: torch.Tensor,
    chunk_size: int = 2_000_000,
) -> torch.Tensor:
    """Vectorized exact membership test: is src[i] in sorted row dst[i] of CSR?

    Uses per-row binary search directly on (ptr, csr_src) with zero extra
    index storage. Works on CPU or GPU; returns a BoolTensor on dst.device.
    """
    out_dev = dst.device
    m = int(dst.numel())
    if m == 0 or csr_src.numel() == 0 or ptr.numel() <= 1:
        return torch.zeros(m, dtype=torch.bool, device=out_dev)

    dev = ptr.device
    n_nodes = int(ptr.numel()) - 1
    out = torch.zeros(m, dtype=torch.bool, device=dev)
    dst_d = dst.to(device=dev, dtype=torch.long)
    src_d = src.to(device=dev, dtype=torch.long)

    for start in range(0, m, max(1, int(chunk_size))):
        end = min(m, start + max(1, int(chunk_size)))
        d_c = dst_d[start:end]
        s_c = src_d[start:end]
        valid = (d_c >= 0) & (d_c < n_nodes)
        if not bool(valid.any().item()):
            continue
        valid_idx = valid.nonzero(as_tuple=False).view(-1)
        d_v = d_c[valid_idx]
        lo = ptr[d_v]
        hi = ptr[d_v + 1]
        has_nb = lo < hi
        if not bool(has_nb.any().item()):
            continue

        cur_idx = valid_idx[has_nb]
        lo_c = lo[has_nb]
        hi_c = hi[has_nb]
        end_c = hi_c.clone()
        s_cur = s_c[cur_idx]
        chunk_out = out[start:end]

        max_idx = int(csr_src.numel()) - 1
        while cur_idx.numel() > 0:
            active = lo_c < hi_c
            mid = torch.clamp((lo_c + hi_c) >> 1, max=max_idx)
            val = csr_src[mid].to(torch.long)
            less = val < s_cur
            lo_c = torch.where(active & less, mid + 1, lo_c)
            hi_c = torch.where(active & ~less, mid, hi_c)
            still = lo_c < hi_c
            n_still = int(still.sum().item())
            if n_still == 0:
                break
            # Compact finished queries once at least 25% of current batch is done.
            if (cur_idx.numel() - n_still) * 4 >= cur_idx.numel():
                done = ~still
                done_lo = lo_c[done]
                done_end = end_c[done]
                in_row = done_lo < done_end
                if bool(in_row.any().item()):
                    found = torch.zeros_like(in_row)
                    found[in_row] = csr_src[done_lo[in_row]].to(torch.long) == s_cur[done][in_row]
                    chunk_out[cur_idx[done]] = found
                cur_idx = cur_idx[still]
                lo_c = lo_c[still]
                hi_c = hi_c[still]
                end_c = end_c[still]
                s_cur = s_cur[still]

        if cur_idx.numel() > 0:
            in_row = lo_c < end_c
            if bool(in_row.any().item()):
                found = torch.zeros_like(in_row)
                found[in_row] = csr_src[lo_c[in_row]].to(torch.long) == s_cur[in_row]
                chunk_out[cur_idx] = found

    return out if out.device == out_dev else out.to(out_dev)


def sample_from_csr_subset(
    ptr: torch.Tensor,
    csr_src: torch.Tensor,
    b: int,
    seed: int,
    query_ids: Optional[torch.Tensor] = None,
    csr_attr: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Uniformly sample min(deg(q), b) neighbors without replacement for q in query_ids.

    When query_ids is None, samples all nodes [0, len(ptr)-1). Because the
    partial Fisher-Yates RNG depends only on (global_node_id, slot, seed),
    sampling a subset query_ids yields the exact same edges per query as
    full-graph sampling restricted to query_ids.
    """
    dev = ptr.device
    b = int(b)
    out_rows = 3 if csr_attr is not None else 2
    n_nodes = max(0, int(ptr.numel()) - 1)
    if b <= 0 or n_nodes == 0:
        return torch.empty((out_rows, 0), dtype=torch.long, device=dev)

    if query_ids is None:
        nodes = torch.arange(n_nodes, device=dev, dtype=torch.long)
    else:
        q = query_ids.to(device=dev, dtype=torch.long).view(-1)
        q = q[(q >= 0) & (q < n_nodes)]
        if q.numel() == 0:
            return torch.empty((out_rows, 0), dtype=torch.long, device=dev)
        nodes = torch.unique(q, sorted=True)

    deg = ptr[nodes + 1] - ptr[nodes]
    cnt = torch.clamp(deg, max=b)
    total = int(cnt.sum().item())
    if total == 0:
        return torch.empty((out_rows, 0), dtype=torch.long, device=dev)

    dst = torch.repeat_interleave(nodes, cnt)
    q_local = torch.repeat_interleave(torch.arange(nodes.numel(), device=dev, dtype=torch.long), cnt)
    out_start = torch.cumsum(cnt, 0) - cnt
    slot = torch.arange(total, device=dev, dtype=torch.long) - torch.repeat_interleave(out_start, cnt)

    offset = slot
    heavy = deg > b
    if bool(heavy.any().item()):
        prefix = _permutation_prefix(nodes[heavy], deg[heavy], b, seed)
        heavy_row = torch.cumsum(heavy.long(), 0) - 1
        on_heavy = heavy[q_local]
        offset = slot.clone()
        offset[on_heavy] = prefix[heavy_row[q_local[on_heavy]], slot[on_heavy]]
    pos = ptr[dst] + offset
    src_out = csr_src[pos].to(torch.long)
    if csr_attr is not None:
        return torch.stack([src_out, dst, csr_attr[pos].to(torch.long)])
    return torch.stack([src_out, dst])


def filter_and_build_disjoint_rw_csr(
    rw_raw: torch.Tensor,
    real_ptr: torch.Tensor,
    real_csr_src: torch.Tensor,
    num_nodes: int,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], dict]:
    """Filter rw_raw to Unique(rw_raw) - N_real(q) - {q} and pack as canonical CSR.

    Accepts [2, M] or [3, M] (with row 2 = hop distance). Filtering uses the
    full 1-hop real adjacency (real_ptr, real_csr_src), NOT only sampled real
    edges, so real_pool(q) and rw_pool(q) are strictly disjoint for every q.
    """
    has_attr = rw_raw is not None and rw_raw.dim() == 2 and rw_raw.size(0) == 3
    dev = real_ptr.device
    if rw_raw is None or rw_raw.numel() == 0:
        empty_src = torch.empty(0, dtype=torch.int32 if num_nodes < (1 << 31) else torch.long, device=dev)
        empty_attr = torch.empty(0, dtype=torch.long, device=dev) if has_attr else None
        return (
            torch.zeros(int(num_nodes) + 1, dtype=torch.long, device=dev),
            empty_src,
            empty_attr,
            {"raw_edges": 0, "post_filter_edges": 0, "unique_edges": 0},
        )

    rw_dev = rw_raw if rw_raw.device == dev else rw_raw.to(dev)
    src = rw_dev[0].to(torch.long)
    dst = rw_dev[1].to(torch.long)
    attr = rw_dev[2].to(torch.long) if has_attr else None
    raw_n = int(src.numel())

    # Step 1: drop self-loops (u == q).
    keep = src != dst
    if not bool(keep.all().item()):
        src = src[keep]
        dst = dst[keep]
        if attr is not None:
            attr = attr[keep]

    # Step 2: drop ALL 1-hop real neighbors u in N_real(q).
    if src.numel() > 0:
        in_real = csr_contains(real_ptr, real_csr_src, dst, src)
        keep_nonlocal = ~in_real
        if not bool(keep_nonlocal.all().item()):
            src = src[keep_nonlocal]
            dst = dst[keep_nonlocal]
            if attr is not None:
                attr = attr[keep_nonlocal]

    post_filter_n = int(src.numel())
    if post_filter_n == 0:
        empty_src = torch.empty(0, dtype=torch.int32 if num_nodes < (1 << 31) else torch.long, device=dev)
        empty_attr = torch.empty(0, dtype=torch.long, device=dev) if has_attr else None
        return (
            torch.zeros(int(num_nodes) + 1, dtype=torch.long, device=dev),
            empty_src,
            empty_attr,
            {"raw_edges": raw_n, "post_filter_edges": 0, "unique_edges": 0},
        )

    # Step 3: canonical dedup by (dst, src) -> sorted CSR (min hop preserved if 3-row).
    rw_ptr, rw_csr_src, rw_csr_attr = build_unique_csr(
        torch.stack([src, dst], dim=0),
        num_nodes=int(num_nodes),
        exclude_self_loops=False,  # already removed above
        edge_attr=attr,
    )
    stats = {
        "raw_edges": raw_n,
        "post_filter_edges": post_filter_n,
        "unique_edges": int(rw_csr_src.numel()),
    }
    return rw_ptr, rw_csr_src, rw_csr_attr, stats


# CSRs keyed by an order-independent content fingerprint, so the CPU graph,
# its GPU copies and a re-materialized pool with the same edges share one CSR.
# Tensors already fingerprinted are remembered by identity (weakref), which
# skips the O(E) fingerprint on repeat calls. At most two CSRs are kept (LRU).
_CSR_BY_FP: "OrderedDict[tuple, Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
_UNIQUE_CSR_BY_FP: "OrderedDict[tuple, Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
_UNIQUE_CSR_GPU_BY_FP: "OrderedDict[tuple, Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
_FP_BY_TENSOR: list = []
_FP_CHUNK = 1 << 22


def clear_gpu_unique_csr_cache() -> int:
    """Release cached GPU copies of unique real CSRs while keeping CPU caches."""
    n = len(_UNIQUE_CSR_GPU_BY_FP)
    _UNIQUE_CSR_GPU_BY_FP.clear()
    return n


def clear_csr_cache() -> int:
    n = len(_CSR_BY_FP) + len(_UNIQUE_CSR_BY_FP) + len(_UNIQUE_CSR_GPU_BY_FP)
    _CSR_BY_FP.clear()
    _UNIQUE_CSR_BY_FP.clear()
    _UNIQUE_CSR_GPU_BY_FP.clear()
    _FP_BY_TENSOR.clear()
    return n


def _fingerprint(edge_index: torch.Tensor) -> tuple:
    """(E, sum of splitmix64(src, dst) mod 2^64): same for any order of the same edges."""
    num_edges = int(edge_index.size(1))
    h = 0
    for s in range(0, num_edges, _FP_CHUNK):
        a = edge_index[0, s:s + _FP_CHUNK].to(torch.long)
        b = edge_index[1, s:s + _FP_CHUNK].to(torch.long)
        h = (h + int(_splitmix64(a * (1 << 32) + b).sum().item())) & _M64
    return (num_edges, h)


def _cached_csr(edge_index: torch.Tensor):
    _FP_BY_TENSOR[:] = [e for e in _FP_BY_TENSOR if e[0]() is not None]
    fp = next((f for ref, f in _FP_BY_TENSOR if ref() is edge_index), None)
    if fp is None:
        fp = _fingerprint(edge_index)
        _FP_BY_TENSOR.append((weakref.ref(edge_index), fp))
    csr = _CSR_BY_FP.get(fp)
    if csr is not None:
        _CSR_BY_FP.move_to_end(fp)
        return csr
    t0 = time.perf_counter()
    csr = build_csr(edge_index[:2].to("cpu"))
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(
            f"[uniform-sampler] built CSR for E={int(edge_index.size(1)):,} "
            f"({edge_index.device}) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
    _CSR_BY_FP[fp] = csr
    while len(_CSR_BY_FP) > 2:
        _CSR_BY_FP.popitem(last=False)
    return csr


def get_unique_real_csr(
    edge_index: torch.Tensor,
    num_nodes: int,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cached (ptr, csr_src) for Unique(N(q)) - {q}.

    Defaults to CPU when ``device`` is None. When ``device`` is a CUDA device
    and sufficient free HBM is available, caches and returns a compact GPU copy
    (falling back cleanly to CPU on tight memory or OOM).
    """
    _FP_BY_TENSOR[:] = [e for e in _FP_BY_TENSOR if e[0]() is not None]
    fp = next((f for ref, f in _FP_BY_TENSOR if ref() is edge_index), None)
    if fp is None:
        fp = _fingerprint(edge_index)
        _FP_BY_TENSOR.append((weakref.ref(edge_index), fp))
    key = (fp, int(num_nodes))
    csr_cpu = _UNIQUE_CSR_BY_FP.get(key)
    if csr_cpu is not None:
        _UNIQUE_CSR_BY_FP.move_to_end(key)
    else:
        t0 = time.perf_counter()
        ptr, csr_src, _ = build_unique_csr(
            edge_index[:2].to("cpu"),
            num_nodes=int(num_nodes),
            exclude_self_loops=True,
        )
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"[uniform-sampler] built unique no-self CSR for E={int(edge_index.size(1)):,} "
                f"-> E_unique={int(csr_src.numel()):,} ({edge_index.device}) in "
                f"{time.perf_counter() - t0:.2f}s",
                flush=True,
            )
        csr_cpu = (ptr, csr_src)
        _UNIQUE_CSR_BY_FP[key] = csr_cpu
        while len(_UNIQUE_CSR_BY_FP) > 2:
            _UNIQUE_CSR_BY_FP.popitem(last=False)

    target_dev = torch.device("cpu") if device is None else torch.device(device)
    if target_dev.type != "cuda":
        return csr_cpu

    gpu_key = (fp, int(num_nodes), str(target_dev))
    csr_gpu = _UNIQUE_CSR_GPU_BY_FP.get(gpu_key)
    if csr_gpu is not None:
        _UNIQUE_CSR_GPU_BY_FP.move_to_end(gpu_key)
        return csr_gpu

    ptr_cpu, src_cpu = csr_cpu
    need_bytes = (
        ptr_cpu.numel() * ptr_cpu.element_size()
        + src_cpu.numel() * src_cpu.element_size()
    )
    # Require >= 2x CSR size + 512 MiB headroom so we never crowd tight HBM runs.
    margin_bytes = need_bytes * 2 + (512 << 20)
    try:
        free_bytes, _ = torch.cuda.mem_get_info(target_dev)
        if free_bytes < margin_bytes:
            return csr_cpu
        # Evict any prior GPU CSR before allocating a new one.
        _UNIQUE_CSR_GPU_BY_FP.clear()
        csr_gpu = (
            ptr_cpu.to(device=target_dev, non_blocking=True),
            src_cpu.to(device=target_dev, non_blocking=True),
        )
        _UNIQUE_CSR_GPU_BY_FP[gpu_key] = csr_gpu
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"[uniform-sampler] cached unique no-self CSR on {target_dev} "
                f"({need_bytes / (1024 ** 2):.1f} MiB)",
                flush=True,
            )
        return csr_gpu
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            _UNIQUE_CSR_GPU_BY_FP.clear()
            torch.cuda.empty_cache()
            return csr_cpu
        raise


def sample_neighbors_uniform(
    edge_index: torch.Tensor,
    b: int,
    seed: int,
    out_device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Uniformly sample min(deg, b) neighbors per dst of edge_index.

    The CSR is built on CPU once per distinct edge set and sampling runs on
    CPU; only the [2, ~N*b] result is moved to out_device.
    """
    out_device = edge_index.device if out_device is None else torch.device(out_device)
    if edge_index.numel() == 0 or int(b) <= 0:
        return edge_index.new_zeros((2, 0), dtype=torch.long, device=out_device)
    ptr, csr_src = _cached_csr(edge_index)
    out = sample_from_csr(ptr, csr_src, int(b), int(seed))
    return out.to(out_device, non_blocking=True)
