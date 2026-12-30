"""Core data, model, dual-pool sampling, adaptive budget, and evaluation utilities."""

import contextlib
import ctypes
import gc
import math
import os
import random
import resource
import sys
import time
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch_geometric.utils import coalesce

from gt_sp.comm_profiler import profile_call, record_scalar
from gt_sp.utils import (
    _merge_edge_index_list,
    adjust_edge_index_nomerge,
    build_head_hop_edges,
    clear_random_walk_graph_cache,
    compute_khop_pool_dgl_neighbor,
    fix_edge_index,
    fixed_random_seed,
    fixed_random_seed_cpu,
    random_split_idx,
)
from models.exphormer_dist_node_level import Exphormer
from models.graphgps_dist_node_level import GraphGPS
from models.graphormer_dist_node_level import Graphormer
from models.gt_dist_node_level import GT
from utils.lr import CosineWithWarmupLR, PolynomialDecayLR
from utils.split_utils import load_default_split
from utils.uniform_neighbor_sampler import (
    clear_gpu_unique_csr_cache,
    derive_domain_seed,
    filter_and_build_disjoint_rw_csr,
    get_unique_real_csr,
    sample_from_csr_subset,
)

# Bounded 2-slot CPU cache for prefetched / repeated epoch merged edges.
_MERGED_EDGE_CACHE: dict = {}
# Single-slot CPU cache for fixed-seed evaluation edges.
_EVAL_EDGE_CACHE: dict = {"key": None, "edges": None}

_GRAPHORMER_VARIANTS = {"graphormer": Graphormer}
_GRAPHORMER_VIRTUAL_NODE_MODELS = frozenset(_GRAPHORMER_VARIANTS)
_EXPHORMER_MODELS = frozenset({"exphormer"})

EDGE_POLICY_GPU_PERSIST = "gpu_persist"
EDGE_POLICY_GPU_EPHEMERAL = "gpu_ephemeral"
EDGE_POLICY_CPU_BROADCAST = "cpu_broadcast"
EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH = "cpu_rank_local_prefetch"
EDGE_POLICY_CPU_BROADCAST_PREFETCH = "cpu_broadcast_prefetch"
_EDGE_POLICY_CHOICES = frozenset(
    {
        EDGE_POLICY_GPU_PERSIST,
        EDGE_POLICY_GPU_EPHEMERAL,
        EDGE_POLICY_CPU_BROADCAST,
        EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH,
        EDGE_POLICY_CPU_BROADCAST_PREFETCH,
    }
)

_READINESS_GATE_ALPHA = 0.85
_DEFAULT_END_LR = 1e-9
_DEFAULT_ATTN_BIAS_DIM = 1
_TIE_SALT = {"gain": 1, "balance": 2}


def _resolve_device() -> str:
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    return "cpu"


def _resolve_real_edge_sampling_device(final_device, rw_device) -> torch.device:
    """Keep real-edge sampling on CPU whenever multi-hop construction runs on CPU."""
    final_torch_device = torch.device(final_device)
    rw_torch_device = torch.device(rw_device)
    if final_torch_device.type == "cuda" and rw_torch_device.type == "cpu":
        return torch.device("cpu")
    return final_torch_device


def _resolve_edge_policy(
    args,
    edge_index_global: Optional[torch.Tensor] = None,
    edge_policy: Optional[str] = None,
) -> str:
    policy = edge_policy if edge_policy is not None else getattr(args, "_runtime_edge_policy", None)
    if policy is None:
        if edge_index_global is not None and edge_index_global.device.type == "cuda":
            policy = EDGE_POLICY_GPU_PERSIST
        else:
            policy = EDGE_POLICY_GPU_EPHEMERAL
    policy = str(policy)
    if policy not in _EDGE_POLICY_CHOICES:
        raise ValueError(f"Unsupported edge policy: {policy!r}")
    return policy


def _edge_policy_build_devices(edge_policy: str, device: str, rw_device) -> tuple[torch.device, torch.device]:
    policy = str(edge_policy)
    if policy not in _EDGE_POLICY_CHOICES:
        raise ValueError(f"Unsupported edge policy: {policy!r}")
    if policy in (EDGE_POLICY_CPU_BROADCAST, EDGE_POLICY_CPU_BROADCAST_PREFETCH):
        return torch.device("cpu"), torch.device("cpu")
    if policy == EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH:
        return torch.device(device), torch.device("cpu")
    return torch.device(device), torch.device(rw_device)


def _edge_policy_force_broadcast(args, edge_policy: str, force_broadcast: Optional[bool] = None) -> bool:
    if force_broadcast is not None:
        return bool(force_broadcast)
    return bool(getattr(args, "_runtime_force_edge_broadcast", False)) or edge_policy in (
        EDGE_POLICY_CPU_BROADCAST,
        EDGE_POLICY_CPU_BROADCAST_PREFETCH,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_process_rss_mib() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as handle:
            fields = handle.readline().strip().split()
        if len(fields) >= 2:
            return int(fields[1]) * os.sysconf("SC_PAGE_SIZE") / (1024 ** 2)
    except Exception:
        pass
    return _get_process_peak_rss_mib()


def _get_process_peak_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 ** 2)
    return usage / 1024.0


def _cuda_empty_cache(args, full: bool = True) -> None:
    if full:
        gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _try_cache_edge_index_on_gpu(
    edge_index_global: torch.Tensor,
    device: str,
    rank: int = 0,
    safety_factor: float = 0.5,
):
    """Attempt to persistently cache edge_index_global on GPU within safety_factor * free HBM."""
    if not torch.cuda.is_available() or not device.startswith("cuda"):
        return None, False
    if edge_index_global.device.type == "cuda":
        return edge_index_global, True

    edge_bytes = edge_index_global.numel() * edge_index_global.element_size()
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info(device)
    budget_bytes = int(free_bytes * safety_factor)

    if edge_bytes > budget_bytes:
        if rank == 0:
            print(
                f"[edge-cache] Insufficient GPU memory to cache edge_index_global "
                f"({edge_bytes / (1024 ** 2):.1f} MiB needed, "
                f"{budget_bytes / (1024 ** 2):.1f} MiB available "
                f"[free={free_bytes / (1024 ** 2):.1f} MiB x safety={safety_factor:.0%}]). "
                "Using rank-0 broadcast path."
            )
        return None, False

    try:
        return edge_index_global.to(device=device), True
    except torch.cuda.OutOfMemoryError:
        if rank == 0:
            print("[edge-cache] OOM caching edge_index_global on GPU; falling back to broadcast.")
        return None, False


def _measure_edge_h2d_time(edge_index_global: torch.Tensor, device: str) -> float:
    """Measure one-shot host-to-device transfer time for edge_index_global."""
    if not torch.cuda.is_available() or not device.startswith("cuda"):
        return 0.0
    if edge_index_global.device.type == "cuda":
        return 0.0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    tmp = edge_index_global.to(device=device)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    del tmp
    return elapsed


def _to_bidirected_edge_index(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    edge_index_bi = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    return coalesce(edge_index_bi, num_nodes=num_nodes)


def _torch_load_cpu(path: str):
    attempts = (
        {"weights_only": True, "mmap": True},
        {"weights_only": False, "mmap": True},
        {"weights_only": True},
        {"weights_only": False},
        {},
    )
    last_exc = None
    for extra_kwargs in attempts:
        try:
            return torch.load(path, map_location="cpu", **extra_kwargs)
        except TypeError as exc:
            last_exc = exc
        except RuntimeError as exc:
            last_exc = exc
            if extra_kwargs:
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed to load tensor from {path}")


def _load_data(args):
    """Load preprocessed graph tensors and train/valid/test splits."""
    data_path = os.path.join(args.dataset_dir, args.dataset)
    feature = _torch_load_cpu(os.path.join(data_path, "x.pt"))
    y = _torch_load_cpu(os.path.join(data_path, "y.pt"))
    edge_index_global = _torch_load_cpu(os.path.join(data_path, "edge_index.pt"))
    num_nodes = feature.shape[0]

    if args.to_bidirected:
        edge_index_global = _to_bidirected_edge_index(edge_index_global, num_nodes=num_nodes)
    if args.dataset == "pokec":
        y = torch.clamp(y, min=0)

    if getattr(args, "force_random_split", False):
        split_idx = None
        if args.rank == 0:
            print("[split] --force_random_split set; using seeded random 60/20/20 split.")
    else:
        split_idx = load_default_split(
            args.dataset,
            args.dataset_dir,
            dist_module=dist,
            wait_for_rank0=True,
            split_id=int(getattr(args, "split_id", 0)),
        )
        if split_idx is None and args.rank == 0:
            print(
                f"[split] WARNING: no default split file found under {data_path}; "
                "falling back to random 60/20/20 split."
            )

    if split_idx is None:
        split_idx = random_split_idx(y, 0.6, 0.2, 0.2, args.seed)
    elif args.rank == 0:
        print(f"[split] Loaded dataset split (split_id={int(getattr(args, 'split_id', 0))}).")

    if args.rank == 0:
        print(args)
        if args.to_bidirected:
            print("[graph] Converted edge_index to bidirected after loading.")
        print(f"Dataset loaded: N={num_nodes:,}  E={edge_index_global.shape[1]:,}")
        print(
            f"  train={split_idx['train'].shape[0]:,}  "
            f"val={split_idx['valid'].shape[0]:,}  "
            f"test={split_idx['test'].shape[0]:,}"
        )
    return feature, y, edge_index_global, num_nodes, split_idx


def _build_model(args, feature, y, device):
    """Instantiate the requested distributed Graph Transformer backbone and checkpoint manager."""
    if int(getattr(args, "rank", 0)) == 0:
        print(
            f"[hparams] model={args.model} "
            f"attention_dropout_rate={args.attention_dropout_rate} "
            f"dropout_rate={args.dropout_rate} "
            f"input_dropout_rate={args.input_dropout_rate}"
        )
    out_dim = int(y.max().item()) + 1
    input_dim = feature.shape[-1]
    common = dict(
        n_layers=args.n_layers,
        num_heads=args.num_heads,
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=out_dim,
        attn_bias_dim=_DEFAULT_ATTN_BIAS_DIM,
        dropout_rate=args.dropout_rate,
        input_dropout_rate=args.input_dropout_rate,
        attention_dropout_rate=args.attention_dropout_rate,
        ffn_dim=args.ffn_dim,
    )

    def _configure_activation_checkpoint(model):
        ckpt_mode = getattr(args, "activation_checkpoint_mode", None)
        if not hasattr(model, "set_activation_checkpoint"):
            if ckpt_mode is not None:
                warnings.warn(
                    f"--activation_checkpoint_mode {ckpt_mode!r} requested, but "
                    f"{type(model).__name__} does not implement set_activation_checkpoint.",
                    stacklevel=3,
                )
            return
        ckpt_deferred = ckpt_mode == "multi_tier" and (
            _adaptive_edge_budget_enabled(args)
            or _fixed_edge_budget_state_from_args(args) is not None
        )
        model.set_activation_checkpoint(mode=ckpt_mode, deferred=ckpt_deferred)
        if ckpt_mode == "multi_tier":
            mgr = getattr(model, "_comm_ckpt", None)
            if mgr is None:
                raise RuntimeError(
                    f"{type(model).__name__}.set_activation_checkpoint(mode='multi_tier') "
                    "did not initialize model._comm_ckpt."
                )
            limit_mib = int(getattr(args, "multi_tier_gpu_memory_limit_mib", 0) or 0)
            if limit_mib > 0 and hasattr(mgr, "set_gpu_memory_limit_bytes"):
                mgr.set_gpu_memory_limit_bytes(limit_mib * (1024 ** 2))

    if args.model in _GRAPHORMER_VARIANTS:
        model = _GRAPHORMER_VARIANTS[args.model](
            **common,
            num_global_node=args.num_global_node,
        ).to(device)
    elif args.model == "gt":
        model = GT(**common, num_global_node=0).to(device)
    elif args.model == "exphormer":
        model = Exphormer(
            **common,
            num_global_node=0,
            pre_mp_layers=int(getattr(args, "pre_mp_layers", 0)),
            local_gnn_type=str(getattr(args, "local_gnn_type", "none")),
        ).to(device)
    elif args.model == "graphgps":
        model = GraphGPS(
            **common,
            num_global_node=0,
            pre_mp_layers=int(getattr(args, "pre_mp_layers", 0)),
            local_gnn_type=str(getattr(args, "local_gnn_type", "none")),
        ).to(device)
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    _configure_activation_checkpoint(model)
    return model


@dataclass(frozen=True)
class _AdaptiveEdgeBudgetConfig:
    enabled: bool
    probe_size: int
    block_size: int
    patience: int
    max_total_edges_per_query: int
    rw_max_per_query: int = 0
    gpu_limit_mib: float = 0.0
    gpu_safety_margin: float = 0.1
    max_confirm_rounds: int = 3
    min_gain: float = 1e-3
    phase1_max_wait_rounds: int = 0
    max_probe_rounds: int = 0


def _adaptive_edge_budget_enabled(args) -> bool:
    return bool(getattr(args, "adaptive_edge_budget", False))


def _fixed_edge_budget_state_from_args(args):
    fixed_real = getattr(args, "fixed_real_edges_per_query", None)
    fixed_rw = getattr(args, "fixed_rw_edges_per_query", None)
    if fixed_real is None or fixed_rw is None:
        return None
    fixed_real_i = int(fixed_real)
    fixed_rw_i = int(fixed_rw)
    if fixed_real_i < 0 or fixed_rw_i < 0:
        raise ValueError(
            f"Fixed edge budgets must be non-negative; got real={fixed_real_i}, rw={fixed_rw_i}."
        )
    max_total = int(getattr(args, "max_total_edges_per_query", 0) or 0)
    if max_total > 0 and (fixed_real_i + fixed_rw_i) > max_total:
        raise ValueError(
            f"Fixed edge budget ({fixed_real_i} + {fixed_rw_i}) exceeds "
            f"--max_total_edges_per_query={max_total}."
        )
    return {
        "real_edges_per_query": fixed_real_i,
        "rw_edges_per_query": fixed_rw_i,
    }


def _fixed_edge_budget_enabled(args, adaptive_edge_budget_cfg=None) -> bool:
    if adaptive_edge_budget_cfg is not None and adaptive_edge_budget_cfg.enabled:
        return False
    return _fixed_edge_budget_state_from_args(args) is not None


def _random_block_sampling_enabled(args, adaptive_edge_budget_cfg=None) -> bool:
    if adaptive_edge_budget_cfg is not None and adaptive_edge_budget_cfg.enabled:
        return True
    return _fixed_edge_budget_enabled(args, adaptive_edge_budget_cfg)


def _is_dgl_neighbor_mode(args) -> bool:
    return str(getattr(args, "rw_edge_mode", "random_walk")) == "dgl_neighbor"


def _get_real_edge_budget(args, edge_budget_state=None, adaptive_edge_budget_cfg=None) -> int:
    state = edge_budget_state if edge_budget_state is not None else _fixed_edge_budget_state_from_args(args)
    if state is not None and "real_edges_per_query" in state:
        return int(state["real_edges_per_query"])
    max_tot = (
        int(adaptive_edge_budget_cfg.max_total_edges_per_query)
        if adaptive_edge_budget_cfg is not None
        else int(getattr(args, "max_total_edges_per_query", 0))
    )
    if not _is_dgl_neighbor_mode(args) and int(getattr(args, "walks_per_node", 0)) <= 0:
        return max_tot
    return (max_tot + 1) // 2


def _get_rw_edge_budget(args, edge_budget_state=None, adaptive_edge_budget_cfg=None) -> int:
    state = edge_budget_state if edge_budget_state is not None else _fixed_edge_budget_state_from_args(args)
    if state is not None and "rw_edges_per_query" in state:
        return int(state["rw_edges_per_query"])
    if not _is_dgl_neighbor_mode(args) and int(getattr(args, "walks_per_node", 0)) <= 0:
        return 0
    max_tot = (
        int(adaptive_edge_budget_cfg.max_total_edges_per_query)
        if adaptive_edge_budget_cfg is not None
        else int(getattr(args, "max_total_edges_per_query", 0))
    )
    return max_tot // 2


def _use_real_edges(args, adaptive_edge_budget_cfg=None) -> bool:
    if _random_block_sampling_enabled(args, adaptive_edge_budget_cfg):
        return _get_real_edge_budget(args, adaptive_edge_budget_cfg=adaptive_edge_budget_cfg) > 0
    return bool(getattr(args, "include_real_edges", 0))


def _use_real_edges_for_state(args, edge_budget_state=None, adaptive_edge_budget_cfg=None) -> bool:
    if _random_block_sampling_enabled(args, adaptive_edge_budget_cfg):
        return _get_real_edge_budget(args, edge_budget_state, adaptive_edge_budget_cfg) > 0
    return bool(getattr(args, "include_real_edges", 0))


def _use_rw_edges(args, edge_budget_state=None, adaptive_edge_budget_cfg=None) -> bool:
    if not _is_dgl_neighbor_mode(args) and int(getattr(args, "walks_per_node", 0)) <= 0:
        return False
    if _random_block_sampling_enabled(args, adaptive_edge_budget_cfg):
        return _get_rw_edge_budget(args, edge_budget_state, adaptive_edge_budget_cfg) > 0
    return True


def _resolve_adaptive_edge_budget_config(args, valid_size: int) -> _AdaptiveEdgeBudgetConfig:
    enabled = _adaptive_edge_budget_enabled(args)
    probe_size = max(0, int(valid_size)) if enabled else 0

    block_size = int(getattr(args, "adaptive_edge_budget_block_size", 0) or 0)
    if block_size <= 0:
        block_size = 2

    min_gain = float(getattr(args, "adaptive_edge_budget_min_gain", 0.0) or 0.0)
    if min_gain <= 0.0:
        min_gain = 1e-3

    patience = int(getattr(args, "adaptive_edge_budget_patience", 0) or 0)
    if patience <= 0:
        patience = 3
    max_confirm = int(getattr(args, "adaptive_edge_budget_max_confirm", 0) or 0)
    if max_confirm <= 0:
        max_confirm = 3

    # In random_walk mode, each query can draw at most R * L candidate walks.
    # In dgl_neighbor mode, fanout controls pool size, so leave rw_max uncapped by R * L.
    if _is_dgl_neighbor_mode(args):
        rw_max_per_query = 0
    else:
        rw_max_per_query = max(
            0,
            int(getattr(args, "walks_per_node", 0)) * int(getattr(args, "walk_length", 0)),
        )

    return _AdaptiveEdgeBudgetConfig(
        enabled=enabled,
        probe_size=probe_size,
        block_size=max(1, block_size),
        patience=patience,
        max_total_edges_per_query=max(0, int(getattr(args, "max_total_edges_per_query", 0))),
        rw_max_per_query=rw_max_per_query,
        gpu_limit_mib=float(
            getattr(args, "_multi_tier_effective_gpu_memory_limit_mib", 0.0)
            or getattr(args, "multi_tier_gpu_memory_limit_mib", 0.0)
            or 0.0
        ),
        gpu_safety_margin=0.1,
        min_gain=min_gain,
        max_confirm_rounds=max_confirm,
    )


def _parse_fanout(fanout) -> list[int]:
    """Parse --fanout into per-hop integer caps (-1 keeps all neighbors at that hop)."""
    if fanout is None:
        return [10, 5]
    if isinstance(fanout, (list, tuple)):
        items = list(fanout)
    else:
        items = [p for p in str(fanout).replace(" ", "").split(",") if p != ""]
    parsed = [int(x) for x in items]
    return parsed if parsed else [10, 5]


def _disjoint_fixed_self_loop_enabled(args) -> bool:
    """Append fixed self-loop anchor {(q, q)} for non-Exphormer backbones."""
    return str(getattr(args, "model", "")).lower() not in _EXPHORMER_MODELS


def _resolve_disjoint_base_seed(args, edge_seed) -> int:
    return int(edge_seed) if edge_seed is not None else int(getattr(args, "seed", 0))


def _resolve_disjoint_work_device(edge_index_global, rw_device) -> torch.device:
    """Use GPU-native disjoint CSR filtering/sampling when topology and RW live on CUDA."""
    rw_dev = torch.device(rw_device)
    if rw_dev.type == "cuda":
        if rw_dev.index is None and torch.cuda.is_available():
            rw_dev = torch.device("cuda", torch.cuda.current_device())
        if (
            edge_index_global is not None
            and edge_index_global.device.type == "cuda"
            and edge_index_global.device == rw_dev
        ):
            return rw_dev
    return torch.device("cpu")


def _build_or_retrieve_disjoint_rw_csr(
    args,
    edge_index_global,
    num_nodes,
    rw_device,
    walk_length,
    walks_per_node,
    num_heads,
    edge_seed,
):
    """Build or retrieve the budget-independent disjoint multi-hop CSR for this seed."""
    edge_mode = str(getattr(args, "rw_edge_mode", "random_walk"))
    fanout_list = _parse_fanout(getattr(args, "fanout", "10,5"))
    base_seed = _resolve_disjoint_base_seed(args, edge_seed)
    rw_paths_seed = derive_domain_seed(base_seed, "rw_paths")
    work_dev = _resolve_disjoint_work_device(edge_index_global, rw_device)

    cache_key = (
        id(edge_index_global),
        int(num_nodes),
        int(walk_length),
        int(walks_per_node),
        int(num_heads),
        int(rw_paths_seed),
        str(rw_device),
        str(work_dev),
        edge_mode,
        tuple(fanout_list),
    )
    cached = getattr(args, "_cached_disjoint_rw_csr", None)
    if cached is not None and cached.get("key") == cache_key:
        return cached["value"]

    rw_torch_device = torch.device(rw_device)
    seed_ctx = (
        _fixed_torch_cpu_seed(rw_paths_seed)
        if rw_torch_device.type == "cpu"
        else contextlib.nullcontext()
    )
    with seed_ctx:
        if edge_mode == "dgl_neighbor":
            rw_raw = profile_call(
                "edge_rw_build",
                lambda: compute_khop_pool_dgl_neighbor(
                    edge_index=edge_index_global,
                    num_nodes=num_nodes,
                    fanout=fanout_list,
                    device=rw_device,
                    min_hop=1,
                    seed=rw_paths_seed,
                ),
                device=rw_device,
            )
        else:
            rw_raw = profile_call(
                "edge_rw_build",
                lambda: build_head_hop_edges(
                    edge_index=edge_index_global,
                    num_nodes=num_nodes,
                    num_heads=num_heads,
                    num_groups=1,
                    device=rw_device,
                    walk_length=walk_length,
                    walks_per_node=walks_per_node,
                    min_hop=1,
                    seed=rw_paths_seed,
                    return_hop_row=False,
                ),
                device=rw_device,
            )
    if isinstance(rw_raw, list):
        rw_raw = _merge_edge_index_list(rw_raw)

    real_ptr, real_csr_src = get_unique_real_csr(edge_index_global, int(num_nodes), device=work_dev)
    try:
        result = profile_call(
            "edge_rw_filter_dedup",
            lambda: filter_and_build_disjoint_rw_csr(rw_raw, real_ptr, real_csr_src, int(num_nodes)),
            device=real_ptr.device,
        )
    except RuntimeError as exc:
        if real_ptr.device.type == "cuda" and "out of memory" in str(exc).lower():
            clear_gpu_unique_csr_cache()
            torch.cuda.empty_cache()
            real_ptr, real_csr_src = get_unique_real_csr(
                edge_index_global, int(num_nodes), device=torch.device("cpu")
            )
            result = profile_call(
                "edge_rw_filter_dedup",
                lambda: filter_and_build_disjoint_rw_csr(rw_raw, real_ptr, real_csr_src, int(num_nodes)),
                device=torch.device("cpu"),
            )
        else:
            raise
    args._cached_disjoint_rw_csr = {"key": cache_key, "value": result}
    return result


def _log_disjoint_pool_stats(
    args,
    real_edges,
    rw_edges,
    rw_csr_tuple,
    real_budget: int,
    rw_budget: int,
    num_nodes: int,
) -> None:
    """Log one-time-per-budget rank-0 summary of disjoint pool utilization."""
    key = (int(real_budget), int(rw_budget))
    seen = getattr(args, "_disjoint_stats_logged", None)
    if seen is None:
        seen = set()
        args._disjoint_stats_logged = seen
    if key in seen:
        return
    seen.add(key)
    try:
        from gt_sp.utils import _rw_log_is_rank0
        if not _rw_log_is_rank0():
            return
    except Exception:
        pass

    n = max(1, int(num_nodes))
    nr = int(real_edges.size(1)) if real_edges is not None else 0
    nw = int(rw_edges.size(1)) if rw_edges is not None else 0
    nom_tot = max(1, n * (int(real_budget) + int(rw_budget)))
    util = (nr + nw) / nom_tot

    rw_info = "rw_pool=skipped(bw=0)"
    if rw_csr_tuple is not None:
        rw_ptr, _, _, stats = rw_csr_tuple
        deg_w = (rw_ptr[1:] - rw_ptr[:-1]).detach().cpu().to(torch.float32)
        empty_frac = float((deg_w == 0).float().mean().item())
        mean_w = float(deg_w.mean().item())
        q10, q50, q90 = torch.quantile(
            deg_w, torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32)
        ).tolist()
        rw_info = (
            f"rw_raw={stats['raw_edges']:,}->filt={stats['post_filter_edges']:,}"
            f"->uniq={stats['unique_edges']:,} | "
            f"|Wq| mean={mean_w:.2f} p10/p50/p90={q10:.0f}/{q50:.0f}/{q90:.0f} "
            f"empty={empty_frac * 100:.1f}%"
        )

    fixed_self_str = " fixed_self/N=1.000" if _disjoint_fixed_self_loop_enabled(args) else ""
    print(
        f"[disjoint-pool] budget=({real_budget},{rw_budget}) "
        f"real/N={nr / n:.3f} rw/N={nw / n:.3f} tot/N={(nr + nw) / n:.3f}{fixed_self_str} "
        f"util={util * 100:.1f}% | {rw_info}",
        flush=True,
    )


def _sample_rw_with_fallback(ptr, src, attr, budget, seed, query_ids):
    def sample(row_ptr, sources, attributes, queries):
        return profile_call(
            "edge_rw_sample",
            lambda: sample_from_csr_subset(
                row_ptr, sources, budget, seed, query_ids=queries, csr_attr=attributes
            ),
            device=row_ptr.device,
        )

    try:
        return sample(ptr, src, attr, query_ids)
    except RuntimeError as exc:
        if not ptr.is_cuda or "out of memory" not in str(exc).lower():
            raise
    clear_gpu_unique_csr_cache()
    torch.cuda.empty_cache()
    return sample(
        ptr.cpu(),
        src.cpu(),
        attr.cpu() if attr is not None else None,
        query_ids.cpu() if query_ids is not None else None,
    )


def _log_merged_edges(args, merged, real_budget, rw_budget, num_nodes) -> None:
    key = (int(real_budget), int(rw_budget))
    seen = getattr(args, "_merged_logged", None)
    if seen is None:
        seen = set()
        args._merged_logged = seen
    if key in seen:
        return
    seen.add(key)
    try:
        from gt_sp.utils import _rw_log_is_rank0
        if not _rw_log_is_rank0():
            return
    except Exception:
        pass
    n_edges = int(merged.size(1))
    print(
        f"[merged] budget=({real_budget},{rw_budget}) edges={n_edges:,} "
        f"per_node={n_edges / max(1, int(num_nodes)):.3f}",
        flush=True,
    )


def _log_realized_edges(args, real_edges, rw_edges, real_budget, rw_budget) -> None:
    key = (int(real_budget), int(rw_budget))
    seen = getattr(args, "_realized_logged", None)
    if seen is None:
        seen = set()
        args._realized_logged = seen
    if key in seen:
        return
    seen.add(key)
    try:
        from gt_sp.utils import _rw_log_is_rank0
        if not _rw_log_is_rank0():
            return
    except Exception:
        pass
    nr = int(real_edges.size(1)) if real_edges is not None else 0
    nw = int(rw_edges.size(1)) if rw_edges is not None else 0
    dsts = [p[1].detach().cpu() for p in (real_edges, rw_edges) if p is not None and p.numel()]
    if not dsts:
        return
    q = int(torch.unique(torch.cat(dsts)).numel())
    if q <= 0:
        return
    print(
        f"[realized] budget=({real_budget},{rw_budget}) "
        f"real={nr:,} rw={nw:,} total={nr + nw:,} over {q:,} queries -> "
        f"real/q={nr / q:.3f} rw/q={nw / q:.3f} Ebar={(nr + nw) / q:.3f}",
        flush=True,
    )


def _build_disjoint_attention_edges_core(
    args,
    edge_index_global,
    num_nodes,
    final_device,
    rw_device,
    nodes_per_rank,
    edge_seed=None,
    edge_budget_state=None,
    adaptive_edge_budget_cfg=None,
    walk_length_override=None,
    query_ids=None,
    rw_csr_override=None,
    log_stats: bool = False,
    add_exphormer_self_loops: bool = False,
):
    """Unified disjoint dual-pool scope constructor for training, probing, and evaluation."""
    n = int(num_nodes)
    final_torch_device = torch.device(final_device)
    if _random_block_sampling_enabled(args, adaptive_edge_budget_cfg):
        real_budget = int(_get_real_edge_budget(args, edge_budget_state, adaptive_edge_budget_cfg))
        rw_budget = int(_get_rw_edge_budget(args, edge_budget_state, adaptive_edge_budget_cfg))
    elif bool(getattr(args, "include_real_edges", 0)):
        real_budget = n
        rw_budget = 0
    else:
        raise ValueError(
            "Budgeted sampling requires --adaptive_edge_budget or "
            "--fixed_real_edges_per_query/--fixed_rw_edges_per_query (or --include_real_edges 1)."
        )

    base_seed = _resolve_disjoint_base_seed(args, edge_seed)
    real_sample_seed = derive_domain_seed(base_seed, "real_sample")
    rw_sample_seed = derive_domain_seed(base_seed, "rw_sample")

    work_dev = _resolve_disjoint_work_device(edge_index_global, rw_device)
    real_ptr, real_csr_src = get_unique_real_csr(edge_index_global, n, device=work_dev)

    real_edges = None
    if _use_real_edges_for_state(args, edge_budget_state, adaptive_edge_budget_cfg) and real_budget > 0:
        try:
            real_edges = profile_call(
                "edge_real_sample",
                lambda: sample_from_csr_subset(
                    real_ptr, real_csr_src, real_budget, real_sample_seed, query_ids=query_ids
                ),
                device=real_ptr.device,
            )
        except RuntimeError as exc:
            if real_ptr.device.type == "cuda" and "out of memory" in str(exc).lower():
                clear_gpu_unique_csr_cache()
                torch.cuda.empty_cache()
                real_ptr, real_csr_src = get_unique_real_csr(
                    edge_index_global, n, device=torch.device("cpu")
                )
                real_edges = profile_call(
                    "edge_real_sample",
                    lambda: sample_from_csr_subset(
                        real_ptr, real_csr_src, real_budget, real_sample_seed, query_ids=query_ids
                    ),
                    device=torch.device("cpu"),
                )
            else:
                raise

    rw_csr_tuple = None
    rw_edges = None
    if _use_rw_edges(args, edge_budget_state, adaptive_edge_budget_cfg) and rw_budget > 0:
        if rw_csr_override is not None:
            rw_csr_tuple = rw_csr_override
        else:
            wl = _resolve_walk_length(
                args,
                edge_budget_state=edge_budget_state,
                walk_length_override=walk_length_override,
            )
            rw_csr_tuple = _build_or_retrieve_disjoint_rw_csr(
                args,
                edge_index_global=edge_index_global,
                num_nodes=n,
                rw_device=rw_device,
                walk_length=wl,
                walks_per_node=getattr(args, "walks_per_node", 3),
                num_heads=args.num_heads,
                edge_seed=base_seed,
            )
        rw_ptr, rw_csr_src, rw_csr_attr, _ = rw_csr_tuple
        rw_edges = _sample_rw_with_fallback(
            rw_ptr, rw_csr_src, rw_csr_attr, rw_budget, rw_sample_seed, query_ids
        )

    if log_stats:
        record_scalar("edge_real_edges", int(real_edges.size(1)) if real_edges is not None else 0, reduce="max")
        record_scalar("edge_rw_edges", int(rw_edges.size(1)) if rw_edges is not None else 0, reduce="max")
        _log_realized_edges(args, real_edges, rw_edges, real_budget, rw_budget)
        _log_disjoint_pool_stats(args, real_edges, rw_edges, rw_csr_tuple, real_budget, rw_budget, n)

    is_exphormer = args.model in _EXPHORMER_MODELS
    add_fixed_self = _disjoint_fixed_self_loop_enabled(args)

    if real_edges is not None and real_edges.device.type == "cuda":
        asm_dev = real_edges.device
    elif rw_edges is not None and rw_edges.device.type == "cuda":
        asm_dev = rw_edges.device
    else:
        asm_dev = torch.device("cpu")

    def _on_asm(t):
        return t if t.device == asm_dev else t.to(asm_dev, non_blocking=(asm_dev.type == "cuda"))

    def _fixed_self_nodes():
        if query_ids is not None:
            q_s = torch.unique(query_ids.to(device=asm_dev, dtype=torch.long).view(-1), sorted=True)
            return q_s[(q_s >= 0) & (q_s < n)]
        return torch.arange(n, dtype=torch.long, device=asm_dev)

    def _assemble():
        if is_exphormer:
            n_real = int(real_edges.size(1)) if real_edges is not None and real_edges.numel() > 0 else 0
            n_rw = int(rw_edges.size(1)) if rw_edges is not None and rw_edges.numel() > 0 else 0
            edge_parts, type_parts = [], []
            if n_real > 0:
                edge_parts.append(_on_asm(real_edges[:2]))
                type_parts.append(torch.zeros(n_real, dtype=torch.long, device=asm_dev))
            if n_rw > 0:
                edge_parts.append(_on_asm(rw_edges[:2]))
                type_parts.append(torch.ones(n_rw, dtype=torch.long, device=asm_dev))
            if add_exphormer_self_loops:
                q_self = _fixed_self_nodes()
                if q_self.numel() > 0:
                    edge_parts.append(torch.stack([q_self, q_self], dim=0))
                    type_parts.append(torch.zeros(q_self.numel(), dtype=torch.long, device=asm_dev))
            if not edge_parts:
                return torch.zeros((3, 0), dtype=torch.long, device=final_torch_device)
            all_edges = torch.cat(edge_parts, dim=1)
            all_types = torch.cat(type_parts, dim=0)
            out = torch.cat([all_edges, all_types.unsqueeze(0)], dim=0)
            if out.device != final_torch_device:
                out = out.to(final_torch_device, non_blocking=(final_torch_device.type == "cuda"))
            return out.contiguous()

        parts2 = []
        if real_edges is not None and real_edges.numel() > 0:
            parts2.append(_on_asm(real_edges[:2].to(torch.long)))
        if rw_edges is not None and rw_edges.numel() > 0:
            parts2.append(_on_asm(rw_edges[:2].to(torch.long)))
        if add_fixed_self:
            q_self = _fixed_self_nodes()
            if q_self.numel() > 0:
                parts2.append(torch.stack([q_self, q_self], dim=0))
        merged_local = (
            torch.cat(parts2, dim=1)
            if len(parts2) > 1
            else (parts2[0] if parts2 else torch.zeros((2, 0), dtype=torch.long, device=asm_dev))
        )
        if log_stats:
            _log_merged_edges(args, merged_local, real_budget, rw_budget, n)
        if merged_local.device != final_torch_device:
            merged_local = merged_local.to(
                final_torch_device, non_blocking=(final_torch_device.type == "cuda")
            )
        if args.model in _GRAPHORMER_VIRTUAL_NODE_MODELS and args.num_global_node > 0:
            merged_local = fix_edge_index(merged_local, n)
            merged_local = adjust_edge_index_nomerge(merged_local, nodes_per_rank)
        return merged_local.contiguous()

    merged = profile_call("edge_merge", _assemble, device=final_torch_device)
    if log_stats:
        record_scalar("edge_merged_edges", int(merged.size(1)), reduce="max")
    return merged


def _build_probe_edge_pools(
    args,
    edge_index_global,
    num_nodes,
    rw_device,
    probe_idx_global,
    edge_seed=None,
    adaptive_edge_budget_cfg=None,
    walk_length_override=None,
    edge_dst_filter=None,
    expand_n_layers: int = 1,
):
    """Build shared CRN-coupled disjoint candidate pools and multi-layer reception cone."""
    probe_idx_global = probe_idx_global.to(dtype=torch.long, device="cpu").view(-1)
    dst_filter = (
        edge_dst_filter.to(dtype=torch.long, device="cpu").view(-1)
        if edge_dst_filter is not None
        else probe_idx_global
    )

    rw_csr = None
    if _use_rw_edges(args, adaptive_edge_budget_cfg=adaptive_edge_budget_cfg):
        wl = _resolve_walk_length(args, walk_length_override=walk_length_override)
        rw_csr = _build_or_retrieve_disjoint_rw_csr(
            args,
            edge_index_global=edge_index_global,
            num_nodes=num_nodes,
            rw_device=rw_device,
            walk_length=wl,
            walks_per_node=getattr(args, "walks_per_node", 3),
            num_heads=args.num_heads,
            edge_seed=edge_seed,
        )

    if edge_dst_filter is None and int(expand_n_layers) > 1:
        work_dev = _resolve_disjoint_work_device(edge_index_global, rw_device)
        real_ptr, real_csr_src = get_unique_real_csr(edge_index_global, num_nodes, device=work_dev)
        rw_ptr = rw_csr[0] if rw_csr is not None else None
        rw_csr_src = rw_csr[1] if rw_csr is not None else None
        dst_filter = _expand_probe_idx_for_disjoint_reception(
            probe_idx_global,
            real_ptr=real_ptr,
            real_csr_src=real_csr_src,
            rw_ptr=rw_ptr,
            rw_csr_src=rw_csr_src,
            n_layers=int(expand_n_layers),
            num_nodes=int(num_nodes),
        )
        if not bool(getattr(args, "_disjoint_probe_cone_logged", False)):
            args._disjoint_probe_cone_logged = True
            if int(getattr(args, "rank", 0)) == 0:
                cov = 100.0 * dst_filter.numel() / max(1, int(num_nodes))
                print(
                    f"[disjoint-probe] reception cone (real+rw, L={int(expand_n_layers)}): "
                    f"|cone|={dst_filter.numel():,}/{int(num_nodes):,} ({cov:.1f}%)",
                    flush=True,
                )

    return {
        "real_graph": edge_index_global,
        "rw_csr": rw_csr,
        "rw_device": rw_device,
        "real_dst_filter": dst_filter,
    }


def _assemble_edges_from_pools(
    args,
    edge_pools,
    num_nodes,
    nodes_per_rank,
    edge_seed=None,
    edge_budget_state=None,
    adaptive_edge_budget_cfg=None,
):
    """Assemble candidate probe edges from the shared CRN disjoint pools."""
    return _build_disjoint_attention_edges_core(
        args=args,
        edge_index_global=edge_pools["real_graph"],
        num_nodes=num_nodes,
        final_device="cpu",
        rw_device=edge_pools.get("rw_device", "cpu"),
        nodes_per_rank=nodes_per_rank,
        edge_seed=edge_seed,
        edge_budget_state=edge_budget_state,
        adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
        query_ids=edge_pools.get("real_dst_filter"),
        rw_csr_override=edge_pools.get("rw_csr"),
        log_stats=False,
        add_exphormer_self_loops=True,
    )


def _share_probe_edges(assemble, device, group, source, rank):
    """Broadcast candidate probe edges from source rank with collective OOM agreement."""
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        return assemble().to(device=device, dtype=torch.long).contiguous()

    shape = torch.empty(2, device=device, dtype=torch.long)
    failed = torch.zeros(1, device=device, dtype=torch.long)
    if rank == source:
        try:
            edges = assemble().to(device=device, dtype=torch.long).contiguous()
            shape[0], shape[1] = edges.shape
        except torch.cuda.OutOfMemoryError:
            shape.fill_(-1)
    dist.broadcast(shape, source, group=group)
    rows, cols = shape.tolist()
    if rows < 0:
        return None
    if rank != source:
        try:
            edges = torch.empty((rows, cols), device=device, dtype=torch.long)
        except torch.cuda.OutOfMemoryError:
            failed.fill_(1)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
    if failed.item():
        return None
    dist.broadcast(edges, source, group=group)
    return edges


def _build_probe_attention_edges(
    args,
    edge_index_global,
    num_nodes,
    device,
    rw_device,
    sp_group,
    sp_src_rank,
    sp_rank,
    nodes_per_rank,
    probe_idx_global,
    edge_seed=None,
    edge_budget_state=None,
    adaptive_edge_budget_cfg=None,
    edge_pools=None,
    walk_length_override=None,
    edge_dst_filter=None,
):
    def assemble():
        pools = edge_pools
        if pools is None:
            resolved_wl = _resolve_walk_length(
                args,
                edge_budget_state=edge_budget_state,
                walk_length_override=walk_length_override,
            )
            pools = _build_probe_edge_pools(
                args,
                edge_index_global,
                num_nodes,
                rw_device,
                probe_idx_global,
                edge_seed=edge_seed,
                adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
                walk_length_override=resolved_wl,
                edge_dst_filter=edge_dst_filter,
            )
        return _assemble_edges_from_pools(
            args,
            pools,
            num_nodes,
            nodes_per_rank,
            edge_seed=edge_seed,
            edge_budget_state=edge_budget_state,
            adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
        )

    return _share_probe_edges(assemble, device, sp_group, sp_src_rank, sp_rank)


class _AdaptiveEdgeBudgetController:
    """Two-phase probe-guided online controller allocating budget B between real and multi-hop pools."""

    def __init__(self, config: _AdaptiveEdgeBudgetConfig) -> None:
        self.enabled = config.enabled
        self.block_size = int(config.block_size)
        self.max_total = int(config.max_total_edges_per_query)
        self.patience = int(config.patience)
        self.bad_rounds = 0
        self.min_gain = float(config.min_gain)
        self.last_signal_kind = None

        self._gpu_limit_mib = float(config.gpu_limit_mib or 0.0)
        self._gpu_safety_margin = float(config.gpu_safety_margin or 0.0)
        self._peak_hist: list = []
        self._over_budget: bool = False

        self.frozen = not self.enabled
        if not self.enabled:
            self.real_budget = self.max_total
            self.rw_budget = 0
            self.walk_length = None
            return

        pl = int(config.rw_max_per_query)
        self.rw_max = min(self.max_total, pl) if pl > 0 else self.max_total
        if self.max_total < 4:
            raise ValueError(
                f"Adaptive edge budget requires max_total_edges_per_query >= 4; got B={self.max_total}."
            )
        if self.block_size <= 0:
            raise ValueError(f"Adaptive edge budget requires block_size >= 1; got {self.block_size}.")
        self.real_budget = 2
        self.rw_budget = min(2, self.rw_max)
        if self.real_budget % self.block_size or self.rw_budget % self.block_size:
            raise ValueError(
                f"Initial split ({self.real_budget},{self.rw_budget}) must align with block_size={self.block_size}."
            )
        init_total = self.real_budget + self.rw_budget
        if (self.max_total - init_total) % self.block_size != 0:
            raise ValueError(
                f"(B - init_total) must be divisible by block_size: "
                f"B={self.max_total}, init=({self.real_budget},{self.rw_budget}), block_size={self.block_size}."
            )

        self.walk_length = None
        self._n_budget_updates: int = 0
        self._max_confirm_rounds: int = int(config.max_confirm_rounds)
        self.freeze_reason: Optional[str] = None
        self.phase1_max_wait_rounds: int = max(
            1, int(config.phase1_max_wait_rounds or (2 * self._max_confirm_rounds))
        )
        self.max_probe_rounds: int = max(1, int(config.max_probe_rounds or 50))
        self._phase1_wait_rounds: int = 0
        self._phase2_probe_rounds: int = 0
        self._last_commit_mode: Optional[str] = None
        self._pending_kind: Optional[str] = None
        self._pending_state: Optional[dict] = None
        self._pending_wins: int = 0

    def current_state(self) -> dict:
        state = {
            "real_edges_per_query": int(self.real_budget),
            "rw_edges_per_query": int(self.rw_budget),
        }
        if self.walk_length is not None:
            state["walk_length"] = int(self.walk_length)
        return state

    def candidate_states(self) -> dict:
        out = {}
        cur_total = self.real_budget + self.rw_budget
        step = self.block_size
        rw_can_grow = (self.rw_budget + step) <= self.rw_max

        # Phase I: expand total budget toward B.
        if cur_total + step <= self.max_total:
            real_up = {
                "real_edges_per_query": self.real_budget + step,
                "rw_edges_per_query": self.rw_budget,
            }
            if self.walk_length is not None:
                real_up["walk_length"] = int(self.walk_length)
            out["real_up"] = real_up
            if rw_can_grow:
                rw_up = {
                    "real_edges_per_query": self.real_budget,
                    "rw_edges_per_query": self.rw_budget + step,
                }
                if self.walk_length is not None:
                    rw_up["walk_length"] = int(self.walk_length)
                out["rw_up"] = rw_up

        # Phase II: reallocate budget at ceiling B.
        if cur_total >= self.max_total:
            if self.rw_budget >= step:
                cand = {
                    "real_edges_per_query": self.real_budget + step,
                    "rw_edges_per_query": self.rw_budget - step,
                }
                if self.walk_length is not None:
                    cand["walk_length"] = int(self.walk_length)
                out["shift_to_real"] = cand
            if self.real_budget >= step and rw_can_grow:
                cand = {
                    "real_edges_per_query": self.real_budget - step,
                    "rw_edges_per_query": self.rw_budget + step,
                }
                if self.walk_length is not None:
                    cand["walk_length"] = int(self.walk_length)
                out["shift_to_rw"] = cand

        return {k: v for k, v in out.items() if self._growth_fits(v)}

    def _predict_peak(self, target_total: int):
        pts = sorted(self._peak_hist)
        if len(pts) < 2:
            return None
        b_hi, p_hi = pts[-1]
        if target_total <= b_hi:
            return p_hi
        slope = 0.0
        for (b0, p0), (b1, p1) in zip(pts, pts[1:]):
            if b1 > b0:
                slope = max(slope, (p1 - p0) / (b1 - b0))
        return p_hi + slope * (target_total - b_hi)

    def _growth_fits(self, cand_state) -> bool:
        if self._gpu_limit_mib <= 0:
            return True
        total = int(cand_state.get("real_edges_per_query", 0) + cand_state.get("rw_edges_per_query", 0))
        if total <= int(self.real_budget + self.rw_budget):
            return True
        pred = self._predict_peak(total)
        if pred is None:
            return True
        return pred <= self._gpu_limit_mib * (1.0 - self._gpu_safety_margin)

    def force_shrink(self):
        """Reduce total budget by one block when peak memory exceeds GPU limit."""
        self._over_budget = False
        if (self.real_budget + self.rw_budget) <= 0:
            return None
        if self.rw_budget >= self.real_budget:
            if self.rw_budget >= self.block_size:
                self.rw_budget -= self.block_size
            else:
                self.real_budget = max(0, self.real_budget - self.block_size)
        else:
            if self.real_budget >= self.block_size:
                self.real_budget -= self.block_size
            else:
                self.rw_budget = max(0, self.rw_budget - self.block_size)
        self._pending_kind = None
        self._pending_state = None
        self._pending_wins = 0
        return self.current_state()

    def set_state(self, state) -> None:
        if state is None:
            return
        new_real = int(state.get("real_edges_per_query", self.real_budget))
        new_rw = int(state.get("rw_edges_per_query", self.rw_budget))
        if new_real < 0 or new_rw < 0:
            raise ValueError(f"Budget state must be non-negative; got real={new_real}, rw={new_rw}.")
        if self.max_total > 0 and (new_real + new_rw) > self.max_total:
            raise ValueError(f"Budget state ({new_real}+{new_rw}) exceeds max_total={self.max_total}.")
        self.real_budget = new_real
        self.rw_budget = new_rw
        if "walk_length" in state:
            self.walk_length = int(state["walk_length"])

    def required_confirm_rounds(self) -> int:
        return min(self._n_budget_updates + 1, self._max_confirm_rounds)

    def _commit_state(self, state: dict, mode: str = "confirmed") -> None:
        self.real_budget = int(state["real_edges_per_query"])
        self.rw_budget = int(state["rw_edges_per_query"])
        if "walk_length" in state:
            self.walk_length = int(state["walk_length"])
        self._n_budget_updates += 1
        self._pending_kind = None
        self._pending_state = None
        self._pending_wins = 0
        self.bad_rounds = 0
        self._phase1_wait_rounds = 0
        self._last_commit_mode = mode

    def update(self, choice, best_gain, next_state=None) -> None:
        """Advance confirmation and consecutive-no-winner freeze state."""
        self._last_commit_mode = None
        in_phase2 = (self.real_budget + self.rw_budget) >= self.max_total
        if in_phase2:
            self._phase2_probe_rounds += 1

        if next_state is not None and choice is not None:
            self.bad_rounds = 0
            required = self.required_confirm_rounds()
            if choice == self._pending_kind:
                self._pending_wins += 1
            else:
                self._pending_kind = choice
                self._pending_state = next_state
                self._pending_wins = 1
            if self._pending_wins >= required:
                self._commit_state(self._pending_state, mode="confirmed")
                if in_phase2 and self._phase2_probe_rounds >= self.max_probe_rounds:
                    self.frozen = True
                    self.freeze_reason = "timeout"
                return
            if not in_phase2:
                self._phase1_wait_rounds += 1
                if self._phase1_wait_rounds >= self.phase1_max_wait_rounds:
                    self._commit_state(next_state, mode="phase1_fallback")
            elif self._phase2_probe_rounds >= self.max_probe_rounds:
                self.frozen = True
                self.freeze_reason = "timeout"
            return

        self._pending_kind = None
        self._pending_state = None
        self._pending_wins = 0
        if in_phase2:
            self.bad_rounds += 1
            if self.bad_rounds >= self.patience:
                self.frozen = True
                self.freeze_reason = "consecutive_no_winner"
            elif self._phase2_probe_rounds >= self.max_probe_rounds:
                self.frozen = True
                self.freeze_reason = "timeout"
        else:
            self._phase1_wait_rounds += 1
            if self._phase1_wait_rounds >= self.phase1_max_wait_rounds:
                self.frozen = True
                self.freeze_reason = "infeasible"


def _select_probe_nodes(split_idx, probe_size: int, seed: int):
    probe_size = max(0, int(probe_size))
    if probe_size <= 0:
        return None
    valid_idx = split_idx.get("valid")
    if valid_idx is None or valid_idx.numel() == 0:
        return None
    valid_idx = valid_idx.to(torch.long).cpu()
    if valid_idx.numel() <= probe_size:
        return valid_idx
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    perm = torch.randperm(valid_idx.numel(), generator=gen)[:probe_size]
    return valid_idx.index_select(0, perm).to(torch.long)


def _gather_csr_in_neighbors(
    ptr: torch.Tensor,
    src: torch.Tensor,
    frontier: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Gather all in-neighbors of frontier nodes from a dst-indexed CSR."""
    if frontier.numel() == 0 or src.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    dev = ptr.device
    f = frontier.to(dtype=torch.long, device=dev)
    starts = ptr.index_select(0, f)
    ends = ptr.index_select(0, f + 1)
    counts = ends - starts
    nz = counts > 0
    if not bool(nz.any()):
        return torch.empty(0, dtype=torch.long)
    starts = starts[nz]
    counts = counts[nz]
    total = int(counts.sum().item())
    if total <= 32_000_000:
        offsets = torch.arange(total, dtype=torch.long, device=dev)
        base = torch.repeat_interleave(starts - (torch.cumsum(counts, 0) - counts), counts)
        out = src.index_select(0, base + offsets).to(torch.long)
        return out[(out >= 0) & (out < num_nodes)].cpu()
    seen = torch.zeros(num_nodes, dtype=torch.bool, device=dev)
    chunk_rows = 65536
    for i in range(0, int(starts.numel()), chunk_rows):
        s_c = starts[i : i + chunk_rows]
        c_c = counts[i : i + chunk_rows]
        t_c = int(c_c.sum().item())
        if t_c <= 0:
            continue
        off_c = torch.arange(t_c, dtype=torch.long, device=dev)
        b_c = torch.repeat_interleave(s_c - (torch.cumsum(c_c, 0) - c_c), c_c)
        u_c = src.index_select(0, b_c + off_c).to(torch.long)
        u_c = u_c[(u_c >= 0) & (u_c < num_nodes)]
        seen[u_c] = True
    return seen.nonzero(as_tuple=False).view(-1).to(dtype=torch.long, device="cpu")


def _expand_probe_idx_for_disjoint_reception(
    probe_idx_global: torch.Tensor,
    real_ptr: torch.Tensor,
    real_csr_src: torch.Tensor,
    rw_ptr: Optional[torch.Tensor],
    rw_csr_src: Optional[torch.Tensor],
    n_layers: int,
    num_nodes: int,
) -> torch.Tensor:
    """Expand probe nodes along real and multi-hop CSRs for (n_layers - 1) hops."""
    n = int(num_nodes)
    if probe_idx_global is None or probe_idx_global.numel() == 0 or n <= 0:
        return probe_idx_global
    probe_cpu = probe_idx_global.cpu().to(torch.long).view(-1)
    probe_cpu = probe_cpu[(probe_cpu >= 0) & (probe_cpu < n)]
    if n_layers <= 1 or probe_cpu.numel() == 0:
        return torch.unique(probe_cpu, sorted=True)

    in_expanded = torch.zeros(n, dtype=torch.bool)
    in_expanded[probe_cpu] = True
    frontier = torch.unique(probe_cpu, sorted=True)

    for _ in range(int(n_layers) - 1):
        if frontier.numel() == 0 or bool(in_expanded.all()):
            break
        step_mask = torch.zeros(n, dtype=torch.bool)
        u_real = _gather_csr_in_neighbors(real_ptr, real_csr_src, frontier, n)
        if u_real.numel() > 0:
            step_mask[u_real] = True
        if rw_ptr is not None and rw_csr_src is not None:
            u_rw = _gather_csr_in_neighbors(rw_ptr, rw_csr_src, frontier, n)
            if u_rw.numel() > 0:
                step_mask[u_rw] = True
        new_mask = step_mask & (~in_expanded)
        if not bool(new_mask.any()):
            break
        frontier = new_mask.nonzero(as_tuple=False).view(-1).to(torch.long)
        in_expanded |= new_mask

    return in_expanded.nonzero(as_tuple=False).view(-1).to(torch.long)


def _edge_count(attn_edges) -> int:
    if isinstance(attn_edges, dict):
        return int(attn_edges["src"].numel())
    return int(attn_edges.size(1))


def _probe_loss_sp(
    args,
    model,
    x_local,
    local_y,
    local_probe_idx,
    edge_index_probe,
    device,
    sp_group,
    sp_world_size,
):
    """Evaluate probe NLL loss and accuracy on local_probe_idx across SP ranks."""
    was_training = model.training
    model.eval()

    loss_sum = torch.zeros(1, device=device, dtype=torch.float32)
    acc_sum = torch.zeros(1, device=device, dtype=torch.float32)
    count = torch.zeros(1, device=device, dtype=torch.long)
    try:
        with torch.no_grad():
            out_local = model(x_local, None, edge_index_probe)
            out_rows = int(out_local.size(0))
            if local_probe_idx is not None and local_probe_idx.numel() > 0:
                valid_probe = (local_probe_idx >= 0) & (local_probe_idx < out_rows)
                probe_idx_eff = local_probe_idx[valid_probe]
                if probe_idx_eff.numel() > 0:
                    logits = out_local.index_select(0, probe_idx_eff)
                    targets = local_y[:out_rows].index_select(0, probe_idx_eff).long()
                    loss_sum = F.nll_loss(logits, targets, reduction="sum").to(torch.float32).view(1)
                    acc_sum = (logits.argmax(dim=-1) == targets).sum().to(torch.float32).view(1)
                    count = torch.tensor([probe_idx_eff.numel()], device=device, dtype=torch.long)
    finally:
        if was_training:
            model.train()

    if sp_world_size > 1:
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM, group=sp_group)
        dist.all_reduce(acc_sum, op=dist.ReduceOp.SUM, group=sp_group)
        dist.all_reduce(count, op=dist.ReduceOp.SUM, group=sp_group)

    denom = max(int(count.item()), 1)
    del out_local
    return float(loss_sum.item() / denom), float(acc_sum.item() / denom)


def _build_optimizer_bundle(args, model):
    """Build AdamW optimizer and learning rate scheduler."""
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.peak_lr,
        weight_decay=args.weight_decay,
    )
    lr_schedule = getattr(args, "lr_schedule", "polynomial")
    if lr_schedule == "cosine_with_warmup":
        lr_scheduler = CosineWithWarmupLR(
            optimizer, warmup=args.warmup_updates, tot=args.epochs, lr=args.peak_lr
        )
    else:
        lr_scheduler = PolynomialDecayLR(
            optimizer,
            warmup=args.warmup_updates,
            tot=args.epochs,
            lr=args.peak_lr,
            end_lr=_DEFAULT_END_LR,
            power=1.0,
        )
    return optimizer, lr_scheduler


def _break_tie_symmetrically(rows, *, epoch: int, seed: int, site: str):
    """Deterministically break ties across SP ranks without candidate-list order bias."""
    if len(rows) <= 1:
        return rows[0]
    key = int(seed) * 1_000_003 + int(epoch) * 97 + _TIE_SALT.get(site, 0)
    return rows[random.Random(key).randrange(len(rows))]


def _sp_mean_training_loss(loss, sp_group, sp_world_size: int) -> float:
    """Recover global mean training NLL across SP ranks for logging and EMA tracking."""
    if sp_world_size == 1:
        return loss.item()
    mean_loss = loss.detach().to(dtype=torch.float64, copy=True)
    dist.all_reduce(mean_loss, op=dist.ReduceOp.SUM, group=sp_group)
    return mean_loss.item() / sp_world_size


def _compute_probe_gain(base_loss: float, cand_loss: float, fixed_scale: Optional[float]) -> float:
    """Fixed-scale probe gain: (L_base - L_cand) / max(loss_ema, 1e-6)."""
    scale = float(fixed_scale) if (fixed_scale is not None and float(fixed_scale) > 0.0) else 1.0
    return (float(base_loss) - float(cand_loss)) / max(scale, 1e-6)


def _maybe_update_edge_budget(
    args,
    adaptive_edge_budget_cfg,
    controller,
    epoch: int,
    model,
    x_local,
    local_y,
    probe_idx_global,
    local_probe_idx,
    edge_index_global,
    num_nodes,
    device,
    rw_device,
    sp_group,
    sp_src_rank,
    sp_rank,
    local_nodes,
    sp_world_size,
    loss_ema: Optional[float] = None,
):
    """Run readiness-gated CRN validation probing and advance the adaptive budget controller."""
    if (not controller.enabled) or controller.frozen:
        if controller.frozen and hasattr(args, "_cached_disjoint_rw_csr"):
            args._cached_disjoint_rw_csr = None
        return

    # Readiness gate: defer probing until training loss escapes the class-prior entropy plateau
    # and stabilizes, bounded by [t_min, t_max].
    if loss_ema is not None and math.isfinite(float(loss_ema)):
        prev_min = getattr(controller, "_rg_min_loss_ema", None)
        if prev_min is None or float(loss_ema) < prev_min:
            controller._rg_min_loss_ema = float(loss_ema)
    if not getattr(controller, "_rg_opened", False):
        t_min = max(int(getattr(args, "warmup_updates", 10)) + 10, 20)
        total_ep = max(1, int(getattr(args, "epochs", 2000)))
        t_max = max(max(80, int(round(0.05 * total_ep))), t_min)
        h_prior = float(getattr(args, "_train_prior_entropy", 0.0) or 0.0)
        min_seen = getattr(controller, "_rg_min_loss_ema", None)
        g1 = (
            loss_ema is not None
            and math.isfinite(float(loss_ema))
            and h_prior > 0.0
            and float(loss_ema) <= _READINESS_GATE_ALPHA * h_prior
        )
        g2 = (
            loss_ema is not None
            and min_seen is not None
            and float(loss_ema) <= 1.20 * float(min_seen)
        )
        force_open = epoch >= t_max
        ready = (epoch >= t_min and g1 and g2) or force_open
        if not ready:
            if args.rank == 0 and (epoch == t_min or epoch % 10 == 0):
                ratio = (float(loss_ema) / h_prior) if (loss_ema is not None and h_prior > 0) else float("nan")
                print(
                    f"  ↳ BudgetCtrl readiness-gate WAIT epoch={epoch} "
                    f"(t_min={t_min}, t_max={t_max}, "
                    f"loss_ema={float(loss_ema) if loss_ema is not None else float('nan'):.4f}, "
                    f"H_prior={h_prior:.4f}, ratio={ratio:.3f} > {_READINESS_GATE_ALPHA:.2f})"
                )
            return
        controller._rg_opened = True
        if args.rank == 0:
            reason = "t_max_fallback" if (force_open and not (epoch >= t_min and g1 and g2)) else "entropy_escaped"
            ratio = (float(loss_ema) / h_prior) if (loss_ema is not None and h_prior > 0) else float("nan")
            print(
                f"  ↳ BudgetCtrl readiness-gate OPEN epoch={epoch} reason={reason} "
                f"(loss_ema={float(loss_ema) if loss_ema is not None else float('nan'):.4f}, "
                f"H_prior={h_prior:.4f}, ratio={ratio:.3f}, alpha={_READINESS_GATE_ALPHA:.2f}, "
                f"min_gain={controller.min_gain:g})"
            )

    if local_probe_idx is None or probe_idx_global is None or probe_idx_global.numel() == 0:
        controller.frozen = True
        _release_probe_caches_on_freeze(controller, args)
        return

    if getattr(controller, "_over_budget", False):
        new_state = controller.force_shrink()
        if args.rank == 0:
            ns = new_state or controller.current_state()
            print(
                f"  ↳ BudgetCtrl shrink epoch={epoch} (peak over GPU limit) "
                f"new_budget=({ns['real_edges_per_query']},{ns['rw_edges_per_query']})"
            )
        return

    # Disjoint seed family for out-of-sample probing (train=seed+ep, eval=seed+1e6, probe=seed+2e6+ep).
    probe_seed = int(getattr(args, "seed", 0)) + 2_000_000 + int(epoch)
    base_state = controller.current_state()
    n_layers = max(1, int(getattr(args, "n_layers", 1)))
    edge_dst_filter = None

    probe_edge_pools = None
    if sp_rank == sp_src_rank:
        probe_edge_pools = _build_probe_edge_pools(
            args,
            edge_index_global,
            num_nodes,
            "cpu",
            probe_idx_global,
            edge_seed=probe_seed,
            adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
            walk_length_override=base_state.get("walk_length"),
            expand_n_layers=n_layers,
        )
        if probe_edge_pools is not None:
            edge_dst_filter = probe_edge_pools.get("real_dst_filter")

    def _probe_edges(budget_state):
        return _build_probe_attention_edges(
            args,
            edge_index_global,
            num_nodes,
            device,
            "cpu",
            sp_group,
            sp_src_rank,
            sp_rank,
            local_nodes,
            probe_idx_global,
            edge_seed=probe_seed,
            edge_budget_state=budget_state,
            adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
            edge_pools=probe_edge_pools,
            walk_length_override=budget_state.get("walk_length"),
            edge_dst_filter=edge_dst_filter,
        )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_edges = _probe_edges(base_state)
    if base_edges is None:
        raise torch.cuda.OutOfMemoryError("Cannot allocate baseline probe edges on every SP rank")
    base_loss, base_acc = _probe_loss_sp(
        args, model, x_local, local_y, local_probe_idx, base_edges, device, sp_group, sp_world_size
    )
    base_count = _edge_count(base_edges)
    del base_edges

    # Eval-mode stability guard: skip probe decision on anomalous eval-loss spikes.
    if math.isfinite(float(base_loss)):
        h_prior_ev = float(getattr(args, "_train_prior_entropy", 0.0) or 0.0)
        min_ev = getattr(controller, "_rg_min_base_loss", None)
        ev_spike = (min_ev is not None and float(base_loss) > 1.25 * float(min_ev)) or (
            h_prior_ev > 0.0 and float(base_loss) > 1.05 * h_prior_ev
        )
        if min_ev is None or float(base_loss) < min_ev:
            controller._rg_min_base_loss = float(base_loss)
        if ev_spike:
            if args.rank == 0:
                print(
                    f"  ↳ BudgetCtrl readiness-gate EVAL-SPIKE skip epoch={epoch} "
                    f"(base_loss={base_loss:.4f}, "
                    f"min_base={min_ev if min_ev is not None else float('nan'):.4f}, "
                    f"H_prior={h_prior_ev:.4f})"
                )
            return

    best_kind = None
    best_gain = float("-inf")
    best_state = None
    best_loss = base_loss
    best_count = 0
    probe_rows = [
        {
            "kind": "current",
            "state": base_state,
            "loss": base_loss,
            "acc": base_acc,
            "gain": 0.0,
            "edges": base_count,
        }
    ]

    for kind, cand_state in controller.candidate_states().items():
        try:
            cand_edges = _probe_edges(cand_state)
        except torch.cuda.OutOfMemoryError:
            if sp_world_size > 1:
                raise
            cand_edges = None
        if cand_edges is None:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if args.rank == 0:
                print(f"[probe] skipping {kind}: edge allocation OOM")
            continue
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            cand_loss, cand_acc = _probe_loss_sp(
                args, model, x_local, local_y, local_probe_idx, cand_edges, device, sp_group, sp_world_size
            )
        except torch.cuda.OutOfMemoryError:
            if sp_world_size > 1:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            del cand_edges
            if args.rank == 0:
                print(f"[probe] candidate {kind!r} OOM during forward; skipping.")
            continue
        cand_count = _edge_count(cand_edges)
        del cand_edges

        gain = _compute_probe_gain(base_loss, cand_loss, fixed_scale=loss_ema)
        probe_rows.append(
            {
                "kind": kind,
                "state": cand_state,
                "loss": cand_loss,
                "acc": cand_acc,
                "gain": gain,
                "edges": cand_count,
            }
        )
        if gain > best_gain:
            best_kind, best_gain, best_state, best_loss, best_count = (
                kind, gain, cand_state, cand_loss, cand_count
            )

    tie_seed = int(getattr(args, "seed", 0))
    cand_rows = [r for r in probe_rows if r["kind"] != "current"]
    if cand_rows:
        top_gain = max(r["gain"] for r in cand_rows)
        tied_rows = [r for r in cand_rows if r["gain"] == top_gain]
        if len(tied_rows) > 1:
            pick = _break_tie_symmetrically(tied_rows, epoch=epoch, seed=tie_seed, site="gain")
            best_kind, best_gain, best_state, best_loss, best_count = (
                pick["kind"], pick["gain"], pick["state"], pick["loss"], pick["edges"]
            )

    def _budget_pair(state):
        return int(state.get("real_edges_per_query", 0)), int(state.get("rw_edges_per_query", 0))

    winner_by_loss = min(probe_rows, key=lambda row: row["loss"])
    budget_at_ceiling = (controller.real_budget + controller.rw_budget) >= controller.max_total
    commit_ok = best_gain > controller.min_gain

    if args.rank == 0:
        cur_real, cur_rw = _budget_pair(base_state)
        loss_real, loss_rw = _budget_pair(winner_by_loss["state"])
        print(
            f"  ↳ BudgetCtrl probe epoch={epoch} current=({cur_real},{cur_rw}) "
            f"winner_by_loss={winner_by_loss['kind']}({loss_real},{loss_rw})"
        )
        for row in probe_rows:
            rb, wb = _budget_pair(row["state"])
            gain_text = "base" if row["kind"] == "current" else f"{row['gain']:.8e}"
            print(
                f"     - {row['kind']:<13} budget=({rb},{wb}) "
                f"loss={row['loss']:.6f} acc={row['acc']:.6f} "
                f"gain={gain_text} probe_edges={row['edges']}"
            )

    if not budget_at_ceiling:
        base_total = sum(_budget_pair(base_state))
        growth_rows = [
            r for r in probe_rows if r["kind"] != "current" and sum(_budget_pair(r["state"])) > base_total
        ]
        if growth_rows:
            growth_win = max(growth_rows, key=lambda row: row["gain"])
            if growth_win["gain"] > controller.min_gain:
                growth_mode = "signal"
                controller.last_signal_kind = growth_win["kind"]
            else:
                persisted = (
                    next((r for r in growth_rows if r["kind"] == controller.last_signal_kind), None)
                    if controller.last_signal_kind is not None
                    else None
                )
                if persisted is not None:
                    growth_win = persisted
                    growth_mode = "no-signal:persist"
                else:
                    def _imbalance(row):
                        rb, wb = _budget_pair(row["state"])
                        return abs(rb - wb)

                    bal_top = min(_imbalance(r) for r in growth_rows)
                    bal_tied = [r for r in growth_rows if _imbalance(r) == bal_top]
                    growth_win = _break_tie_symmetrically(
                        bal_tied, epoch=epoch, seed=tie_seed, site="balance"
                    )
                    growth_mode = "no-signal:balance" if len(bal_tied) == 1 else "no-signal:balance-tie"
            controller.update(growth_win["kind"], growth_win["gain"], growth_win["state"])
            if args.rank == 0:
                cur_budget = controller.current_state()
                pending_tag = (
                    f" [confirm {controller._pending_wins}/{controller.required_confirm_rounds()}]"
                    if controller._pending_wins > 0
                    else ""
                )
                fb_tag = (
                    " [phase1-fallback]"
                    if getattr(controller, "_last_commit_mode", None) == "phase1_fallback"
                    else ""
                )
                frz_tag = f" [frozen:{controller.freeze_reason}]" if controller.frozen else ""
                print(
                    f"  ↳ BudgetCtrl grow-below-ceiling epoch={epoch}: "
                    f"move={growth_win['kind']}{pending_tag}{fb_tag}{frz_tag} [{growth_mode}] "
                    f"rel_gain={growth_win['gain']:.8e} "
                    f"new_budget=({cur_budget['real_edges_per_query']},{cur_budget['rw_edges_per_query']}) "
                    f"probe_loss={growth_win['loss']:.4f} probe_edges={growth_win['edges']}"
                )
            if controller.frozen:
                _release_probe_caches_on_freeze(controller, args)
            return

        controller.frozen = True
        controller.freeze_reason = "infeasible"
        if args.rank == 0:
            cur_budget = controller.current_state()
            print(
                f"  ↳ BudgetCtrl grow-below-ceiling epoch={epoch}: "
                f"no feasible growth candidates below B={controller.max_total}; "
                f"freezing at ({cur_budget['real_edges_per_query']},{cur_budget['rw_edges_per_query']}) "
                "[frozen:infeasible]."
            )
        _release_probe_caches_on_freeze(controller, args)
        return

    controller.update(best_kind if commit_ok else None, best_gain, best_state if commit_ok else None)
    if args.rank == 0:
        actual_move = best_kind if commit_ok else "STAY"
        cur_budget = controller.current_state()
        pending_tag = (
            f" [confirm {controller._pending_wins}/{controller.required_confirm_rounds()}]"
            if controller._pending_wins > 0
            else ""
        )
        frz_tag = f" [frozen:{controller.freeze_reason}]" if controller.frozen else ""
        print(
            f"  ↳ BudgetCtrl update epoch={epoch} move={actual_move}{pending_tag}{frz_tag} "
            f"rel_gain={best_gain:.8e} "
            f"new_budget=({cur_budget['real_edges_per_query']},{cur_budget['rw_edges_per_query']}) "
            f"probe_loss={best_loss:.4f} probe_edges={best_count}"
        )

    if controller.frozen:
        _release_probe_caches_on_freeze(controller, args)


@contextlib.contextmanager
def _fixed_torch_cpu_seed(seed: int):
    torch_state = torch.random.get_rng_state()
    torch.default_generator.manual_seed(seed)
    try:
        yield
    finally:
        torch.random.set_rng_state(torch_state)


def _build_merged_edges(
    args,
    edge_index_global,
    num_nodes,
    final_device,
    rw_device,
    nodes_per_rank,
    edge_seed=None,
    edge_budget_state=None,
    adaptive_edge_budget_cfg=None,
    walk_length_override=None,
):
    return _build_disjoint_attention_edges_core(
        args=args,
        edge_index_global=edge_index_global,
        num_nodes=num_nodes,
        final_device=final_device,
        rw_device=rw_device,
        nodes_per_rank=nodes_per_rank,
        edge_seed=edge_seed,
        edge_budget_state=edge_budget_state,
        adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
        walk_length_override=walk_length_override,
        query_ids=None,
        rw_csr_override=None,
        log_stats=True,
        add_exphormer_self_loops=False,
    )


def _resolve_walk_length(args, edge_budget_state=None, walk_length_override=None) -> int:
    if walk_length_override is not None:
        return max(1, int(walk_length_override))
    if edge_budget_state is not None and "walk_length" in edge_budget_state:
        return max(1, int(edge_budget_state["walk_length"]))
    return max(1, int(getattr(args, "walk_length", 4)))


def _make_merged_edge_cache_key(
    args,
    edge_index_global: torch.Tensor,
    num_nodes: int,
    rw_build_device,
    resolved_policy: str,
    nodes_per_rank: int,
    edge_seed: int,
    edge_budget_state,
    adaptive_edge_budget_cfg,
    walk_length_override,
) -> tuple:
    real_budget = _get_real_edge_budget(args, edge_budget_state, adaptive_edge_budget_cfg)
    rw_budget = _get_rw_edge_budget(args, edge_budget_state, adaptive_edge_budget_cfg)
    walk_length = _resolve_walk_length(args, edge_budget_state, walk_length_override)
    edge_mode = str(getattr(args, "rw_edge_mode", "random_walk"))
    fanout_tuple = tuple(_parse_fanout(getattr(args, "fanout", "10,5")))
    return (
        int(edge_seed),
        int(real_budget),
        int(rw_budget),
        int(walk_length),
        int(getattr(args, "walks_per_node", 3)),
        edge_mode,
        fanout_tuple,
        str(rw_build_device),
        str(resolved_policy),
        int(nodes_per_rank),
        int(num_nodes),
        id(edge_index_global),
        int(getattr(args, "num_heads", 1)),
        str(getattr(args, "model", "")),
        int(getattr(args, "num_global_node", 0)),
        bool(_disjoint_fixed_self_loop_enabled(args)),
    )


def _store_merged_edge_cache(key: tuple, merged: torch.Tensor) -> None:
    cpu_tensor = merged if merged.device.type == "cpu" else merged.detach().cpu()
    if len(_MERGED_EDGE_CACHE) >= 2:
        _MERGED_EDGE_CACHE.pop(next(iter(_MERGED_EDGE_CACHE)))
    _MERGED_EDGE_CACHE[key] = cpu_tensor


def clear_merged_edge_cache() -> None:
    _MERGED_EDGE_CACHE.clear()


def _glibc_malloc_trim() -> None:
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _release_probe_caches_on_freeze(controller, args=None) -> None:
    """Release probe-only caches upon budget freeze and return arenas to the OS."""
    if args is not None and hasattr(args, "_cached_disjoint_rw_csr"):
        args._cached_disjoint_rw_csr = None
    clear_random_walk_graph_cache()
    clear_merged_edge_cache()
    gc.collect()
    _glibc_malloc_trim()


def _build_and_broadcast_edges(
    args,
    edge_index_global,
    num_nodes,
    device,
    rw_device,
    sp_group,
    sp_src_rank,
    sp_rank,
    nodes_per_rank,
    edge_seed=None,
    edge_budget_state=None,
    adaptive_edge_budget_cfg=None,
    walk_length_override=None,
    edge_policy=None,
    force_broadcast=None,
):
    """Build attention edges rank-locally when deterministic, or broadcast from sp_src_rank."""
    resolved_policy = _resolve_edge_policy(args, edge_index_global=edge_index_global, edge_policy=edge_policy)
    final_build_device, rw_build_device = _edge_policy_build_devices(resolved_policy, device, rw_device)
    resolved_force_broadcast = _edge_policy_force_broadcast(args, resolved_policy, force_broadcast)

    # DGL CPU neighbor sampling is not bit-identical across SP ranks; force source-rank broadcast.
    if _is_dgl_neighbor_mode(args) and force_broadcast is not False:
        resolved_force_broadcast = True

    if edge_seed is not None and not resolved_force_broadcast:
        cache_key = _make_merged_edge_cache_key(
            args, edge_index_global, num_nodes, rw_build_device, resolved_policy,
            nodes_per_rank, edge_seed, edge_budget_state, adaptive_edge_budget_cfg,
            walk_length_override,
        )
        if cache_key in _MERGED_EDGE_CACHE:
            profile_call("edge_build_local", lambda: None, device=device, payload_bytes=0)
            profile_call("edge_broadcast", lambda: None, device=device, payload_bytes=0)
            cached = _MERGED_EDGE_CACHE[cache_key]
            target = torch.device(final_build_device)
            if cached.device == target:
                return cached
            return cached.to(device=target, dtype=torch.long, non_blocking=(cached.device.type == "cpu"))

        seed_ctx = (
            fixed_random_seed_cpu(edge_seed)
            if torch.device(rw_build_device).type == "cpu"
            else fixed_random_seed(edge_seed)
        )
        with seed_ctx:
            merged = profile_call(
                "edge_build_local",
                lambda: _build_merged_edges(
                    args,
                    edge_index_global,
                    num_nodes,
                    final_build_device,
                    rw_build_device,
                    nodes_per_rank,
                    edge_seed=edge_seed,
                    edge_budget_state=edge_budget_state,
                    adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
                    walk_length_override=walk_length_override,
                ),
                device=device,
            )
        _store_merged_edge_cache(cache_key, merged)
        profile_call("edge_broadcast", lambda: None, device=device, payload_bytes=0)
        return merged

    if sp_rank == sp_src_rank:
        bcast_cache_key = (
            _make_merged_edge_cache_key(
                args, edge_index_global, num_nodes, rw_build_device, resolved_policy,
                nodes_per_rank, edge_seed, edge_budget_state, adaptive_edge_budget_cfg,
                walk_length_override,
            )
            if edge_seed is not None
            else None
        )
        if bcast_cache_key is not None and bcast_cache_key in _MERGED_EDGE_CACHE:
            profile_call("edge_build_local", lambda: None, device=device, payload_bytes=0)
            merged = _MERGED_EDGE_CACHE[bcast_cache_key].to(device=device, dtype=torch.long, non_blocking=True)
        else:
            merged = profile_call(
                "edge_build_local",
                lambda: _build_merged_edges(
                    args,
                    edge_index_global,
                    num_nodes,
                    final_build_device,
                    rw_build_device,
                    nodes_per_rank,
                    edge_seed=edge_seed,
                    edge_budget_state=edge_budget_state,
                    adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
                    walk_length_override=walk_length_override,
                ),
                device=device,
            )
            if merged.device != torch.device(device):
                merged = merged.to(
                    device=device,
                    dtype=torch.long,
                    non_blocking=(merged.device.type == "cpu"),
                )
            if bcast_cache_key is not None:
                _store_merged_edge_cache(bcast_cache_key, merged)

    bcast_dev = torch.device(device)
    if dist.is_initialized():
        try:
            is_nccl = dist.get_backend(sp_group) == "nccl"
        except Exception:
            is_nccl = torch.cuda.is_available()
        if is_nccl and torch.cuda.is_available():
            bcast_dev = torch.device(f"cuda:{torch.cuda.current_device()}")

    if sp_rank == sp_src_rank:
        size_t = torch.tensor([merged.shape[0], merged.shape[1]], device=bcast_dev, dtype=torch.long)
    else:
        size_t = torch.empty(2, device=bcast_dev, dtype=torch.long)
        merged = None

    if dist.is_initialized():
        def _broadcast():
            nonlocal merged
            dist.broadcast(size_t, sp_src_rank, group=sp_group)
            if sp_rank != sp_src_rank:
                merged = torch.empty(
                    (int(size_t[0].item()), int(size_t[1].item())),
                    device=bcast_dev,
                    dtype=torch.long,
                )
            elif merged.device != bcast_dev:
                merged = merged.to(bcast_dev, dtype=torch.long)
            merged = merged.contiguous()
            dist.broadcast(merged, sp_src_rank, group=sp_group)

        payload_bytes = int(merged.numel() * merged.element_size()) if merged is not None else 0
        profile_call("edge_broadcast", _broadcast, device=device, payload_bytes=payload_bytes)

    if merged is not None and merged.device != torch.device(device):
        merged = merged.to(
            device=device, dtype=torch.long, non_blocking=(torch.device(device).type == "cpu")
        )
    return merged


def _build_attention_edges(
    args,
    edge_index_global,
    num_nodes,
    device,
    rw_device,
    sp_group,
    sp_src_rank,
    sp_rank,
    nodes_per_rank,
    edge_seed=None,
    edge_budget_state=None,
    adaptive_edge_budget_cfg=None,
    walk_length_override=None,
    edge_policy=None,
    force_broadcast=None,
):
    return _build_and_broadcast_edges(
        args,
        edge_index_global,
        num_nodes,
        device,
        rw_device,
        sp_group,
        sp_src_rank,
        sp_rank,
        nodes_per_rank,
        edge_seed=edge_seed,
        edge_budget_state=edge_budget_state,
        adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
        walk_length_override=walk_length_override,
        edge_policy=edge_policy,
        force_broadcast=force_broadcast,
    )


def _eval_sp(
    args,
    model,
    x_local,
    y,
    split_idx,
    edge_index_global,
    num_nodes,
    device,
    rw_device,
    sp_group,
    sp_src_rank,
    sp_rank,
    sp_world_size,
    rank_start,
    rank_end,
    local_nodes,
    cached_edge_index=None,
    edge_budget_state=None,
    adaptive_edge_budget_cfg=None,
    edge_seed=None,
):
    """Evaluate full-graph distributed node predictions on train/valid/test splits."""
    use_rocauc = str(getattr(args, "dataset", "")).lower() == "genius"

    if cached_edge_index is None:
        eval_seed = int(edge_seed) if edge_seed is not None else int(getattr(args, "seed", 0))
        eval_cache_key = (
            eval_seed,
            int(_get_real_edge_budget(args, edge_budget_state, adaptive_edge_budget_cfg)),
            int(_get_rw_edge_budget(args, edge_budget_state, adaptive_edge_budget_cfg)),
            int(_resolve_walk_length(args, edge_budget_state, None)),
            int(getattr(args, "walks_per_node", 3)),
            str(getattr(args, "rw_edge_mode", "random_walk")),
            tuple(_parse_fanout(getattr(args, "fanout", "10,5"))),
            int(num_nodes),
            int(local_nodes),
            id(edge_index_global),
            int(getattr(args, "num_heads", 1)),
            str(getattr(args, "model", "")),
            int(getattr(args, "num_global_node", 0)),
            bool(_disjoint_fixed_self_loop_enabled(args)),
        )
        if _EVAL_EDGE_CACHE["key"] == eval_cache_key:
            edge_index_eval = _EVAL_EDGE_CACHE["edges"].to(device)
        else:
            with fixed_random_seed(eval_seed):
                edge_index_eval = _build_attention_edges(
                    args,
                    edge_index_global,
                    num_nodes,
                    device,
                    rw_device,
                    sp_group,
                    sp_src_rank,
                    sp_rank,
                    local_nodes,
                    edge_seed=eval_seed,
                    edge_budget_state=edge_budget_state,
                    adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
                )
            if (
                args.model == "exphormer"
                and isinstance(edge_index_eval, torch.Tensor)
                and edge_index_eval.size(0) == 3
            ):
                self_nn = torch.arange(num_nodes, dtype=torch.long, device=edge_index_eval.device)
                self_loops = torch.stack([self_nn, self_nn], dim=0)
                self_types = torch.zeros(num_nodes, dtype=torch.long, device=edge_index_eval.device)
                edge_index_eval = torch.cat(
                    [
                        torch.cat([edge_index_eval[:2], self_loops], dim=1),
                        torch.cat([edge_index_eval[2], self_types]).unsqueeze(0),
                    ],
                    dim=0,
                )
            _EVAL_EDGE_CACHE["key"] = eval_cache_key
            _EVAL_EDGE_CACHE["edges"] = edge_index_eval.detach().cpu()
    else:
        edge_index_eval = cached_edge_index

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out_local = model(x_local, None, edge_index_eval)
            if use_rocauc:
                score_local = out_local.softmax(dim=1)[:, 1].float().contiguous()
            else:
                score_local = out_local.argmax(dim=1)
    finally:
        if was_training:
            model.train()

    if sp_world_size > 1:
        local_len = torch.tensor([score_local.size(0)], dtype=torch.long, device=device)
        len_list = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(sp_world_size)]
        dist.all_gather(len_list, local_len, group=sp_group)
        pred_lens = [int(t.item()) for t in len_list]
        max_pred_len = max(pred_lens) if pred_lens else 0

        if score_local.size(0) < max_pred_len:
            padded = torch.zeros(max_pred_len, dtype=score_local.dtype, device=device)
            padded[: score_local.size(0)] = score_local
            score_local = padded

        gather_list = [
            torch.zeros(max_pred_len, dtype=score_local.dtype, device=device)
            for _ in range(sp_world_size)
        ]
        dist.all_gather(gather_list, score_local, group=sp_group)
        score_global = torch.cat(
            [gather_list[i][: pred_lens[i]] for i in range(sp_world_size)], dim=0
        )[:num_nodes].cpu()
    else:
        score_global = score_local.cpu()

    result = None
    if args.rank == 0:
        if y is None or split_idx is None:
            raise RuntimeError("Rank 0 requires full labels and split_idx for evaluation.")
        valid_n = min(int(score_global.size(0)), int(num_nodes))
        score_global = score_global[:valid_n]
        y_cpu = y[:valid_n].cpu().view(-1)
        metrics = {}
        if use_rocauc:
            from sklearn.metrics import roc_auc_score
            for split_name, idx in split_idx.items():
                idx_valid = idx[idx < valid_n]
                metrics[split_name] = float(
                    roc_auc_score(y_cpu[idx_valid].numpy(), score_global[idx_valid].numpy())
                )
        else:
            for split_name, idx in split_idx.items():
                idx_valid = idx[idx < valid_n]
                correct = (score_global[idx_valid].long() == y_cpu[idx_valid]).sum().item()
                metrics[split_name] = float(correct) / max(1, len(idx_valid))
        result = metrics

    del score_local, score_global, out_local, x_local
    if cached_edge_index is None:
        del edge_index_eval
    _cuda_empty_cache(args)
    return result
