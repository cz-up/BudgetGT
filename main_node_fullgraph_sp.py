"""Full-graph node-level Graph Transformer training with 2D sequence parallelism."""

import argparse
import copy
import gc
import hashlib
import os
import shlex
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# Enable expandable CUDA segments before the first allocation so multi_tier
# allocated budgets are not thwarted by reserved-block fragmentation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    from torch.utils.checkpoint import CheckpointError as _CheckpointError
except ImportError:
    class _CheckpointError(Exception):
        pass

from gt_sp.comm_profiler import (
    enable_comm_profiler,
    get_comm_profile_summary,
    reset_comm_profiler,
)
from gt_sp.initialize import (
    get_sequence_parallel_group,
    get_sequence_parallel_rank,
    get_sequence_parallel_src_rank,
    get_sequence_parallel_world_size,
    initialize_distributed,
    sequence_parallel_is_initialized,
    set_global_token_indices,
    set_last_batch_global_token_indices,
)
from gt_sp.layer import set_sp_all_to_all_impl
from gt_sp.reducer import build_gradient_reducer, sync_params_and_buffers
from gt_sp.sp_gnn import build_sp_gnn_adj
from gt_sp.utils import (
    clear_random_walk_graph_cache,
    resolve_edge_build_device,
    restore_rw_device_state,
    rw_realedge_gpu_infeasible_any,
    set_force_rw_on_gpu,
    set_rw_gpu_csr_requires_plan,
    snapshot_rw_device_state,
)
from utils.fullgraph_sp_runtime import (
    _aggregate_comm_profile,
    _apply_multi_tier_active_plan,
    _apply_multi_tier_gpu_memory_limit,
    _edge_seed_for_epoch,
    _format_comm_profile,
    _format_edge_cardinality,
    _pad_to_sequence_parallel_world,
    _pre_profile_gpu_cleanup,
    _print_cpu_rss,
    _print_peak_gpu_memory,
    _print_rank0_training_summary,
    _print_training_header,
    _profile_multi_tier_edge_policy,
    _should_force_ckpt_sync_timers,
    _should_sync_step_timers,
    _time_step_block,
)
from utils.fullgraph_sp_support import (
    EDGE_POLICY_CPU_BROADCAST,
    EDGE_POLICY_CPU_BROADCAST_PREFETCH,
    EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH,
    EDGE_POLICY_GPU_EPHEMERAL,
    EDGE_POLICY_GPU_PERSIST,
    _AdaptiveEdgeBudgetController,
    _adaptive_edge_budget_enabled,
    _build_attention_edges,
    _build_model,
    _build_optimizer_bundle,
    _cuda_empty_cache,
    _eval_sp,
    _fixed_edge_budget_state_from_args,
    _get_process_peak_rss_mib,
    _get_process_rss_mib,
    _load_data,
    _maybe_update_edge_budget,
    _measure_edge_h2d_time,
    _random_block_sampling_enabled,
    _release_probe_caches_on_freeze,
    _resolve_adaptive_edge_budget_config,
    _resolve_device,
    _resolve_real_edge_sampling_device,
    _select_probe_nodes,
    _set_seed,
    _sp_mean_training_loss,
    _try_cache_edge_index_on_gpu,
    _use_real_edges,
    _use_rw_edges,
)
from utils.parser_node_level import (
    add_node_common_args,
    add_node_fullgraph_sp_args,
    normalize_main_node_fullgraph_sp_args,
)
from utils.peak_mem_tracker import begin_steady_state_window, note_epoch_completed
from utils.uniform_neighbor_sampler import clear_gpu_unique_csr_cache


def _parse_force_multi_tier_plan(spec: str, n_layers: int):
    """Parse --force_multi_tier_plan into (edge_policy, layer_modes).

    Supports '<edge_policy>:<tier_spec>' where tier_spec is one of:
    'recompute', 'keep_mha=N', 'retain=N', or 'tiers=R,K,N'.
    """
    valid_policies = {
        EDGE_POLICY_GPU_PERSIST,
        EDGE_POLICY_GPU_EPHEMERAL,
        EDGE_POLICY_CPU_BROADCAST_PREFETCH,
        EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH,
    }
    parts = spec.strip().split(":", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid --force_multi_tier_plan {spec!r}: expected '<edge_policy>:<tier_spec>'")
    edge_policy, tier_spec = parts[0].strip(), parts[1].strip()
    if edge_policy not in valid_policies:
        raise ValueError(f"Unknown edge_policy {edge_policy!r} in --force_multi_tier_plan")

    if tier_spec == "recompute":
        modes = ["recompute"] * n_layers
    elif tier_spec.startswith("keep_mha="):
        k = int(tier_spec.split("=", 1)[1])
        if not (0 <= k <= n_layers):
            raise ValueError(f"keep_mha={k} out of range [0, {n_layers}]")
        modes = ["recompute"] * (n_layers - k) + ["keep_mha"] * k
    elif tier_spec.startswith("retain="):
        k = int(tier_spec.split("=", 1)[1])
        if not (0 <= k <= n_layers):
            raise ValueError(f"retain={k} out of range [0, {n_layers}]")
        modes = ["recompute"] * (n_layers - k) + ["retain"] * k
    elif tier_spec.startswith("tiers="):
        rkn = [int(x.strip()) for x in tier_spec.split("=", 1)[1].split(",")]
        if len(rkn) != 3 or any(v < 0 for v in rkn) or sum(rkn) != n_layers:
            raise ValueError(f"tiers={tier_spec} must specify R,K,N summing to {n_layers}")
        modes = ["recompute"] * rkn[0] + ["keep_mha"] * rkn[1] + ["retain"] * rkn[2]
    else:
        raise ValueError(f"Unknown tier_spec {tier_spec!r} in --force_multi_tier_plan")

    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[force_multi_tier_plan] Overriding planner: edge_policy={edge_policy}  tiers={modes}")
    return edge_policy, modes


def _print_launch_command() -> None:
    """Print sanitized CLI invocation and relevant runtime environment variables."""
    script_name = os.path.basename(sys.argv[0]) if sys.argv else "main_node_fullgraph_sp.py"
    print(f"[cmd] {shlex.join(['python', script_name] + sys.argv[1:])}")
    env = {
        k: os.environ.get(k)
        for k in ("WORLD_SIZE", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")
    }
    print("[env] " + " ".join(f"{k}={v}" for k, v in env.items() if v is not None))


def main():
    parser = argparse.ArgumentParser(
        description="Full-Graph Node-Level Training with Sequence Parallelism."
    )
    add_node_common_args(
        parser,
        defaults={
            "peak_lr": 1e-3,
            "warmup_updates": 10,
            "sequence_parallel_size": 1,
            "num_global_node": 1,
        },
    )
    add_node_fullgraph_sp_args(parser)
    args = normalize_main_node_fullgraph_sp_args(parser.parse_args())
    fixed_edge_budget_state = _fixed_edge_budget_state_from_args(args)
    if _adaptive_edge_budget_enabled(args) and fixed_edge_budget_state is not None:
        raise ValueError(
            "--fixed_real_edges_per_query/--fixed_rw_edges_per_query cannot be combined with --adaptive_edge_budget."
        )

    initialize_distributed(args)

    sp_initialized = sequence_parallel_is_initialized()
    sp_world_size = get_sequence_parallel_world_size() if sp_initialized else 1
    sp_rank = get_sequence_parallel_rank() if sp_initialized else 0
    sp_src_rank = get_sequence_parallel_src_rank() if sp_initialized else 0
    sp_group = get_sequence_parallel_group() if sp_initialized else None

    device = _resolve_device()
    rw_device = resolve_edge_build_device(args, device)
    _set_seed(args.seed)
    _apply_multi_tier_gpu_memory_limit(args, device)
    profile_sp_comm = bool(getattr(args, "profile_sp_comm", False))
    precise_step_timing = _should_sync_step_timers(profile_sp_comm, device)
    enable_comm_profiler(profile_sp_comm)
    set_sp_all_to_all_impl(args.sp_a2a_impl)

    if args.rank == 0:
        _print_launch_command()
        if args.save_model:
            os.makedirs(args.model_dir, exist_ok=True)

    feature, y, edge_index_global, num_nodes, split_idx = _load_data(args)
    valid_idx = split_idx.get("valid")
    valid_size = int(valid_idx.numel()) if valid_idx is not None else 0
    adaptive_edge_budget_cfg = _resolve_adaptive_edge_budget_config(args, valid_size)

    feature, y, pad_num_nodes = _pad_to_sequence_parallel_world(
        feature, y, num_nodes, sp_world_size
    )

    nodes_per_rank = pad_num_nodes // sp_world_size
    rank_start = sp_rank * nodes_per_rank
    rank_end = rank_start + nodes_per_rank
    local_num_nodes = nodes_per_rank

    if args.model == "graphormer" and args.num_global_node > 0:
        sub_real_seq_len = nodes_per_rank + args.num_global_node
        global_token_indices = list(range(0, sp_world_size * sub_real_seq_len, sub_real_seq_len))
        set_global_token_indices(global_token_indices)
    else:
        set_global_token_indices([])
    set_last_batch_global_token_indices(None)

    train_idx_global = split_idx["train"]
    total_train_nodes = int(train_idx_global.numel())

    # Exact empirical training class-prior entropy H_prior for the readiness gate.
    y_tr_prior = y[train_idx_global].long().view(-1)
    y_tr_prior = y_tr_prior[y_tr_prior >= 0]
    if y_tr_prior.numel() > 0:
        tr_counts = torch.bincount(y_tr_prior).to(torch.float64)
        tr_probs = tr_counts[tr_counts > 0] / float(y_tr_prior.numel())
        args._train_prior_entropy = float((-(tr_probs * torch.log(tr_probs))).sum().item())
    else:
        args._train_prior_entropy = 0.0
    if _adaptive_edge_budget_enabled(args) and args.rank == 0:
        print(
            f"[BudgetCtrl] readiness_gate=ON  H_prior={args._train_prior_entropy:.4f}  "
            f"alpha=0.85  target_loss<={0.85 * args._train_prior_entropy:.4f}"
        )

    local_train_mask = (train_idx_global >= rank_start) & (train_idx_global < min(rank_end, num_nodes))
    local_train_idx = (train_idx_global[local_train_mask] - rank_start).to(device=device, dtype=torch.long)
    local_y = y[rank_start:rank_end].to(device)

    edge_budget_controller = _AdaptiveEdgeBudgetController(adaptive_edge_budget_cfg)
    fixed_split_hold_epochs = 0
    fixed_split_hold_state = None
    if fixed_edge_budget_state is not None:
        fixed_split_hold_epochs = min(int(getattr(args, "warmup_updates", 10)), int(args.epochs) - 1)
        max_tot_hold = int(getattr(args, "max_total_edges_per_query", 0) or 0)
        if fixed_split_hold_epochs > 0 and (max_tot_hold <= 0 or max_tot_hold >= 4):
            fixed_split_hold_state = dict(fixed_edge_budget_state)
            fixed_split_hold_state["real_edges_per_query"] = 2
            fixed_split_hold_state["rw_edges_per_query"] = 2
        if fixed_split_hold_state is not None:
            edge_budget_controller.set_state(fixed_split_hold_state)
            if args.rank == 0:
                print(
                    f"[fixed-hold] Epochs 1..{fixed_split_hold_epochs} train on hold budget "
                    f"(2,2); switching to ({fixed_edge_budget_state['real_edges_per_query']},"
                    f"{fixed_edge_budget_state['rw_edges_per_query']}) at epoch {fixed_split_hold_epochs + 1}."
                )
        else:
            fixed_split_hold_epochs = 0
            edge_budget_controller.set_state(fixed_edge_budget_state)
        edge_budget_controller.frozen = True
        _release_probe_caches_on_freeze(edge_budget_controller, args)

    total_adjustment_time = 0.0
    probe_idx_global = None
    local_probe_idx = None
    if edge_budget_controller.enabled:
        probe_idx_global = _select_probe_nodes(
            split_idx, adaptive_edge_budget_cfg.probe_size, getattr(args, "seed", 0)
        )
        if probe_idx_global is not None:
            local_probe_mask = (probe_idx_global >= rank_start) & (
                probe_idx_global < min(rank_end, num_nodes)
            )
            local_probe_idx = (probe_idx_global[local_probe_mask] - rank_start).to(
                device=device, dtype=torch.long
            )

    model = _build_model(args, feature, y, device)
    if sp_world_size > 1 and str(device).startswith("cuda"):
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model, process_group=sp_group)
        if args.rank == 0:
            n_sync_bn = sum(1 for m in model.modules() if isinstance(m, torch.nn.SyncBatchNorm))
            if n_sync_bn > 0:
                print(f"[sync-bn] Converted {n_sync_bn} BatchNorm layers to SyncBatchNorm over sp_group.")

    args._runtime_edge_policy = EDGE_POLICY_GPU_EPHEMERAL
    args._runtime_force_edge_broadcast = False
    args._runtime_edge_policy_locked = False
    sync_params_and_buffers(model)

    local_gnn_type = str(getattr(args, "local_gnn_type", "none") or "none").lower()
    if local_gnn_type != "none":
        if not hasattr(model, "set_gnn_adj"):
            raise ValueError(
                f"--local_gnn_type {local_gnn_type!r} is only supported for 'graphgps' and 'exphormer'."
            )
        gnn_adj_csr, gnn_adj_t_csr = build_sp_gnn_adj(
            edge_index_global, pad_num_nodes, gnn_type=local_gnn_type, device=device
        )
        model.set_gnn_adj(gnn_adj_csr, gnn_adj_t_csr)
        if args.rank == 0:
            print(
                f"[local-gnn] Enabled {local_gnn_type} branch with CSR SpMM "
                f"(N={pad_num_nodes}, nnz={gnn_adj_csr._nnz()})."
            )

    grad_reducer = build_gradient_reducer(model, process_group=sp_group, world_size=sp_world_size)

    x_local = feature[rank_start:rank_end].float().to(device)
    y_eval = y if args.rank == 0 else None
    split_idx_eval = split_idx if args.rank == 0 else None
    del feature
    if args.rank != 0:
        del y
        del split_idx

    random_blocks_dynamic = _random_block_sampling_enabled(args, adaptive_edge_budget_cfg) and (
        (
            _use_real_edges(args, adaptive_edge_budget_cfg)
            and max(adaptive_edge_budget_cfg.max_total_edges_per_query, edge_budget_controller.real_budget) > 0
        )
        or (
            (str(getattr(args, "rw_edge_mode", "random_walk")) == "dgl_neighbor" or int(getattr(args, "walks_per_node", 0)) > 0)
            and max(adaptive_edge_budget_cfg.max_total_edges_per_query, edge_budget_controller.rw_budget) > 0
        )
    )
    dynamic_edges = _use_rw_edges(args, adaptive_edge_budget_cfg=adaptive_edge_budget_cfg) or random_blocks_dynamic
    real_edge_sampling_device = _resolve_real_edge_sampling_device(device, rw_device)
    cpu_real_edge_sampling = real_edge_sampling_device.type == "cpu" and device.startswith("cuda")

    def _set_runtime_edge_policy_for_phase(*, budget_phase_active: bool) -> None:
        if bool(getattr(args, "_runtime_edge_policy_locked", False)):
            return
        if budget_phase_active or cpu_real_edge_sampling:
            args._runtime_edge_policy = EDGE_POLICY_CPU_BROADCAST
            args._runtime_force_edge_broadcast = True
            return
        args._runtime_edge_policy = EDGE_POLICY_GPU_EPHEMERAL
        args._runtime_force_edge_broadcast = False

    _set_runtime_edge_policy_for_phase(budget_phase_active=_adaptive_edge_budget_enabled(args))

    is_multi_tier = getattr(args, "activation_checkpoint_mode", None) == "multi_tier"
    set_rw_gpu_csr_requires_plan(is_multi_tier)
    if is_multi_tier and getattr(model, "_comm_ckpt", None) is None:
        raise RuntimeError(
            "--activation_checkpoint_mode multi_tier requested, but model has no _MultiTierResourceManager."
        )
    edge_index_gpu_cached = False

    _cuda_empty_cache(args)
    if is_multi_tier:
        t_h2d = _measure_edge_h2d_time(edge_index_global, device)
        edge_bytes_for_cache = edge_index_global.numel() * edge_index_global.element_size()
        mt_ckpt_pre = getattr(model, "_comm_ckpt", None)
        if mt_ckpt_pre is not None:
            mt_ckpt_pre.set_edge_info(edge_bytes_for_cache, t_h2d)
        if args.rank == 0:
            print(
                f"[edge-cache] multi_tier mode: t_h2d={t_h2d * 1000:.1f} ms, "
                f"edge={edge_bytes_for_cache / (1024 ** 2):.1f} MiB. "
                "Edge-policy decision deferred to planner calibration."
            )
    elif cpu_real_edge_sampling:
        if args.rank == 0:
            print("[edge-cache] Disabled: edge_build_device=cpu keeps topology on CPU.")
    else:
        ei_gpu, ei_cached_local = _try_cache_edge_index_on_gpu(edge_index_global, device, rank=args.rank)
        if sp_world_size > 1 and dist.is_initialized():
            can_cache_t = torch.tensor([int(ei_cached_local)], device=device, dtype=torch.long)
            dist.all_reduce(can_cache_t, op=dist.ReduceOp.MIN, group=sp_group)
            if int(can_cache_t.item()) == 0 and ei_cached_local:
                del ei_gpu
                ei_gpu = None
                ei_cached_local = False
        edge_index_gpu_cached = ei_cached_local
        if edge_index_gpu_cached:
            edge_index_global = ei_gpu
            clear_random_walk_graph_cache()
            if args.rank == 0:
                ei_mib = edge_index_global.numel() * edge_index_global.element_size() / (1024 ** 2)
                free_mib = torch.cuda.mem_get_info(device)[0] / (1024 ** 2)
                print(
                    f"[edge-cache] edge_index_global cached on GPU "
                    f"({ei_mib:.1f} MiB; GPU free after: {free_mib:.1f} MiB)."
                )
        else:
            if ei_gpu is not None:
                del ei_gpu
            if not getattr(args, "_runtime_force_edge_broadcast", False):
                args._runtime_force_edge_broadcast = True
                if args.rank == 0:
                    print(
                        "[edge-cache] edge_index_global not cached on GPU; "
                        "enabling runtime edge broadcast fallback."
                    )

    _print_training_header(
        args=args,
        sp_world_size=sp_world_size,
        sp_rank=sp_rank,
        nodes_per_rank=nodes_per_rank,
        rank_start=rank_start,
        rank_end=rank_end,
        edge_index_global=edge_index_global,
        rw_device=rw_device,
        real_edge_sampling_device=real_edge_sampling_device,
        edge_index_gpu_cached=edge_index_gpu_cached,
        model=model,
        adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
        edge_budget_controller=edge_budget_controller,
        fixed_edge_budget_state=fixed_edge_budget_state,
    )
    if args.rank == 0:
        print(f"Model params: {sum(param.numel() for param in model.parameters()):,}")

    optimizer, lr_scheduler = _build_optimizer_bundle(args, model)

    best_train_at_best_val = 0.0
    best_val = float("-inf")
    best_test_at_best_val = 0.0
    best_epoch = -1
    loss_ema = None
    epoch_wall_time_sum = 0.0
    epoch_wall_time_count = 0
    data_prep_time_sum = 0.0
    eval_time_sum = 0.0
    eval_time_count = 0
    eval_warmup_done = False
    edge_broadcast_ms_sum = 0.0
    edge_broadcast_bytes_sum = 0
    edge_broadcast_epoch_count = 0

    multi_tier_edge_profiled = not is_multi_tier
    multi_tier_decision_done = not is_multi_tier
    mt_adapt_fwd_sum = 0.0
    mt_adapt_bwd_sum = 0.0
    mt_adapt_wait_sum = 0.0
    mt_adapt_skip_next = True
    mt_adapt_count = 0
    mt_adapt_warmup = 3
    mt_adapt_interval = 5
    mt_adapt_keep_confirm = 2
    mt_adapt_keep_streak = 0
    mt_adapt_check_disabled = False
    budget_frozen_notified = not (
        is_multi_tier and (_adaptive_edge_budget_enabled(args) or fixed_split_hold_state is not None)
    )

    use_epoch_seed = dynamic_edges
    eval_edge_seed = int(getattr(args, "seed", 0)) + 1_000_000 if use_epoch_seed else None
    if eval_edge_seed is not None and args.rank == 0:
        print(f"[edge-seed] eval uses independent fixed edge seed={eval_edge_seed}.")

    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    prefetch_future = None

    def _prefetch_cache_compatible() -> bool:
        if edge_index_global.device.type != "cpu":
            return False
        edge_policy = str(getattr(args, "_runtime_edge_policy", EDGE_POLICY_GPU_EPHEMERAL))
        if edge_policy in (EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH, EDGE_POLICY_CPU_BROADCAST_PREFETCH):
            return True
        return torch.device(rw_device).type == "cpu"

    def _prefetch_topology_plan_stable() -> bool:
        return (not is_multi_tier) or multi_tier_decision_done

    def _next_epoch_budget_known_at_epoch_start(epoch_idx: int) -> bool:
        return (not edge_budget_controller.enabled) or edge_budget_controller.frozen or epoch_idx <= 0

    def _submit_prefetch(next_epoch: int, budget_state) -> bool:
        nonlocal prefetch_future
        if prefetch_future is not None or next_epoch > args.epochs:
            return False
        # DGL neighbor sampling is not thread-safe alongside main-thread CUDA execution.
        if str(getattr(args, "rw_edge_mode", "random_walk")) == "dgl_neighbor":
            return False
        if (
            not use_epoch_seed
            or profile_sp_comm
            or not _prefetch_cache_compatible()
            or not _prefetch_topology_plan_stable()
        ):
            return False

        edge_policy_snap = str(getattr(args, "_runtime_edge_policy", EDGE_POLICY_GPU_EPHEMERAL))
        force_broadcast_snap = bool(getattr(args, "_runtime_force_edge_broadcast", False))
        is_cpu_broadcast_prefetch = edge_policy_snap == EDGE_POLICY_CPU_BROADCAST_PREFETCH
        if force_broadcast_snap and not is_cpu_broadcast_prefetch:
            return False
        if is_cpu_broadcast_prefetch and sp_rank != sp_src_rank:
            return False

        next_seed = _edge_seed_for_epoch(next_epoch, args=args, use_epoch_seed=use_epoch_seed)
        if next_seed is None:
            return False

        edge_index_cpu = edge_index_global
        budget_snap = copy.copy(budget_state)

        def _prefetch_fn(
            _seed=next_seed,
            _ei=edge_index_cpu,
            _budget=budget_snap,
            _edge_policy=edge_policy_snap,
            _force_broadcast=(False if is_cpu_broadcast_prefetch else force_broadcast_snap),
        ):
            _build_attention_edges(
                args,
                _ei,
                num_nodes,
                "cpu",
                "cpu",
                sp_group,
                sp_src_rank,
                sp_rank,
                local_num_nodes,
                edge_seed=_seed,
                edge_budget_state=_budget,
                adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
                edge_policy=_edge_policy,
                force_broadcast=_force_broadcast,
            )

        prefetch_future = prefetch_pool.submit(_prefetch_fn)
        return True

    consecutive_oom_drops = 0
    max_consecutive_oom_drops = 5

    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()
        prefetch_wait_time = 0.0

        if fixed_split_hold_state is not None and epoch == fixed_split_hold_epochs + 1:
            edge_budget_controller.set_state(fixed_edge_budget_state)
            if args.rank == 0:
                print(
                    f"[fixed-hold] Switching to target split "
                    f"({fixed_edge_budget_state['real_edges_per_query']},"
                    f"{fixed_edge_budget_state['rw_edges_per_query']}) at epoch {epoch}."
                )

        if profile_sp_comm:
            reset_comm_profiler()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _set_runtime_edge_policy_for_phase(
            budget_phase_active=_adaptive_edge_budget_enabled(args) and not budget_frozen_notified
        )
        epoch_edge_seed = _edge_seed_for_epoch(epoch, args=args, use_epoch_seed=use_epoch_seed)
        epoch_budget_state = dict(edge_budget_controller.current_state())
        sync_step_timing = precise_step_timing or _should_force_ckpt_sync_timers(model)

        if not sync_step_timing and is_multi_tier and multi_tier_decision_done and not mt_adapt_check_disabled:
            mt_sync_mgr = getattr(model, "_comm_ckpt", None)
            if (
                mt_sync_mgr is not None
                and mt_sync_mgr.is_active()
                and mt_sync_mgr.edge_policy in (
                    EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH,
                    EDGE_POLICY_CPU_BROADCAST_PREFETCH,
                )
            ):
                sync_step_timing = "event"

        # Profile candidate edge policies once the budget stabilizes.
        if is_multi_tier and dynamic_edges and not multi_tier_edge_profiled and budget_frozen_notified:
            force_plan_str = str(getattr(args, "force_multi_tier_plan", "") or "")
            mt_prof_mgr = getattr(model, "_comm_ckpt", None)
            if force_plan_str and mt_prof_mgr is not None:
                _parse_force_multi_tier_plan(force_plan_str, mt_prof_mgr.n_layers)
                if args.rank == 0:
                    print(
                        f"[multi_tier] --force_multi_tier_plan={force_plan_str!r} set; "
                        "skipping edge-policy profiling."
                    )
                for p in (
                    EDGE_POLICY_GPU_EPHEMERAL,
                    EDGE_POLICY_GPU_PERSIST,
                    EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH,
                    EDGE_POLICY_CPU_BROADCAST_PREFETCH,
                ):
                    mt_prof_mgr.set_edge_policy_profile(
                        p, prep_time_s=0.0, gpu_peak_bytes=0, cpu_delta_bytes=0, live_edge_bytes=0, enabled=False
                    )
                multi_tier_edge_profiled = True
                if profile_sp_comm:
                    reset_comm_profiler()
                mt_prof_mgr = None

            if mt_prof_mgr is not None:
                candidate_policies = []
                if device.startswith("cuda"):
                    candidate_policies.extend([EDGE_POLICY_GPU_EPHEMERAL, EDGE_POLICY_GPU_PERSIST])
                if device.startswith("cuda") and edge_index_global.device.type == "cpu":
                    candidate_policies.extend(
                        [EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH, EDGE_POLICY_CPU_BROADCAST_PREFETCH]
                    )
                if args.rank == 0:
                    print(
                        f"[multi_tier] Profiling edge policies at epoch {epoch} "
                        f"(budget={edge_budget_controller.current_state()})"
                    )
                gpu_policies = (EDGE_POLICY_GPU_EPHEMERAL, EDGE_POLICY_GPU_PERSIST)
                cpu_contamination_threshold_mib = 6000.0
                bcast_metrics = None

                for policy in (
                    EDGE_POLICY_GPU_EPHEMERAL,
                    EDGE_POLICY_GPU_PERSIST,
                    EDGE_POLICY_CPU_BROADCAST_PREFETCH,
                    EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH,
                ):
                    if policy not in candidate_policies:
                        mt_prof_mgr.set_edge_policy_profile(
                            policy, prep_time_s=0.0, gpu_peak_bytes=0, cpu_delta_bytes=0, live_edge_bytes=0, enabled=False
                        )
                        continue
                    if policy == EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH and bcast_metrics is not None:
                        host_hash = (
                            int.from_bytes(hashlib.md5(socket.gethostname().encode()).digest()[:8], "little")
                            & 0x7FFFFFFFFFFFFFFF
                        )
                        single_node = True
                        if sp_world_size > 1 and dist.is_initialized():
                            h_min = torch.tensor([host_hash], device=device, dtype=torch.long)
                            h_max = h_min.clone()
                            dist.all_reduce(h_min, op=dist.ReduceOp.MIN, group=sp_group)
                            dist.all_reduce(h_max, op=dist.ReduceOp.MAX, group=sp_group)
                            single_node = int(h_min.item()) == int(h_max.item())
                        t_build_solo = float(bcast_metrics.get("overlap_time_s", 0.0))
                        t_bcast_total = float(bcast_metrics.get("prep_time_s", 0.0))
                        cores = os.cpu_count() or 1
                        omp = int(os.environ.get("OMP_NUM_THREADS", cores))
                        local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", max(1, sp_world_size)))
                        contention_lb = max(1.0, (omp * local_ranks) / cores)
                        rank_local_lb = t_build_solo * contention_lb
                        skip_rank_local = int(single_node and rank_local_lb >= t_bcast_total)
                        if sp_world_size > 1 and dist.is_initialized():
                            skip_t = torch.tensor([skip_rank_local], device=device, dtype=torch.long)
                            dist.all_reduce(skip_t, op=dist.ReduceOp.MIN, group=sp_group)
                            skip_rank_local = int(skip_t.item())
                        if skip_rank_local:
                            mt_prof_mgr.set_edge_policy_profile(
                                policy, prep_time_s=0.0, gpu_peak_bytes=0, cpu_delta_bytes=0, live_edge_bytes=0, enabled=False
                            )
                            if args.rank == 0:
                                print(
                                    f"[multi_tier] edge_policy={policy} skipped: dominated "
                                    f"(est_lb={rank_local_lb:.1f}s >= broadcast {t_bcast_total:.1f}s)."
                                )
                            continue

                    if policy in gpu_policies and device.startswith("cuda"):
                        _pre_profile_gpu_cleanup(device, args=args)

                    profile_kwargs = dict(
                        args=args,
                        policy=policy,
                        edge_index_global=edge_index_global,
                        num_nodes=num_nodes,
                        device=device,
                        rw_device=rw_device,
                        sp_group=sp_group,
                        sp_src_rank=sp_src_rank,
                        sp_rank=sp_rank,
                        local_num_nodes=local_num_nodes,
                        edge_seed=epoch_edge_seed,
                        edge_budget_state=edge_budget_controller.current_state(),
                        adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
                        precise_step_timing=sync_step_timing,
                        sp_initialized=sp_world_size > 1 and dist.is_initialized(),
                    )
                    metrics = _profile_multi_tier_edge_policy(**profile_kwargs)
                    if (
                        metrics is not None
                        and policy in gpu_policies
                        and device.startswith("cuda")
                        and metrics["cpu_delta_bytes"] / (1024 ** 2) > cpu_contamination_threshold_mib
                    ):
                        _pre_profile_gpu_cleanup(device, args=args)
                        metrics_retry = _profile_multi_tier_edge_policy(**profile_kwargs)
                        if metrics_retry is not None:
                            metrics = metrics_retry
                    if metrics is None:
                        mt_prof_mgr.set_edge_policy_profile(
                            policy, prep_time_s=0.0, gpu_peak_bytes=0, cpu_delta_bytes=0, live_edge_bytes=0, enabled=False
                        )
                        if args.rank == 0:
                            print(f"[multi_tier] edge_policy={policy} infeasible during probe; skipping.")
                        continue

                    rw_gpu_profile = None
                    if policy in gpu_policies and device.startswith("cuda"):
                        rw_state = snapshot_rw_device_state()
                        m_rwgpu = None
                        try:
                            set_force_rw_on_gpu(True)
                            _pre_profile_gpu_cleanup(device, args=args)
                            m_rwgpu = _profile_multi_tier_edge_policy(**profile_kwargs)
                        finally:
                            rw_fell_back = restore_rw_device_state(rw_state)
                            clear_random_walk_graph_cache(device_type="cuda")
                            clear_gpu_unique_csr_cache()
                            _pre_profile_gpu_cleanup(device, args=args)
                        rw_bad = int(m_rwgpu is None or rw_fell_back)
                        if sp_world_size > 1 and dist.is_initialized():
                            rw_bad_t = torch.tensor([rw_bad], device=device, dtype=torch.long)
                            dist.all_reduce(rw_bad_t, op=dist.ReduceOp.MAX, group=sp_group)
                            rw_bad = int(rw_bad_t.item())
                        if not rw_bad:
                            rw_gpu_profile = {
                                "serial_time_s": m_rwgpu.get("serial_time_s", m_rwgpu["prep_time_s"]),
                                "gpu_peak_bytes": m_rwgpu["gpu_peak_bytes"],
                                "cpu_delta_bytes": m_rwgpu["cpu_delta_bytes"],
                                "resident_bytes": (int(num_nodes) + 1) * 8 + (
                                    int(edge_index_global.size(1)) * 8
                                    if policy == EDGE_POLICY_GPU_EPHEMERAL
                                    else 0
                                ),
                            }

                    mt_prof_mgr.set_edge_policy_profile(
                        policy,
                        prep_time_s=metrics["prep_time_s"],
                        serial_time_s=metrics.get("serial_time_s"),
                        overlap_time_s=metrics.get("overlap_time_s", 0.0),
                        gpu_peak_bytes=metrics["gpu_peak_bytes"],
                        cpu_delta_bytes=metrics["cpu_delta_bytes"],
                        live_edge_bytes=metrics["live_edge_bytes"],
                        rw_gpu_profile=rw_gpu_profile,
                        enabled=True,
                    )
                    if policy == EDGE_POLICY_CPU_BROADCAST_PREFETCH:
                        bcast_metrics = metrics
                    if args.rank == 0:
                        print(
                            f"[multi_tier] edge_policy={policy}: "
                            f"prep={metrics['prep_time_s'] * 1000:.1f} ms "
                            f"serial={metrics.get('serial_time_s', metrics['prep_time_s']) * 1000:.1f} ms "
                            f"overlap={metrics.get('overlap_time_s', 0.0) * 1000:.1f} ms "
                            f"gpu_peak={metrics['gpu_peak_bytes'] / (1024 ** 2):.1f} MiB "
                            f"cpu_delta={metrics['cpu_delta_bytes'] / (1024 ** 2):.1f} MiB "
                            f"live_edge={metrics['live_edge_bytes'] / (1024 ** 2):.1f} MiB"
                        )
                multi_tier_edge_profiled = True

                rw_gpu_local = int(rw_realedge_gpu_infeasible_any())
                if sp_world_size > 1 and dist.is_initialized():
                    rw_gpu_t = torch.tensor([rw_gpu_local], device=device, dtype=torch.long)
                    dist.all_reduce(rw_gpu_t, op=dist.ReduceOp.MAX, group=sp_group)
                    rw_gpu_local = int(rw_gpu_t.item())
                if rw_gpu_local:
                    if args.rank == 0:
                        print("[multi_tier] GPU real-edge sampling infeasible; disabling GPU edge policies.")
                    for gpu_p in (EDGE_POLICY_GPU_EPHEMERAL, EDGE_POLICY_GPU_PERSIST):
                        mt_prof_mgr.set_edge_policy_profile(
                            gpu_p, prep_time_s=0.0, gpu_peak_bytes=0, cpu_delta_bytes=0, live_edge_bytes=0, enabled=False
                        )

                if device.startswith("cuda"):
                    gc.collect()
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                if profile_sp_comm:
                    reset_comm_profiler()

        # Apply synced ACTIVE plan at epoch start before building edges.
        if is_multi_tier and not multi_tier_decision_done:
            mt_ckpt = getattr(model, "_comm_ckpt", None)
            if mt_ckpt is not None and mt_ckpt.is_active():
                multi_tier_decision_done = True
                force_plan = str(getattr(args, "force_multi_tier_plan", "") or "")
                if force_plan:
                    forced_policy, forced_modes = _parse_force_multi_tier_plan(force_plan, mt_ckpt.n_layers)
                    mt_ckpt.override_active_plan(edge_policy=forced_policy, modes=forced_modes, rw_on_gpu=False)
                edge_index_global, edge_index_gpu_cached = _apply_multi_tier_active_plan(
                    model, args, edge_index_global, edge_index_gpu_cached,
                    device=device, sp_group=sp_group, sp_world_size=sp_world_size,
                )
                begin_steady_state_window(
                    device, epoch=epoch, reason="active_init", is_plan_switch=False, clear_cache=True
                )

        if is_multi_tier:
            mt_fb = getattr(model, "_comm_ckpt", None)
            if mt_fb is not None and mt_fb.is_active():
                local_infeasible = int(
                    mt_fb.edge_policy in (EDGE_POLICY_GPU_EPHEMERAL, EDGE_POLICY_GPU_PERSIST)
                    and rw_realedge_gpu_infeasible_any()
                )
                if sp_world_size > 1 and dist.is_initialized():
                    fb_t = torch.tensor([local_infeasible], device=device, dtype=torch.long)
                    dist.all_reduce(fb_t, op=dist.ReduceOp.MAX, group=sp_group)
                    local_infeasible = int(fb_t.item())
                if local_infeasible and mt_fb.report_runtime_edge_gpu_infeasible(device):
                    if prefetch_future is not None:
                        try:
                            prefetch_future.result()
                        except Exception:
                            pass
                        prefetch_future = None
                    edge_index_global, edge_index_gpu_cached = _apply_multi_tier_active_plan(
                        model, args, edge_index_global, edge_index_gpu_cached,
                        device=device, sp_group=sp_group, sp_world_size=sp_world_size,
                    )
                    begin_steady_state_window(
                        device, epoch=epoch, reason="runtime_gpu_fallback", is_plan_switch=True, clear_cache=True
                    )

        if (not is_multi_tier) and epoch == (int(getattr(args, "warmup_updates", 0)) + 2):
            begin_steady_state_window(
                device, epoch=epoch, reason="fixed_policy_steady", is_plan_switch=False, clear_cache=True
            )

        def _build_edges_for_epoch():
            return _build_attention_edges(
                args,
                edge_index_global,
                num_nodes,
                device,
                rw_device,
                sp_group,
                sp_src_rank,
                sp_rank,
                local_num_nodes,
                edge_seed=epoch_edge_seed,
                edge_budget_state=edge_budget_controller.current_state(),
                adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
            )

        if prefetch_future is not None:
            t_wait = time.perf_counter()
            try:
                prefetch_future.result()
            except Exception as exc:
                if args.rank == 0:
                    print(f"[edge-prefetch] background build failed; rebuilding foreground: {exc}")
            prefetch_wait_time = time.perf_counter() - t_wait
            prefetch_future = None

        in_steady_state = budget_frozen_notified and (not is_multi_tier or multi_tier_decision_done)
        if torch.cuda.is_available() and not in_steady_state:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

        def _sp_any_flag(flag: bool) -> bool:
            if sp_world_size > 1 and dist.is_initialized():
                t = torch.tensor([int(flag)], device=device, dtype=torch.long)
                dist.all_reduce(t, op=dist.ReduceOp.MAX, group=sp_group)
                return bool(t.item())
            return bool(flag)

        build_fail_local = False
        edge_index_rw, rw_time = None, 0.0
        try:
            edge_index_rw, rw_time = _time_step_block(
                _build_edges_for_epoch, device=device, synchronize_cuda=sync_step_timing
            )
        except torch.cuda.OutOfMemoryError:
            build_fail_local = True
        if _sp_any_flag(build_fail_local):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if is_multi_tier:
                mt_b = getattr(model, "_comm_ckpt", None)
                if (
                    mt_b is not None
                    and mt_b.is_active()
                    and mt_b.edge_policy in (EDGE_POLICY_GPU_EPHEMERAL, EDGE_POLICY_GPU_PERSIST)
                    and mt_b.report_runtime_edge_gpu_infeasible(device)
                ):
                    edge_index_global, edge_index_gpu_cached = _apply_multi_tier_active_plan(
                        model, args, edge_index_global, edge_index_gpu_cached,
                        device=device, sp_group=sp_group, sp_world_size=sp_world_size,
                    )
            if args.rank == 0:
                print(f"[edge-build] OOM during epoch {epoch} edge build; rebuilding after cleanup/re-plan.")
            build_fail_local = False
            try:
                edge_index_rw, rw_time = _time_step_block(
                    _build_edges_for_epoch, device=device, synchronize_cuda=sync_step_timing
                )
            except torch.cuda.OutOfMemoryError:
                build_fail_local = True
            if _sp_any_flag(build_fail_local):
                raise RuntimeError(f"Edge build OOM persists after re-plan at epoch {epoch}.")

        if args.model == "exphormer" and edge_index_rw is not None:
            ei = edge_index_rw[:2]
            existing_types = edge_index_rw[2]
            self_nn = torch.arange(num_nodes, dtype=torch.long, device=ei.device)
            self_loops = torch.stack([self_nn, self_nn], dim=0)
            self_types = torch.zeros(num_nodes, dtype=torch.long, device=ei.device)
            edge_index_rw = torch.cat(
                [
                    torch.cat([ei, self_loops], dim=1),
                    torch.cat([existing_types, self_types]).unsqueeze(0),
                ],
                dim=0,
            )

        prefetch_submitted = False
        if _next_epoch_budget_known_at_epoch_start(epoch):
            prefetch_submitted = _submit_prefetch(epoch + 1, budget_state=epoch_budget_state)

        def _forward_step():
            out_local = model(x_local, None, edge_index_rw)
            out_rows = int(out_local.size(0))
            local_y_eff = local_y[:out_rows]
            valid_train_mask = (local_train_idx >= 0) & (local_train_idx < out_rows)
            local_train_idx_eff = local_train_idx[valid_train_mask]
            if local_train_idx_eff.numel() > 0:
                loss = F.nll_loss(
                    out_local.index_select(0, local_train_idx_eff),
                    local_y_eff.index_select(0, local_train_idx_eff).long(),
                    reduction="sum",
                ) * (sp_world_size / max(1, total_train_nodes))
            else:
                loss = out_local[:0].float().sum()
            return out_local, out_rows, local_y_eff, valid_train_mask, local_train_idx_eff, loss

        step_phase = {"bwd_started": False}

        def _run_fwd_bwd_opt():
            step_phase["bwd_started"] = False
            fwd_result, fwd_t = _time_step_block(
                _forward_step, device=device, synchronize_cuda=sync_step_timing
            )
            out_local_, out_rows_, local_y_eff_, valid_train_mask_, local_train_idx_eff_, loss_ = fwd_result

            def _autograd_backward_step():
                grad_reducer.prepare_backward()
                loss_.backward()

            step_phase["bwd_started"] = True
            _, autograd_bwd_t = _time_step_block(
                _autograd_backward_step, device=device, synchronize_cuda=sync_step_timing
            )
            _, grad_sync_t = _time_step_block(
                lambda: grad_reducer.finalize_backward(), device=device, synchronize_cuda=sync_step_timing
            )
            bwd_t = autograd_bwd_t + grad_sync_t

            def _optimizer_step():
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()

            _, opt_t = _time_step_block(_optimizer_step, device=device, synchronize_cuda=sync_step_timing)
            return (
                out_local_, out_rows_, local_y_eff_, valid_train_mask_, local_train_idx_eff_,
                loss_, fwd_t, autograd_bwd_t, grad_sync_t, bwd_t, opt_t,
            )

        def _oom_log(msg: str) -> None:
            print(f"[rank {args.rank}] {msg}", flush=True)

        def _log_local_oom(exc, phase: str) -> None:
            mem = ""
            if torch.cuda.is_available():
                mib = 1024 ** 2
                mem = (
                    f" allocated={torch.cuda.memory_allocated(device) / mib:.0f} MiB"
                    f" reserved={torch.cuda.memory_reserved(device) / mib:.0f} MiB"
                    f" max_allocated={torch.cuda.max_memory_allocated(device) / mib:.0f} MiB"
                )
            first_line = str(exc).strip().splitlines()[0][:300] if str(exc).strip() else type(exc).__name__
            _oom_log(f"[oom] local {type(exc).__name__} at epoch {epoch} during {phase};{mem}; {first_line}")

        def _step_with_oom_recovery():
            oom_exc = None
            max_oom_retries = 3
            oom_retries = 0
            while True:
                local_oom = False
                local_retry_unsafe = False
                step_outputs = None
                try:
                    step_outputs = _run_fwd_bwd_opt()
                except torch.cuda.OutOfMemoryError as exc:
                    local_oom = True
                    oom_exc = exc
                    local_retry_unsafe = step_phase["bwd_started"]
                    _log_local_oom(exc, "backward" if local_retry_unsafe else "forward")
                except _CheckpointError as exc:
                    local_oom = True
                    oom_exc = exc
                    local_retry_unsafe = True
                    _log_local_oom(exc, "checkpoint-recompute")

                if not _sp_any_flag(local_oom):
                    if step_outputs is None:
                        if oom_exc is not None:
                            raise oom_exc
                        raise RuntimeError("OOM vote returned clean with no step output")
                    return step_outputs, False

                optimizer.zero_grad(set_to_none=True)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad = None
                if torch.cuda.is_available():
                    try:
                        torch.cuda.synchronize(device)
                    except Exception:
                        pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if not is_multi_tier:
                    if local_oom and oom_exc is not None:
                        raise oom_exc
                    raise RuntimeError("Peer rank reported CUDA OOM")

                mt_mgr = getattr(model, "_comm_ckpt", None)
                if mt_mgr is None or oom_retries >= max_oom_retries:
                    if mt_mgr is not None and mt_mgr.is_active() and mt_mgr.cache_edge:
                        mt_mgr.report_runtime_edge_gpu_infeasible(device)
                    _oom_log(f"[multi_tier] OOM at epoch {epoch} after {oom_retries} retries; dropping step.")
                    return None, True

                if mt_mgr.is_active():
                    recovered = mt_mgr.apply_oom_fallback(device, sp_group=sp_group, sp_world_size=sp_world_size)
                    recovery_kind = "tier-demote"
                else:
                    recovered = mt_mgr.mark_current_calibration_infeasible(device)
                    recovery_kind = "calibration-skip"

                if not recovered:
                    if mt_mgr.is_active() and mt_mgr.cache_edge:
                        mt_mgr.report_runtime_edge_gpu_infeasible(device)
                    _oom_log(
                        f"[multi_tier] OOM at epoch {epoch} with no remaining fallback "
                        f"(state={mt_mgr.state_name}); dropping step."
                    )
                    return None, True

                if _sp_any_flag(local_retry_unsafe):
                    _oom_log(
                        f"[multi_tier] OOM at epoch {epoch} ({recovery_kind}) after backward started; "
                        "dropping step so adjusted plan applies next epoch."
                    )
                    return None, True

                oom_retries += 1
                _oom_log(
                    f"[multi_tier] OOM at epoch {epoch} ({recovery_kind}); "
                    f"retry {oom_retries}/{max_oom_retries}; new state={mt_mgr.state_name}."
                )

        step_outputs, epoch_skipped_due_to_oom = _step_with_oom_recovery()
        if epoch_skipped_due_to_oom:
            consecutive_oom_drops += 1
            if consecutive_oom_drops >= max_consecutive_oom_drops:
                raise RuntimeError(
                    f"multi_tier: {consecutive_oom_drops} consecutive OOM step drops through epoch {epoch}; "
                    "even all-recompute does not fit."
                )
            if sp_world_size > 1 and dist.is_initialized():
                try:
                    dist.barrier(group=sp_group)
                except Exception:
                    pass
            continue
        consecutive_oom_drops = 0

        (
            out_local, out_rows, local_y_eff, valid_train_mask, local_train_idx_eff,
            loss, fwd_time, autograd_bwd_time, grad_sync_time, bwd_time, opt_time,
        ) = step_outputs

        note_epoch_completed(epoch)
        if hasattr(model, "comm_aware_notify_step_end"):
            model.comm_aware_notify_step_end(device, t_bwd=bwd_time, t_fwd=fwd_time)

        loss_val = _sp_mean_training_loss(loss, sp_group, sp_world_size)
        loss_ema = loss_val if loss_ema is None else 0.9 * loss_ema + 0.1 * loss_val

        del out_local, loss, local_y_eff, valid_train_mask, local_train_idx_eff
        if edge_index_rw is not None:
            del edge_index_rw

        cpu_rss = _get_process_rss_mib()
        cpu_rss_peak = _get_process_peak_rss_mib()
        comm_profile = None
        if profile_sp_comm:
            comm_profile = _aggregate_comm_profile(get_comm_profile_summary(reset=True))
            edge_broadcast = comm_profile.get("edge_broadcast") if comm_profile else None
            if edge_broadcast and edge_broadcast.get("kind", "timing") == "timing":
                edge_broadcast_ms_sum += float(edge_broadcast["total_ms"])
                edge_broadcast_bytes_sum += int(edge_broadcast["total_bytes"])
                edge_broadcast_epoch_count += 1

        t_adjust_start = time.time()
        _maybe_update_edge_budget(
            args,
            adaptive_edge_budget_cfg,
            edge_budget_controller,
            epoch,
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
            local_num_nodes,
            sp_world_size,
            loss_ema=loss_ema,
        )
        adjust_time = time.time() - t_adjust_start
        total_adjustment_time += adjust_time

        if not budget_frozen_notified:
            post_adjust_budget_state = dict(edge_budget_controller.current_state())
            if edge_budget_controller.frozen and epoch > fixed_split_hold_epochs:
                budget_frozen_notified = True
                _set_runtime_edge_policy_for_phase(budget_phase_active=False)
                _release_probe_caches_on_freeze(edge_budget_controller, args)
                ckpt_mgr = getattr(model, "_comm_ckpt", None)
                if ckpt_mgr is not None and hasattr(model, "comm_aware_notify_budget_frozen"):
                    model.comm_aware_notify_budget_frozen(
                        reuse_deferred_baseline=(
                            _adaptive_edge_budget_enabled(args)
                            and epoch_budget_state == post_adjust_budget_state
                        )
                    )
                if args.rank == 0:
                    ckpt_msg = (
                        "Checkpoint calibration will start next epoch."
                        if ckpt_mgr is not None
                        else "No activation-checkpoint calibration is active."
                    )
                    print(
                        f"[edge-cache] Edge budget stable at epoch {epoch} "
                        f"(real={edge_budget_controller.real_budget}, "
                        f"rw={edge_budget_controller.rw_budget}). {ckpt_msg}"
                    )

        if not prefetch_submitted:
            prefetch_submitted = _submit_prefetch(
                epoch + 1, budget_state=edge_budget_controller.current_state()
            )

        if sp_world_size > 1:
            dist.barrier(group=sp_group)

        epoch_wall_time = time.time() - t_epoch
        if sp_world_size > 1 and dist.is_initialized():
            epoch_wall_time_t = torch.tensor([epoch_wall_time], device=device, dtype=torch.float64)
            dist.all_reduce(epoch_wall_time_t, op=dist.ReduceOp.MAX, group=sp_group)
            epoch_wall_time = float(epoch_wall_time_t.item())

        data_prep_time = rw_time + prefetch_wait_time
        if sp_world_size > 1 and dist.is_initialized():
            data_prep_time_t = torch.tensor([data_prep_time], device=device, dtype=torch.float64)
            dist.all_reduce(data_prep_time_t, op=dist.ReduceOp.MAX, group=sp_group)
            data_prep_time = float(data_prep_time_t.item())

        if epoch > 1:
            epoch_wall_time_sum += epoch_wall_time
            epoch_wall_time_count += 1
            data_prep_time_sum += data_prep_time

        # Runtime adaptive-timing feedback for CPU-prefetch policies.
        if is_multi_tier and multi_tier_decision_done and not mt_adapt_check_disabled and mt_adapt_skip_next:
            mt_adapt_skip_next = False
        elif is_multi_tier and multi_tier_decision_done and not mt_adapt_check_disabled:
            mt_adapt_fwd_sum += fwd_time
            mt_adapt_bwd_sum += bwd_time
            mt_adapt_wait_sum += prefetch_wait_time
            mt_adapt_count += 1
            do_adapt_check = mt_adapt_count == mt_adapt_warmup or (
                mt_adapt_count > mt_adapt_warmup
                and (mt_adapt_count - mt_adapt_warmup) % mt_adapt_interval == 0
            )
            if do_adapt_check:
                mt_ckpt_adapt = getattr(model, "_comm_ckpt", None)
                if mt_ckpt_adapt is not None and mt_ckpt_adapt.is_active():
                    synced_wait_sum = mt_adapt_wait_sum
                    synced_model_sum = mt_adapt_fwd_sum + mt_adapt_bwd_sum
                    if sp_world_size > 1 and dist.is_initialized():
                        wt = torch.tensor(
                            [mt_adapt_wait_sum, synced_model_sum], device=device, dtype=torch.float64
                        )
                        dist.all_reduce(wt, op=dist.ReduceOp.MAX, group=sp_group)
                        synced_wait_sum = float(wt[0].item())
                        synced_model_sum = float(wt[1].item())
                    pre_check_policy = mt_ckpt_adapt.edge_policy
                    switched = mt_ckpt_adapt.reconsider_with_actual_timing(
                        actual_t_model_s=synced_model_sum / mt_adapt_count,
                        actual_prefetch_wait_s=synced_wait_sum / mt_adapt_count,
                    )
                    if switched:
                        if prefetch_future is not None:
                            try:
                                prefetch_future.result()
                            except Exception:
                                pass
                            prefetch_future = None
                        edge_index_global, edge_index_gpu_cached = _apply_multi_tier_active_plan(
                            model, args, edge_index_global, edge_index_gpu_cached,
                            device=device, sp_group=sp_group, sp_world_size=sp_world_size,
                        )
                        begin_steady_state_window(
                            device, epoch=epoch + 1, reason="reconsider_switch", is_plan_switch=True, clear_cache=True
                        )
                        mt_adapt_check_disabled = True
                        mt_adapt_keep_streak = 0
                        mt_adapt_fwd_sum = 0.0
                        mt_adapt_bwd_sum = 0.0
                        mt_adapt_wait_sum = 0.0
                        mt_adapt_count = 0
                    elif pre_check_policy in (
                        EDGE_POLICY_CPU_RANK_LOCAL_PREFETCH,
                        EDGE_POLICY_CPU_BROADCAST_PREFETCH,
                    ):
                        mt_adapt_keep_streak += 1
                        if mt_adapt_keep_streak >= mt_adapt_keep_confirm:
                            mt_adapt_check_disabled = True
                            if args.rank == 0:
                                print(
                                    f"[MultiTierManager] adaptive-timing checks disabled: "
                                    f"{mt_adapt_keep_streak} consecutive checks confirm {pre_check_policy}."
                                )

        if args.rank == 0:
            timer_fields = (
                f"rw={rw_time:.2f}s fwd={fwd_time:.2f}s bwd={bwd_time:.2f}s"
                f" opt={opt_time:.2f}s adj={adjust_time:.2f}s"
                f" prefetch_wait={prefetch_wait_time:.2f}s"
            )
            if profile_sp_comm:
                timer_fields += f" (autograd={autograd_bwd_time:.2f}s grad_sync={grad_sync_time:.2f}s)"
            print(
                f"Epoch {epoch:04d} | loss={loss_val:.4f} (ema={loss_ema:.4f}) "
                f"| t={epoch_wall_time:.2f}s ({timer_fields}) "
                f"| cpu_rss={cpu_rss:.1f}/{cpu_rss_peak:.1f} MiB"
            )
            if comm_profile:
                for line in _format_comm_profile(comm_profile, rw_time + fwd_time + bwd_time):
                    print(line)
                for line in _format_edge_cardinality(comm_profile):
                    print(line)

        if epoch % args.eval_every == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            t_eval = time.perf_counter()
            accs = _eval_sp(
                args,
                model,
                x_local,
                y_eval,
                split_idx_eval,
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
                local_num_nodes,
                cached_edge_index=None,
                edge_budget_state=epoch_budget_state,
                adaptive_edge_budget_cfg=adaptive_edge_budget_cfg,
                edge_seed=eval_edge_seed,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            eval_time = time.perf_counter() - t_eval
            if args.rank == 0:
                if not eval_warmup_done:
                    eval_warmup_done = True
                else:
                    eval_time_sum += eval_time
                    eval_time_count += 1

            if args.rank == 0 and accs is not None:
                train_acc = accs.get("train", 0.0)
                val_acc = accs.get("valid", 0.0)
                test_acc = accs.get("test", 0.0)
                use_rocauc = str(getattr(args, "dataset", "")).lower() == "genius"
                fmt = (lambda v: f"{v:.4f}") if use_rocauc else (lambda v: f"{v:.2%}")
                metric_name = "ROC-AUC" if use_rocauc else "Acc"
                print(
                    f"  ↳ Eval ({eval_time:.2f}s) [{metric_name}] | "
                    f"Train={fmt(train_acc)}  Val={fmt(val_acc)}  Test={fmt(test_acc)}"
                )
                if val_acc > best_val:
                    best_train_at_best_val = train_acc
                    best_val = val_acc
                    best_test_at_best_val = test_acc
                    best_epoch = epoch
                    if args.save_model:
                        ckpt_name = f"{args.dataset}_{args.model}_s{args.seed}_fg_sp.pkl"
                        torch.save(model.state_dict(), os.path.join(args.model_dir, ckpt_name))
                print(
                    f"  ↳ Best by Val: epoch={best_epoch}  "
                    f"train={fmt(best_train_at_best_val)}  "
                    f"val={fmt(best_val)}  "
                    f"test={fmt(best_test_at_best_val)}"
                )
            del accs

    prefetch_pool.shutdown(wait=True)

    _print_rank0_training_summary(
        args=args,
        profile_sp_comm=profile_sp_comm,
        edge_broadcast_epoch_count=edge_broadcast_epoch_count,
        edge_broadcast_ms_sum=edge_broadcast_ms_sum,
        edge_broadcast_bytes_sum=edge_broadcast_bytes_sum,
        sp_world_size=sp_world_size,
        best_epoch=best_epoch,
        best_train_at_best_val=best_train_at_best_val,
        best_val=best_val,
        best_test_at_best_val=best_test_at_best_val,
        epoch_wall_time_sum=epoch_wall_time_sum,
        epoch_wall_time_count=epoch_wall_time_count,
        data_prep_time_sum=data_prep_time_sum,
        eval_time_sum=eval_time_sum,
        eval_time_count=eval_time_count,
        num_nodes=num_nodes,
        edge_budget_controller=edge_budget_controller,
        total_adjustment_time=total_adjustment_time,
    )
    _print_peak_gpu_memory(args, device)
    _print_cpu_rss(args, device)

    if dist.is_initialized():
        try:
            dist.barrier()
            dist.destroy_process_group()
        except Exception:
            pass


if __name__ == "__main__":
    main()
