"""Per-phase and steady-state CUDA peak memory tracker."""
from __future__ import annotations

import torch

_WHOLE_RUN_MAX_ALLOC: int = 0
_WHOLE_RUN_MAX_RES: int = 0
_PHASE_RECORDS: list[tuple[str, float, float]] = []
_STEADY_STARTED: bool = False
_STEADY_START_EPOCH: int = 0
_PLAN_SWITCHES: int = 0
_EMPTY_CACHE_ALLOC_BEFORE: float = 0.0
_EMPTY_CACHE_ALLOC_AFTER: float = 0.0
_EMPTY_CACHE_RES_BEFORE: float = 0.0
_EMPTY_CACHE_RES_AFTER: float = 0.0
_FINAL_EPOCH_SEEN: int = 0


def _is_cuda_dev(device) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is None:
        return True
    return str(device).startswith("cuda")


def record_phase_peak(device, phase_name: str) -> tuple[int, int]:
    """Snapshot current CUDA peak stats into the whole-run high-water mark."""
    global _WHOLE_RUN_MAX_ALLOC, _WHOLE_RUN_MAX_RES
    if not _is_cuda_dev(device):
        return 0, 0
    alloc = int(torch.cuda.max_memory_allocated(device))
    res = int(torch.cuda.max_memory_reserved(device))
    if alloc > _WHOLE_RUN_MAX_ALLOC:
        _WHOLE_RUN_MAX_ALLOC = alloc
    if res > _WHOLE_RUN_MAX_RES:
        _WHOLE_RUN_MAX_RES = res
    mib = 1024.0 ** 2
    _PHASE_RECORDS.append((str(phase_name), alloc / mib, res / mib))
    return alloc, res


def snapshot_and_reset_peak_memory(device, phase_name: str) -> None:
    """Save current phase peak to whole-run max, then reset CUDA peak counters."""
    if not _is_cuda_dev(device):
        return
    record_phase_peak(device, phase_name)
    torch.cuda.reset_peak_memory_stats(device)


def begin_steady_state_window(
    device,
    epoch: int,
    reason: str = "active_plan",
    is_plan_switch: bool = False,
    clear_cache: bool = True,
) -> None:
    """Synchronize GPU, snapshot whole-run peak, clear cache consistently, and
    reset peak stats right before steady-state training begins."""
    global _STEADY_STARTED, _STEADY_START_EPOCH, _PLAN_SWITCHES
    global _EMPTY_CACHE_ALLOC_BEFORE, _EMPTY_CACHE_ALLOC_AFTER
    global _EMPTY_CACHE_RES_BEFORE, _EMPTY_CACHE_RES_AFTER
    if not _is_cuda_dev(device):
        return
    torch.cuda.synchronize(device)
    record_phase_peak(device, f"pre_steady_{reason}_ep{epoch}")
    mib = 1024.0 ** 2
    alloc_before = torch.cuda.memory_allocated(device) / mib
    res_before = torch.cuda.memory_reserved(device) / mib
    if clear_cache:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
    alloc_after = torch.cuda.memory_allocated(device) / mib
    res_after = torch.cuda.memory_reserved(device) / mib
    torch.cuda.reset_peak_memory_stats(device)
    if is_plan_switch and _STEADY_STARTED:
        _PLAN_SWITCHES += 1
    _STEADY_STARTED = True
    _STEADY_START_EPOCH = int(epoch)
    _EMPTY_CACHE_ALLOC_BEFORE = alloc_before
    _EMPTY_CACHE_ALLOC_AFTER = alloc_after
    _EMPTY_CACHE_RES_BEFORE = res_before
    _EMPTY_CACHE_RES_AFTER = res_after


def note_epoch_completed(epoch: int) -> None:
    global _FINAL_EPOCH_SEEN
    if int(epoch) > _FINAL_EPOCH_SEEN:
        _FINAL_EPOCH_SEEN = int(epoch)


def get_peak_summary(device) -> dict:
    """Finalize current window peak into whole-run max and return full summary."""
    mib = 1024.0 ** 2
    if not _is_cuda_dev(device):
        return {
            "steady_alloc_mib": 0.0,
            "steady_res_mib": 0.0,
            "whole_alloc_mib": 0.0,
            "whole_res_mib": 0.0,
            "steady_started": _STEADY_STARTED,
            "steady_start_epoch": _STEADY_START_EPOCH,
            "final_epoch": _FINAL_EPOCH_SEEN,
            "plan_switches": _PLAN_SWITCHES,
            "empty_cache_alloc_before": 0.0,
            "empty_cache_alloc_after": 0.0,
            "empty_cache_res_before": 0.0,
            "empty_cache_res_after": 0.0,
            "phases": list(_PHASE_RECORDS),
        }
    cur_alloc, cur_res = record_phase_peak(
        device,
        f"steady_ep{_STEADY_START_EPOCH}..{_FINAL_EPOCH_SEEN}" if _STEADY_STARTED else "final",
    )
    return {
        "steady_alloc_mib": cur_alloc / mib,
        "steady_res_mib": cur_res / mib,
        "whole_alloc_mib": _WHOLE_RUN_MAX_ALLOC / mib,
        "whole_res_mib": _WHOLE_RUN_MAX_RES / mib,
        "steady_started": _STEADY_STARTED,
        "steady_start_epoch": _STEADY_START_EPOCH,
        "final_epoch": _FINAL_EPOCH_SEEN,
        "plan_switches": _PLAN_SWITCHES,
        "empty_cache_alloc_before": _EMPTY_CACHE_ALLOC_BEFORE,
        "empty_cache_alloc_after": _EMPTY_CACHE_ALLOC_AFTER,
        "empty_cache_res_before": _EMPTY_CACHE_RES_BEFORE,
        "empty_cache_res_after": _EMPTY_CACHE_RES_AFTER,
        "phases": list(_PHASE_RECORDS),
    }
