import math
import os

import torch
from datetime import timedelta


# For DeepSpeed's sequence parallel
_SEQUENCE_PARALLEL_GROUP = None
_SEQUENCE_PARALLEL_WORLD_SIZE = None
_SEQUENCE_PARALLEL_RANK = None
_SEQUENCE_LENGTH = None
_SEQUENCE_PARALLEL_TIMEOUT = None
_SP_2D_GROUPS_CACHE = {}

# For sequence parallel rest nodes
_GLOBAL_TOKEN_INDICES = None
_GLOBAL_TOKEN_INDICES_LAST_BATCH = None
_GLOBAL_TOKEN_NUM = None
_REST_SPLIT_SIZES = None
_LAST_BATCH_FLAG = False


def initialize_distributed(args):
    """Initialize torch.distributed and core model parallel."""
    global _SEQUENCE_PARALLEL_GROUP
    global _SEQUENCE_PARALLEL_WORLD_SIZE
    global _SEQUENCE_PARALLEL_RANK
    global _SEQUENCE_LENGTH
    global _GLOBAL_TOKEN_NUM
    device_count = torch.cuda.device_count()
    env_has_dist = ("RANK" in os.environ and "WORLD_SIZE" in os.environ)
    env_world_size = int(os.environ.get("WORLD_SIZE", "1")) if env_has_dist else 1
    # Auto fallback to single-process mode when runtime is effectively single-card/single-process.
    run_single = (not env_has_dist) or (env_world_size <= 1)
    if run_single:
        args.rank = 0
        args.world_size = 1
        args.sequence_parallel_size = 1
        _SEQUENCE_PARALLEL_GROUP = None
        _SEQUENCE_PARALLEL_WORLD_SIZE = None
        _SEQUENCE_PARALLEL_RANK = None
        _SEQUENCE_LENGTH = None
        if device_count > 0:
            local_device = int(getattr(args, "device", 0)) % device_count
            args.local_rank = local_device
            torch.cuda.set_device(local_device)
        else:
            args.local_rank = 0
        _GLOBAL_TOKEN_NUM = args.num_global_node
        return

    assert device_count != 0, 'expected GPU number > 0.'
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            print('torch distributed is already initialized, '
                  'skipping initialization ...', flush=True)
        args.rank = torch.distributed.get_rank()
        args.world_size = torch.distributed.get_world_size()

    else:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        if args.rank == 0:
            print("> initializing torch distributed ...", flush=True)

        if device_count > 0:
            local_rank = int(os.environ.get("LOCAL_RANK", str(args.rank % device_count)))
            args.local_rank = local_rank
            torch.cuda.set_device(local_rank)
        else:
            args.local_rank = 0
    
    _GLOBAL_TOKEN_NUM = args.num_global_node


    # Call the init process
    torch.distributed.init_process_group(
        backend=args.distributed_backend,
        world_size=args.world_size, rank=args.rank,
        timeout=timedelta(minutes=args.distributed_timeout_minutes))

    # Set the sequence-parallel communicators.
    if device_count > 0:
        args.sequence_parallel_size = args.world_size # sp only
        seq_len = int(getattr(args, "seq_len", 1))
        initialize_sequence_parallel(
            seq_len, 1, 1, args.sequence_parallel_size,
            timeout=timedelta(minutes=args.distributed_timeout_minutes),
        )


def initialize_sequence_parallel(
    seq_length: int,
    tensor_model_parallel_size: int = 1,
    pipeline_model_parallel_size: int = 1,
    sequence_parallel_size: int = 1,
    timeout=None,
) -> None:
    # Get world size and rank. Ensure some consistencies.
    assert torch.distributed.is_initialized()
    world_size: int = torch.distributed.get_world_size()
    
    if sequence_parallel_size is None:
        sequence_parallel_size = world_size
    else:
        assert world_size % sequence_parallel_size == 0
    num_sequence_parallel_groups: int = world_size // sequence_parallel_size
    
    rank = torch.distributed.get_rank()
    
    # For sequence parallel
    global _SEQUENCE_PARALLEL_GROUP
    global _SEQUENCE_PARALLEL_WORLD_SIZE
    global _SEQUENCE_PARALLEL_RANK
    global _SEQUENCE_LENGTH
    global _SEQUENCE_LENGTH_PER_RANK
    global _SEQUENCE_PARALLEL_TIMEOUT

    # Build the sequence parallel groups.
    _SEQUENCE_LENGTH = seq_length
    _SEQUENCE_PARALLEL_TIMEOUT = timeout
    _SP_2D_GROUPS_CACHE.clear()
    assert _SEQUENCE_PARALLEL_GROUP is None, \
    'sequence parallel group is already initialized'
    for i in range(num_sequence_parallel_groups):
        ranks = range(i * sequence_parallel_size,
                        (i + 1) * sequence_parallel_size)
        # new_group does not inherit init_process_group's timeout; without it the
        # SP group (which carries every training collective) silently uses
        # torch's 30-minute default instead of --distributed_timeout_minutes.
        group = torch.distributed.new_group(ranks, timeout=timeout)
        if rank in ranks:
            _SEQUENCE_PARALLEL_GROUP = group
            _SEQUENCE_PARALLEL_RANK = ranks.index(rank)
            _SEQUENCE_PARALLEL_WORLD_SIZE = len(ranks)
            _SEQUENCE_LENGTH_PER_RANK = seq_length // _SEQUENCE_PARALLEL_WORLD_SIZE
    
    if torch.distributed.get_rank() == 0:
        print("************ Finish sequence parallel group Initialization. ***********")   
            

def get_sequence_parallel_group():
    """Get the sequence parallel group the caller rank belongs to."""
    assert _SEQUENCE_PARALLEL_GROUP is not None, \
        'sequence parallel group is not initialized'
    return _SEQUENCE_PARALLEL_GROUP


def get_sequence_parallel_world_size():
    """Return world size for the sequence parallel group."""
    if _SEQUENCE_PARALLEL_WORLD_SIZE is not None:
        return _SEQUENCE_PARALLEL_WORLD_SIZE
    return torch.distributed.get_world_size(group=get_sequence_parallel_group())
    
    
def sequence_parallel_is_initialized():
    """Check if sequence and data parallel groups are initialized."""
    # if _SEQUENCE_PARALLEL_GROUP is None or \
    #     _DATA_PARALLEL_GROUP is None:
    if _SEQUENCE_PARALLEL_GROUP is None:
        return False
    return True


def get_sequence_parallel_rank():
    """Return my rank for the sequence parallel group."""
    if _SEQUENCE_PARALLEL_RANK is not None:
        return _SEQUENCE_PARALLEL_RANK
    return torch.distributed.get_rank(group=get_sequence_parallel_group())


def get_sequence_parallel_src_rank():
    """Calculate the global rank corresponding to the first local rank
    in the sequence parallel group."""
    global_rank = torch.distributed.get_rank()
    local_world_size = get_sequence_parallel_world_size()
    return (global_rank // local_world_size) * local_world_size


def get_2d_sp_groups(num_heads: int):
    """Return (head_group, query_group, u, r, head_rank, query_rank) for 2D SP.

    Decomposes SP world size P into P = u * r where u = gcd(num_heads, P)
    partitions attention heads and r = P // u partitions destination queries.
    Rank p in [0, P) has coordinates:
      query_rank = p // u  (owns contiguous dst slice [q * N/r, (q+1) * N/r))
      head_rank  = p %  u  (owns head slice [h * H/u, (h+1) * H/u))

    When num_heads % P == 0, u == P and r == 1, returning the existing SP group
    as head_group and query_group = None with zero new process groups created.
    Must be called collectively by all ranks in the same order when r > 1.
    """
    sp_world = get_sequence_parallel_world_size()
    sp_rank = get_sequence_parallel_rank()
    u = math.gcd(int(num_heads), sp_world)
    r = sp_world // u
    if r == 1:
        return get_sequence_parallel_group(), None, u, 1, sp_rank, 0

    key = (sp_world, u)
    cached = _SP_2D_GROUPS_CACHE.get(key)
    if cached is not None:
        return cached

    world_size = torch.distributed.get_world_size()
    global_rank = torch.distributed.get_rank()
    num_sp_groups = world_size // sp_world
    timeout = _SEQUENCE_PARALLEL_TIMEOUT

    my_head_group = None
    my_query_group = None
    for g in range(num_sp_groups):
        base = g * sp_world
        # Head-parallel subgroups: contiguous blocks of size u (same query_rank)
        for q in range(r):
            h_ranks = [base + q * u + h for h in range(u)]
            if u > 1:
                grp = torch.distributed.new_group(h_ranks, timeout=timeout)
                if global_rank in h_ranks:
                    my_head_group = grp
        # Query-parallel subgroups: strided by u, size r (same head_rank)
        for h in range(u):
            q_ranks = [base + q * u + h for q in range(r)]
            grp = torch.distributed.new_group(q_ranks, timeout=timeout)
            if global_rank in q_ranks:
                my_query_group = grp

    head_rank = sp_rank % u
    query_rank = sp_rank // u
    result = (my_head_group, my_query_group, u, r, head_rank, query_rank)
    _SP_2D_GROUPS_CACHE[key] = result
    if global_rank == 0:
        print(
            f"[sp-2d] Initialized 2D Head x Query-Block SP for num_heads={num_heads}, "
            f"P={sp_world}: u={u} (heads/rank={num_heads // u}), r={r} (query blocks)."
        )
    return result


def set_global_token_indices(global_token_indices):
    """Set global token indices for the sequence parallel group."""
    global _GLOBAL_TOKEN_INDICES
    _GLOBAL_TOKEN_INDICES = global_token_indices


def set_last_batch_global_token_indices(global_token_indices_last_batch):
    global _GLOBAL_TOKEN_INDICES_LAST_BATCH
    _GLOBAL_TOKEN_INDICES_LAST_BATCH = global_token_indices_last_batch


def get_global_token_indices(last_batch=False):
    """get global token indices for the sequence parallel group.
    The last batch's nodes are less than seq_len.
    """
    if not last_batch:
        assert _GLOBAL_TOKEN_INDICES is not None, \
        'global token indices is not initialized'
        return _GLOBAL_TOKEN_INDICES
    else:
        return _GLOBAL_TOKEN_INDICES_LAST_BATCH
    

def get_global_token_num():
    """Set global token indices for the sequence parallel group."""
    assert _GLOBAL_TOKEN_NUM is not None, \
        'global token num is not initialized'
    return _GLOBAL_TOKEN_NUM


def get_last_batch_flag():
    """Return whether the current batch is the final partial batch."""
    return _LAST_BATCH_FLAG
