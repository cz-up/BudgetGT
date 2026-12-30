"""CLI argument definitions and normalization for full-graph SP training."""


def add_node_common_args(parser, defaults=None):
    """Register common dataset, model, optimization, sampling, and SP arguments."""
    defaults = defaults or {}

    # Data and splits (5)
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=defaults.get("dataset_dir", "./dataset"),
        help="Root directory containing preprocessed dataset folders.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=defaults.get("dataset", "ogbn-arxiv"),
        help="Dataset name.",
    )
    parser.add_argument(
        "--split_id",
        type=int,
        default=defaults.get("split_id", 0),
        help="Split index for datasets providing multiple fixed splits.",
    )

    # Model architecture (11)
    parser.add_argument(
        "--model",
        type=str,
        default=defaults.get("model", "graphormer"),
        choices=["graphormer", "gt", "exphormer", "graphgps"],
        help="Graph Transformer backbone.",
    )
    parser.add_argument(
        "--n_layers",
        type=int,
        default=defaults.get("n_layers", 4),
        help="Number of Transformer encoder layers.",
    )
    parser.add_argument(
        "--pre_mp_layers",
        type=int,
        default=defaults.get("pre_mp_layers", 0),
        help="Pre-message-passing linear-BN-ReLU blocks before the attention stack (exphormer/graphgps).",
    )
    parser.add_argument(
        "--num_heads",
        type=int,
        default=defaults.get("num_heads", 8),
        help="Number of attention heads.",
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=defaults.get("hidden_dim", 64),
        help="Hidden embedding dimension.",
    )
    parser.add_argument(
        "--ffn_dim",
        type=int,
        default=defaults.get("ffn_dim", 256),
        help="Feed-forward intermediate dimension.",
    )
    parser.add_argument(
        "--dropout_rate",
        type=float,
        default=defaults.get("dropout_rate", 0.3),
        help="Hidden and residual dropout rate.",
    )
    parser.add_argument(
        "--input_dropout_rate",
        type=float,
        default=defaults.get("input_dropout_rate", 0.1),
        help="Input embedding dropout rate.",
    )
    parser.add_argument(
        "--attention_dropout_rate",
        type=float,
        default=defaults.get("attention_dropout_rate"),
        help="Post-softmax attention dropout (default: 0.0 for gt/exphormer, 0.5 for graphormer/graphgps).",
    )
    parser.add_argument(
        "--num_global_node",
        type=int,
        default=defaults.get("num_global_node", 1),
        help="Number of virtual global nodes for graphormer (0 or 1).",
    )
    parser.add_argument(
        "--local_gnn_type",
        type=str,
        default=defaults.get("local_gnn_type", "none"),
        choices=["none", "gcn", "sage"],
        help="Parallel local MPNN branch for exphormer/graphgps.",
    )

    # Training and optimization (9)
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=defaults.get("weight_decay", 0.01),
        help="AdamW weight decay.",
    )
    parser.add_argument(
        "--warmup_updates",
        type=int,
        default=defaults.get("warmup_updates", 10),
        help="Linear warmup epochs for the learning rate schedule.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=defaults.get("epochs", 300),
        help="Total training epochs.",
    )
    parser.add_argument(
        "--eval_every",
        type=int,
        default=defaults.get("eval_every", 5),
        help="Evaluate validation and test metrics every N epochs.",
    )
    parser.add_argument(
        "--peak_lr",
        type=float,
        default=defaults.get("peak_lr", 2e-4),
        help="Peak learning rate.",
    )
    parser.add_argument(
        "--lr_schedule",
        type=str,
        default=defaults.get("lr_schedule", "polynomial"),
        choices=["polynomial", "cosine_with_warmup"],
        help="Learning rate decay schedule.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.get("seed", 42),
        help="Random seed.",
    )
    parser.add_argument(
        "--save_model",
        action="store_true",
        default=False,
        help="Save best-validation checkpoint to --model_dir.",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=defaults.get("model_dir", "./model_ckpt/"),
        help="Directory for saved model checkpoints.",
    )

    # Sampling pool & DGL fanout (4 of 13; rest added in add_node_fullgraph_sp_args)
    parser.add_argument(
        "--walk_length",
        type=int,
        default=defaults.get("walk_length", 4),
        help="Random-walk length L.",
    )
    parser.add_argument(
        "--walks_per_node",
        type=int,
        default=defaults.get("walks_per_node", 3),
        help="Random walks per node R (0 disables RW edges in random_walk mode).",
    )
    parser.add_argument(
        "--rw_edge_mode",
        type=str,
        default=defaults.get("rw_edge_mode", "random_walk"),
        choices=["random_walk", "dgl_neighbor"],
        help="Multi-hop candidate pool builder: random_walk or dgl_neighbor (DGL fanout sampling).",
    )
    parser.add_argument(
        "--fanout",
        type=str,
        default=defaults.get("fanout", "10,5"),
        help="Comma-separated per-hop fanout for --rw_edge_mode dgl_neighbor (-1 keeps all neighbors).",
    )

    # Distributed SP & edge build device (4 of 9; rest added below)
    parser.add_argument(
        "--edge_build_device",
        type=str,
        default=defaults.get("edge_build_device", "gpu"),
        help="Device for edge construction/sampling: gpu, cpu, cuda, or cuda:N.",
    )
    parser.add_argument(
        "--distributed-backend",
        default=defaults.get("distributed_backend", "nccl"),
        choices=["nccl", "gloo", "ccl"],
        help="Distributed communication backend.",
    )
    parser.add_argument(
        "--distributed-timeout-minutes",
        type=int,
        default=defaults.get("distributed_timeout_minutes", 10),
        help="Timeout in minutes for torch.distributed process groups.",
    )
    parser.add_argument(
        "--sequence-parallel-size",
        type=int,
        default=defaults.get("sequence_parallel_size", 4),
        help="Sequence-parallel world size.",
    )


def add_node_fullgraph_sp_args(parser, defaults=None):
    """Register full-graph SP, adaptive budget controller, and multi-tier planner arguments."""
    defaults = defaults or {}

    parser.add_argument(
        "--force_random_split",
        action="store_true",
        default=defaults.get("force_random_split", False),
        help="Ignore official splits and use a seeded random 60/20/20 split.",
    )
    parser.add_argument(
        "--to_bidirected",
        action="store_true",
        default=defaults.get("to_bidirected", False),
        help="Convert directed input edges to bidirected.",
    )
    parser.add_argument(
        "--activation_checkpoint_mode",
        type=str,
        default=defaults.get("activation_checkpoint_mode"),
        choices=["all", "multi_tier"],
        help="Activation checkpointing: 'all' (full layer recompute) or 'multi_tier' (physical planner).",
    )
    parser.add_argument(
        "--sp_a2a_impl",
        type=str,
        default=defaults.get("sp_a2a_impl", "auto"),
        choices=["auto", "nccl", "pairwise"],
        help="Sequence-parallel all-to-all implementation.",
    )
    parser.add_argument(
        "--profile_sp_comm",
        action="store_true",
        default=defaults.get("profile_sp_comm", False),
        help="Profile sequence-parallel communication and CUDA-synchronized step timings.",
    )
    parser.add_argument(
        "--multi_tier_gpu_memory_limit_mib",
        type=int,
        default=defaults.get("multi_tier_gpu_memory_limit_mib", 0),
        help="Per-rank GPU memory cap in MiB for multi_tier planner (<=0 uses physical GPU size).",
    )
    parser.add_argument(
        "--force_multi_tier_plan",
        type=str,
        default=defaults.get("force_multi_tier_plan", ""),
        help=(
            "Force a specific multi_tier plan as '<edge_policy>:<tier_spec>', where edge_policy is in "
            "{gpu_persist, gpu_ephemeral, cpu_rank_local_prefetch, cpu_broadcast_prefetch} and tier_spec "
            "is 'recompute', 'keep_mha=N', 'retain=N', or 'tiers=R,K,N' (recompute, keep_mha, retain counts)."
        ),
    )
    parser.add_argument(
        "--max_total_edges_per_query",
        type=int,
        default=defaults.get("max_total_edges_per_query", 8),
        help="Total per-query disjoint edge budget B (<=0 disables budgeted block sampling).",
    )
    parser.add_argument(
        "--adaptive_edge_budget",
        action="store_true",
        default=defaults.get("adaptive_edge_budget", False),
        help="Enable online readiness-gated adaptive allocation between real and multi-hop edge budgets.",
    )
    parser.add_argument(
        "--adaptive_edge_budget_block_size",
        type=int,
        default=defaults.get("adaptive_edge_budget_block_size", 0),
        help="Per-query budget transfer step size Delta (<=0 uses default 2).",
    )
    parser.add_argument(
        "--adaptive_edge_budget_min_gain",
        type=float,
        default=defaults.get("adaptive_edge_budget_min_gain", 0.0),
        help="Minimum fixed-scale probe loss gain tau to consider a move significant (<=0 uses default 1e-3).",
    )
    parser.add_argument(
        "--adaptive_edge_budget_patience",
        type=int,
        default=defaults.get("adaptive_edge_budget_patience", 0),
        help="Consecutive non-winning rounds P_frz before freezing in Phase II (<=0 uses default 3).",
    )
    parser.add_argument(
        "--adaptive_edge_budget_max_confirm",
        type=int,
        default=defaults.get("adaptive_edge_budget_max_confirm", 0),
        help="Cap K_max on consecutive confirmation wins required to commit a move (<=0 uses default 3).",
    )
    parser.add_argument(
        "--include_real_edges",
        type=int,
        default=defaults.get("include_real_edges", 0),
        help="Include all real edges when running without budgeted sampling (Full baseline).",
    )
    parser.add_argument(
        "--fixed_real_edges_per_query",
        type=int,
        default=defaults.get("fixed_real_edges_per_query"),
        help="Fixed per-query real-edge budget b_r (set together with --fixed_rw_edges_per_query).",
    )
    parser.add_argument(
        "--fixed_rw_edges_per_query",
        type=int,
        default=defaults.get("fixed_rw_edges_per_query"),
        help="Fixed per-query multi-hop edge budget b_w (set together with --fixed_real_edges_per_query).",
    )


def _normalize_attention_dropout_args(args):
    """Resolve per-backbone attention_dropout_rate when omitted."""
    if getattr(args, "attention_dropout_rate", None) is None:
        model = str(getattr(args, "model", "")).lower()
        args.attention_dropout_rate = 0.0 if model in ("gt", "exphormer") else 0.5


def _normalize_checkpoint_args(args):
    checkpoint_mode = getattr(args, "activation_checkpoint_mode", None)
    if checkpoint_mode is None:
        return
    checkpoint_mode = str(checkpoint_mode).lower()
    if checkpoint_mode not in {"all", "multi_tier"}:
        raise ValueError(f"Unsupported activation_checkpoint_mode: {checkpoint_mode}")
    args.activation_checkpoint_mode = checkpoint_mode


def _normalize_multi_tier_gpu_memory_limit_args(args):
    limit_mib = int(getattr(args, "multi_tier_gpu_memory_limit_mib", 0) or 0)
    args.multi_tier_gpu_memory_limit_mib = max(0, limit_mib)


def _normalize_fixed_edge_budget_args(args):
    fixed_real = getattr(args, "fixed_real_edges_per_query", None)
    fixed_rw = getattr(args, "fixed_rw_edges_per_query", None)
    if fixed_real is None and fixed_rw is None:
        return
    if fixed_real is None or fixed_rw is None:
        raise ValueError("--fixed_real_edges_per_query and --fixed_rw_edges_per_query must be set together.")
    fixed_real = int(fixed_real)
    fixed_rw = int(fixed_rw)
    if fixed_real < 0 or fixed_rw < 0:
        raise ValueError("Fixed edge budgets must be >= 0.")
    args.fixed_real_edges_per_query = fixed_real
    args.fixed_rw_edges_per_query = fixed_rw
    is_dgl_mode = str(getattr(args, "rw_edge_mode", "random_walk")) == "dgl_neighbor"
    if fixed_rw > 0 and not is_dgl_mode and int(getattr(args, "walks_per_node", 0)) <= 0:
        raise ValueError("--fixed_rw_edges_per_query > 0 requires --walks_per_node > 0 in random_walk mode.")


def normalize_main_node_fullgraph_sp_args(args):
    """Validate and normalize parsed CLI arguments for full-graph SP execution."""
    _normalize_checkpoint_args(args)
    _normalize_attention_dropout_args(args)
    _normalize_fixed_edge_budget_args(args)
    _normalize_multi_tier_gpu_memory_limit_args(args)

    if args.model != "graphormer":
        args.num_global_node = 0
    elif args.num_global_node not in (0, 1):
        raise ValueError("main_node_fullgraph_sp.py supports at most one virtual node (--num_global_node 0 or 1).")

    if str(getattr(args, "dataset", "")).lower() == "ogbn-arxiv":
        args.to_bidirected = True

    fixed_set = (
        getattr(args, "fixed_real_edges_per_query", None) is not None
        and getattr(args, "fixed_rw_edges_per_query", None) is not None
    )
    if fixed_set and int(getattr(args, "max_total_edges_per_query", 0)) <= 0:
        args.max_total_edges_per_query = int(args.fixed_real_edges_per_query) + int(args.fixed_rw_edges_per_query)
    if (
        not fixed_set
        and not bool(getattr(args, "adaptive_edge_budget", False))
        and not bool(getattr(args, "include_real_edges", 0))
        and int(getattr(args, "max_total_edges_per_query", 0)) <= 0
    ):
        raise ValueError(
            "Specify an edge budget via --max_total_edges_per_query (>0) with --adaptive_edge_budget "
            "or --fixed_real_edges_per_query/--fixed_rw_edges_per_query, or pass --include_real_edges 1."
        )
    return args
