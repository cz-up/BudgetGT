# BudgetGT

**BudgetGT** is a distributed, full-graph Graph Transformer training system that scales sparse attention backbones (`GT`, `Graphormer`, `Exphormer`, and `GraphGPS`) to million-node graphs under tight GPU memory budgets.

It coordinates two mechanisms:
1. **Disjoint Dual-Pool Attention & Readiness-Gated Adaptive Budget Selection (Logical)**: Under a per-query edge budget `B`, each query draws neighbors uniformly without replacement from two disjoint pools — 1-hop real graph edges (`Unique(N(q)) \ {q}`) and multi-hop candidate edges (`Unique(W(q)) \ N(q) \ {q}`, built via seeded uniform random walks or DGL fanout sampling) — plus model-driven fixed self-loops. Once training loss escapes the class-prior entropy plateau (`loss_ema <= 0.85 * H_prior`), a CRN-coupled validation probe controller shifts budget blocks between the two pools and freezes automatically upon convergence.
2. **2D Sequence Parallelism & Multi-Tier Physical Execution Planner (Physical)**: Supports 1D and 2D `(u, r)` Head x Query-Block sequence parallelism (enabling `P > num_heads`), auto-selected NCCL/pairwise all-to-all, and a profile-driven planner that jointly chooses edge placement/prefetch policies (`gpu_persist`, `gpu_ephemeral`, `cpu_rank_local_prefetch`, `cpu_broadcast_prefetch`) and per-layer activation tiers (`recompute`, `keep_mha`, `retain`) within a GPU HBM cap.

---

## Installation

Python 3.10 with PyTorch >= 2.1 and CUDA >= 11.8/12.1 is recommended:

```bash
conda create -n budgetgt python=3.10 -y
conda activate budgetgt
pip install -r requirements.txt
```

Install the `torch`, `torch-scatter`, `torch-sparse`, `torch-cluster`, and `dgl` wheels matching your CUDA toolkit version.

---

## Data Preparation

Preprocess datasets into `<dataset_dir>/<name>/{x.pt, y.pt, edge_index.pt, split_idx.pt}` using `utils/preprocess_data.py`:

```bash
python utils/preprocess_data.py --dataset ogbn-arxiv --dataset_dir ./dataset
python utils/preprocess_data.py --dataset ogbn-products --dataset_dir ./dataset
```

### Datasets Requiring Raw Files

Stage raw files under `./dataset/<name>/` (or `utils/dataset/`), then run preprocessing:

| Dataset | Raw Files | Source |
|---|---|---|
| `snap-patents` | `snap_patents.mat` | [LINKX / Non-Homophily-Large-Scale](https://drive.google.com/file/d/1ldh23TSY1PwXia6dU0MYcpyEgX-w3Hia/view) |
| `genius` | `genius.mat` | [LINKX / Non-Homophily-Large-Scale](https://github.com/CUAI/Non-Homophily-Large-Scale) (`genius.mat` under repository `data` directory) |
| `amazon` | `adj_full.npz`, `feats.npy`, `labels.npy` | GraphSAINT / PyG `AmazonProducts` release |

```bash
# snap-patents: extract tensors, then quantize publication years into 5 classes and fetch official splits
python utils/preprocess_data.py --dataset snap-patents --dataset_dir ./dataset
python utils/prepare_snap-patents.py --dataset_dir ./dataset --split_id 0

# genius: extract tensors and generate 5 reproducible 50/25/25 splits
python utils/preprocess_data.py --dataset genius --dataset_dir ./dataset --split_id 0

# amazon: extract tensors and fetch official GraphSAINT split (role.json)
python utils/preprocess_data.py --dataset amazon --dataset_dir ./dataset
```

---

## Quick Start

### Distributed Full-Graph Training (4 GPUs, Adaptive Budget + Multi-Tier Planner)

```bash
torchrun --standalone --nproc_per_node=4 main_node_fullgraph_sp.py \
  --dataset_dir ./dataset --dataset ogbn-products --model graphormer \
  --n_layers 4 --num_heads 8 --hidden_dim 64 --ffn_dim 256 \
  --epochs 2000 --eval_every 10 --seed 42 \
  --sequence-parallel-size 4 \
  --walk_length 4 --walks_per_node 3 --max_total_edges_per_query 8 \
  --adaptive_edge_budget \
  --activation_checkpoint_mode multi_tier
```

### DGL Fanout Multi-Hop Pool Mode

```bash
python main_node_fullgraph_sp.py \
  --dataset_dir ./dataset --dataset ogbn-arxiv --model gt \
  --epochs 300 --eval_every 10 --seed 42 \
  --sequence-parallel-size 1 \
  --rw_edge_mode dgl_neighbor --fanout 10,5 \
  --max_total_edges_per_query 8 \
  --fixed_real_edges_per_query 4 --fixed_rw_edges_per_query 4
```

### Forced Multi-Tier Plan Override

```bash
torchrun --standalone --nproc_per_node=4 main_node_fullgraph_sp.py \
  --dataset_dir ./dataset --dataset amazon --model graphormer \
  --n_layers 4 --hidden_dim 64 --epochs 50 --seed 42 \
  --sequence-parallel-size 4 \
  --max_total_edges_per_query 8 --fixed_real_edges_per_query 4 --fixed_rw_edges_per_query 4 \
  --activation_checkpoint_mode multi_tier \
  --force_multi_tier_plan cpu_broadcast_prefetch:tiers=2,1,1
```

---

## CLI Reference (47 Arguments)

- **Data & Splits (5)**: `--dataset`, `--dataset_dir`, `--split_id`, `--force_random_split`, `--to_bidirected`
- **Model Architecture (11)**: `--model` (`graphormer`/`gt`/`exphormer`/`graphgps`), `--n_layers`, `--num_heads`, `--hidden_dim`, `--ffn_dim`, `--dropout_rate`, `--input_dropout_rate`, `--attention_dropout_rate`, `--pre_mp_layers`, `--local_gnn_type` (`none`/`gcn`/`sage`), `--num_global_node`
- **Training & Optimization (9)**: `--epochs`, `--peak_lr`, `--weight_decay`, `--warmup_updates`, `--lr_schedule` (`polynomial`/`cosine_with_warmup`), `--eval_every`, `--seed`, `--save_model`, `--model_dir`
- **Dual-Pool Sampling, DGL Fanout & Adaptive Controller (13)**:
  - `--max_total_edges_per_query`, `--walk_length`, `--walks_per_node`, `--rw_edge_mode` (`random_walk`/`dgl_neighbor`), `--fanout`
  - `--adaptive_edge_budget`, `--adaptive_edge_budget_block_size`, `--adaptive_edge_budget_min_gain`, `--adaptive_edge_budget_max_confirm`, `--adaptive_edge_budget_patience`
  - `--fixed_real_edges_per_query`, `--fixed_rw_edges_per_query`, `--include_real_edges`
- **2D Sequence Parallelism & Physical Planner (9)**: `--sequence-parallel-size`, `--distributed-backend`, `--distributed-timeout-minutes`, `--activation_checkpoint_mode` (`all`/`multi_tier`), `--multi_tier_gpu_memory_limit_mib`, `--force_multi_tier_plan` (`<edge_policy>:<recompute|keep_mha=N|retain=N|tiers=R,K,N>`), `--sp_a2a_impl` (`auto`/`nccl`/`pairwise`), `--profile_sp_comm`, `--edge_build_device`

---

## Reproducing Paper Results

Experiment reproduction scripts live under `scripts/`:
- `scripts/repro_table3_distributed.sh` — 4-GPU distributed main training and million-node fixed-split controls.
- `scripts/repro_fig5_tableB2_official.sh` — Cross-paradigm Pareto benchmarks on official splits (`ogbn-products`, `snap-patents`, `ogbn-arxiv`).
- `scripts/repro_fig6_tableB4_2d_scaling.sh` — Strong scaling (`SP=1/2/4`) and Pairwise vs. NCCL all-to-all communication benchmarks.
- `scripts/repro_table4_tableA1_controller.sh` — Scope composition sweeps and adaptive controller evaluation at `B=8` and `B=16`.
- `scripts/repro_table5_fig7_planner.sh` — Multi-tier physical memory planner vs. static policies and exhaustive `tiers=R,K,N` verification.
- `scripts/repro_tableB3_generality.sh` — Backbone generality (`Exphormer` and `GraphGPS`) across `B=8` and `B=16`.

Single-GPU external baseline wrappers live under `scripts/baselines/` (`run_sgformer.py`, `run_polynormer.py`, `run_polyformer.py`, `run_cobformer.py`, `run_degta_probe.py`); point `--repo_dir` to each official baseline checkout and `--dataset_dir` to the shared preprocessed dataset directory.

---

## Unit Tests

```bash
# Random walk accuracy, determinism, and thread safety
python -B scripts/test_vectorized_random_walk.py --skip-large

# Uniform disjoint sampler invariants, FP32 model checks, and SP GNN equivalence
python -B scripts/test_sp_gnn_bf16_rwhash.py
torchrun --standalone --nproc_per_node=2 scripts/test_sp_gnn_bf16_rwhash.py

# 2D (u, r) Head x Query-Block sequence-parallel numerical equivalence (4 GPUs)
torchrun --standalone --nproc_per_node=4 scripts/test_2d_sp_equiv.py
```
