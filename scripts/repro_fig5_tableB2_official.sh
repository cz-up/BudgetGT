#!/usr/bin/env bash
# Reproduce cross-paradigm Pareto benchmarks on official splits (Fig. 5 & Table B.2).
# Usage:
#   DATASET_DIR=./dataset LOG_DIR=./logs_repro SEEDS="0 1 42" bash scripts/repro_fig5_tableB2_official.sh
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-./dataset}"
LOG_DIR="${LOG_DIR:-./logs_repro/fig5_pareto}"
SEEDS="${SEEDS:-0 1 42}"
mkdir -p "$LOG_DIR"

# 1. ogbn-products (official OGB split, bidirected, 4-GPU 2D SP Exphormer, 600 epochs)
for seed in $SEEDS; do
  torchrun --standalone --nproc_per_node=4 main_node_fullgraph_sp.py \
    --dataset_dir "$DATASET_DIR" \
    --dataset ogbn-products --to_bidirected \
    --model exphormer --n_layers 4 --pre_mp_layers 1 \
    --num_heads 2 --hidden_dim 80 --ffn_dim 160 \
    --dropout_rate 0.3 --input_dropout_rate 0.0 --attention_dropout_rate 0.0 \
    --weight_decay 1e-3 --local_gnn_type none --num_global_node 0 \
    --lr_schedule cosine_with_warmup --peak_lr 3e-3 --warmup_updates 10 \
    --epochs 600 --eval_every 20 \
    --walk_length 4 --walks_per_node 3 --max_total_edges_per_query 8 \
    --adaptive_edge_budget \
    --sequence-parallel-size 4 --distributed-timeout-minutes 30 \
    --activation_checkpoint_mode multi_tier --edge_build_device cpu \
    --seed "$seed" 2>&1 | tee "$LOG_DIR/products_exphormer_B8_s${seed}.log"
done

# 2. snap-patents (native directed, official split, 4-GPU 2D SP Exphormer, 600 epochs)
for seed in $SEEDS; do
  torchrun --standalone --nproc_per_node=4 main_node_fullgraph_sp.py \
    --dataset_dir "$DATASET_DIR" \
    --dataset snap-patents \
    --model exphormer --n_layers 4 --pre_mp_layers 1 \
    --num_heads 2 --hidden_dim 80 --ffn_dim 160 \
    --dropout_rate 0.3 --input_dropout_rate 0.0 --attention_dropout_rate 0.0 \
    --weight_decay 1e-3 --local_gnn_type none --num_global_node 0 \
    --lr_schedule cosine_with_warmup --peak_lr 3e-3 --warmup_updates 10 \
    --epochs 600 --eval_every 10 \
    --walk_length 4 --walks_per_node 3 --max_total_edges_per_query 8 \
    --adaptive_edge_budget \
    --sequence-parallel-size 4 --distributed-timeout-minutes 30 \
    --activation_checkpoint_mode multi_tier \
    --seed "$seed" 2>&1 | tee "$LOG_DIR/snap_exphormer_dir_B8_s${seed}.log"
done

# 3. ogbn-arxiv (official OGB split, bidirected, Exphormer + SP-GCN, 1500 epochs)
for seed in $SEEDS; do
  python -B main_node_fullgraph_sp.py \
    --dataset_dir "$DATASET_DIR" \
    --dataset ogbn-arxiv --to_bidirected \
    --model exphormer --n_layers 3 --pre_mp_layers 1 \
    --num_heads 4 --hidden_dim 256 --ffn_dim 512 \
    --dropout_rate 0.5 --input_dropout_rate 0.0 --attention_dropout_rate 0.0 \
    --weight_decay 1e-3 --local_gnn_type gcn \
    --lr_schedule cosine_with_warmup --peak_lr 3e-3 --warmup_updates 5 \
    --epochs 1500 --eval_every 10 \
    --walk_length 4 --walks_per_node 4 --max_total_edges_per_query 16 \
    --adaptive_edge_budget --activation_checkpoint_mode all \
    --sequence-parallel-size 1 \
    --seed "$seed" 2>&1 | tee "$LOG_DIR/arxiv_exphormer_gcn_B16_s${seed}.log"
done

# 4. genius (official split, Graphormer at B=8 and B=16, 2000 epochs)
for budget_spec in "8:3" "16:4"; do
  IFS=":" read -r B R <<< "$budget_spec"
  for seed in $SEEDS; do
    python -B main_node_fullgraph_sp.py \
      --dataset_dir "$DATASET_DIR" \
      --dataset genius --model graphormer \
      --n_layers 4 --num_heads 8 --hidden_dim 64 --ffn_dim 256 \
      --epochs 2000 --eval_every 10 \
      --walk_length 4 --walks_per_node "$R" --max_total_edges_per_query "$B" \
      --adaptive_edge_budget --activation_checkpoint_mode multi_tier \
      --sequence-parallel-size 1 \
      --seed "$seed" 2>&1 | tee "$LOG_DIR/genius_graphormer_B${B}_s${seed}.log"
  done
done
