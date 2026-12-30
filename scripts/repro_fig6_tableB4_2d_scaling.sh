#!/usr/bin/env bash
# Reproduce 1D/2D sequence-parallel strong scaling and pairwise vs. NCCL all-to-all (Fig. 6 & Table B.4).
# Usage:
#   DATASET_DIR=./dataset LOG_DIR=./logs_repro bash scripts/repro_fig6_tableB4_2d_scaling.sh
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-./dataset}"
LOG_DIR="${LOG_DIR:-./logs_repro/scaling}"
mkdir -p "$LOG_DIR"

# 1. Strong scaling (SP = 1, 2, 4) for 1D SP backbones (GT & Graphormer, num_heads=8)
for ds in amazon ogbn-products; do
  for spec in "gt:128" "graphormer:64"; do
    IFS=":" read -r model hdim <<< "$spec"
    for sp in 1 2 4; do
      echo "[RUN] 1D scaling: $ds $model SP=$sp"
      torchrun --standalone --nproc_per_node="$sp" main_node_fullgraph_sp.py \
        --dataset_dir "$DATASET_DIR" \
        --dataset "$ds" --model "$model" \
        --n_layers 4 --num_heads 8 --hidden_dim "$hdim" --ffn_dim 256 \
        --walk_length 4 --walks_per_node 3 --max_total_edges_per_query 8 \
        --fixed_real_edges_per_query 4 --fixed_rw_edges_per_query 4 \
        --sequence-parallel-size "$sp" --distributed-timeout-minutes 30 \
        --activation_checkpoint_mode all --sp_a2a_impl auto \
        --epochs 15 --warmup_updates 0 --eval_every 1000000 --seed 42 --force_random_split \
        2>&1 | tee "$LOG_DIR/strong_1d_${ds}_${model}_sp${sp}.log" || true
    done
  done
done

# 2. Strong scaling (SP = 1, 2, 4) for 2D SP backbones (Exphormer & GraphGPS, num_heads=2)
for ds in amazon ogbn-products; do
  for spec in "exphormer:1:0.0" "graphgps:0:0.5"; do
    IFS=":" read -r model pre_mp attn_drop <<< "$spec"
    for sp in 1 2 4; do
      echo "[RUN] 2D scaling: $ds $model SP=$sp"
      torchrun --standalone --nproc_per_node="$sp" main_node_fullgraph_sp.py \
        --dataset_dir "$DATASET_DIR" \
        --dataset "$ds" --model "$model" --pre_mp_layers "$pre_mp" \
        --attention_dropout_rate "$attn_drop" --local_gnn_type none \
        --n_layers 4 --num_heads 2 --hidden_dim 80 --ffn_dim 160 \
        --walk_length 4 --walks_per_node 3 --max_total_edges_per_query 8 \
        --fixed_real_edges_per_query 4 --fixed_rw_edges_per_query 4 \
        --sequence-parallel-size "$sp" --distributed-timeout-minutes 30 \
        --activation_checkpoint_mode all --sp_a2a_impl auto \
        --epochs 15 --warmup_updates 0 --eval_every 1000000 --seed 42 --force_random_split \
        2>&1 | tee "$LOG_DIR/strong_2d_${ds}_${model}_sp${sp}.log" || true
    done
  done
done

# 3. Pairwise vs. NCCL all-to-all communication comparison (SP=4)
for ds in amazon ogbn-products snap-patents; do
  for spec in "gt:128" "graphormer:64"; do
    IFS=":" read -r model hdim <<< "$spec"
    for impl in nccl pairwise auto; do
      echo "[RUN] A2A: $ds $model impl=$impl"
      torchrun --standalone --nproc_per_node=4 main_node_fullgraph_sp.py \
        --dataset_dir "$DATASET_DIR" \
        --dataset "$ds" --model "$model" --hidden_dim "$hdim" --ffn_dim 256 \
        --n_layers 4 --num_heads 8 --sp_a2a_impl "$impl" \
        --walk_length 4 --walks_per_node 3 --max_total_edges_per_query 8 \
        --fixed_real_edges_per_query 4 --fixed_rw_edges_per_query 4 \
        --sequence-parallel-size 4 --distributed-timeout-minutes 30 \
        --activation_checkpoint_mode all --profile_sp_comm \
        --epochs 10 --eval_every 1000000 --seed 42 --force_random_split \
        2>&1 | tee "$LOG_DIR/${ds}_${model}_sp4_${impl}.log"
    done
  done
done
