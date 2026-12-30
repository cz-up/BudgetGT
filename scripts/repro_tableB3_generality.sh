#!/usr/bin/env bash
# Reproduce backbone generality results for Exphormer and GraphGPS (Table B.3).
# Usage:
#   DATASET_DIR=./dataset LOG_DIR=./logs_repro SEED=42 bash scripts/repro_tableB3_generality.sh
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-./dataset}"
LOG_DIR="${LOG_DIR:-./logs_repro/generality}"
SEED="${SEED:-42}"
mkdir -p "$LOG_DIR"

for budget_spec in "8:3" "16:4"; do
  IFS=":" read -r B R <<< "$budget_spec"

  # Small/medium graphs (SP=1): ogbn-arxiv and genius
  for ds in ogbn-arxiv genius; do
    for spec in "exphormer:1:0.0" "graphgps:0:0.5"; do
      IFS=":" read -r model pre_mp attn_drop <<< "$spec"
      python -B main_node_fullgraph_sp.py \
        --dataset_dir "$DATASET_DIR" --dataset "$ds" --model "$model" \
        --pre_mp_layers "$pre_mp" --attention_dropout_rate "$attn_drop" \
        --n_layers 4 --num_heads 2 --hidden_dim 80 --ffn_dim 160 \
        --dropout_rate 0.3 --input_dropout_rate 0.0 --weight_decay 1e-3 \
        --peak_lr 1e-3 --lr_schedule cosine_with_warmup --warmup_updates 5 \
        --walk_length 4 --walks_per_node "$R" --max_total_edges_per_query "$B" \
        --adaptive_edge_budget --activation_checkpoint_mode all \
        --sequence-parallel-size 1 --epochs 2000 --eval_every 10 --seed "$SEED" \
        2>&1 | tee "$LOG_DIR/${ds}_${model}_B${B}_sp1_s${SEED}.log"
    done
  done

  # Million-node graph (amazon): Exphormer at 2D SP=4, GraphGPS at SP=2
  exph_ckpt="all"
  [ "$B" = "16" ] && exph_ckpt="multi_tier"
  torchrun --standalone --nproc_per_node=4 main_node_fullgraph_sp.py \
    --dataset_dir "$DATASET_DIR" --dataset amazon --model exphormer \
    --pre_mp_layers 1 --attention_dropout_rate 0.0 \
    --n_layers 4 --num_heads 2 --hidden_dim 80 --ffn_dim 160 \
    --dropout_rate 0.3 --input_dropout_rate 0.0 --weight_decay 1e-3 \
    --peak_lr 1e-3 --lr_schedule cosine_with_warmup --warmup_updates 5 \
    --walk_length 4 --walks_per_node "$R" --max_total_edges_per_query "$B" \
    --adaptive_edge_budget --activation_checkpoint_mode "$exph_ckpt" \
    --sequence-parallel-size 4 --distributed-timeout-minutes 30 \
    --epochs 2000 --eval_every 10 --seed "$SEED" \
    2>&1 | tee "$LOG_DIR/amazon_exphormer_B${B}_sp4_s${SEED}.log"

  torchrun --standalone --nproc_per_node=2 main_node_fullgraph_sp.py \
    --dataset_dir "$DATASET_DIR" --dataset amazon --model graphgps \
    --pre_mp_layers 0 --attention_dropout_rate 0.5 \
    --n_layers 4 --num_heads 2 --hidden_dim 80 --ffn_dim 160 \
    --dropout_rate 0.3 --input_dropout_rate 0.0 --weight_decay 1e-3 \
    --peak_lr 1e-3 --lr_schedule cosine_with_warmup --warmup_updates 5 \
    --walk_length 4 --walks_per_node "$R" --max_total_edges_per_query "$B" \
    --adaptive_edge_budget --activation_checkpoint_mode all \
    --sequence-parallel-size 2 --distributed-timeout-minutes 30 \
    --epochs 2000 --eval_every 10 --seed "$SEED" \
    2>&1 | tee "$LOG_DIR/amazon_graphgps_B${B}_sp2_s${SEED}.log"
done
