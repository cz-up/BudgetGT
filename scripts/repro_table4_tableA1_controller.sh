#!/usr/bin/env bash
# Reproduce scope composition sweeps and online adaptive controller at B=8 (Table 4) and B=16 (Table A.1).
# Usage:
#   DATASET_DIR=./dataset LOG_DIR=./logs_repro SEEDS="0 1 42" bash scripts/repro_table4_tableA1_controller.sh
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-./dataset}"
LOG_DIR="${LOG_DIR:-./logs_repro/controller}"
SEEDS="${SEEDS:-0 1 42}"
mkdir -p "$LOG_DIR"

model_flags() {
  local model="$1"
  case "$model" in
    gt)
      echo "--model gt --n_layers 4 --num_heads 8 --hidden_dim 128 --ffn_dim 256 --peak_lr 1e-3 --warmup_updates 10 --lr_schedule polynomial"
      ;;
    graphormer)
      echo "--model graphormer --n_layers 4 --num_heads 8 --hidden_dim 64 --ffn_dim 256 --peak_lr 1e-3 --warmup_updates 10 --lr_schedule polynomial"
      ;;
    exphormer)
      echo "--model exphormer --n_layers 4 --pre_mp_layers 1 --num_heads 2 --hidden_dim 80 --ffn_dim 160 --attention_dropout_rate 0.0 --input_dropout_rate 0.0 --weight_decay 1e-3 --peak_lr 1e-3 --warmup_updates 5 --lr_schedule cosine_with_warmup"
      ;;
    graphgps)
      echo "--model graphgps --n_layers 4 --pre_mp_layers 0 --num_heads 2 --hidden_dim 80 --ffn_dim 160 --attention_dropout_rate 0.5 --input_dropout_rate 0.0 --weight_decay 1e-3 --peak_lr 1e-3 --warmup_updates 5 --lr_schedule cosine_with_warmup"
      ;;
  esac
}

for budget_spec in "8:3" "16:4"; do
  IFS=":" read -r B R <<< "$budget_spec"
  for ds in ogbn-arxiv genius; do
    for model in gt graphormer exphormer graphgps; do
      mflags="$(model_flags "$model")"
      for seed in $SEEDS; do
        # Adaptive controller run
        # shellcheck disable=SC2086
        python -B main_node_fullgraph_sp.py \
          --dataset_dir "$DATASET_DIR" --dataset "$ds" \
          $mflags \
          --sequence-parallel-size 1 --walk_length 4 --walks_per_node "$R" \
          --max_total_edges_per_query "$B" --adaptive_edge_budget \
          --activation_checkpoint_mode multi_tier \
          --epochs 2000 --eval_every 10 --seed "$seed" \
          2>&1 | tee "$LOG_DIR/${ds}_${model}_B${B}_adaptive_s${seed}.log"

        # Fixed split grid (br = B, B-2, ..., 0)
        for ((br=B; br>=0; br-=2)); do
          bw=$((B - br))
          # shellcheck disable=SC2086
          python -B main_node_fullgraph_sp.py \
            --dataset_dir "$DATASET_DIR" --dataset "$ds" \
            $mflags \
            --sequence-parallel-size 1 --walk_length 4 --walks_per_node "$R" \
            --max_total_edges_per_query "$B" \
            --fixed_real_edges_per_query "$br" --fixed_rw_edges_per_query "$bw" \
            --activation_checkpoint_mode multi_tier \
            --epochs 2000 --eval_every 10 --seed "$seed" \
            2>&1 | tee "$LOG_DIR/${ds}_${model}_B${B}_r${br}_w${bw}_s${seed}.log"
        done
      done
    done
  done
done
