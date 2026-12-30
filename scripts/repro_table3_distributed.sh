#!/usr/bin/env bash
# Reproduce distributed 4-GPU full-graph training (Table 3) and million-node fixed controls.
# Usage:
#   DATASET_DIR=./dataset LOG_DIR=./logs_repro bash scripts/repro_table3_distributed.sh
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-./dataset}"
LOG_DIR="${LOG_DIR:-./logs_repro/table3}"
NPROC="${NPROC:-4}"
SEED="${SEED:-42}"
mkdir -p "$LOG_DIR"

run_sp() {
  local tag="$1"; shift
  echo "[RUN] $tag"
  torchrun --standalone --nproc_per_node="$NPROC" main_node_fullgraph_sp.py \
    --dataset_dir "$DATASET_DIR" \
    --sequence-parallel-size "$NPROC" \
    --distributed-timeout-minutes 30 \
    --n_layers 4 --num_heads 8 --ffn_dim 256 \
    --walk_length 4 --walks_per_node 3 \
    --max_total_edges_per_query 8 \
    --activation_checkpoint_mode multi_tier \
    --force_random_split \
    --seed "$SEED" "$@" 2>&1 | tee "$LOG_DIR/${tag}.log"
}

# Adaptive BudgetGT (B=8, 4-GPU) across 5 datasets x 2 backbones
for spec in \
  "ogbn-arxiv:gt:128:2000:10" \
  "ogbn-arxiv:graphormer:64:2000:10" \
  "genius:gt:128:2000:10" \
  "genius:graphormer:64:2000:10" \
  "ogbn-products:gt:128:2000:10" \
  "ogbn-products:graphormer:64:2000:10" \
  "snap-patents:gt:128:2000:10" \
  "snap-patents:graphormer:64:2000:10" \
  "amazon:gt:128:6000:50" \
  "amazon:graphormer:64:5000:50"; do
  IFS=":" read -r ds model hdim epochs eval_every <<< "$spec"
  run_sp "${ds}_${model}_adaptive_B8_s${SEED}" \
    --dataset "$ds" --model "$model" --hidden_dim "$hdim" \
    --epochs "$epochs" --eval_every "$eval_every" \
    --adaptive_edge_budget
done

# Optional: Full-real + self-loop baseline (uncomment to run)
# for spec in "ogbn-arxiv:gt:128:2000:10" "genius:gt:128:2000:10" "snap-patents:gt:128:2000:10"; do
#   IFS=":" read -r ds model hdim epochs eval_every <<< "$spec"
#   run_sp "${ds}_${model}_full_s${SEED}" \
#     --dataset "$ds" --model "$model" --hidden_dim "$hdim" \
#     --epochs "$epochs" --eval_every "$eval_every" \
#     --max_total_edges_per_query 1000000 --fixed_real_edges_per_query 1000000 \
#     --fixed_rw_edges_per_query 0 --walks_per_node 0
# done

# Optional: Million-node fixed-split controls (8,0), (4,4), (0,8)
# for spec in \
#   "ogbn-products:graphormer:64:2000:10" "ogbn-products:gt:128:2000:10" \
#   "amazon:graphormer:64:5000:50" "amazon:gt:128:6000:50" \
#   "snap-patents:graphormer:64:2000:10" "snap-patents:gt:128:2000:10"; do
#   IFS=":" read -r ds model hdim epochs eval_every <<< "$spec"
#   for split in "8:0" "4:4" "0:8"; do
#     IFS=":" read -r br bw <<< "$split"
#     run_sp "${ds}_${model}_fixed_r${br}_w${bw}_s${SEED}" \
#       --dataset "$ds" --model "$model" --hidden_dim "$hdim" \
#       --epochs "$epochs" --eval_every "$eval_every" \
#       --fixed_real_edges_per_query "$br" --fixed_rw_edges_per_query "$bw"
#   done
# done
