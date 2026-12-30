#!/usr/bin/env bash
# Reproduce Multi-Tier Memory Planner vs. static baselines and exhaustive tier audit (Table 5, Fig. 7, Table B.1, Table B.5).
# Usage:
#   DATASET_DIR=./dataset LOG_DIR=./logs_repro MEM_LIMITS="16000 24000" bash scripts/repro_table5_fig7_planner.sh
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-./dataset}"
LOG_DIR="${LOG_DIR:-./logs_repro/planner}"
MEM_LIMITS="${MEM_LIMITS:-16000 24000}"
NPROC="${NPROC:-4}"
mkdir -p "$LOG_DIR"

run_case() {
  local tag="$1"; shift
  echo "[RUN] $tag"
  torchrun --standalone --nproc_per_node="$NPROC" main_node_fullgraph_sp.py \
    --dataset_dir "$DATASET_DIR" \
    --sequence-parallel-size "$NPROC" --distributed-timeout-minutes 30 \
    --epochs 50 --warmup_updates 10 --eval_every 1000000 --seed 42 \
    "$@" 2>&1 | tee "$LOG_DIR/${tag}.log" || true
}

# 10 workloads: (dataset, model, hidden_dim, B, R, br, bw, L)
for spec in \
  "amazon:graphormer:64:8:3:4:4:4" \
  "snap-patents:graphormer:64:8:3:4:4:4" \
  "amazon:graphormer:64:8:3:4:4:8" \
  "snap-patents:graphormer:64:8:3:4:4:8" \
  "amazon:gt:128:8:3:4:4:4" \
  "snap-patents:gt:128:8:3:4:4:4" \
  "amazon:gt:128:8:3:4:4:8" \
  "snap-patents:gt:128:8:3:4:4:8" \
  "amazon:graphormer:64:16:4:8:8:4" \
  "amazon:gt:128:16:4:8:8:4"; do
  IFS=":" read -r ds model hdim B R br bw L <<< "$spec"
  base=(--dataset "$ds" --model "$model" --n_layers "$L" --hidden_dim "$hdim"
        --walk_length 4 --walks_per_node "$R" --max_total_edges_per_query "$B"
        --fixed_real_edges_per_query "$br" --fixed_rw_edges_per_query "$bw")

  # Static baselines (no cap)
  run_case "${ds}_${model}_B${B}_L${L}_naive_aggressive" "${base[@]}"
  run_case "${ds}_${model}_B${B}_L${L}_naive_gpu_recomp" "${base[@]}" --activation_checkpoint_mode all
  run_case "${ds}_${model}_B${B}_L${L}_fixed_cpu_prefetch" "${base[@]}" \
    --activation_checkpoint_mode multi_tier --force_multi_tier_plan cpu_broadcast_prefetch:recompute

  # Automatic multi_tier planner across HBM caps (16G/24G on 24GB GPUs; 16G/24G/32G/40G on 48GB GPUs)
  for lim in $MEM_LIMITS; do
    run_case "${ds}_${model}_B${B}_L${L}_planner_${lim}MiB" "${base[@]}" \
      --activation_checkpoint_mode multi_tier --multi_tier_gpu_memory_limit_mib "$lim"
  done
done

# Example exhaustive tier-layout verification (Table B.1) using tiers=R,K,N syntax (L=4 -> 15 layouts):
# for pol in gpu_persist gpu_ephemeral cpu_rank_local_prefetch cpu_broadcast_prefetch; do
#   for R in 0 1 2 3 4; do
#     for K in $(seq 0 $((4 - R))); do
#       N=$((4 - R - K))
#       run_case "exhaustive_${pol}_R${R}_K${K}_N${N}" \
#         --dataset amazon --model graphormer --n_layers 4 --hidden_dim 64 \
#         --walk_length 4 --walks_per_node 3 --max_total_edges_per_query 8 \
#         --fixed_real_edges_per_query 4 --fixed_rw_edges_per_query 4 \
#         --activation_checkpoint_mode multi_tier --multi_tier_gpu_memory_limit_mib 16000 \
#         --force_multi_tier_plan "${pol}:tiers=${R},${K},${N}"
#     done
#   done
# done
