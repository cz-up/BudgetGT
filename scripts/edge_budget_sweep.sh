#!/usr/bin/env bash
set -euo pipefail

# Examples:
#   scripts/edge_budget_sweep.sh
#   DATASETS="amazon ogbn-arxiv" MAX_TOTAL_EDGES_PER_QUERY=8 scripts/edge_budget_sweep.sh
#   SEEDS="0 1 2 7 42" scripts/edge_budget_sweep.sh

# Space-separated list of seeds to sweep.  Each seed produces an independent
# adaptive run so you can check whether the chosen budget is stable across
# random initialisations / probe samples.
# if you want to run multi model, run following:
# MODELS="gt graphormer" scripts/edge_budget_sweep.sh
SEEDS="${SEEDS:-0}"
# DATASETS="${DATASETS:-cora pubmed}"
# EPOCHS="${EPOCHS:-100}"

MODELS="${MODELS:-graphormer}"
DATASETS="${DATASETS:-ogbn-arxiv ogbn-products genius amazon snap-patents}"
# DATASETS="${DATASETS:-snap-patents}"
# Per-model epoch counts: graphormer converges faster than gt here, so they
# run for different lengths in a single sweep. EPOCHS is the fallback for any
# other model name.
EPOCHS="${EPOCHS:-2000}"
GRAPHORMER_EPOCHS="${GRAPHORMER_EPOCHS:-2000}"
GT_EPOCHS="${GT_EPOCHS:-2000}"

# Model architecture --- aligned with torchgt/node_all_sparse.sh so the two
# codebases use identical hyperparameters for a fair comparison. gt is wider
# (hidden_dim 128) than graphormer (64), exactly as in torchgt.
N_LAYERS="${N_LAYERS:-4}"
FFN_DIM="${FFN_DIM:-256}"
NUM_HEADS="${NUM_HEADS:-8}"
GRAPHORMER_HIDDEN_DIM="${GRAPHORMER_HIDDEN_DIM:-64}"
GT_HIDDEN_DIM="${GT_HIDDEN_DIM:-128}"
EVAL_EVERY="${EVAL_EVERY:-10}"
MAX_TOTAL_EDGES_PER_QUERY="${MAX_TOTAL_EDGES_PER_QUERY:-8}"
FIXED_BUDGET_STEP="${FIXED_BUDGET_STEP:-2}"

WALKS_PER_NODE="${WALKS_PER_NODE:-2}"
WALK_LENGTH="${WALK_LENGTH:-4}"
CKPT_MODE="${CKPT_MODE:-multi_tier}"
# Adaptive warmup: probes start right after LR warmup and the budget freezes as
# soon as a significant, confirmed signal appears (min_gain + confirmation +
# acc-veto; sub-threshold rounds before the first signal do NOT count toward
# patience). The probe start epoch and loss-drop trigger used to be tunable
# here, but both flags were deleted from the parser in 418c60d ("remove loss
# decrease judge logic") — probing now always begins right after LR warmup.

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MASTER_PORT="${MASTER_PORT:-29501}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
# Use the expandable-segments allocator to avoid the "free memory available
# but allocation fails" fragmentation pattern that's common when multi_tier
# tier residues + RW build + real-edge sampling all compete for the same
# caching pool on large graphs. Allow override from caller env via the
# ${VAR:-default} pattern so callers can opt out or set additional flags.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

LOG_DIR="${LOG_DIR:-logs/adaptive_traverse/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${LOG_DIR}"

run_case() {
    local dataset="$1"
    local model="$2"
    local tag="$3"
    shift 3

    local log_file="${LOG_DIR}/${dataset}_${tag}.log"
    local args=(
      main_node_fullgraph_sp.py
      --dataset "${dataset}"
      --model "${model}"
      --epochs "${EPOCHS}"
      --eval_every "${EVAL_EVERY}"
      --n_layers "${N_LAYERS}"
      --num_heads "${NUM_HEADS}"
      --hidden_dim "${HIDDEN_DIM}"
      --ffn_dim "${FFN_DIM}"
      --walks_per_node "${WALKS_PER_NODE}"
      --walk_length "${WALK_LENGTH}"
      --activation_checkpoint_mode "${CKPT_MODE}"
      --max_total_edges_per_query "${MAX_TOTAL_EDGES_PER_QUERY}"
      "$@"
    )
    # EXTRA_ARGS: optional extra flags appended verbatim (word-split), e.g.
    # EXTRA_ARGS="--multi_tier_gpu_memory_limit_mib 24000"
    if [[ -n "${EXTRA_ARGS:-}" ]]; then
      # shellcheck disable=SC2206
      args+=(${EXTRA_ARGS})
    fi

    echo "START ${dataset}/${tag} -> ${log_file}"

    local status=0
    {
      echo "OMP_NUM_THREADS=${OMP_NUM_THREADS} torchrun --standalone --nproc_per_node=${NPROC_PER_NODE} --master_port ${MASTER_PORT} ${args[*]}"
      echo
      # 关键：用 || status=$? 捕获失败，避免 set -e 终止脚本
      torchrun \
        --standalone \
        --nproc_per_node="${NPROC_PER_NODE}" \
        --master_port "${MASTER_PORT}" \
        "${args[@]}" || status=$?
    } > "${log_file}" 2>&1

    if [[ "${status}" -ne 0 ]]; then
      echo "FAIL  ${dataset}/${tag} (exit ${status}) -> ${log_file}"
      echo "${dataset}/${tag}   exit=${status}  ${log_file}" >> "${LOG_DIR}/FAILURES.tsv"
    else
      echo "DONE  ${dataset}/${tag}"
    fi
    return 0   # 永远返回成功，不让外层循环中断
}

for seed in ${SEEDS}; do
    seed_tag="$(printf "seed%s" "${seed}")"

    for dataset in ${DATASETS}; do
      for model in ${MODELS}; do
        # Pick epoch budget and hidden_dim for this model (run_case reads the
        # globals ${EPOCHS} and ${HIDDEN_DIM}). hidden_dim follows torchgt.
        case "${model}" in
          graphormer) EPOCHS="${GRAPHORMER_EPOCHS}"; HIDDEN_DIM="${GRAPHORMER_HIDDEN_DIM}" ;;
          gt)         EPOCHS="${GT_EPOCHS}";         HIDDEN_DIM="${GT_HIDDEN_DIM}" ;;
          *)          HIDDEN_DIM="${GRAPHORMER_HIDDEN_DIM}" ;;  # keep fallback EPOCHS
        esac
        run_case \
          "${dataset}" \
          "${model}" \
          "${model}_${seed_tag}_adp_m${MAX_TOTAL_EDGES_PER_QUERY}_L${WALK_LENGTH}_R${WALKS_PER_NODE}_e${EPOCHS}" \
          --seed "${seed}" --adaptive_edge_budget # --multi_tier_gpu_memory_limit_mib 24000 --force_random_split 

        for ((real_edges = 0; real_edges <= MAX_TOTAL_EDGES_PER_QUERY; real_edges += FIXED_BUDGET_STEP)); do
          rw_edges=$((MAX_TOTAL_EDGES_PER_QUERY - real_edges))
          run_case \
            "${dataset}" \
            "${model}" \
            "${model}_${seed_tag}_r${real_edges}_rw${rw_edges}_m${MAX_TOTAL_EDGES_PER_QUERY}_L${WALK_LENGTH}_R${WALKS_PER_NODE}" \
            --fixed_real_edges_per_query "${real_edges}" \
            --fixed_rw_edges_per_query "${rw_edges}" \
            --fixed_walk_length "${WALK_LENGTH}" \
            --seed "${seed}"
        done
      done
    done
done

echo "Logs: ${LOG_DIR}"
