#!/usr/bin/env bash
# Chapter 4: Fixed-Policy Failure Modes vs. Planner (reviewer-rebuttal grid)
#
# Runs four conditions on an identical (dataset x split x B x mem-limit) grid
# so a single summary CSV supports the "no fixed policy survives every regime;
# the planner matches the per-configuration oracle" claim:
#
#   naive_aggressive    : all-retain activations + GPU edge construction.
#                         Fastest when it fits; OOMs on large graphs/budgets.
#   naive_conservative  : all-recompute + CPU construction.
#                         Always fits; up to 3x slower on real-heavy splits.
#   naive_gpu_recompute : all-recompute + GPU construction — the "obvious"
#                         reviewer baseline (memory-safe AND fast build).
#                         Fails in three regimes:
#                         (1) feasibility: GPU build transient scales with E;
#                             under a 16 GB limit amazon's ~18.7 GiB build
#                             OOMs / silently degrades to CPU sampling;
#                         (2) overlap: on RW-heavy splits CPU prefetch hides
#                             the build behind model compute (~40 ms serial),
#                             beating the GPU build's serial 0.7-2.5 s;
#                         (3) headroom: all-recompute wastes free HBM that
#                             retain tiers convert into ~18% faster backward.
#   planner             : --activation_checkpoint_mode multi_tier (ours).
#
# The GPU memory limit is passed to every condition.  The allocator cap is
# currently enforced by the multi-tier path; fixed baselines are still judged
# against the requested limit by their measured peak memory.
#
# Two modes:
#   (default)  Paper mode — only runs what §5.6 needs (Table 1, Table 2,
#              Figure split-sweep).  ~84 cases per seed.
#   --all      Full exploration grid including extra datasets (ogbn-products),
#              extra conditions (naive_aggressive/conservative), B=16 OOM
#              test, and all splits for every dataset.  ~720 cases per seed.
#
# Usage:
#   scripts/planner_vs_fixed_policy.sh            # paper mode (default)
#   scripts/planner_vs_fixed_policy.sh --all      # full grid
#   DATASETS="amazon" scripts/planner_vs_fixed_policy.sh   # env overrides still work

set -uo pipefail

# ── mode selection ───────────────────────────────────────────────────────────
SWEEP_MODE="paper"
for _arg in "$@"; do
  case "${_arg}" in
    --all)   SWEEP_MODE="all" ;;
    --paper) SWEEP_MODE="paper" ;;
  esac
done

if [[ "${SWEEP_MODE}" == "all" ]]; then
  _DEF_DATASETS="amazon snap-patents ogbn-products"
  _DEF_CONDITIONS="naive_aggressive naive_conservative naive_gpu_recompute fixed_cpu_prefetch planner"
  _DEF_SPLITS="0,8 4,4 8,0"
  _DEF_LARGE_BUDGET="16"
else
  _DEF_DATASETS="amazon snap-patents"
  _DEF_CONDITIONS="naive_gpu_recompute fixed_cpu_prefetch planner"
  _DEF_SPLITS="4,4"
  _DEF_LARGE_BUDGET=""
fi

DATASETS="${DATASETS:-${_DEF_DATASETS}}"
SEEDS="${SEEDS:-42}"
SP_SIZE="${SP_SIZE:-4}"
MODELS="${MODELS:-${MODEL:-graphormer gt}}"
GRAPHORMER_HIDDEN_DIM="${GRAPHORMER_HIDDEN_DIM:-64}"
GT_HIDDEN_DIM="${GT_HIDDEN_DIM:-128}"
_HIDDEN_DIM_OVERRIDE="${HIDDEN_DIM:-}"
# 20 epochs: the planner's ACTIVE plan kicks in around epoch 10-11 and
# needs 1 transition epoch.  20 epochs leaves ≥8 clean steady-state
# epochs after the transition.
EPOCHS="${EPOCHS:-20}"
EVAL_EVERY="${EVAL_EVERY:-1000000}"

WALK_LENGTH="${WALK_LENGTH:-4}"
WALKS_PER_NODE="${WALKS_PER_NODE:-2}"

BUDGET="${BUDGET:-8}"
SPLITS="${SPLITS:-${_DEF_SPLITS}}"
LARGE_BUDGET="${LARGE_BUDGET:-${_DEF_LARGE_BUDGET}}"

# GPU memory limits (MiB) to emulate smaller cards; 0 = physical (24 GB).
# 16000 makes amazon's GPU edge-build transient (~18.7 GiB) infeasible while
# the model itself still fits — isolating the construction-feasibility regime.
MEM_LIMITS_MIB="${MEM_LIMITS_MIB:-16000 24000 40000}"

CONDITIONS="${CONDITIONS:-${_DEF_CONDITIONS}}"

# Transformer layers to sweep.  Default = single value (4) so existing runs
# are unchanged.  Set N_LAYERS="4 8 12" to test the overlap-hiding claim:
# deeper models have longer compute windows, making CPU prefetch more likely
# to be fully hidden — the planner detects this and switches policy accordingly.
N_LAYERS="${N_LAYERS:-4 8}"

# The planner needs warmup + 4 calibration epochs before the ACTIVE plan, so
# it runs longer; steady-state timing is extracted from the LAST
# STEADY_EPOCHS epochs for every condition (fair comparison, and it keeps the
# planner's calibration epochs out of its average).
PLANNER_EPOCHS="${PLANNER_EPOCHS:-20}"
STEADY_EPOCHS="${STEADY_EPOCHS:-5}"

AMP_DTYPE="${AMP_DTYPE:-none}"
DIST_TIMEOUT_MINUTES="${DIST_TIMEOUT_MINUTES:-30}"
RUN_TIMEOUT_MINUTES="${RUN_TIMEOUT_MINUTES:-0}"   # 0 = no wall-clock timeout
SKIP_PREDICTABLE_OOM="${SKIP_PREDICTABLE_OOM:-0}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-30100}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
CPU_THREADS="${CPU_THREADS:-${OMP_NUM_THREADS:-16}}"
LOG_DIR="${LOG_DIR:-logs/planner_vs_fixed_policy/$(date +%Y%m%d_%H%M%S)}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export OMP_NUM_THREADS="${CPU_THREADS}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "${LOG_DIR}"
SUMMARY_CSV="${LOG_DIR}/summary.csv"
SUMMARY_MD="${LOG_DIR}/summary.md"
CURRENT_RUN_PID=""

kill_process_tree() {
  local pid="$1"
  local signal="${2:-TERM}"
  [[ -n "${pid}" ]] || return 0

  if command -v pgrep >/dev/null 2>&1; then
    local child
    while IFS= read -r child; do
      [[ -n "${child}" ]] && kill_process_tree "${child}" "${signal}"
    done < <(pgrep -P "${pid}" 2>/dev/null || true)
  fi

  kill "-${signal}" "${pid}" 2>/dev/null || true
}

abort_sweep() {
  local signal="${1:-INT}"
  echo "[abort] received ${signal}; terminating current run and stopping sweep." >&2
  trap - INT TERM

  if [[ -n "${CURRENT_RUN_PID:-}" ]]; then
    kill_process_tree "${CURRENT_RUN_PID}" TERM
    sleep 2
    kill_process_tree "${CURRENT_RUN_PID}" KILL
  fi

  exit 130
}

trap 'abort_sweep INT' INT
trap 'abort_sweep TERM' TERM

echo "dataset,model,total_budget,real_budget,rw_budget,sp_size,n_layers,mem_limit_mib,condition,seed,"\
"exit_code,valid_run,oom_count,planner_edge_policy,"\
"tiers_recompute,tiers_keep_mha,tiers_retain,"\
"avg_epoch_s,avg_fwd_s,avg_bwd_s,avg_rw_s,"\
"peak_alloc_mib,peak_reserved_mib,"\
"log_file" \
  > "${SUMMARY_CSV}"

# ── metric extraction ─────────────────────────────────────────────────────────

extract_timing() {
  # Detect "Synced ACTIVE plan:" in the log (appears in planner and
  # fixed_cpu_prefetch runs), skip the transition epoch after it, and
  # average the last STEADY_EPOCHS clean epochs.
  # For naive_gpu_recompute (no marker): average the last STEADY_EPOCHS epochs.
  local f="$1"
  awk -v N="${STEADY_EPOCHS}" '
    /Synced ACTIVE plan:/ { mark_next = 1 }
    /^Epoch [0-9]+ \|/ {
      match($0, /\| t=([0-9.]+)s/, tot);
      match($0, /fwd=([0-9.]+)s/, fwd);
      match($0, /bwd=([0-9.]+)s/, bwd);
      match($0, /rw=([0-9.]+)s/, rw);
      if (tot[1]+0 > 0) {
        n++; T[n]=tot[1]; F[n]=fwd[1]; B[n]=bwd[1]; R[n]=rw[1];
        if (mark_next) { mark_next = 0; trans_epoch = n; first_steady = n + 1 }
      }
    }
    END {
      if (first_steady > 0 && first_steady <= n) {
        avail = n - first_steady + 1
        k = (avail < N) ? avail : N
      } else if (first_steady > n && trans_epoch > 0) {
        # Transition was the last epoch — average N epochs before it
        usable = trans_epoch - 1
        k = (usable < N) ? usable : N
        first_steady = 1
        n = trans_epoch - 1
      } else {
        k = (n < N) ? n : N
        first_steady = 1
      }
      start = n - k + 1
      if (start < first_steady) start = first_steady
      k = n - start + 1
      for (i = start; i <= n; i++) {
        st += T[i]; sf += F[i]; sb += B[i]; sr += R[i];
      }
      printf "%.3f,%.3f,%.3f,%.3f",
        (k>0?st/k:0), (k>0?sf/k:0), (k>0?sb/k:0), (k>0?sr/k:0);
    }
  ' "${f}"
}

extract_planner_policy() {
  # For planner runs: the final ACTIVE edge policy (last switch wins).
  # For fixed conditions the caller passes through "fixed".
  local f="$1"
  awk '
    /\[multi_tier\] edge_index_global cached on GPU/ { ep = "gpu_persist"; }
    /Applying edge_policy=/ {
      match($0, /edge_policy=([a-z_]+)/, arr); ep = arr[1];
    }
    END { printf "%s", (ep == "" ? "unknown" : ep); }
  ' "${f}"
}

extract_retention_tiers() {
  # For planner runs: parse the committed ACTIVE plan's per-tier layer counts.
  # Output: R,K,N  (recompute, keep_mha, retain).
  local f="$1"
  local line
  line=$(grep '\[MultiTierManager\] ACTIVE plan:' "${f}" | tail -1)
  if [[ -z "${line}" ]]; then
    printf "0,0,0"
    return
  fi
  local r k n
  r=$(echo "${line}" | grep -oP "'recompute': \K[0-9]+" || echo 0)
  k=$(echo "${line}" | grep -oP "'keep_mha': \K[0-9]+" || echo 0)
  n=$(echo "${line}" | grep -oP "'retain': \K[0-9]+" || echo 0)
  printf "%s,%s,%s" "${r:-0}" "${k:-0}" "${n:-0}"
}

extract_peak_gpu() {
  local f="$1"
  awk '
    /rank [0-9]+: allocated=/ {
      split($0,a,"allocated="); split(a[2],b," ");
      split($0,c,"reserved=");  split(c[2],d," ");
      if (b[1]+0>ma) ma=b[1]+0; if (d[1]+0>mr) mr=d[1]+0;
    }
    /Peak GPU memory: allocated=/ {
      split($0,a,"allocated="); split(a[2],b," ");
      split($0,c,"reserved=");  split(c[2],d," ");
      if (b[1]+0>ma) ma=b[1]+0; if (d[1]+0>mr) mr=d[1]+0;
    }
    END { printf "%.1f,%.1f", ma+0, mr+0; }
  ' "${f}"
}

extract_markers() {
  local f="$1"
  awk '
    /OutOfMemory|CUDA out of memory|out_of_memory/ { oom++; }
    /^Epoch [0-9]+/ { epochs++; }
    END { printf "%d,%d", oom+0, epochs+0; }
  ' "${f}"
}

run_with_optional_timeout() {
  local timeout_minutes="$1"
  shift
  local cmd=("$@")

  if [[ "${timeout_minutes}" =~ ^[0-9]+$ && "${timeout_minutes}" -gt 0 ]]; then
    if command -v timeout >/dev/null 2>&1; then
      echo "[timeout] wall-clock limit: ${timeout_minutes}m"
      cmd=(timeout --kill-after=60s "${timeout_minutes}m" "$@")
    elif command -v gtimeout >/dev/null 2>&1; then
      echo "[timeout] wall-clock limit: ${timeout_minutes}m"
      cmd=(gtimeout --kill-after=60s "${timeout_minutes}m" "$@")
    else
      echo "[timeout] requested (${timeout_minutes}m), but timeout/gtimeout was not found; running without a wall-clock limit."
    fi
  fi

  "${cmd[@]}" &
  CURRENT_RUN_PID=$!
  wait "${CURRENT_RUN_PID}"
  local rc=$?
  CURRENT_RUN_PID=""
  return "${rc}"
}

should_skip_predictable_oom() {
  local dataset="$1"
  local total_budget="$2"
  local condition="$3"
  local mem_limit="$4"
  local n_layers="$5"

  [[ "${SKIP_PREDICTABLE_OOM}" == "1" ]] || return 1
  [[ "${MODEL}" == "graphormer" ]] || return 1
  [[ "${dataset}" == "amazon" ]] || return 1
  [[ "${condition}" == "naive_aggressive" ]] || return 1
  [[ "${n_layers}" -ge 8 ]] || return 1
  [[ "${total_budget}" -ge 16 ]] || return 1
  [[ "${mem_limit}" -gt 0 && "${mem_limit}" -le 16000 ]] || return 1
  return 0
}

write_md() {
  {
    echo "# Ch4 Fixed Policies vs Planner (reviewer-rebuttal grid)"
    echo
    echo "- Log dir: \`${LOG_DIR}\`"
    echo "- Model: \`${MODEL}\`, SP: \`${SP_SIZE}\`"
    echo "- Datasets: \`${DATASETS}\`"
    echo "- Conditions: \`${CONDITIONS}\`"
    echo "- Mem limits (MiB, 0=physical): \`${MEM_LIMITS_MIB}\`"
    echo "- Run timeout (minutes, 0=disabled): \`${RUN_TIMEOUT_MINUTES}\`"
    echo "- Steady-state timing: mean of last ${STEADY_EPOCHS} epochs"
    echo
    echo "Reading guide: for each (dataset, B, split, mem) row group, the"
    echo "planner row should match the best valid fixed row (oracle), while"
    echo "each fixed condition should fail (valid=no) or lag in at least one"
    echo "row group."
    echo
    echo "| dataset | model | B | real | rw | L | mem | condition | policy | R/K/N | valid | OOM | epoch_s | bwd_s | peak_res_MiB |"
    echo "|---|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|"
    tail -n +2 "${SUMMARY_CSV}" | while IFS=, read -r \
        ds mdl bud real rw sp nl mem cond seed rc valid oom policy tr tk tn ep fwd bwd rw_t pa pr log; do
      echo "| ${ds} | ${mdl} | ${bud} | ${real} | ${rw} | ${nl} | ${mem} | ${cond} | ${policy} | ${tr}/${tk}/${tn} | ${valid} | ${oom} | ${ep} | ${bwd} | ${pr} |"
    done
  } > "${SUMMARY_MD}"
}

write_paper_tables() {
  # Generate paper-ready tables for §5.6 (Effectiveness of Planner).
  #   Table 1  – pivoted by condition (gpurec / cpu-pf / planner)
  #   Table 2  – planner retention plans at L=8
  #   Figure   – split-sweep data normalised to cpu-pf
  local out="${LOG_DIR}/paper_tables.md"
  local csv="${SUMMARY_CSV}"
  local mem_16="${MEM_16GIB:-16000}"

  {
    echo "# §5.6 Paper Tables (auto-generated)"
    echo
    echo "Source: \`${csv}\`"
    echo

    # ── Table 1 ────────────────────────────────────────────────────────────────
    echo "## Table 1 — Per-epoch time (s) at ${mem_16} MiB budget"
    echo "(B=8, SP=${SP_SIZE}, (b_r,b_w)=(4,4)).  OOM = peak_reserved > budget."
    echo
    echo "| Model | Dataset | L | gpurec | cpu-pf | planner |"
    echo "|---|---|---:|---:|---:|---:|"
    sort -t, -k2,2 -k1,1 -k7,7n "${csv}" | awk -F, -v mlim="${mem_16}" '
      /^dataset/ { next }
      $3==8 && $4==4 && $5==4 && $8==mlim {
        key=$2 "\t" $1 "\t" $7
        ep=$18+0; pr=$23+0; ok=($12=="yes")
        if ($9=="naive_gpu_recompute") {
          v[key,"g"] = (pr>mlim+0 || !ok) ? "OOM" : sprintf("%.1f",ep)
        } else if ($9=="fixed_cpu_prefetch") {
          v[key,"c"] = ok ? sprintf("%.1f",ep) : "FAIL"
        } else if ($9=="planner") {
          v[key,"p"] = ok ? sprintf("%.1f",ep) : "FAIL"
        }
        if (!(key in seen)) { seen[key]=1; ord[++n]=key }
      }
      END {
        for(i=1;i<=n;i++){
          k=ord[i]; split(k,a,"\t")
          m=(a[1]=="graphormer")?"Graph.":"GT"
          d=a[2]; if(d=="amazon") d="Amazon"; else if(d=="snap-patents") d="snap-pat."
          g=(k,"g") in v ? v[k,"g"] : "—"
          c=(k,"c") in v ? v[k,"c"] : "—"
          p=(k,"p") in v ? v[k,"p"] : "—"
          printf "| %s | %s | %s | %s | %s | %s |\n",m,d,a[3],g,c,p
        }
      }'

    echo
    # ── Table 2 ────────────────────────────────────────────────────────────────
    echo "## Table 2 — Planner retention plans at L=8"
    echo "(B=8, (b_r,b_w)=(4,4)).  R/K/N = recompute / keep-MHA / retain."
    echo "CL = CPU-local, GE = GPU-ephemeral, GP = GPU-persistent."
    echo
    echo "| Dataset | Model | HBM (MiB) | Edge | R/K/N | Epoch (s) | Bwd (s) |"
    echo "|---|---|---:|---|---|---:|---:|"
    sort -t, -k1,1r -k2,2 -k8,8n "${csv}" | awk -F, '
      /^dataset/ { next }
      $9=="planner" && $7==8 && $3==8 && $4==4 && $5==4 && $12=="yes" {
        pol=$14
        if      (pol~/gpu_persist/)   e="GP"
        else if (pol~/gpu_ephemeral/) e="GE"
        else if (pol~/cpu/)           e="CL"
        else                          e=pol
        d=$1; if(d=="amazon") d="Amazon"; else if(d=="snap-patents") d="snap-pat."
        m=($2=="graphormer")?"Graph.":"GT"
        printf "| %s | %s | %s | %s | %s/%s/%s | %.1f | %.2f |\n",d,m,$8,e,$15,$16,$17,$18,$20
      }'

    echo
    # ── Figure data ────────────────────────────────────────────────────────────
    echo "## Figure — Split sweep (Amazon, L=8, B=8, ${mem_16} MiB)"
    echo "Norm = epoch / cpu-pf; < 1.0 is faster."
    echo
    echo "| Model | Split (r,rw) | gpurec | cpu-pf | planner | gpurec_norm | planner_norm |"
    echo "|---|---|---:|---:|---:|---:|---:|"
    awk -F, -v mlim="${mem_16}" '
      /^dataset/ { next }
      $1=="amazon" && $7==8 && $3==8 && $8==mlim && \
      ($9=="naive_gpu_recompute"||$9=="fixed_cpu_prefetch"||$9=="planner") {
        key=$2 "\t" $4","$5
        ep=$18+0; pr=$23+0; ok=($12=="yes")
        if ($9=="naive_gpu_recompute") {
          if (pr>mlim+0||!ok) { v[key,"g"]="OOM"; r[key,"g"]=0 }
          else                { v[key,"g"]=sprintf("%.1f",ep); r[key,"g"]=ep }
        } else if ($9=="fixed_cpu_prefetch") {
          v[key,"c"]=sprintf("%.1f",ep); r[key,"c"]=ep
          ref[key]=ep
        } else if ($9=="planner") {
          v[key,"p"]=ok?sprintf("%.1f",ep):"FAIL"; r[key,"p"]=ep
        }
        if (!(key in seen)) { seen[key]=1; ord[++n]=key }
      }
      END {
        for(i=1;i<=n;i++){
          k=ord[i]; split(k,a,"\t")
          m=(a[1]=="graphormer")?"Graph.":"GT"; s=a[2]
          g=(k,"g") in v?v[k,"g"]:"—"; c=(k,"c") in v?v[k,"c"]:"—"; p=(k,"p") in v?v[k,"p"]:"—"
          rf=(k in ref && ref[k]>0)?ref[k]:0
          gn=(rf>0 && r[k,"g"]>0)?sprintf("%.2f",r[k,"g"]/rf):"—"
          pn=(rf>0 && r[k,"p"]>0)?sprintf("%.2f",r[k,"p"]/rf):"—"
          if (g=="OOM") gn="OOM"
          printf "| %s | %s | %s | %s | %s | %s | %s |\n",m,s,g,c,p,gn,pn
        }
      }' "${csv}"

  } > "${out}"
  echo "Paper tables : ${out}"
}

# ── condition → training args ─────────────────────────────────────────────────

condition_args() {
  # Sets CKPT_ARGS and EDGE_ARGS arrays based on condition name.
  local cond="$1"
  CKPT_ARGS=()
  EDGE_ARGS=()
  case "${cond}" in
    naive_aggressive)
      # All-retain activations (no recomputation) + GPU edge construction.
      # Maximum performance when it fits; will OOM on large B or tight HBM.
      # No --activation_checkpoint_mode flag = default "none" (retain all).
      EDGE_ARGS=(--edge_build_device gpu)
      ;;
    naive_conservative)
      # All-recompute activations + SERIAL CPU edge construction (no prefetch
      # overlap): each epoch builds edges on the CPU on the critical path, then
      # trains.  This is the naive "build on CPU, then train" baseline — the
      # overlap/prefetch optimization is reserved for the planner, so the
      # baseline does not borrow it.
      CKPT_ARGS=(--activation_checkpoint_mode all)
      EDGE_ARGS=(--edge_build_device cpu --disable_edge_prefetch)
      ;;
    naive_gpu_recompute)
      # All-recompute + GPU construction: the "obvious" reviewer baseline.
      # Memory-safe on the model side and fast construction — but fails on
      # (1) build-transient feasibility, (2) overlap, (3) wasted headroom.
      CKPT_ARGS=(--activation_checkpoint_mode all)
      EDGE_ARGS=(--edge_build_device gpu)
      ;;
    fixed_cpu_prefetch)
      # CPU broadcast-prefetch construction + all-recompute, as a FIXED plan
      # (planner bypassed via --force_multi_tier_plan; no probing, no tier
      # search).  Isolates the overlap mechanism in a fixed-vs-fixed
      # comparison against naive_gpu_recompute: same all-recompute
      # activations, but construction is hidden behind the previous step's
      # compute instead of sitting serially on the GPU critical path.
      CKPT_ARGS=(
        --activation_checkpoint_mode multi_tier
        --force_multi_tier_plan cpu_broadcast_prefetch:recompute
      )
      EDGE_ARGS=()
      ;;
    planner)
      # Ours: joint edge-policy + activation-tier planning.
      CKPT_ARGS=(--activation_checkpoint_mode multi_tier)
      EDGE_ARGS=()
      ;;
    *)
      echo "Unknown condition: ${cond}" >&2; exit 1 ;;
  esac
}

# ── run_case ──────────────────────────────────────────────────────────────────

case_id=0

run_case() {
  local dataset="$1"
  local total_budget="$2"
  local real_budget="$3"
  local rw_budget="$4"
  local condition="$5"
  local seed="$6"
  local mem_limit="$7"
  local n_layers="$8"

  condition_args "${condition}"

  local epochs="${EPOCHS}"
  [[ "${condition}" == "planner" || "${condition}" == "fixed_cpu_prefetch" ]] \
    && epochs="${PLANNER_EPOCHS}"

  case_id=$((case_id + 1))
  local master_port=$((MASTER_PORT_BASE + case_id))
  local tag="${dataset}_${MODEL}_B${total_budget}_r${real_budget}_rw${rw_budget}_sp${SP_SIZE}_L${n_layers}_mem${mem_limit}_${condition}_seed${seed}"
  local log_file="${LOG_DIR}/${tag}.log"

  if should_skip_predictable_oom "${dataset}" "${total_budget}" "${condition}" "${mem_limit}" "${n_layers}"; then
    echo "SKIP   ${tag}  predictable_oom"
    {
      echo "[skip] predictable OOM/high-risk hang:"
      echo "dataset=${dataset} model=${MODEL} B=${total_budget} L=${n_layers} mem=${mem_limit} condition=${condition}"
      echo "Set SKIP_PREDICTABLE_OOM=0 to force this case."
    } > "${log_file}"
    echo "${dataset},${MODEL},${total_budget},${real_budget},${rw_budget},${SP_SIZE},${n_layers},${mem_limit},"\
"${condition},${seed},125,no,1,fixed,0,0,0,0.000,0.000,0.000,0.000,0.0,0.0,${log_file}" \
      >> "${SUMMARY_CSV}"
    write_md
    return 0
  fi

  local extra_args=()
  [[ -n "${EXTRA_ARGS}" ]] && read -r -a extra_args <<< "${EXTRA_ARGS}"

  local args=(
    main_node_fullgraph_sp.py
    --dataset           "${dataset}"
    --model             "${MODEL}"
    --n_layers          "${n_layers}"
    --hidden_dim        "${HIDDEN_DIM}"
    --epochs            "${epochs}"
    --eval_every        "${EVAL_EVERY}"
    --seed              "${seed}"
    --sequence-parallel-size "${SP_SIZE}"
    --distributed-timeout-minutes "${DIST_TIMEOUT_MINUTES}"
    --walk_length       "${WALK_LENGTH}"
    --walks_per_node    "${WALKS_PER_NODE}"
    --fixed_real_edges_per_query "${real_budget}"
    --fixed_rw_edges_per_query   "${rw_budget}"
    --fixed_walk_length "${WALK_LENGTH}"
    --max_total_edges_per_query  "${total_budget}"
    --multi_tier_gpu_memory_limit_mib "${mem_limit}"
    --amp_dtype         "${AMP_DTYPE}"
    "${CKPT_ARGS[@]}"
    "${EDGE_ARGS[@]}"
    "${extra_args[@]}"
  )

  echo "START  ${tag}"
  local t0; t0=$(date +%s)
  {
    echo "OMP_NUM_THREADS=${CPU_THREADS}  condition=${condition}"
    echo "ckpt_args=${CKPT_ARGS[*]:-<none>}  edge_args=${EDGE_ARGS[*]}"
    echo "torchrun --nnodes=1 --nproc_per_node=${SP_SIZE} --master_addr=${MASTER_ADDR} --master_port=${master_port} ${args[*]}"
    echo
    run_with_optional_timeout "${RUN_TIMEOUT_MINUTES}" \
      torchrun \
      --nnodes=1 \
      --node_rank=0 \
      --nproc_per_node="${SP_SIZE}" \
      --master_addr="${MASTER_ADDR}" \
      --master_port="${master_port}" \
      "${args[@]}"
  } > "${log_file}" 2>&1
  local rc=$?

  if [[ "${rc}" -eq 130 || "${rc}" -eq 143 ]]; then
    echo "INTERRUPTED ${tag}  rc=${rc}"
    exit "${rc}"
  fi

  local timing;  timing=$(extract_timing "${log_file}")
  local gpu;     gpu=$(extract_peak_gpu "${log_file}")
  local markers; markers=$(extract_markers "${log_file}")
  local oom_cnt epochs_done valid=no
  IFS=, read -r oom_cnt epochs_done <<< "${markers}"
  # valid = the run COMPLETED (rc==0, trained epochs).  OOM markers in the log
  # are reported separately via oom_count: for the planner a recovered OOM
  # (fallback + re-plan, then training completes) is correct behaviour, not a
  # failure; for fixed conditions a recovered OOM means silent degradation
  # (e.g. GPU sampling fell back to CPU) — visible as oom_count>0 + slower
  # epochs.  Fatal OOMs surface as rc!=0 and stay invalid.
  [[ "${rc}" -eq 0 && "${epochs_done}" -gt 0 ]] && valid=yes

  local policy="fixed" tiers="0,0,0"
  if [[ "${condition}" == "planner" ]]; then
    policy=$(extract_planner_policy "${log_file}")
    tiers=$(extract_retention_tiers "${log_file}")
  fi

  echo "${dataset},${MODEL},${total_budget},${real_budget},${rw_budget},${SP_SIZE},${n_layers},${mem_limit},"\
"${condition},${seed},${rc},${valid},${oom_cnt},${policy},${tiers},${timing},${gpu},${log_file}" \
    >> "${SUMMARY_CSV}"

  local ep_s; ep_s=$(echo "${timing}" | cut -d, -f1)
  if [[ "${rc}" -eq 0 && "${oom_cnt}" -eq 0 ]]; then
    echo "DONE   ${tag}  valid=${valid}  epoch=${ep_s}s  gpu_res=$(echo "${gpu}"|cut -d,  -f2)MiB"
  else
    echo "FAIL   ${tag}  rc=${rc}  oom=${oom_cnt}  valid=${valid}"
  fi
  write_md
}

resolve_hidden_dim() {
  if [[ -n "${_HIDDEN_DIM_OVERRIDE}" ]]; then
    HIDDEN_DIM="${_HIDDEN_DIM_OVERRIDE}"
  else
    case "${MODEL}" in
      gt) HIDDEN_DIM="${GT_HIDDEN_DIM}" ;;
      *)  HIDDEN_DIM="${GRAPHORMER_HIDDEN_DIM}" ;;
    esac
  fi
}

# ── main sweep ────────────────────────────────────────────────────────────────

echo "Sweep mode : ${SWEEP_MODE}"
echo "Datasets   : ${DATASETS}"
echo "Models     : ${MODELS}"
echo "Conditions : ${CONDITIONS}"
echo "Splits     : ${SPLITS}"
echo "Layers     : ${N_LAYERS}"
echo "Mem limits : ${MEM_LIMITS_MIB}"
echo "Large B    : ${LARGE_BUDGET:-<disabled>}"
echo

for MODEL in ${MODELS}; do
  resolve_hidden_dim

  for seed in ${SEEDS}; do
    for mem_limit in ${MEM_LIMITS_MIB}; do
      for n_layers in ${N_LAYERS}; do
        for dataset in ${DATASETS}; do
          for cond in ${CONDITIONS}; do

            # Primary: B=8, vary split composition
            for split in ${SPLITS}; do
              real_budget="${split%%,*}"
              rw_budget="${split##*,}"
              run_case "${dataset}" "${BUDGET}" "${real_budget}" "${rw_budget}" "${cond}" "${seed}" "${mem_limit}" "${n_layers}"
            done

            # OOM test: large budget B=16 with balanced split
            if [[ -n "${LARGE_BUDGET}" ]]; then
              real_b=$(( (LARGE_BUDGET + 1) / 2 ))
              rw_b=$(( LARGE_BUDGET / 2 ))
              run_case "${dataset}" "${LARGE_BUDGET}" "${real_b}" "${rw_b}" "${cond}" "${seed}" "${mem_limit}" "${n_layers}"
            fi

          done
        done
      done
    done
  done
done

# ── paper-mode: Figure split sweep (Amazon-only extras) ──────────────────────
# Table 1 & Table 2 only need split=(4,4), already covered by the main grid.
# The Figure needs the full split sweep but only for Amazon, L=8, mem=16000.
# In --all mode the main grid already runs all splits, so this is a no-op.

if [[ "${SWEEP_MODE}" == "paper" ]]; then
  _FIG_EXTRA_SPLITS="0,8 8,0"
  _FIG_DATASET="amazon"
  _FIG_LAYERS="8"
  _FIG_MEM="16000"

  echo
  echo "── Figure split sweep (${_FIG_DATASET}, L=${_FIG_LAYERS}, mem=${_FIG_MEM}) ──"

  for MODEL in ${MODELS}; do
    resolve_hidden_dim
    for seed in ${SEEDS}; do
      for cond in ${CONDITIONS}; do
        for split in ${_FIG_EXTRA_SPLITS}; do
          real_budget="${split%%,*}"
          rw_budget="${split##*,}"
          run_case "${_FIG_DATASET}" "${BUDGET}" "${real_budget}" "${rw_budget}" "${cond}" "${seed}" "${_FIG_MEM}" "${_FIG_LAYERS}"
        done
      done
    done
  done
fi

write_md
write_paper_tables
echo
echo "Sweep mode  : ${SWEEP_MODE}"
echo "Summary CSV : ${SUMMARY_CSV}"
echo "Summary MD  : ${SUMMARY_MD}"
echo "Paper tables: ${LOG_DIR}/paper_tables.md"
