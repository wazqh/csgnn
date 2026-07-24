#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/data3/qhu/CSGNN
PYTHON=/data3/qhu/csgnn-venv/bin/python
PROTOCOL=configs/csgnn_zinc_mechanism_controls_v1.yaml
RESULT_ROOT=results/zinc/mechanism_controls_v1_k4_r6
CHECKPOINT_ROOT=checkpoints/zinc/mechanism_controls_v1_k4_r6
LOG_ROOT=logs/zinc/mechanism_controls_v1_k4_r6
DRIVER_ROOT="$LOG_ROOT/drivers"
P_WIDE=hop_gine_geodesic_wide
STATIC=hop_gine_geodesic_static_cycle_counts

usage() {
  printf '%s\n' \
    "usage: $0 {preflight|cpu-smoke|p-wide-five|static-five|aggregate-five|p-wide-expansion|analyze-buckets}"
}

if (( $# != 1 )); then
  usage >&2
  exit 2
fi
MODE=$1

cd "$REPO_ROOT"
export PYTHONPATH=/data3/qhu/CSGNN/codes
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/data3/qhu/CSGNN/tmp/tests/matplotlib
mkdir -p "$MPLCONFIGDIR"

preflight_source() {
  : "${CSGNN_MECHANISM_EXPECTED_HEAD:?set CSGNN_MECHANISM_EXPECTED_HEAD to the committed mechanism-control HEAD}"
  : "${CSGNN_MECHANISM_EXPECTED_TREE:?set CSGNN_MECHANISM_EXPECTED_TREE to the committed mechanism-control tree}"
  test "$(git branch --show-current)" = submission/aaai-csgnn-supplement-v1
  test "$(git rev-parse HEAD)" = "$CSGNN_MECHANISM_EXPECTED_HEAD"
  test "$(git rev-parse 'HEAD^{tree}')" = "$CSGNN_MECHANISM_EXPECTED_TREE"
  test -z "$(git status --porcelain=v1 --untracked-files=no)"
}

gpu0_ready() {
  local compute_apps
  local memory_free
  compute_apps=$(nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits)
  if test -n "$(printf '%s' "$compute_apps" | tr -d '[:space:]')"; then
    printf '%s\n' "GPU0_ACTIVE_COMPUTE_PROCESS" >&2
    printf '%s\n' "$compute_apps" >&2
    return 20
  fi
  memory_free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')
  if ! [[ "$memory_free" =~ ^[0-9]+$ ]] || (( memory_free < 30000 )); then
    printf 'GPU0_INSUFFICIENT_FREE_MEMORY memory_free_mib=%s\n' "$memory_free" >&2
    return 21
  fi
  printf 'GPU0_READY memory_free_mib=%s\n' "$memory_free"
}

run_logged() {
  local label=$1
  shift
  mkdir -p "$DRIVER_ROOT"
  local stdout_log="$DRIVER_ROOT/${label}.stdout.log"
  local rc_log="$DRIVER_ROOT/${label}.rc"
  local runner_rc
  local tee_rc
  test ! -e "$stdout_log"
  test ! -e "$rc_log"
  set +e
  "$@" 2>&1 | tee "$stdout_log"
  local -a pipeline_status=("${PIPESTATUS[@]}")
  set -e
  runner_rc=${pipeline_status[0]}
  tee_rc=${pipeline_status[1]}
  printf '%s\n' "$runner_rc" > "$rc_log"
  if (( runner_rc != 0 )); then
    printf 'RUN_FAILED label=%s rc=%s\n' "$label" "$runner_rc" >&2
    exit "$runner_rc"
  fi
  if (( tee_rc != 0 )); then
    printf 'LOG_WRITE_FAILED label=%s rc=%s\n' "$label" "$tee_rc" >&2
    exit 31
  fi
}

run_one() {
  local variant=$1
  local seed=$2
  local conditional=${3:-false}
  local run_dir="$RESULT_ROOT/$variant/seed_$seed"
  local checkpoint_dir="$CHECKPOINT_ROOT/$variant/seed_$seed"
  local lifecycle_log_dir="$LOG_ROOT/$variant/seed_$seed"
  local label="${variant}_seed_${seed}_validation"
  local -a conditional_args=()
  if [[ "$conditional" = true ]]; then
    conditional_args+=(--allow-conditional-expansion)
  fi
  if [[ -f "$run_dir/validation_completion.json" ]]; then
    run_logged "${label}_verify" \
      "$PYTHON" codes/experiments/run_zinc_mechanism_controls_v1.py \
        --verify-validation \
        --protocol "$PROTOCOL" \
        --variant "$variant" \
        --seed "$seed" \
        --device cuda:0 \
        --result-root "$RESULT_ROOT" \
        --checkpoint-root "$CHECKPOINT_ROOT" \
        --log-root "$LOG_ROOT" \
        "${conditional_args[@]}"
    return
  fi
  if [[ -e "$run_dir" || -e "$checkpoint_dir" || -e "$lifecycle_log_dir" || -e "${run_dir}.run.lock" ]]; then
    printf 'PARTIAL_RUN_REQUIRES_MANUAL_AUDIT variant=%s seed=%s\n' "$variant" "$seed" >&2
    exit 30
  fi
  run_logged "$label" \
    "$PYTHON" codes/experiments/run_zinc_mechanism_controls_v1.py \
      --train-validation-only \
      --protocol "$PROTOCOL" \
      --variant "$variant" \
      --seed "$seed" \
      --device cuda:0 \
      --result-root "$RESULT_ROOT" \
      --checkpoint-root "$CHECKPOINT_ROOT" \
      --log-root "$LOG_ROOT" \
      "${conditional_args[@]}"
}

case "$MODE" in
  preflight)
    preflight_source
    "$PYTHON" codes/experiments/run_zinc_mechanism_controls_v1.py --describe
    "$PYTHON" codes/experiments/run_zinc_mechanism_controls_v1.py --preflight --device cpu
    gpu0_ready
    ;;
  cpu-smoke)
    "$PYTHON" codes/experiments/run_zinc_mechanism_controls_v1.py \
      --cpu-smoke --protocol "$PROTOCOL" --device cpu
    ;;
  p-wide-five)
    preflight_source
    gpu0_ready
    export CUDA_VISIBLE_DEVICES=0
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    for seed in 0 1 2 3 4; do
      run_one "$P_WIDE" "$seed"
    done
    run_logged p_wide_five_seed_gate \
      "$PYTHON" codes/scripts/aggregate_zinc_mechanism_controls_v1.py \
        p-wide-five --protocol "$PROTOCOL"
    ;;
  static-five)
    preflight_source
    gpu0_ready
    export CUDA_VISIBLE_DEVICES=0
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    for seed in 0 1 2 3 4; do
      run_one "$STATIC" "$seed"
    done
    run_logged mechanism_controls_five_seed_aggregate \
      "$PYTHON" codes/scripts/aggregate_zinc_mechanism_controls_v1.py \
        five --protocol "$PROTOCOL"
    ;;
  aggregate-five)
    preflight_source
    "$PYTHON" codes/scripts/aggregate_zinc_mechanism_controls_v1.py \
      p-wide-five --protocol "$PROTOCOL"
    "$PYTHON" codes/scripts/aggregate_zinc_mechanism_controls_v1.py \
      five --protocol "$PROTOCOL"
    ;;
  p-wide-expansion)
    preflight_source
    gpu0_ready
    export CUDA_VISIBLE_DEVICES=0
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    for seed in 5 6 7 8 9; do
      run_one "$P_WIDE" "$seed" true
    done
    run_logged p_wide_ten_seed_aggregate \
      "$PYTHON" codes/scripts/aggregate_zinc_mechanism_controls_v1.py \
        p-wide-ten --protocol "$PROTOCOL"
    ;;
  analyze-buckets)
    preflight_source
    gpu0_ready
    export CUDA_VISIBLE_DEVICES=0
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    run_logged cycle_bucket_analysis \
      "$PYTHON" codes/scripts/analyze_zinc_cycle_buckets_v1.py \
        --protocol "$PROTOCOL" \
        --device cuda:0
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
