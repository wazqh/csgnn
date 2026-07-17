#!/usr/bin/env bash
set -euo pipefail

cd /data3/qhu/CSGNN

export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=/data3/qhu/CSGNN/codes
export PYTHONUNBUFFERED=1

: "${CSGNN_EXPANSION_EXPECTED_HEAD:?set CSGNN_EXPANSION_EXPECTED_HEAD to the committed expansion HEAD}"
: "${CSGNN_EXPANSION_EXPECTED_TREE:?set CSGNN_EXPANSION_EXPECTED_TREE to the committed expansion tree}"

PYTHON=/data3/qhu/csgnn-venv/bin/python
PROTOCOL=configs/csgnn_zinc_scientific_recovery_expansion_v1.yaml
RECOVERY_PROTOCOL=configs/csgnn_zinc_scientific_recovery_v1.yaml
RESULT_ROOT=results/zinc/scientific_recovery_v1_k4_r6
CHECKPOINT_ROOT=checkpoints/zinc/scientific_recovery_v1_k4_r6
LOG_ROOT=logs/zinc/scientific_recovery_v1_k4_r6
DRIVER_ROOT="$LOG_ROOT/expansion_drivers"
SUMMARY="$RESULT_ROOT/ten_seed_validation_summary.json"
EXPECTED_PARENT=e48a4f71df3969231ad4cea73f27a1f031742047
EXPECTED_PROTOCOL_SHA256=6dce3132e83c4e6a14d47549b9de9e1f11d3af46f81d12df1c813995f4f41d3f
EXPECTED_RECOVERY_PROTOCOL_SHA256=363e95dc2264e2dd4844b7c374fec2f032ebfd6bc6ad9de594e887304caf64b6
EXPECTED_PRIMARY_DECISION_SHA256=3a62f91c6524cc86a4e8fda7b21d5c05925e18829defa378f959f2d72590f956

test "$(git branch --show-current)" = experiment/zinc-scientific-recovery-v1
test "$(git rev-parse HEAD)" = "$CSGNN_EXPANSION_EXPECTED_HEAD"
test "$(git rev-parse 'HEAD^{tree}')" = "$CSGNN_EXPANSION_EXPECTED_TREE"
test "$(git rev-parse 'HEAD^')" = "$EXPECTED_PARENT"
test -z "$(git status --porcelain=v1 --untracked-files=no)"
test "$(sha256sum "$PROTOCOL" | awk '{print $1}')" = "$EXPECTED_PROTOCOL_SHA256"
test "$(sha256sum "$RECOVERY_PROTOCOL" | awk '{print $1}')" = "$EXPECTED_RECOVERY_PROTOCOL_SHA256"
test "$(sha256sum "$RESULT_ROOT/primary_validation_decision.json" | awk '{print $1}')" = "$EXPECTED_PRIMARY_DECISION_SHA256"
test ! -e "$SUMMARY"

compute_apps="$(nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits)"
if test -n "$(printf '%s' "$compute_apps" | tr -d '[:space:]')"; then
  printf '%s\n' "GPU0_ACTIVE_COMPUTE_PROCESS" >&2
  printf '%s\n' "$compute_apps" >&2
  exit 20
fi
memory_free="$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
if ! [[ "$memory_free" =~ ^[0-9]+$ ]] || (( memory_free < 30000 )); then
  printf 'GPU0_INSUFFICIENT_FREE_MEMORY memory_free_mib=%s\n' "$memory_free" >&2
  exit 21
fi

mkdir -p "$DRIVER_ROOT"

run_one() {
  local variant=$1
  local seed=$2
  local label="${variant}_seed_${seed}"
  local run_dir="$RESULT_ROOT/$variant/seed_$seed"
  local checkpoint_dir="$CHECKPOINT_ROOT/$variant/seed_$seed"
  local lifecycle_log_dir="$LOG_ROOT/$variant/seed_$seed"
  local stdout_log="$DRIVER_ROOT/${label}.validation_train.stdout.log"
  local rc_log="$DRIVER_ROOT/${label}.validation_train.rc"

  if test -e "$run_dir/validation_completion.json"; then
    "$PYTHON" codes/experiments/run_zinc_pilot_v3.py \
      --verify-validation \
      --protocol "$PROTOCOL" \
      --variant "$variant" \
      --seed "$seed" \
      --device cuda:0 \
      --result-root "$RESULT_ROOT" \
      --checkpoint-root "$CHECKPOINT_ROOT" \
      --log-root "$LOG_ROOT"
    printf 'SKIP_VALID_COMPLETED variant=%s seed=%s\n' "$variant" "$seed"
    return 0
  fi

  if test -e "$run_dir" || test -e "$checkpoint_dir" || test -e "$lifecycle_log_dir" || \
     test -e "${run_dir}.run.lock" || test -e "$stdout_log" || test -e "$rc_log"; then
    printf 'PARTIAL_RUN_REQUIRES_MANUAL_AUDIT variant=%s seed=%s\n' "$variant" "$seed" >&2
    exit 30
  fi

  set +e
  "$PYTHON" codes/experiments/run_zinc_pilot_v3.py \
    --train-validation-only \
    --protocol "$PROTOCOL" \
    --variant "$variant" \
    --seed "$seed" \
    --device cuda:0 \
    --result-root "$RESULT_ROOT" \
    --checkpoint-root "$CHECKPOINT_ROOT" \
    --log-root "$LOG_ROOT" \
    2>&1 | tee "$stdout_log"
  local -a pipeline_status=("${PIPESTATUS[@]}")
  set -e
  local runner_rc=${pipeline_status[0]}
  local tee_rc=${pipeline_status[1]}
  printf '%s\n' "$runner_rc" > "$rc_log"
  if (( runner_rc != 0 )); then
    printf 'RUN_FAILED variant=%s seed=%s rc=%s\n' "$variant" "$seed" "$runner_rc" >&2
    exit "$runner_rc"
  fi
  if (( tee_rc != 0 )); then
    printf 'LOG_WRITE_FAILED variant=%s seed=%s tee_rc=%s\n' "$variant" "$seed" "$tee_rc" >&2
    exit 31
  fi
}

verify_one() {
  local variant=$1
  local seed=$2
  local label="${variant}_seed_${seed}"
  local stdout_log="$DRIVER_ROOT/${label}.validation_verify.stdout.log"
  local rc_log="$DRIVER_ROOT/${label}.validation_verify.rc"
  test ! -e "$stdout_log"
  test ! -e "$rc_log"
  set +e
  "$PYTHON" codes/experiments/run_zinc_pilot_v3.py \
    --verify-validation \
    --protocol "$PROTOCOL" \
    --variant "$variant" \
    --seed "$seed" \
    --device cuda:0 \
    --result-root "$RESULT_ROOT" \
    --checkpoint-root "$CHECKPOINT_ROOT" \
    --log-root "$LOG_ROOT" \
    2>&1 | tee "$stdout_log"
  local -a pipeline_status=("${PIPESTATUS[@]}")
  set -e
  local runner_rc=${pipeline_status[0]}
  local tee_rc=${pipeline_status[1]}
  printf '%s\n' "$runner_rc" > "$rc_log"
  if (( runner_rc != 0 )); then
    printf 'VERIFY_FAILED variant=%s seed=%s rc=%s\n' "$variant" "$seed" "$runner_rc" >&2
    exit "$runner_rc"
  fi
  if (( tee_rc != 0 )); then
    printf 'VERIFY_LOG_WRITE_FAILED variant=%s seed=%s tee_rc=%s\n' "$variant" "$seed" "$tee_rc" >&2
    exit 32
  fi
}

run_one hop_gine_geodesic 3
run_one full_csgnn_geodesic_cc 3
run_one hop_gine_geodesic 4
run_one full_csgnn_geodesic_cc 4
run_one hop_gine_geodesic 5
run_one full_csgnn_geodesic_cc 5
run_one hop_gine_geodesic 6
run_one full_csgnn_geodesic_cc 6
run_one hop_gine_geodesic 7
run_one full_csgnn_geodesic_cc 7
run_one hop_gine_geodesic 8
run_one full_csgnn_geodesic_cc 8
run_one hop_gine_geodesic 9
run_one full_csgnn_geodesic_cc 9
run_one base_gine 0
run_one cc_witness_gine 0
run_one base_gine 1
run_one cc_witness_gine 1
run_one base_gine 2
run_one cc_witness_gine 2

verify_one hop_gine_geodesic 3
verify_one full_csgnn_geodesic_cc 3
verify_one hop_gine_geodesic 4
verify_one full_csgnn_geodesic_cc 4
verify_one hop_gine_geodesic 5
verify_one full_csgnn_geodesic_cc 5
verify_one hop_gine_geodesic 6
verify_one full_csgnn_geodesic_cc 6
verify_one hop_gine_geodesic 7
verify_one full_csgnn_geodesic_cc 7
verify_one hop_gine_geodesic 8
verify_one full_csgnn_geodesic_cc 8
verify_one hop_gine_geodesic 9
verify_one full_csgnn_geodesic_cc 9
verify_one base_gine 0
verify_one cc_witness_gine 0
verify_one base_gine 1
verify_one cc_witness_gine 1
verify_one base_gine 2
verify_one cc_witness_gine 2

aggregate_stdout="$DRIVER_ROOT/ten_seed_validation_summary.aggregate.stdout.log"
aggregate_rc="$DRIVER_ROOT/ten_seed_validation_summary.aggregate.rc"
test ! -e "$aggregate_stdout"
test ! -e "$aggregate_rc"
set +e
"$PYTHON" codes/scripts/aggregate_zinc_scientific_recovery_expansion_v1.py \
  --protocol "$PROTOCOL" \
  --recovery-protocol "$RECOVERY_PROTOCOL" \
  --result-root "$RESULT_ROOT" \
  2>&1 | tee "$aggregate_stdout"
aggregate_pipeline_status=("${PIPESTATUS[@]}")
set -e
aggregate_runner_rc=${aggregate_pipeline_status[0]}
aggregate_tee_rc=${aggregate_pipeline_status[1]}
printf '%s\n' "$aggregate_runner_rc" > "$aggregate_rc"
if (( aggregate_runner_rc != 0 )); then
  printf 'AGGREGATION_FAILED rc=%s\n' "$aggregate_runner_rc" >&2
  exit "$aggregate_runner_rc"
fi
if (( aggregate_tee_rc != 0 )); then
  printf 'AGGREGATION_LOG_WRITE_FAILED tee_rc=%s\n' "$aggregate_tee_rc" >&2
  exit 33
fi

printf '%s\n' "ZINC_RECOVERY_EXPANSION_VALIDATION_COMPLETE"
