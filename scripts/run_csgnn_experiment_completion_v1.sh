#!/usr/bin/env bash
set -euo pipefail

cd /data3/qhu/CSGNN

export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=/data3/qhu/CSGNN/codes
export PYTHONUNBUFFERED=1

PYTHON=/data3/qhu/csgnn-venv/bin/python
PROTOCOL=configs/csgnn_zinc_all_cycle_extension_v1.yaml
VARIANT=full_all_bounded_cycles
RESULT_ROOT=results/zinc/all_cycle_extension_v1_k4_r6
CHECKPOINT_ROOT=checkpoints/zinc/all_cycle_extension_v1_k4_r6
LOG_ROOT=logs/zinc/all_cycle_extension_v1_k4_r6
DRIVER_ROOT="$LOG_ROOT/drivers"
EXPECTED_PARENT_HEAD=7dddb036e4d559fd34db326aea0277f10d00d81e
EXPECTED_PARENT_TREE=dc39bc41be0cc6d04462a392550130571cb8e4f7
EXPECTED_PROTOCOL_SHA=04356e6f9900886ba1eadc420c338001c14b49a59746283ccd6ddfab61cf6bc9

: "${CSGNN_EXPERIMENT_COMPLETION_EXPECTED_HEAD:?set exact committed experiment-completion HEAD}"
: "${CSGNN_EXPERIMENT_COMPLETION_EXPECTED_TREE:?set exact committed experiment-completion tree}"

test "$(git branch --show-current)" = experiment/zinc-scientific-recovery-v1
test "$(git rev-parse HEAD)" = "$CSGNN_EXPERIMENT_COMPLETION_EXPECTED_HEAD"
test "$(git rev-parse 'HEAD^{tree}')" = "$CSGNN_EXPERIMENT_COMPLETION_EXPECTED_TREE"
test "$(git rev-parse 'HEAD^')" = "$EXPECTED_PARENT_HEAD"
test "$(git rev-parse 'HEAD^^{tree}')" = "$EXPECTED_PARENT_TREE"
test -z "$(git status --porcelain=v1 --untracked-files=no)"
test "$(sha256sum "$PROTOCOL" | awk '{print $1}')" = "$EXPECTED_PROTOCOL_SHA"

gpu_status="$(nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits)"
gpu_util="${gpu_status%%,*}"
gpu_free="${gpu_status##*,}"
gpu_util="${gpu_util//[[:space:]]/}"
gpu_free="${gpu_free//[[:space:]]/}"
compute_apps="$(nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)"
if [[ -n "$compute_apps" ]]; then
  printf '%s\n' "GPU0 has an active compute process; no process was killed." >&2
  printf '%s\n' "$compute_apps" >&2
  exit 1
fi
if (( gpu_free < 30000 )); then
  printf 'GPU0 has only %s MiB free; stopping.\n' "$gpu_free" >&2
  exit 1
fi
printf 'GPU0 accepted: utilization=%s%% free=%s MiB\n' "$gpu_util" "$gpu_free"

mkdir -p "$DRIVER_ROOT"

run_step() {
  local label=$1
  shift
  local stdout_log="$DRIVER_ROOT/${label}.stdout.log"
  local rc_log="$DRIVER_ROOT/${label}.rc"
  if [[ -e "$stdout_log" || -e "$rc_log" ]]; then
    printf 'Refusing to overwrite driver evidence for %s\n' "$label" >&2
    exit 1
  fi
  set +e
  "$@" 2>&1 | tee "$stdout_log"
  local statuses=("${PIPESTATUS[@]}")
  set -e
  local rc="${statuses[0]}"
  printf '%s\n' "$rc" > "$rc_log"
  if (( rc != 0 )); then
    printf 'Step %s failed with RC=%s; no retry or resume was attempted.\n' "$label" "$rc" >&2
    exit "$rc"
  fi
}

run_step protocol_validate \
  "$PYTHON" codes/experiments/run_zinc_all_cycle_extension_v1.py \
  --validate-protocol --protocol "$PROTOCOL" --variant "$VARIANT" --device cpu

run_step theory_alignment \
  "$PYTHON" codes/scripts/run_csgnn_theory_alignment_v1.py

run_step test_cache_build \
  "$PYTHON" codes/experiments/run_zinc_all_cycle_extension_v1.py \
  --build-test-cache --protocol "$PROTOCOL" --variant "$VARIANT" --device cpu

run_step gpu_smoke \
  "$PYTHON" codes/experiments/run_zinc_all_cycle_extension_v1.py \
  --gpu-smoke --protocol "$PROTOCOL" --variant "$VARIANT" --device cuda:0

for seed in 3 4; do
  run_step "${VARIANT}_seed_${seed}.train_validation" \
    "$PYTHON" codes/experiments/run_zinc_all_cycle_extension_v1.py \
    --train-validation-only --protocol "$PROTOCOL" --variant "$VARIANT" \
    --seed "$seed" --device cuda:0
  run_step "${VARIANT}_seed_${seed}.verify_validation" \
    "$PYTHON" codes/experiments/run_zinc_all_cycle_extension_v1.py \
    --verify-validation --protocol "$PROTOCOL" --variant "$VARIANT" \
    --seed "$seed" --device cpu
done

run_step freeze_five_seed_validation \
  "$PYTHON" codes/scripts/aggregate_csgnn_experiment_data_v1.py \
  --freeze-all-cycle-validation

for seed in 0 1 2 3 4; do
  run_step "${VARIANT}_seed_${seed}.test_once" \
    "$PYTHON" codes/experiments/run_zinc_all_cycle_extension_v1.py \
    --test-once --protocol "$PROTOCOL" --variant "$VARIANT" \
    --seed "$seed" --device cuda:0
  run_step "${VARIANT}_seed_${seed}.verify_test" \
    "$PYTHON" codes/experiments/run_zinc_all_cycle_extension_v1.py \
    --verify-test --protocol "$PROTOCOL" --variant "$VARIANT" \
    --seed "$seed" --device cpu
done

run_step final_experiment_data_aggregation \
  "$PYTHON" codes/scripts/aggregate_csgnn_experiment_data_v1.py \
  --aggregate-final

printf '%s\n' "CSGNN_EXPERIMENT_COMPLETION_V1_COMPLETE"
