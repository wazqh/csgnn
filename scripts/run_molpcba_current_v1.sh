#!/usr/bin/env bash
set -euo pipefail

cd /data3/qhu/CSGNN

export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=/data3/qhu/CSGNN/codes
export PYTHONUNBUFFERED=1

PYTHON=/data3/qhu/csgnn-venv/bin/python
RUNNER=codes/experiments/run_ogb_graph.py
PROTOCOL=configs/csgnn_molpcba_current_v1.yaml
RESULT_ROOT=results/molpcba/current_p_full_v1
CHECKPOINT_ROOT=checkpoints/molpcba/current_p_full_v1
LOG_ROOT=logs/molpcba/current_p_full_v1
CACHE=cache/csgnn/molpcba_current_v1_k4_r6/structural_cache.sqlite3

: "${CSGNN_MOLPCBA_EXPECTED_HEAD:?set CSGNN_MOLPCBA_EXPECTED_HEAD}"
: "${CSGNN_MOLPCBA_EXPECTED_TREE:?set CSGNN_MOLPCBA_EXPECTED_TREE}"

test "$(git branch --show-current)" = experiment/zinc-scientific-recovery-v1
test "$(git rev-parse HEAD)" = "$CSGNN_MOLPCBA_EXPECTED_HEAD"
test "$(git rev-parse 'HEAD^{tree}')" = "$CSGNN_MOLPCBA_EXPECTED_TREE"
test -z "$(git status --porcelain=v1 --untracked-files=no)"

compute_apps=$(nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
if [[ -n "$compute_apps" ]]; then
  printf '%s\n' "GPU0 has an active compute process; refusing to start:" >&2
  printf '%s\n' "$compute_apps" >&2
  exit 1
fi

mkdir -p "$LOG_ROOT/drivers"

if [[ -e "$CACHE.building" ]]; then
  printf '%s\n' "Partial MolPCBA cache build exists; manual inspection required: $CACHE.building" >&2
  exit 1
fi
if [[ ! -f "$CACHE" || ! -f "$CACHE.manifest.json" ]]; then
  "$PYTHON" "$RUNNER" --prepare-cache --protocol "$PROTOCOL" \
    2>&1 | tee "$LOG_ROOT/drivers/prepare_cache.stdout.log"
  printf '%s\n' "${PIPESTATUS[0]}" > "$LOG_ROOT/drivers/prepare_cache.rc"
fi

run_one() {
  local variant=$1
  local seed=$2
  local run_dir="$RESULT_ROOT/$variant/seed_$seed"
  local checkpoint_dir="$CHECKPOINT_ROOT/$variant/seed_$seed"
  local label="${variant}_seed_${seed}"

  if [[ -f "$run_dir/run_completion.json" ]]; then
    "$PYTHON" "$RUNNER" --verify --protocol "$PROTOCOL" --variant "$variant" --seed "$seed" \
      > "$LOG_ROOT/drivers/$label.verify.stdout.log" 2>&1
    printf '%s\n' "0" > "$LOG_ROOT/drivers/$label.verify.rc"
    printf '%s\n' "verified_skip $variant seed=$seed"
    return 0
  fi
  if [[ -e "$run_dir" || -e "$checkpoint_dir" ]]; then
    printf '%s\n' "Partial MolPCBA run requires manual handling; refusing overwrite: $variant seed=$seed" >&2
    exit 1
  fi
  if [[ -e "$LOG_ROOT/drivers/$label.train.stdout.log" || -e "$LOG_ROOT/drivers/$label.train.rc" ]]; then
    printf '%s\n' "Existing driver evidence blocks retry: $label" >&2
    exit 1
  fi

  set +e
  "$PYTHON" "$RUNNER" --train --protocol "$PROTOCOL" --variant "$variant" --seed "$seed" --device cuda:0 \
    2>&1 | tee "$LOG_ROOT/drivers/$label.train.stdout.log"
  local rc=${PIPESTATUS[0]}
  set -e
  printf '%s\n' "$rc" > "$LOG_ROOT/drivers/$label.train.rc"
  if [[ "$rc" -ne 0 ]]; then
    exit "$rc"
  fi
}

run_one hop_gine_geodesic 0
run_one full_csgnn_geodesic_cc 0
run_one hop_gine_geodesic 1
run_one full_csgnn_geodesic_cc 1
run_one hop_gine_geodesic 2
run_one full_csgnn_geodesic_cc 2

"$PYTHON" "$RUNNER" --aggregate --protocol "$PROTOCOL" \
  2>&1 | tee "$LOG_ROOT/drivers/aggregate.stdout.log"
printf '%s\n' "${PIPESTATUS[0]}" > "$LOG_ROOT/drivers/aggregate.rc"
