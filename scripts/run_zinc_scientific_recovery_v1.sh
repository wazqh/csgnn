#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/data3/qhu/CSGNN
PYTHON=/data3/qhu/csgnn-venv/bin/python
PROTOCOL=configs/csgnn_zinc_scientific_recovery_v1.yaml
RESULT_ROOT=results/zinc/scientific_recovery_v1_k4_r6
CHECKPOINT_ROOT=checkpoints/zinc/scientific_recovery_v1_k4_r6
LOG_ROOT=logs/zinc/scientific_recovery_v1_k4_r6
LAUNCHER_REL=scripts/run_zinc_scientific_recovery_v1.sh
PREPARATION_PARENT=8a9606993eead156db87ab4fbdc4e9691ed62bf1

export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=/data3/qhu/CSGNN/codes
export PYTHONUNBUFFERED=1

cd "$REPO_ROOT"

EXPECTED_HEAD=${CSGNN_RECOVERY_EXPECTED_HEAD:?CSGNN_RECOVERY_EXPECTED_HEAD is required}
EXPECTED_TREE=${CSGNN_RECOVERY_EXPECTED_TREE:?CSGNN_RECOVERY_EXPECTED_TREE is required}
CURRENT_BRANCH=$(git branch --show-current)
CURRENT_HEAD=$(git rev-parse HEAD)
CURRENT_TREE=$(git rev-parse 'HEAD^{tree}')
CURRENT_PARENT=$(git rev-parse 'HEAD^')

test "$CURRENT_BRANCH" = experiment/zinc-scientific-recovery-v1
test "$CURRENT_HEAD" = "$EXPECTED_HEAD"
test "$CURRENT_TREE" = "$EXPECTED_TREE"
test "$CURRENT_PARENT" = "$PREPARATION_PARENT"
test -z "$(git status --porcelain=v1 --untracked-files=no)"

LAUNCHER_SHA256=$(sha256sum "$LAUNCHER_REL" | awk '{print $1}')
COMMITTED_LAUNCHER_SHA256=$(git show "$CURRENT_HEAD:$LAUNCHER_REL" | sha256sum | awk '{print $1}')
PROTOCOL_SHA256=$(sha256sum "$PROTOCOL" | awk '{print $1}')
COMMITTED_PROTOCOL_SHA256=$(git show "$CURRENT_HEAD:$PROTOCOL" | sha256sum | awk '{print $1}')
test "$LAUNCHER_SHA256" = "$COMMITTED_LAUNCHER_SHA256"
test "$PROTOCOL_SHA256" = "$COMMITTED_PROTOCOL_SHA256"

for root in "$RESULT_ROOT" "$CHECKPOINT_ROOT" "$LOG_ROOT"; do
  if test -e "$root"; then
    echo "recovery root must be absent: $root" >&2
    exit 1
  fi
done

mkdir -p "$LOG_ROOT/drivers"

run_one() {
  local variant=$1
  local seed=$2
  local label=${variant}_seed_${seed}
  local stdout_log=$LOG_ROOT/drivers/${label}.train.stdout.log
  local rc_log=$LOG_ROOT/drivers/${label}.train.rc
  local pipeline_status

  set +e
  "$PYTHON" codes/experiments/run_zinc_pilot_v3.py \
    --train \
    --protocol "$PROTOCOL" \
    --variant "$variant" \
    --seed "$seed" \
    --device cuda:0 \
    --result-root "$RESULT_ROOT" \
    --checkpoint-root "$CHECKPOINT_ROOT" \
    --log-root "$LOG_ROOT" \
    2>&1 | tee "$stdout_log"
  pipeline_status=("${PIPESTATUS[@]}")
  local rc=${pipeline_status[0]}
  local tee_rc=${pipeline_status[1]}
  set -e
  printf '%s\n' "$rc" > "$rc_log"
  if test "$rc" -ne 0; then
    return "$rc"
  fi
  if test "$tee_rc" -ne 0; then
    return "$tee_rc"
  fi
}

run_one hop_gine_geodesic 0
run_one full_csgnn_geodesic_cc 0
run_one hop_gine_geodesic 1
run_one full_csgnn_geodesic_cc 1
run_one hop_gine_geodesic 2
run_one full_csgnn_geodesic_cc 2

"$PYTHON" codes/scripts/aggregate_zinc_scientific_recovery_v1.py \
  --protocol "$PROTOCOL" \
  --result-root "$RESULT_ROOT"

# Manual-only foreground resume commands; this launcher never invokes them.
# CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=/data3/qhu/CSGNN/codes PYTHONUNBUFFERED=1 /data3/qhu/csgnn-venv/bin/python codes/experiments/run_zinc_pilot_v3.py --resume --protocol configs/csgnn_zinc_scientific_recovery_v1.yaml --variant hop_gine_geodesic --seed 0 --device cuda:0 --result-root results/zinc/scientific_recovery_v1_k4_r6 --checkpoint-root checkpoints/zinc/scientific_recovery_v1_k4_r6 --log-root logs/zinc/scientific_recovery_v1_k4_r6
# CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=/data3/qhu/CSGNN/codes PYTHONUNBUFFERED=1 /data3/qhu/csgnn-venv/bin/python codes/experiments/run_zinc_pilot_v3.py --resume --protocol configs/csgnn_zinc_scientific_recovery_v1.yaml --variant full_csgnn_geodesic_cc --seed 0 --device cuda:0 --result-root results/zinc/scientific_recovery_v1_k4_r6 --checkpoint-root checkpoints/zinc/scientific_recovery_v1_k4_r6 --log-root logs/zinc/scientific_recovery_v1_k4_r6
# CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=/data3/qhu/CSGNN/codes PYTHONUNBUFFERED=1 /data3/qhu/csgnn-venv/bin/python codes/experiments/run_zinc_pilot_v3.py --resume --protocol configs/csgnn_zinc_scientific_recovery_v1.yaml --variant hop_gine_geodesic --seed 1 --device cuda:0 --result-root results/zinc/scientific_recovery_v1_k4_r6 --checkpoint-root checkpoints/zinc/scientific_recovery_v1_k4_r6 --log-root logs/zinc/scientific_recovery_v1_k4_r6
# CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=/data3/qhu/CSGNN/codes PYTHONUNBUFFERED=1 /data3/qhu/csgnn-venv/bin/python codes/experiments/run_zinc_pilot_v3.py --resume --protocol configs/csgnn_zinc_scientific_recovery_v1.yaml --variant full_csgnn_geodesic_cc --seed 1 --device cuda:0 --result-root results/zinc/scientific_recovery_v1_k4_r6 --checkpoint-root checkpoints/zinc/scientific_recovery_v1_k4_r6 --log-root logs/zinc/scientific_recovery_v1_k4_r6
# CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=/data3/qhu/CSGNN/codes PYTHONUNBUFFERED=1 /data3/qhu/csgnn-venv/bin/python codes/experiments/run_zinc_pilot_v3.py --resume --protocol configs/csgnn_zinc_scientific_recovery_v1.yaml --variant hop_gine_geodesic --seed 2 --device cuda:0 --result-root results/zinc/scientific_recovery_v1_k4_r6 --checkpoint-root checkpoints/zinc/scientific_recovery_v1_k4_r6 --log-root logs/zinc/scientific_recovery_v1_k4_r6
# CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=/data3/qhu/CSGNN/codes PYTHONUNBUFFERED=1 /data3/qhu/csgnn-venv/bin/python codes/experiments/run_zinc_pilot_v3.py --resume --protocol configs/csgnn_zinc_scientific_recovery_v1.yaml --variant full_csgnn_geodesic_cc --seed 2 --device cuda:0 --result-root results/zinc/scientific_recovery_v1_k4_r6 --checkpoint-root checkpoints/zinc/scientific_recovery_v1_k4_r6 --log-root logs/zinc/scientific_recovery_v1_k4_r6
