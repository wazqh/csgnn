#!/usr/bin/env bash
set -euo pipefail

ROOT="/data3/qhu/CSGNN"
PYTHON="/data3/qhu/csgnn-venv/bin/python"
PROTOCOL="${ROOT}/configs/csgnn_zinc_pilot_protocol_v1.yaml"
APPROVAL="${ROOT}/configs/csgnn_zinc_pilot_approval_v1.yaml"
RESULT_ROOT="${ROOT}/results/zinc/pilot_v1_k4_r6"
CHECKPOINT_ROOT="${ROOT}/checkpoints/zinc/pilot_v1_k4_r6"
LOG_ROOT="${ROOT}/logs/zinc/pilot_v1_k4_r6"

if [[ ! -f "${APPROVAL}" ]]; then
  echo "D.11H GPU pilot disabled: missing exact D.11G-B approval" >&2
  exit 3
fi

cd "${ROOT}"
PYTHONPATH="${ROOT}/codes" "${PYTHON}" codes/scripts/validate_csgnn_zinc_pilot_v1.py \
  --protocol "${PROTOCOL}" \
  --approval "${APPROVAL}" \
  --preflight \
  --strict-cache-provenance \
  --json >/dev/null

export CUDA_VISIBLE_DEVICES=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

run_one() {
  local seed="$1"
  local variant="$2"
  export PYTHONHASHSEED="${seed}"
  PYTHONPATH="${ROOT}/codes" "${PYTHON}" codes/experiments/run_zinc_pilot_v1.py \
    --train \
    --protocol "${PROTOCOL}" \
    --approval "${APPROVAL}" \
    --variant "${variant}" \
    --seed "${seed}" \
    --device cuda:0 \
    --result-root "${RESULT_ROOT}" \
    --checkpoint-root "${CHECKPOINT_ROOT}" \
    --log-root "${LOG_ROOT}"
}

run_one 0 base_gine
run_one 0 hop_gine_geodesic
run_one 0 cc_witness_gine
run_one 0 full_csgnn_geodesic_cc
run_one 1 base_gine
run_one 1 hop_gine_geodesic
run_one 1 cc_witness_gine
run_one 1 full_csgnn_geodesic_cc
run_one 2 base_gine
run_one 2 hop_gine_geodesic
run_one 2 cc_witness_gine
run_one 2 full_csgnn_geodesic_cc
