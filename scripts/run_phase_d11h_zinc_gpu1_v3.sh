#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON=/data3/qhu/csgnn-venv/bin/python
RUNNER=codes/experiments/run_zinc_pilot_v3.py
COMMON=(--train --protocol configs/csgnn_zinc_pilot_protocol_v3.yaml --approval configs/csgnn_zinc_pilot_approval_v3.yaml --device cuda:0 --result-root results/zinc/pilot_v3_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v3_k4_r6 --log-root logs/zinc/pilot_v3_k4_r6)

"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant base_gine --seed 0
"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant hop_gine_geodesic --seed 0
"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant cc_witness_gine --seed 0
"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant full_csgnn_geodesic_cc --seed 0
"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant base_gine --seed 1
"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant hop_gine_geodesic --seed 1
"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant cc_witness_gine --seed 1
"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant full_csgnn_geodesic_cc --seed 1
"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant base_gine --seed 2
"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant hop_gine_geodesic --seed 2
"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant cc_witness_gine --seed 2
"$PYTHON" "$RUNNER" "${COMMON[@]}" --variant full_csgnn_geodesic_cc --seed 2
