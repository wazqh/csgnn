#!/usr/bin/env bash
set -euo pipefail

ROOT="/data3/qhu/CSGNN"
PYTHON="/data3/qhu/csgnn-venv/bin/python"
export CUDA_VISIBLE_DEVICES=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="${ROOT}/codes"

cd "${ROOT}"

"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant base_gine --seed 0 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6
"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant hop_gine_geodesic --seed 0 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6
"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant cc_witness_gine --seed 0 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6
"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant full_csgnn_geodesic_cc --seed 0 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6

"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant base_gine --seed 1 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6
"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant hop_gine_geodesic --seed 1 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6
"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant cc_witness_gine --seed 1 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6
"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant full_csgnn_geodesic_cc --seed 1 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6

"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant base_gine --seed 2 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6
"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant hop_gine_geodesic --seed 2 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6
"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant cc_witness_gine --seed 2 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6
"${PYTHON}" codes/experiments/run_zinc_pilot_v2.py --train --protocol configs/csgnn_zinc_pilot_protocol_v2.yaml --approval configs/csgnn_zinc_pilot_approval_v2.yaml --variant full_csgnn_geodesic_cc --seed 2 --device cuda:0 --result-root results/zinc/pilot_v2_k4_r6 --checkpoint-root checkpoints/zinc/pilot_v2_k4_r6 --log-root logs/zinc/pilot_v2_k4_r6
