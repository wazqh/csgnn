#!/usr/bin/env bash
set -euo pipefail

cd /data3/qhu/CSGNN
source /data3/qhu/csgnn-venv/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=/data3/qhu/CSGNN/codes:${PYTHONPATH:-}

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; refusing to run legacy GPU synthetic command")
print(torch.cuda.get_device_name(0))
PY

mkdir -p results/synthetic_phase_c/legacy logs/synthetic_phase_c/legacy cache/synthetic_phase_c/legacy

case "${1:-}" in
  exp)
    python codes/experiments/run_synthetic.py --protocol legacy_neural --dataset EXP --K 3 --cycle_radius 6 --seeds 0 1 2 3 4 --epsilon_grid 1e-8 1e-7 1e-6 1e-5 1e-4 1e-3 --device cuda --save_dir /data3/qhu/CSGNN/results/synthetic_phase_c --log_dir /data3/qhu/CSGNN/logs/synthetic_phase_c --cache_dir /data3/qhu/CSGNN/cache/synthetic_phase_c
    ;;
  sr25)
    python codes/experiments/run_synthetic.py --protocol legacy_neural --dataset SR25 --K 3 --cycle_radius 6 --seeds 0 1 2 3 4 --epsilon_grid 1e-8 1e-7 1e-6 1e-5 1e-4 1e-3 --device cuda --save_dir /data3/qhu/CSGNN/results/synthetic_phase_c --log_dir /data3/qhu/CSGNN/logs/synthetic_phase_c --cache_dir /data3/qhu/CSGNN/cache/synthetic_phase_c
    ;;
  graph8c-seed0)
    python codes/experiments/run_synthetic.py --protocol legacy_neural --dataset GRAPH8C --K 3 --cycle_radius 6 --seeds 0 --epsilon_grid 1e-8 1e-7 1e-6 1e-5 1e-4 1e-3 --pair_block_size 1024 --device cuda --save_dir /data3/qhu/CSGNN/results/synthetic_phase_c --log_dir /data3/qhu/CSGNN/logs/synthetic_phase_c --cache_dir /data3/qhu/CSGNN/cache/synthetic_phase_c
    ;;
  all-approved)
    "$0" exp
    "$0" sr25
    "$0" graph8c-seed0
    ;;
  *)
    echo "usage: $0 {exp|sr25|graph8c-seed0|all-approved}" >&2
    exit 2
    ;;
esac
