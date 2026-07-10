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
    raise SystemExit("CUDA is unavailable; refusing to run Phase D MolHIV GPU command")
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.get_device_name(0))
PY

mkdir -p results/molhiv/smoke results/molhiv/integration results/molhiv/pilot_runs results/molhiv/legacy logs/molhiv cache/molhiv datasets/ogb

case "${1:-}" in
  smoke-base)
    python codes/experiments/run_molhiv.py --track unified_cem --variant base --backbone GINE --seeds 0 --epochs 1 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --limit_graphs 128 --smoke --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/smoke --log_dir /data3/qhu/CSGNN/logs/molhiv/smoke --cache_dir /data3/qhu/CSGNN/cache/molhiv
    ;;
  smoke-full-cem)
    python codes/experiments/run_molhiv.py --track unified_cem --variant full_cem_bfs_cc --backbone GINE --seeds 0 --epochs 1 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --limit_graphs 128 --smoke --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/smoke --log_dir /data3/qhu/CSGNN/logs/molhiv/smoke --cache_dir /data3/qhu/CSGNN/cache/molhiv
    ;;
  pilot-seeds012)
    for variant in base parameter_matched_base ccfeat_binary_count pathmask_bfs full_cem_bfs_cc; do
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --backbone GINE --seeds 0 1 2 --epochs 5 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/pilot_runs --log_dir /data3/qhu/CSGNN/logs/molhiv/pilot_runs --cache_dir /data3/qhu/CSGNN/cache/molhiv
    done
    ;;
  legacy-smoke)
    python codes/experiments/run_molhiv.py --track legacy_reproduction --variant legacy_csgnn_original --backbone GINE --seeds 0 --epochs 1 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/legacy --log_dir /data3/qhu/CSGNN/logs/molhiv/legacy --cache_dir /data3/qhu/CSGNN/cache/molhiv
    ;;
  *)
    echo "usage: $0 {smoke-base|smoke-full-cem|pilot-seeds012|legacy-smoke}" >&2
    exit 2
    ;;
esac
