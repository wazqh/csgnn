#!/usr/bin/env bash
set -euo pipefail

cd /data3/qhu/CSGNN
source /data3/qhu/csgnn-venv/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=/data3/qhu/CSGNN/codes:${PYTHONPATH:-}
MODE="${1:-}"

if [[ "${MODE}" != "rebuild-pilot-caches-v2" ]]; then
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; refusing to run Phase D MolHIV GPU command")
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.get_device_name(0))
PY
fi

mkdir -p results/molhiv/smoke results/molhiv/integration results/molhiv/pilot_runs results/molhiv/legacy results/molhiv/cache_precompute results/molhiv/cache_precompute_v2 results/molhiv/convergence_core results/molhiv/convergence_core_v2 results/molhiv/convergence_components results/molhiv/parity_integration_seed0 results/molhiv/parity_pilot_seeds012 results/molhiv/learning_curves logs/molhiv logs/molhiv/cache_precompute logs/molhiv/cache_precompute_v2 logs/molhiv/convergence_core logs/molhiv/convergence_core_v2 logs/molhiv/convergence_components logs/molhiv/parity_integration_seed0 logs/molhiv/parity_pilot_seeds012 cache/molhiv datasets/ogb

python codes/scripts/check_molecular_environment.py \
  --strict \
  --output /data3/qhu/CSGNN/logs/molhiv/environment/molecular_preflight_gpu_latest.json

run_smoke_split_diagnostic() {
  local variant="$1"
  python codes/experiments/run_molhiv.py \
    --track unified_cem \
    --variant "${variant}" \
    --backbone GINE \
    --diagnose_splits \
    --smoke \
    --smoke_subset_seed 0 \
    --smoke_train_size 64 \
    --smoke_valid_size 32 \
    --smoke_test_size 32 \
    --path_radius 3 \
    --cycle_radius 6 \
    --seeds 0 \
    --device cuda \
    --data_root /data3/qhu/CSGNN/datasets/ogb \
    --save_dir /data3/qhu/CSGNN/results/molhiv/smoke \
    --log_dir /data3/qhu/CSGNN/logs/molhiv/smoke \
    --cache_dir /data3/qhu/CSGNN/cache/molhiv
  python - <<'PY'
import csv
from pathlib import Path
path = Path("/data3/qhu/CSGNN/results/molhiv/smoke/molhiv_smoke_split_diagnostic.csv")
rows = list(csv.DictReader(path.open()))
rows = [row for row in rows if row["mode"] == "class_aware_smoke_subset"][-3:]
if len(rows) != 3:
    raise SystemExit("Missing class-aware smoke diagnostic rows")
for row in rows:
    print(f"{row['split']}_size={row['num_graphs']} positives={row['num_positive']} negatives={row['num_negative']} rocauc_defined={row['rocauc_defined']}")
    if row["rocauc_defined"] != "True":
        raise SystemExit(f"Refusing to train smoke run: {row['split']} is single-class")
PY
}

case "${MODE}" in
  smoke-base)
    run_smoke_split_diagnostic base
    python codes/experiments/run_molhiv.py --track unified_cem --variant base --backbone GINE --seeds 0 --epochs 1 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --smoke --smoke_subset_seed 0 --smoke_train_size 64 --smoke_valid_size 32 --smoke_test_size 32 --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/smoke --log_dir /data3/qhu/CSGNN/logs/molhiv/smoke --cache_dir /data3/qhu/CSGNN/cache/molhiv
    ;;
  smoke-full-cem)
    run_smoke_split_diagnostic full_cem_bfs_cc
    python codes/experiments/run_molhiv.py --track unified_cem --variant full_cem_bfs_cc --backbone GINE --seeds 0 --epochs 1 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --smoke --smoke_subset_seed 0 --smoke_train_size 64 --smoke_valid_size 32 --smoke_test_size 32 --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/smoke --log_dir /data3/qhu/CSGNN/logs/molhiv/smoke --cache_dir /data3/qhu/CSGNN/cache/molhiv
    ;;
  integration-base)
    echo "Running MolHIV integration smoke: full official split, variant=base, seed=0, epochs=1"
    python codes/experiments/run_molhiv.py --track unified_cem --variant base --backbone GINE --seeds 0 --epochs 1 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --integration_smoke --resume --skip_completed --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/integration --log_dir /data3/qhu/CSGNN/logs/molhiv/integration --cache_dir /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    ;;
  integration-full-cem)
    echo "Running MolHIV integration smoke: full official split, variant=full_cem_bfs_cc, seed=0, epochs=1"
    python codes/experiments/run_molhiv.py --track unified_cem --variant full_cem_bfs_cc --backbone GINE --seeds 0 --epochs 1 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --integration_smoke --resume --skip_completed --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/integration --log_dir /data3/qhu/CSGNN/logs/molhiv/integration --cache_dir /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    ;;
  precompute-pilot-caches)
    for variant in ccfeat_binary_count pathmask_bfs full_cem_bfs_cc; do
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --backbone GINE --precompute_cache_only --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/cache_precompute --log_dir /data3/qhu/CSGNN/logs/molhiv/cache_precompute --cache_dir /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    done
    ;;
  rebuild-pilot-caches-v2)
    for variant in ccfeat_binary_count pathmask_bfs full_cem_bfs_cc; do
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --backbone GINE --precompute_cache_only --cache_schema_version 2 --force_rebuild_cache --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --device cpu --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/cache_precompute_v2 --log_dir /data3/qhu/CSGNN/logs/molhiv/cache_precompute_v2 --cache_root /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    done
    ;;
  convergence-core-seeds012)
    for variant in base parameter_matched_base full_cem_bfs_cc; do
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --backbone GINE --seeds 0 1 2 --epochs 30 --early_stopping_patience 10 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --cache_schema_version 2 --convergence_pilot --resume --skip_completed --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/convergence_core --log_dir /data3/qhu/CSGNN/logs/molhiv/convergence_core --cache_root /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    done
    ;;
  convergence-core-v2-seeds012)
    for variant in base parameter_matched_base full_cem_bfs_cc; do
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --backbone GINE --seeds 0 1 2 --epochs 50 --early_stopping_patience 10 --checkpoint_every 1 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --cache_schema_version 2 --convergence_pilot --convergence_protocol convergence_pilot_v2 --resume --skip_completed --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/convergence_core_v2 --log_dir /data3/qhu/CSGNN/logs/molhiv/convergence_core_v2 --cache_root /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    done
    ;;
  convergence-components-seeds012)
    for variant in base ccfeat_binary_count pathmask_bfs full_cem_bfs_cc; do
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --backbone GINE --seeds 0 1 2 --epochs 30 --early_stopping_patience 10 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --cache_schema_version 2 --convergence_pilot --resume --skip_completed --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/convergence_components --log_dir /data3/qhu/CSGNN/logs/molhiv/convergence_components --cache_root /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    done
    ;;
  molhiv-parity-integration-seed0)
    for variant in current_gine_base paperlike_csgnn_without_cs paperlike_gin_cc_R11 corrected_full_cem_K3_R6; do
      cycle_radius=6
      if [[ "${variant}" == "paperlike_gin_cc_R11" ]]; then
        cycle_radius=11
      fi
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --backbone GINE --seeds 0 --epochs 1 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius "${cycle_radius}" --path_gate_init 0.1 --cc_gate_init 0.1 --path_aggregation mean --channel_norm layernorm --cache_schema_version 2 --integration_smoke --resume --skip_completed --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/parity_integration_seed0 --log_dir /data3/qhu/CSGNN/logs/molhiv/parity_integration_seed0 --cache_root /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    done
    ;;
  molhiv-parity-pilot-seeds012)
    for variant in current_gine_base paperlike_csgnn_without_cs paperlike_gin_cc_R11 corrected_full_cem_K3_R6; do
      cycle_radius=6
      if [[ "${variant}" == "paperlike_gin_cc_R11" ]]; then
        cycle_radius=11
      fi
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --backbone GINE --seeds 0 1 2 --epochs 50 --early_stopping_patience 10 --checkpoint_every 1 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius "${cycle_radius}" --path_gate_init 0.1 --cc_gate_init 0.1 --path_aggregation mean --channel_norm layernorm --cache_schema_version 2 --convergence_pilot --convergence_protocol molhiv_parity_pilot --resume --skip_completed --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/parity_pilot_seeds012 --log_dir /data3/qhu/CSGNN/logs/molhiv/parity_pilot_seeds012 --cache_root /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    done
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
    echo "usage: $0 {smoke-base|smoke-full-cem|integration-base|integration-full-cem|precompute-pilot-caches|rebuild-pilot-caches-v2|convergence-core-seeds012|convergence-core-v2-seeds012|convergence-components-seeds012|molhiv-parity-integration-seed0|molhiv-parity-pilot-seeds012|pilot-seeds012|legacy-smoke}" >&2
    exit 2
    ;;
esac
