#!/usr/bin/env bash
set -euo pipefail

cd /data3/qhu/CSGNN
source /data3/qhu/csgnn-venv/bin/activate
export PYTHONPATH=/data3/qhu/CSGNN/codes:${PYTHONPATH:-}
MODE="${1:-}"
CPU_CACHE_MODE=0

case "${MODE}" in
  legacy-smoke|molhiv-parity-integration-seed0|molhiv-parity-pilot-seeds012)
    echo "DISABLED: this mode used misleading or underdetermined semantics" >&2
    exit 3
    ;;
  rebuild-pilot-caches-v2|preprocess-smoke-corrected-k3r6-v3|validate-smoke-corrected-k3r6-v3|preprocess-smoke-reconstruction-r11-v3|validate-smoke-reconstruction-r11-v3)
    CPU_CACHE_MODE=1
    ;;
esac

if [[ "${CPU_CACHE_MODE}" != "1" ]]; then
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; refusing to run Phase D MolHIV GPU command")
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.get_device_name(0))
PY
fi

mkdir -p results/molhiv/smoke results/molhiv/integration results/molhiv/pilot_runs results/molhiv/legacy results/molhiv/cache_precompute results/molhiv/cache_precompute_v2 results/molhiv/smoke_prepared_v3 results/molhiv/convergence_core results/molhiv/convergence_core_v2 results/molhiv/convergence_components results/molhiv/parity_integration_seed0 results/molhiv/parity_pilot_seeds012 results/molhiv/learning_curves logs/molhiv logs/molhiv/environment logs/molhiv/cache_precompute logs/molhiv/cache_precompute_v2 logs/molhiv/smoke_prepared_v3 logs/molhiv/convergence_core logs/molhiv/convergence_core_v2 logs/molhiv/convergence_components logs/molhiv/parity_integration_seed0 logs/molhiv/parity_pilot_seeds012 cache/molhiv datasets/ogb

python codes/scripts/check_molecular_environment.py \
  --strict \
  --output /data3/qhu/CSGNN/logs/molhiv/environment/molecular_preflight_latest.json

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
  preprocess-smoke-corrected-k3r6-v3)
    python codes/experiments/run_molhiv.py --track unified_cem --variant corrected_full_cem_K3_R6 --backbone GINE --precompute_cache_only --cache_schema_version 3 --cache_scope bounded_smoke --cache_limit_graphs 32 --allow_bounded_cache_build --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --device cpu --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/smoke_prepared_v3 --log_dir /data3/qhu/CSGNN/logs/molhiv/smoke_prepared_v3 --cache_root /data3/qhu/CSGNN/cache/molhiv/smoke_prepared_v3 --progress_every 1000
    ;;
  validate-smoke-corrected-k3r6-v3)
    python codes/experiments/run_molhiv.py --track unified_cem --variant corrected_full_cem_K3_R6 --backbone GINE --validate_cache_only --cache_schema_version 3 --cache_scope bounded_smoke --cache_limit_graphs 32 --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --device cpu --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/smoke_prepared_v3 --log_dir /data3/qhu/CSGNN/logs/molhiv/smoke_prepared_v3 --cache_root /data3/qhu/CSGNN/cache/molhiv/smoke_prepared_v3 --progress_every 1000
    ;;
  preprocess-smoke-reconstruction-r11-v3)
    python codes/experiments/run_molhiv.py --track unified_cem --variant reconstruction_gine_cc_lenbin_R11 --backbone GINE --precompute_cache_only --cache_schema_version 3 --cache_scope bounded_smoke --cache_limit_graphs 32 --allow_bounded_cache_build --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 11 --device cpu --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/smoke_prepared_v3 --log_dir /data3/qhu/CSGNN/logs/molhiv/smoke_prepared_v3 --cache_root /data3/qhu/CSGNN/cache/molhiv/smoke_prepared_v3 --progress_every 1000
    ;;
  validate-smoke-reconstruction-r11-v3)
    python codes/experiments/run_molhiv.py --track unified_cem --variant reconstruction_gine_cc_lenbin_R11 --backbone GINE --validate_cache_only --cache_schema_version 3 --cache_scope bounded_smoke --cache_limit_graphs 32 --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 11 --device cpu --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/smoke_prepared_v3 --log_dir /data3/qhu/CSGNN/logs/molhiv/smoke_prepared_v3 --cache_root /data3/qhu/CSGNN/cache/molhiv/smoke_prepared_v3 --progress_every 1000
    ;;
  convergence-core-seeds012)
    for variant in base parameter_matched_base full_cem_bfs_cc; do
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --study_id molhiv_convergence_core_v1 --comparison_group_id molhiv_convergence_core --treatment_axis variant --backbone GINE --seeds 0 1 2 --epochs 30 --early_stopping_patience 10 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --cache_schema_version 2 --convergence_pilot --resume --skip_completed --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/convergence_core --log_dir /data3/qhu/CSGNN/logs/molhiv/convergence_core --cache_root /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    done
    ;;
  convergence-core-v2-seeds012)
    for variant in base parameter_matched_base full_cem_bfs_cc; do
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --study_id molhiv_convergence_core_v2 --comparison_group_id molhiv_convergence_core_v2 --treatment_axis variant --backbone GINE --seeds 0 1 2 --epochs 50 --early_stopping_patience 10 --checkpoint_every 1 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --cache_schema_version 2 --convergence_pilot --convergence_protocol convergence_pilot_v2 --resume --skip_completed --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/convergence_core_v2 --log_dir /data3/qhu/CSGNN/logs/molhiv/convergence_core_v2 --cache_root /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    done
    ;;
  convergence-components-seeds012)
    for variant in base ccfeat_binary_count pathmask_bfs full_cem_bfs_cc; do
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --study_id molhiv_convergence_components_v1 --comparison_group_id molhiv_convergence_components --treatment_axis variant --backbone GINE --seeds 0 1 2 --epochs 30 --early_stopping_patience 10 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --cache_schema_version 2 --convergence_pilot --resume --skip_completed --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/convergence_components --log_dir /data3/qhu/CSGNN/logs/molhiv/convergence_components --cache_root /data3/qhu/CSGNN/cache/molhiv --progress_every 1000
    done
    ;;
  molhiv-parity-integration-seed0)
    echo "DISABLED: this mode used misleading or underdetermined semantics" >&2
    exit 3
    ;;
  molhiv-parity-pilot-seeds012)
    echo "DISABLED: this mode used misleading or underdetermined semantics" >&2
    exit 3
    ;;
  pilot-seeds012)
    for variant in base parameter_matched_base ccfeat_binary_count pathmask_bfs full_cem_bfs_cc; do
      python codes/experiments/run_molhiv.py --track unified_cem --variant "${variant}" --study_id molhiv_reconstruction_pilot_v3 --comparison_group_id molhiv_reconstruction_pilot_v3 --treatment_axis variant --backbone GINE --seeds 0 1 2 --epochs 5 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --device cuda --data_root /data3/qhu/CSGNN/datasets/ogb --save_dir /data3/qhu/CSGNN/results/molhiv/pilot_runs --log_dir /data3/qhu/CSGNN/logs/molhiv/pilot_runs --cache_dir /data3/qhu/CSGNN/cache/molhiv
    done
    ;;
  legacy-smoke)
    echo "DISABLED: this mode used misleading or underdetermined semantics" >&2
    exit 3
    ;;
  *)
    echo "usage: $0 {smoke-base|smoke-full-cem|integration-base|integration-full-cem|precompute-pilot-caches|rebuild-pilot-caches-v2|preprocess-smoke-corrected-k3r6-v3|validate-smoke-corrected-k3r6-v3|preprocess-smoke-reconstruction-r11-v3|validate-smoke-reconstruction-r11-v3|convergence-core-seeds012|convergence-core-v2-seeds012|convergence-components-seeds012|molhiv-parity-integration-seed0|molhiv-parity-pilot-seeds012|pilot-seeds012|legacy-smoke}" >&2
    exit 2
    ;;
esac
