#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/data3/qhu/CSGNN"
PYTHON_BIN="/data3/qhu/csgnn-venv/bin/python"
MODE="${1:-}"

cd "${REPO_ROOT}"

usage() {
  cat >&2 <<'EOF'
usage: scripts/run_phase_d_molhiv_gpu.sh {semantic-contract-dry-run|describe-modes|--describe|preprocess-smoke-corrected-k3r6-v3|validate-smoke-corrected-k3r6-v3|preprocess-smoke-reconstruction-r11-v3|validate-smoke-reconstruction-r11-v3}

Disabled historical, underdetermined, and future-gated labels remain visible in describe-modes.
EOF
}

disabled_exit() {
  local mode="$1"
  local class="$2"
  local reason_kind="$3"
  local reason="$4"
  local replacement="$5"
  local identity="$6"
  {
    echo "mode=${mode}"
    echo "mode_class=${class}"
    echo "disabled=true"
    echo "reason_kind=${reason_kind}"
    echo "reason=${reason}"
    echo "replacement=${replacement}"
    echo "intended_contract_or_preprocessing_identity=${identity}"
    echo "no full cache build or performance run is authorized"
    echo "MolHIV settings lock remains required"
    echo "82.22 is not reproduced"
  } >&2
  exit 3
}

describe_modes() {
  cat <<'JSON'
[
  {"mode":"semantic-contract-dry-run","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"contract_audit","cache_scope":"none","graph_limit":0,"training":false,"reason":"no dataset, cache, model, optimizer, result, or CUDA side effects","replacement":"","next_gate":"MolHIV Settings Lock"},
  {"mode":"describe-modes","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"mode_introspection","cache_scope":"none","graph_limit":0,"training":false,"reason":"prints machine-readable mode registry","replacement":"","next_gate":"MolHIV Settings Lock"},
  {"mode":"--describe","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"mode_introspection","cache_scope":"none","graph_limit":0,"training":false,"reason":"alias for describe-modes","replacement":"describe-modes","next_gate":"MolHIV Settings Lock"},
  {"mode":"preprocess-smoke-corrected-k3r6-v3","mode_class":"SAFE_BOUNDED_PREPROCESSING","enabled":true,"device":"cpu","operation":"precompute_cache_only","cache_scope":"bounded_smoke","graph_limit":32,"training":false,"reason":"bounded V3 smoke cache build for corrected_full_cem_K3_R6","replacement":"","next_gate":"validate-smoke-corrected-k3r6-v3"},
  {"mode":"validate-smoke-corrected-k3r6-v3","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"validate_cache_only","cache_scope":"bounded_smoke","graph_limit":32,"training":false,"reason":"write-free V3 smoke cache validation for corrected_full_cem_K3_R6","replacement":"","next_gate":"MolHIV Settings Lock"},
  {"mode":"preprocess-smoke-reconstruction-r11-v3","mode_class":"SAFE_BOUNDED_PREPROCESSING","enabled":true,"device":"cpu","operation":"precompute_cache_only","cache_scope":"bounded_smoke","graph_limit":32,"training":false,"reason":"bounded V3 smoke cache build for reconstruction_gine_cc_lenbin_R11","replacement":"","next_gate":"validate-smoke-reconstruction-r11-v3"},
  {"mode":"validate-smoke-reconstruction-r11-v3","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"validate_cache_only","cache_scope":"bounded_smoke","graph_limit":32,"training":false,"reason":"write-free V3 smoke cache validation for reconstruction_gine_cc_lenbin_R11","replacement":"","next_gate":"MolHIV Settings Lock"},
  {"mode":"legacy-smoke","mode_class":"DISABLED_UNDERDETERMINED","enabled":false,"device":"none","operation":"disabled","cache_scope":"none","graph_limit":0,"training":false,"reason":"unsupported semantics and underdetermined legacy paper model","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"smoke-base","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"none","graph_limit":0,"training":false,"reason":"performance smoke is disabled until settings lock","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"smoke-full-cem","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"none","graph_limit":0,"training":false,"reason":"historical double-hop implementation cannot be launched from this gate","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"integration-base","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"none","graph_limit":0,"training":false,"reason":"seed-0 performance integration requires settings lock","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"integration-full-cem","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical double-hop full-CEM implementation cannot be launched from this gate","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"precompute-pilot-caches","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical V2 full-cache build is disabled","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"rebuild-pilot-caches-v2","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical V2 full-cache rebuild is disabled","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"convergence-core-seeds012","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical double-hop convergence matrix is disabled","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"convergence-core-v2-seeds012","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical double-hop convergence matrix is disabled","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"convergence-components-seeds012","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical component matrix uses old double-hop semantics","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"molhiv-parity-integration-seed0","mode_class":"DISABLED_UNDERDETERMINED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"paperlike parity name is underdetermined and not an executable contract","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"molhiv-parity-pilot-seeds012","mode_class":"DISABLED_UNDERDETERMINED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"paperlike parity pilot is underdetermined and not an executable contract","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"pilot-seeds012","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"old pilot matrix includes historical double-hop semantics","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"precompute-corrected-k3r6-v3","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"full corrected V3 cache build is not authorized","replacement":"preprocess-smoke-corrected-k3r6-v3","next_gate":"MolHIV Settings Lock"},
  {"mode":"precompute-reconstruction-r11-v3","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"full reconstruction V3 cache build is not authorized","replacement":"preprocess-smoke-reconstruction-r11-v3","next_gate":"MolHIV Settings Lock"},
  {"mode":"integration-corrected-k3r6-seed0-v3","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"corrected seed-0 integration requires settings lock and full V3 cache approval","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"integration-reconstruction-r11-seed0-v3","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"reconstruction seed-0 integration requires settings lock and full V3 cache approval","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"pilot-corrected-seeds012-v3","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"corrected three-seed pilot requires settings lock and full V3 cache approval","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"pilot-reconstruction-seeds012-v3","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"reconstruction three-seed pilot requires settings lock and full V3 cache approval","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"final-corrected-seeds","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"corrected final seeds require settings lock and explicit approval","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"},
  {"mode":"final-reconstruction-seeds","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"reconstruction final seeds require settings lock and explicit approval","replacement":"semantic-contract-dry-run","next_gate":"MolHIV Settings Lock"}
]
JSON
}

run_cpu_preflight() {
  mkdir -p logs/molhiv/environment
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" codes/scripts/check_molecular_environment.py \
    --strict \
    --output "${REPO_ROOT}/logs/molhiv/environment/molecular_preflight_latest.json"
}

run_molhiv_cpu() {
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" codes/experiments/run_molhiv.py "$@"
}

case "${MODE}" in
  "")
    usage
    exit 2
    ;;
  describe-modes|--describe)
    describe_modes
    exit 0
    ;;
  semantic-contract-dry-run)
    PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" codes/scripts/audit_molhiv_contracts.py
    exit 0
    ;;
  legacy-smoke)
    disabled_exit "${MODE}" "DISABLED_UNDERDETERMINED" "underdetermined reconstruction" "legacy paperlike CSGNN settings are unrecovered and unsupported" "semantic-contract-dry-run" "legacy_csgnn_original"
    ;;
  smoke-full-cem|integration-full-cem|precompute-pilot-caches|rebuild-pilot-caches-v2|convergence-core-seeds012|convergence-core-v2-seeds012|convergence-components-seeds012|pilot-seeds012)
    disabled_exit "${MODE}" "HISTORICAL_AUDIT_ONLY" "historical double-hop implementation" "the mode uses historical V2/double-hop MolHIV semantics and may write historical result roots" "semantic-contract-dry-run" "full_cem_bfs_cc / v2 historical cache"
    ;;
  smoke-base|integration-base)
    disabled_exit "${MODE}" "FUTURE_GATED" "missing settings lock" "performance execution is disabled until MolHIV settings are locked and explicitly approved" "semantic-contract-dry-run" "current_gine_base"
    ;;
  molhiv-parity-integration-seed0|molhiv-parity-pilot-seeds012)
    disabled_exit "${MODE}" "DISABLED_UNDERDETERMINED" "underdetermined reconstruction" "paperlike parity labels claim unresolved legacy semantics" "semantic-contract-dry-run" "paperlike_gin_cc_R11 / paperlike_csgnn_without_cs"
    ;;
  precompute-corrected-k3r6-v3)
    disabled_exit "${MODE}" "FUTURE_GATED" "missing settings lock" "full corrected V3 cache build is not authorized" "preprocess-smoke-corrected-k3r6-v3" "corrected_full_cem_K3_R6 / bfs_exact_hops_2_3__cc_len3_6_binary_logcount"
    ;;
  precompute-reconstruction-r11-v3)
    disabled_exit "${MODE}" "FUTURE_GATED" "missing settings lock" "full reconstruction V3 cache build is not authorized" "preprocess-smoke-reconstruction-r11-v3" "reconstruction_gine_cc_lenbin_R11 / path_none__cc_len4_11_binary"
    ;;
  integration-corrected-k3r6-seed0-v3|pilot-corrected-seeds012-v3|final-corrected-seeds)
    disabled_exit "${MODE}" "FUTURE_GATED" "missing settings lock" "corrected performance runs require settings lock, full V3 cache approval, and explicit GPU authorization" "semantic-contract-dry-run" "corrected_full_cem_K3_R6"
    ;;
  integration-reconstruction-r11-seed0-v3|pilot-reconstruction-seeds012-v3|final-reconstruction-seeds)
    disabled_exit "${MODE}" "FUTURE_GATED" "missing settings lock" "reconstruction performance runs require settings lock, full V3 cache approval, and explicit GPU authorization" "semantic-contract-dry-run" "reconstruction_gine_cc_lenbin_R11"
    ;;
  preprocess-smoke-corrected-k3r6-v3)
    run_cpu_preflight
    run_molhiv_cpu --track unified_cem --variant corrected_full_cem_K3_R6 --study_id molhiv_bounded_smoke_v3 --comparison_group_id corrected_k3r6_bounded_smoke --treatment_axis variant --backbone GINE --precompute_cache_only --cache_schema_version 3 --cache_scope bounded_smoke --cache_limit_graphs 32 --allow_bounded_cache_build --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --device cpu --data_root "${REPO_ROOT}/datasets/ogb" --save_dir "${REPO_ROOT}/results/molhiv/smoke_prepared_v3" --log_dir "${REPO_ROOT}/logs/molhiv/smoke_prepared_v3" --cache_root "${REPO_ROOT}/cache/molhiv/smoke_prepared_v3" --progress_every 1000
    ;;
  validate-smoke-corrected-k3r6-v3)
    run_cpu_preflight
    run_molhiv_cpu --track unified_cem --variant corrected_full_cem_K3_R6 --study_id molhiv_bounded_smoke_v3 --comparison_group_id corrected_k3r6_bounded_smoke --treatment_axis variant --backbone GINE --validate_cache_only --cache_schema_version 3 --cache_scope bounded_smoke --cache_limit_graphs 32 --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 6 --device cpu --data_root "${REPO_ROOT}/datasets/ogb" --save_dir "${REPO_ROOT}/results/molhiv/smoke_prepared_v3" --log_dir "${REPO_ROOT}/logs/molhiv/smoke_prepared_v3" --cache_root "${REPO_ROOT}/cache/molhiv/smoke_prepared_v3" --progress_every 1000
    ;;
  preprocess-smoke-reconstruction-r11-v3)
    run_cpu_preflight
    run_molhiv_cpu --track unified_cem --variant reconstruction_gine_cc_lenbin_R11 --study_id molhiv_bounded_smoke_v3 --comparison_group_id reconstruction_r11_bounded_smoke --treatment_axis variant --backbone GINE --precompute_cache_only --cache_schema_version 3 --cache_scope bounded_smoke --cache_limit_graphs 32 --allow_bounded_cache_build --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 11 --device cpu --data_root "${REPO_ROOT}/datasets/ogb" --save_dir "${REPO_ROOT}/results/molhiv/smoke_prepared_v3" --log_dir "${REPO_ROOT}/logs/molhiv/smoke_prepared_v3" --cache_root "${REPO_ROOT}/cache/molhiv/smoke_prepared_v3" --progress_every 1000
    ;;
  validate-smoke-reconstruction-r11-v3)
    run_cpu_preflight
    run_molhiv_cpu --track unified_cem --variant reconstruction_gine_cc_lenbin_R11 --study_id molhiv_bounded_smoke_v3 --comparison_group_id reconstruction_r11_bounded_smoke --treatment_axis variant --backbone GINE --validate_cache_only --cache_schema_version 3 --cache_scope bounded_smoke --cache_limit_graphs 32 --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius 3 --cycle_radius 11 --device cpu --data_root "${REPO_ROOT}/datasets/ogb" --save_dir "${REPO_ROOT}/results/molhiv/smoke_prepared_v3" --log_dir "${REPO_ROOT}/logs/molhiv/smoke_prepared_v3" --cache_root "${REPO_ROOT}/cache/molhiv/smoke_prepared_v3" --progress_every 1000
    ;;
  *)
    usage
    echo "unknown_mode=${MODE}" >&2
    exit 2
    ;;
esac
