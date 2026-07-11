#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/data3/qhu/CSGNN"
PYTHON_BIN="/data3/qhu/csgnn-venv/bin/python"
APPROVAL_FILE="${REPO_ROOT}/configs/molhiv_full_cache_build_approval.yaml"
APPROVAL_VALIDATOR="${REPO_ROOT}/codes/scripts/validate_molhiv_full_cache_approval.py"
MODE="${1:-}"
if [[ $# -gt 0 ]]; then
  shift
fi

PREFLIGHT_ONLY=false
if [[ "${1:-}" == "--preflight-only" ]]; then
  PREFLIGHT_ONLY=true
  shift
fi

if [[ $# -ne 0 ]]; then
  echo "unknown_extra_args=$*" >&2
  exit 2
fi

cd "${REPO_ROOT}"

usage() {
  cat >&2 <<'EOF'
usage: scripts/run_phase_d_molhiv_gpu.sh {semantic-contract-dry-run|describe-modes|--describe|preprocess-smoke-corrected-k3r6-v3|validate-smoke-corrected-k3r6-v3|preprocess-smoke-reconstruction-r11-v3|validate-smoke-reconstruction-r11-v3|precompute-corrected-k3r6-v3|precompute-reconstruction-r11-v3|validate-corrected-k3r6-v3|validate-reconstruction-r11-v3|preflight-corrected-k3r6-v3|preflight-reconstruction-r11-v3}

Full V3 cache modes are cache-build-only approvals. Training, evaluator, checkpoint, CUDA, integration, pilot, and final modes remain disabled.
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
    echo "complete cache construction is approved only for the two exact V3 cache routes"
    echo "training remains unapproved"
    echo "completion and strict validation of the exact full cache are required"
    echo "a separate seed-0 integration gate is required"
    echo "82.22 is not reproduced"
  } >&2
  exit 3
}

describe_modes() {
  cat <<'JSON'
[
  {"mode":"semantic-contract-dry-run","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"contract_audit","cache_scope":"none","graph_limit":0,"training":false,"reason":"no dataset, cache, model, optimizer, result, or CUDA side effects","replacement":"","next_gate":"Full V3 Cache Build Approval"},
  {"mode":"describe-modes","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"mode_introspection","cache_scope":"none","graph_limit":0,"training":false,"reason":"prints machine-readable mode registry","replacement":"","next_gate":"Full V3 Cache Build Approval"},
  {"mode":"--describe","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"mode_introspection","cache_scope":"none","graph_limit":0,"training":false,"reason":"alias for describe-modes","replacement":"describe-modes","next_gate":"Full V3 Cache Build Approval"},
  {"mode":"preprocess-smoke-corrected-k3r6-v3","mode_class":"SAFE_BOUNDED_PREPROCESSING","enabled":true,"device":"cpu","operation":"precompute_cache_only","cache_scope":"bounded_smoke","graph_limit":32,"training":false,"reason":"bounded V3 smoke cache build for corrected_full_cem_K3_R6","replacement":"","next_gate":"validate-smoke-corrected-k3r6-v3"},
  {"mode":"validate-smoke-corrected-k3r6-v3","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"validate_cache_only","cache_scope":"bounded_smoke","graph_limit":32,"training":false,"reason":"write-free V3 smoke cache validation for corrected_full_cem_K3_R6","replacement":"","next_gate":"Full V3 Cache Build Approval"},
  {"mode":"preprocess-smoke-reconstruction-r11-v3","mode_class":"SAFE_BOUNDED_PREPROCESSING","enabled":true,"device":"cpu","operation":"precompute_cache_only","cache_scope":"bounded_smoke","graph_limit":32,"training":false,"reason":"bounded V3 smoke cache build for reconstruction_gine_cc_lenbin_R11","replacement":"","next_gate":"validate-smoke-reconstruction-r11-v3"},
  {"mode":"validate-smoke-reconstruction-r11-v3","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"validate_cache_only","cache_scope":"bounded_smoke","graph_limit":32,"training":false,"reason":"write-free V3 smoke cache validation for reconstruction_gine_cc_lenbin_R11","replacement":"","next_gate":"Full V3 Cache Build Approval"},
  {"mode":"precompute-corrected-k3r6-v3","mode_class":"SAFE_FULL_PREPROCESSING","enabled":true,"device":"cpu","operation":"precompute_cache_only","cache_scope":"full_dataset","graph_limit":0,"training":false,"reason":"approved cache-build-only full V3 construction for corrected current K3/R6","replacement":"","next_gate":"validate-corrected-k3r6-v3"},
  {"mode":"precompute-reconstruction-r11-v3","mode_class":"SAFE_FULL_PREPROCESSING","enabled":true,"device":"cpu","operation":"precompute_cache_only","cache_scope":"full_dataset","graph_limit":0,"training":false,"reason":"approved cache-build-only full V3 construction for explicit non-exact R11 reconstruction","replacement":"","next_gate":"validate-reconstruction-r11-v3"},
  {"mode":"validate-corrected-k3r6-v3","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"validate_cache_only","cache_scope":"full_dataset","graph_limit":0,"training":false,"reason":"read-only strict full V3 validation for corrected current K3/R6","replacement":"","next_gate":"Seed-0 Integration Approval"},
  {"mode":"validate-reconstruction-r11-v3","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"validate_cache_only","cache_scope":"full_dataset","graph_limit":0,"training":false,"reason":"read-only strict full V3 validation for explicit non-exact R11 reconstruction","replacement":"","next_gate":"Seed-0 Integration Approval"},
  {"mode":"preflight-corrected-k3r6-v3","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"storage_preflight","cache_scope":"full_dataset","graph_limit":0,"training":false,"reason":"approval and storage preflight only; no dataset/cache build","replacement":"precompute-corrected-k3r6-v3 --preflight-only","next_gate":"precompute-corrected-k3r6-v3"},
  {"mode":"preflight-reconstruction-r11-v3","mode_class":"SAFE_READ_ONLY","enabled":true,"device":"cpu","operation":"storage_preflight","cache_scope":"full_dataset","graph_limit":0,"training":false,"reason":"approval and storage preflight only; no dataset/cache build","replacement":"precompute-reconstruction-r11-v3 --preflight-only","next_gate":"precompute-reconstruction-r11-v3"},
  {"mode":"legacy-smoke","mode_class":"DISABLED_UNDERDETERMINED","enabled":false,"device":"none","operation":"disabled","cache_scope":"none","graph_limit":0,"training":false,"reason":"unsupported semantics and underdetermined legacy paper model","replacement":"semantic-contract-dry-run","next_gate":"none"},
  {"mode":"smoke-base","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"none","graph_limit":0,"training":false,"reason":"performance smoke remains unapproved","replacement":"semantic-contract-dry-run","next_gate":"Seed-0 Integration Approval"},
  {"mode":"smoke-full-cem","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"none","graph_limit":0,"training":false,"reason":"historical double-hop implementation cannot be launched from this gate","replacement":"semantic-contract-dry-run","next_gate":"none"},
  {"mode":"integration-base","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"none","graph_limit":0,"training":false,"reason":"seed-0 performance integration requires a separate approval gate","replacement":"semantic-contract-dry-run","next_gate":"Seed-0 Integration Approval"},
  {"mode":"integration-full-cem","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical double-hop full-CEM implementation cannot be launched from this gate","replacement":"semantic-contract-dry-run","next_gate":"none"},
  {"mode":"precompute-pilot-caches","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical V2 full-cache build is disabled","replacement":"semantic-contract-dry-run","next_gate":"none"},
  {"mode":"rebuild-pilot-caches-v2","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical V2 full-cache rebuild is disabled","replacement":"semantic-contract-dry-run","next_gate":"none"},
  {"mode":"convergence-core-seeds012","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical double-hop convergence matrix is disabled","replacement":"semantic-contract-dry-run","next_gate":"none"},
  {"mode":"convergence-core-v2-seeds012","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical double-hop convergence matrix is disabled","replacement":"semantic-contract-dry-run","next_gate":"none"},
  {"mode":"convergence-components-seeds012","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"historical component matrix uses old double-hop semantics","replacement":"semantic-contract-dry-run","next_gate":"none"},
  {"mode":"molhiv-parity-integration-seed0","mode_class":"DISABLED_UNDERDETERMINED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"paperlike parity name is underdetermined and not an executable contract","replacement":"semantic-contract-dry-run","next_gate":"none"},
  {"mode":"molhiv-parity-pilot-seeds012","mode_class":"DISABLED_UNDERDETERMINED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"paperlike parity pilot is underdetermined and not an executable contract","replacement":"semantic-contract-dry-run","next_gate":"none"},
  {"mode":"pilot-seeds012","mode_class":"HISTORICAL_AUDIT_ONLY","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"old pilot matrix includes historical double-hop semantics","replacement":"semantic-contract-dry-run","next_gate":"none"},
  {"mode":"integration-corrected-k3r6-seed0-v3","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"corrected seed-0 integration requires completed and strictly validated full V3 cache plus separate approval","replacement":"validate-corrected-k3r6-v3","next_gate":"Seed-0 Integration Approval"},
  {"mode":"integration-reconstruction-r11-seed0-v3","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"reconstruction seed-0 integration requires completed and strictly validated full V3 cache plus separate approval","replacement":"validate-reconstruction-r11-v3","next_gate":"Seed-0 Integration Approval"},
  {"mode":"pilot-corrected-seeds012-v3","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"corrected three-seed pilot requires a separate post-integration approval gate","replacement":"semantic-contract-dry-run","next_gate":"Pilot Approval"},
  {"mode":"pilot-reconstruction-seeds012-v3","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"reconstruction three-seed pilot requires a separate post-integration approval gate","replacement":"semantic-contract-dry-run","next_gate":"Pilot Approval"},
  {"mode":"final-corrected-seeds","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"corrected final seeds require explicit final-run approval","replacement":"semantic-contract-dry-run","next_gate":"Final Approval"},
  {"mode":"final-reconstruction-seeds","mode_class":"FUTURE_GATED","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"reconstruction final seeds require explicit final-run approval","replacement":"semantic-contract-dry-run","next_gate":"Final Approval"}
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

validate_route_preflight() {
  local route_id="$1"
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" "${APPROVAL_VALIDATOR}" \
    --approval "${APPROVAL_FILE}" \
    --route "${route_id}" \
    --preflight-only \
    --json
}

write_route_preflight_audit() {
  local route_id="$1"
  local audit_path="$2"
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" "${APPROVAL_VALIDATOR}" \
    --approval "${APPROVAL_FILE}" \
    --route "${route_id}" \
    --preflight-only \
    --output "${audit_path}"
}

write_route_final_audit() {
  local route_id="$1"
  local audit_path="$2"
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" "${APPROVAL_VALIDATOR}" \
    --approval "${APPROVAL_FILE}" \
    --route "${route_id}" \
    --output "${audit_path}"
}

run_full_precompute() {
  local route_id="$1"
  local variant="$2"
  local path_radius="$3"
  local cycle_radius="$4"
  local study_id="$5"
  local group_id="$6"
  local audit_path="${REPO_ROOT}/results/molhiv/cache_build_audit/${route_id}_precompute_audit.json"

  if [[ "${PREFLIGHT_ONLY}" == true ]]; then
    validate_route_preflight "${route_id}"
    exit 0
  fi

  write_route_preflight_audit "${route_id}" "${audit_path}"
  run_molhiv_cpu --track unified_cem --variant "${variant}" --study_id "${study_id}" --comparison_group_id "${group_id}" --treatment_axis variant --backbone GINE --precompute_cache_only --allow_full_v3_cache_build --cache_schema_version 3 --cache_scope full_dataset --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius "${path_radius}" --cycle_radius "${cycle_radius}" --device cpu --data_root "${REPO_ROOT}/datasets/ogb" --save_dir "${REPO_ROOT}/results/molhiv/cache_build_audit" --log_dir "${REPO_ROOT}/logs/molhiv/cache_build_audit" --cache_root "${REPO_ROOT}/cache/molhiv/prepared_v3" --progress_every 1000
  write_route_final_audit "${route_id}" "${audit_path}"
}

run_full_validation() {
  local route_id="$1"
  local variant="$2"
  local path_radius="$3"
  local cycle_radius="$4"
  local study_id="$5"
  local group_id="$6"

  if [[ "${PREFLIGHT_ONLY}" == true ]]; then
    validate_route_preflight "${route_id}"
    exit 0
  fi

  validate_route_preflight "${route_id}" >/dev/null
  run_molhiv_cpu --track unified_cem --variant "${variant}" --study_id "${study_id}" --comparison_group_id "${group_id}" --treatment_axis variant --backbone GINE --validate_cache_only --cache_schema_version 3 --cache_scope full_dataset --seeds 0 --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --path_radius "${path_radius}" --cycle_radius "${cycle_radius}" --device cpu --data_root "${REPO_ROOT}/datasets/ogb" --save_dir "${REPO_ROOT}/results/molhiv/cache_build_audit" --log_dir "${REPO_ROOT}/logs/molhiv/cache_build_audit" --cache_root "${REPO_ROOT}/cache/molhiv/prepared_v3" --progress_every 1000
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
  preflight-corrected-k3r6-v3)
    validate_route_preflight "corrected_current_k3r6_v3"
    exit 0
    ;;
  preflight-reconstruction-r11-v3)
    validate_route_preflight "reconstruction_gine_cc_r11_v3"
    exit 0
    ;;
  legacy-smoke)
    disabled_exit "${MODE}" "DISABLED_UNDERDETERMINED" "underdetermined reconstruction" "legacy paperlike CSGNN settings are unrecovered and unsupported" "semantic-contract-dry-run" "legacy_csgnn_original"
    ;;
  smoke-full-cem|integration-full-cem|precompute-pilot-caches|rebuild-pilot-caches-v2|convergence-core-seeds012|convergence-core-v2-seeds012|convergence-components-seeds012|pilot-seeds012)
    disabled_exit "${MODE}" "HISTORICAL_AUDIT_ONLY" "historical double-hop implementation" "the mode uses historical V2/double-hop MolHIV semantics and may write historical result roots" "semantic-contract-dry-run" "full_cem_bfs_cc / v2 historical cache"
    ;;
  smoke-base|integration-base)
    disabled_exit "${MODE}" "FUTURE_GATED" "missing performance approval" "performance execution is disabled until full cache completion and a separate integration approval" "semantic-contract-dry-run" "current_gine_base"
    ;;
  molhiv-parity-integration-seed0|molhiv-parity-pilot-seeds012)
    disabled_exit "${MODE}" "DISABLED_UNDERDETERMINED" "underdetermined reconstruction" "paperlike parity labels claim unresolved legacy semantics" "semantic-contract-dry-run" "paperlike_gin_cc_R11 / paperlike_csgnn_without_cs"
    ;;
  integration-corrected-k3r6-seed0-v3|pilot-corrected-seeds012-v3|final-corrected-seeds)
    disabled_exit "${MODE}" "FUTURE_GATED" "performance gate closed" "corrected performance runs require completed and strictly validated full V3 cache plus separate seed-0/GPU approval" "validate-corrected-k3r6-v3" "corrected_full_cem_K3_R6"
    ;;
  integration-reconstruction-r11-seed0-v3|pilot-reconstruction-seeds012-v3|final-reconstruction-seeds)
    disabled_exit "${MODE}" "FUTURE_GATED" "performance gate closed" "reconstruction performance runs require completed and strictly validated full V3 cache plus separate seed-0/GPU approval" "validate-reconstruction-r11-v3" "reconstruction_gine_cc_lenbin_R11"
    ;;
  precompute-corrected-k3r6-v3)
    run_full_precompute "corrected_current_k3r6_v3" "corrected_full_cem_K3_R6" 3 6 "molhiv_full_cache_build_v3" "corrected_k3r6_full_cache"
    ;;
  precompute-reconstruction-r11-v3)
    run_full_precompute "reconstruction_gine_cc_r11_v3" "reconstruction_gine_cc_lenbin_R11" 3 11 "molhiv_full_cache_build_v3" "reconstruction_r11_full_cache"
    ;;
  validate-corrected-k3r6-v3)
    run_full_validation "corrected_current_k3r6_v3" "corrected_full_cem_K3_R6" 3 6 "molhiv_full_cache_validation_v3" "corrected_k3r6_full_cache"
    ;;
  validate-reconstruction-r11-v3)
    run_full_validation "reconstruction_gine_cc_r11_v3" "reconstruction_gine_cc_lenbin_R11" 3 11 "molhiv_full_cache_validation_v3" "reconstruction_r11_full_cache"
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
