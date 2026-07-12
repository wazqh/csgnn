#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/data3/qhu/CSGNN"
PYTHON_BIN="/data3/qhu/csgnn-venv/bin/python"
APPROVAL_FILE="${REPO_ROOT}/configs/molhiv_full_cache_build_approval.yaml"
APPROVAL_VALIDATOR="${REPO_ROOT}/codes/scripts/validate_molhiv_full_cache_approval.py"
SEED0_APPROVAL_FILE="${REPO_ROOT}/configs/molhiv_seed0_integration_approval.yaml"
SEED0_APPROVAL_VALIDATOR="${REPO_ROOT}/codes/scripts/validate_molhiv_seed0_integration_approval.py"
GPU_AMENDMENT_FILE="${REPO_ROOT}/configs/molhiv_seed0_gpu_execution_amendment.yaml"
GPU_AMENDMENT_VALIDATOR="${REPO_ROOT}/codes/scripts/validate_molhiv_seed0_gpu_amendment.py"
RECOVERY_APPROVAL_FILE="${REPO_ROOT}/configs/molhiv_seed0_integration_recovery2_approval.yaml"
RECOVERY_APPROVAL_VALIDATOR="${REPO_ROOT}/codes/scripts/validate_molhiv_seed0_recovery2_approval.py"
PILOT_APPROVAL_FILE="${REPO_ROOT}/configs/molhiv_pilot_seeds012_approval.yaml"
PILOT_APPROVAL_VALIDATOR="${REPO_ROOT}/codes/scripts/validate_molhiv_pilot_seeds012_approval.py"
APPROVED_PHYSICAL_GPU_INDEX=1
EXPECTED_GPU_NAME="NVIDIA A100-PCIE-40GB"
LOGICAL_CUDA_DEVICE="cuda:0"
REQUIRED_CUBLAS_WORKSPACE_CONFIG=":4096:8"
CUDA_DETERMINISM_POLICY="torch_deterministic_algorithms_cublas_workspace_config"
MODE="${1:-}"
if [[ $# -gt 0 ]]; then
  shift
fi

PREFLIGHT_ONLY=false
HOST_GPU_PREFLIGHT_ONLY=false
if [[ "${1:-}" == "--preflight-only" ]]; then
  PREFLIGHT_ONLY=true
  shift
fi
if [[ "${1:-}" == "--host-gpu-preflight-only" ]]; then
  HOST_GPU_PREFLIGHT_ONLY=true
  shift
fi

if [[ $# -ne 0 ]]; then
  echo "unknown_extra_args=$*" >&2
  exit 2
fi

cd "${REPO_ROOT}"

usage() {
  cat >&2 <<'EOF'
usage: scripts/run_phase_d_molhiv_gpu.sh {semantic-contract-dry-run|describe-modes|--describe|preprocess-smoke-corrected-k3r6-v3|validate-smoke-corrected-k3r6-v3|preprocess-smoke-reconstruction-r11-v3|validate-smoke-reconstruction-r11-v3|precompute-corrected-k3r6-v3|precompute-reconstruction-r11-v3|validate-corrected-k3r6-v3|validate-reconstruction-r11-v3|preflight-corrected-k3r6-v3|preflight-reconstruction-r11-v3|integration-seed0-v3-recovery2|pilot-seeds012-v3}

Full V3 cache modes are cache-build-only approvals. One scoped seed-0 recovery integration mode and one exact three-seed pilot mode are enabled; final modes remain disabled.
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

disabled_superseded_seed0_exit() {
  disabled_exit \
    "integration-seed0-v3" \
    "SUPERSEDED_FAILED_PARTIAL" \
    "failed partial attempt preserved" \
    "failed partial attempt preserved; superseded by integration-seed0-v3-recovery2" \
    "integration-seed0-v3-recovery2" \
    "molhiv_seed0_integration_v3"
}

disabled_superseded_recovery1_exit() {
  disabled_exit \
    "integration-seed0-v3-recovery1" \
    "SUPERSEDED_FAILED_PARTIAL_POSTPROCESSING" \
    "failed partial postprocessing attempt preserved" \
    "failed partial postprocessing attempt preserved; superseded by integration-seed0-v3-recovery2" \
    "integration-seed0-v3-recovery2" \
    "molhiv_seed0_integration_v3_recovery1"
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
  {"mode":"integration-seed0-v3","mode_class":"SUPERSEDED_FAILED_PARTIAL","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"failed partial attempt preserved; superseded by integration-seed0-v3-recovery2","replacement":"integration-seed0-v3-recovery2","next_gate":"none"},
  {"mode":"integration-seed0-v3-recovery1","mode_class":"SUPERSEDED_FAILED_PARTIAL_POSTPROCESSING","enabled":false,"device":"none","operation":"disabled","cache_scope":"full_dataset","graph_limit":41127,"training":false,"reason":"failed partial postprocessing attempt preserved; superseded by integration-seed0-v3-recovery2","replacement":"integration-seed0-v3-recovery2","next_gate":"none"},
  {"mode":"integration-seed0-v3-recovery2","mode_class":"ENABLED_INTEGRATION_RECOVERY","enabled":true,"device":"cuda","operation":"three-run seed-0 postprocessing recovery integration","cache_scope":"full_dataset","graph_limit":41127,"training":true,"max_epochs":1,"paper_reproduction":false,"reason":"approved isolated recovery2 of exact base plus corrected K3/R6 plus non-exact R11 reconstruction seed-0 matrix","replacement":"","next_gate":"Manual recovery2 execution"},
  {"mode":"pilot-seeds012-v3","mode_class":"ENABLED_PILOT","enabled":true,"device":"cuda","operation":"nine-run validation-governed pilot","cache_scope":"full_dataset","graph_limit":41127,"training":true,"max_epochs":50,"paper_reproduction":false,"reason":"approved exact base plus corrected K3/R6 plus non-exact R11 reconstruction seeds 0/1/2 pilot matrix","replacement":"","next_gate":"Manual D.10B pilot execution"},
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

validate_seed0_integration_preflight() {
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" "${SEED0_APPROVAL_VALIDATOR}" \
    --approval "${SEED0_APPROVAL_FILE}" \
    --preflight-only \
    --json
}

validate_gpu_amendment_preflight() {
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" "${GPU_AMENDMENT_VALIDATOR}" \
    --amendment "${GPU_AMENDMENT_FILE}" \
    --preflight-only \
    --json
}

validate_recovery_approval_preflight() {
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" "${RECOVERY_APPROVAL_VALIDATOR}" \
    --approval "${RECOVERY_APPROVAL_FILE}" \
    --preflight-only \
    --json
}

validate_pilot_approval_preflight() {
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" "${PILOT_APPROVAL_VALIDATOR}" \
    --approval "${PILOT_APPROVAL_FILE}" \
    --preflight-only \
    --json
}

print_recovery_identity_preflight() {
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" "${RECOVERY_APPROVAL_VALIDATOR}" \
    --approval "${RECOVERY_APPROVAL_FILE}" \
    --preflight-only \
    --identity-jsonl
}

print_recovery_pairing_preflight() {
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" "${RECOVERY_APPROVAL_VALIDATOR}" \
    --approval "${RECOVERY_APPROVAL_FILE}" \
    --preflight-only \
    --pairing-jsonl
}

require_clean_tracked_worktree() {
  if ! git diff --quiet --no-ext-diff || ! git diff --cached --quiet --no-ext-diff; then
    echo "dirty_tracked_worktree=true" >&2
    git status --short >&2
    exit 3
  fi
}

print_source_identity() {
  echo "hostname=$(hostname)"
  echo "user=$(id -un)"
  echo "git_commit=$(git rev-parse HEAD)"
  echo "git_tree=$(git rev-parse HEAD^{tree})"
  echo "worktree_status=$(git status --short | wc -l)"
}

trim_field() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "${value}"
}

host_gpu1_preflight() {
  validate_seed0_integration_preflight >/dev/null
  validate_gpu_amendment_preflight >/dev/null
  local line
  if ! line="$(nvidia-smi -i "${APPROVED_PHYSICAL_GPU_INDEX}" --query-gpu=uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null)"; then
    echo "physical_gpu_index=${APPROVED_PHYSICAL_GPU_INDEX}" >&2
    echo "gpu1_unavailable=true" >&2
    exit 3
  fi
  IFS=',' read -r gpu_uuid gpu_name memory_used utilization <<< "${line}"
  gpu_uuid="$(trim_field "${gpu_uuid}")"
  gpu_name="$(trim_field "${gpu_name}")"
  memory_used="$(trim_field "${memory_used}")"
  utilization="$(trim_field "${utilization}")"
  echo "approved_physical_gpu_index=${APPROVED_PHYSICAL_GPU_INDEX}"
  echo "physical_gpu_index=${APPROVED_PHYSICAL_GPU_INDEX}"
  echo "physical_gpu_uuid=${gpu_uuid}"
  echo "physical_gpu_name=${gpu_name}"
  echo "physical_gpu_memory_used_mib=${memory_used}"
  echo "physical_gpu_utilization_pct=${utilization}"
  echo "logical_cuda_device=${LOGICAL_CUDA_DEVICE}"
  if [[ "${gpu_name}" != "${EXPECTED_GPU_NAME}" ]]; then
    echo "physical_gpu_name_mismatch=true expected=${EXPECTED_GPU_NAME} observed=${gpu_name}" >&2
    exit 3
  fi
  if (( memory_used >= 5000 || utilization >= 10 )); then
    echo "gpu1_threshold_rejected=true memory_used_mib=${memory_used} utilization_pct=${utilization}" >&2
    exit 3
  fi
  local proc_lines
  proc_lines="$(nvidia-smi -i "${APPROVED_PHYSICAL_GPU_INDEX}" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)"
  local current_user
  current_user="$(id -un)"
  local foreign_found=false
  while IFS=',' read -r pid used_memory; do
    [[ -n "${pid//[[:space:]]/}" ]] || continue
    pid="$(trim_field "${pid}")"
    used_memory="$(trim_field "${used_memory}")"
    local ps_detail owner elapsed command
    ps_detail="$(ps -o user=,etime=,args= -p "${pid}" 2>/dev/null || true)"
    owner="$(awk '{print $1}' <<< "${ps_detail}")"
    elapsed="$(awk '{print $2}' <<< "${ps_detail}")"
    command="$(cut -d' ' -f3- <<< "${ps_detail}")"
    if [[ -n "${owner}" && "${owner}" != "${current_user}" ]]; then
      foreign_found=true
      echo "foreign_gpu1_process pid=${pid} owner=${owner} used_memory_mib=${used_memory} elapsed=${elapsed} command=${command}" >&2
    fi
  done <<< "${proc_lines}"
  if [[ "${foreign_found}" == true ]]; then
    exit 3
  fi
  echo "foreign_gpu1_compute_processes=[]"
}

verify_logical_cuda_device() {
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" - <<'PY'
import getpass
import socket
import sys

import torch

expected_name = "NVIDIA A100-PCIE-40GB"

print(f"pytorch_version={torch.__version__}")
print(f"torch_cuda_version={torch.version.cuda}")
if not torch.cuda.is_available():
    print("cuda_available=false", file=sys.stderr)
    raise SystemExit(3)
print("cuda_available=true")
device_count = torch.cuda.device_count()
current_device = torch.cuda.current_device()
name = torch.cuda.get_device_name(0) if device_count else ""
print(f"torch_cuda_device_count={device_count}")
print(f"torch_cuda_current_device={current_device}")
print(f"torch_cuda_device_name_0={name}")
print("logical_cuda_device=cuda:0")
if device_count != 1:
    print(f"cuda_device_count_mismatch=true observed={device_count}", file=sys.stderr)
    raise SystemExit(3)
if current_device != 0:
    print(f"cuda_current_device_mismatch=true observed={current_device}", file=sys.stderr)
    raise SystemExit(3)
if name != expected_name:
    print(f"cuda_device_name_mismatch=true expected={expected_name} observed={name}", file=sys.stderr)
    raise SystemExit(3)
print(f"hostname={socket.gethostname()}")
print(f"user={getpass.getuser()}")
PY
}

run_molhiv_gpu() {
  PYTHONPATH="${REPO_ROOT}/codes:${PYTHONPATH:-}" "${PYTHON_BIN}" codes/experiments/run_molhiv.py "$@"
}

run_seed0_variant() {
  local variant="$1"
  local path_radius="$2"
  local cycle_radius="$3"
  local scientific_label="$4"
  run_molhiv_gpu --track unified_cem --variant "${variant}" --study_id molhiv_seed0_integration_v3 --comparison_group_id molhiv_seed0_integration_v3 --treatment_axis variant --backbone GINE --protocol_override integration_v3 --integration_only --exclude_from_performance_claims --test_descriptive_only --expected_run_count 3 --scientific_label "${scientific_label}" --require_complete_cache --cache_schema_version 3 --cache_scope full_dataset --seeds 0 --epochs 1 --checkpoint_every 1 --skip_completed --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --early_stopping_patience 10 --path_radius "${path_radius}" --cycle_radius "${cycle_radius}" --device cuda --approved_physical_gpu_index "${APPROVED_PHYSICAL_GPU_INDEX}" --physical_gpu_index "${APPROVED_PHYSICAL_GPU_INDEX}" --logical_cuda_index 0 --cuda_visible_devices "${CUDA_VISIBLE_DEVICES}" --gpu_execution_amendment_sha256 "${GPU_EXECUTION_AMENDMENT_SHA256}" --gpu_execution_amendment_status validated --data_root "${REPO_ROOT}/datasets/ogb" --save_dir "${REPO_ROOT}/results/molhiv/integration_v3_seed0" --log_dir "${REPO_ROOT}/logs/molhiv/integration_v3_seed0" --cache_root "${REPO_ROOT}/cache/molhiv/prepared_v3" --progress_every 1000
}

run_seed0_recovery_variant() {
  local variant="$1"
  local path_radius="$2"
  local cycle_radius="$3"
  local scientific_label="$4"
  run_molhiv_gpu --track unified_cem --variant "${variant}" --study_id molhiv_seed0_integration_v3_recovery2 --comparison_group_id molhiv_seed0_integration_v3_recovery2 --treatment_axis variant --backbone GINE --protocol_override integration_v3_recovery2 --integration_only --exclude_from_performance_claims --test_descriptive_only --expected_run_count 3 --scientific_label "${scientific_label}" --require_complete_cache --cache_schema_version 3 --cache_scope full_dataset --seeds 0 --epochs 1 --checkpoint_every 1 --skip_completed --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --early_stopping_patience 10 --path_radius "${path_radius}" --cycle_radius "${cycle_radius}" --device cuda --approved_physical_gpu_index "${APPROVED_PHYSICAL_GPU_INDEX}" --physical_gpu_index "${APPROVED_PHYSICAL_GPU_INDEX}" --logical_cuda_index 0 --cuda_visible_devices "${CUDA_VISIBLE_DEVICES}" --gpu_execution_amendment_sha256 "${GPU_EXECUTION_AMENDMENT_SHA256}" --gpu_execution_amendment_status validated --cublas_workspace_config "${CUBLAS_WORKSPACE_CONFIG}" --cuda_determinism_policy "${CUDA_DETERMINISM_POLICY}" --cuda_determinism_environment_validated --data_root "${REPO_ROOT}/datasets/ogb" --save_dir "${REPO_ROOT}/results/molhiv/integration_v3_seed0_recovery2" --log_dir "${REPO_ROOT}/logs/molhiv/integration_v3_seed0_recovery2" --cache_root "${REPO_ROOT}/cache/molhiv/prepared_v3" --progress_every 1000
}

run_seed0_integration() {
  if [[ "${PREFLIGHT_ONLY}" == true ]]; then
    validate_seed0_integration_preflight
    validate_gpu_amendment_preflight
    cat <<'EOF'
physical_gpu_index=1
logical_cuda_device=cuda:0
matrix_variant=base seed=0 epochs=1 path_radius_K=3 cycle_radius_R=6
matrix_variant=corrected_full_cem_K3_R6 seed=0 epochs=1 path_radius_K=3 cycle_radius_R=6
matrix_variant=reconstruction_gine_cc_lenbin_R11 seed=0 epochs=1 path_radius_K=3 cycle_radius_R=11
result_root=results/molhiv/integration_v3_seed0/
log_root=logs/molhiv/integration_v3_seed0/
checkpoint_root=results/molhiv/integration_v3_seed0/checkpoints/
learning_curve_path=results/molhiv/learning_curves/integration_v3_seed0_learning_curves.csv
EOF
    exit 0
  fi
  if [[ "${HOST_GPU_PREFLIGHT_ONLY}" == true ]]; then
    host_gpu1_preflight
    exit 0
  fi
  validate_seed0_integration_preflight >/dev/null
  validate_gpu_amendment_preflight >/dev/null
  require_clean_tracked_worktree
  print_source_identity
  host_gpu1_preflight
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES="${APPROVED_PHYSICAL_GPU_INDEX}"
  export GPU_EXECUTION_AMENDMENT_SHA256
  GPU_EXECUTION_AMENDMENT_SHA256="$(sha256sum "${GPU_AMENDMENT_FILE}" | awk '{print $1}')"
  echo "CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo "logical_cuda_device=${LOGICAL_CUDA_DEVICE}"
  verify_logical_cuda_device
  run_seed0_variant "base" 3 6 "current_gine_control"
  run_seed0_variant "corrected_full_cem_K3_R6" 3 6 "corrected_current_evaluation"
  run_seed0_variant "reconstruction_gine_cc_lenbin_R11" 3 11 "explicit_nonexact_reconstruction"
}

run_seed0_recovery_integration() {
  if [[ "${PREFLIGHT_ONLY}" == true ]]; then
    validate_recovery_approval_preflight
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="${APPROVED_PHYSICAL_GPU_INDEX}"
    export CUBLAS_WORKSPACE_CONFIG="${REQUIRED_CUBLAS_WORKSPACE_CONFIG}"
    echo "physical_gpu_index=1"
    echo "logical_cuda_device=cuda:0"
    echo "CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER}"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
    echo "cublas_workspace_config=${CUBLAS_WORKSPACE_CONFIG}"
    echo "cuda_determinism_environment_validated=true"
    print_recovery_identity_preflight
    print_recovery_pairing_preflight
    echo "result_root=results/molhiv/integration_v3_seed0_recovery2/"
    echo "log_root=logs/molhiv/integration_v3_seed0_recovery2/"
    echo "checkpoint_root=results/molhiv/integration_v3_seed0_recovery2/checkpoints/"
    echo "learning_curve_path=results/molhiv/learning_curves/integration_v3_seed0_recovery2_learning_curves.csv"
    exit 0
  fi
  if [[ "${HOST_GPU_PREFLIGHT_ONLY}" == true ]]; then
    validate_recovery_approval_preflight >/dev/null
    host_gpu1_preflight
    exit 0
  fi
  validate_recovery_approval_preflight >/dev/null
  validate_seed0_integration_preflight >/dev/null
  validate_gpu_amendment_preflight >/dev/null
  require_clean_tracked_worktree
  print_source_identity
  host_gpu1_preflight
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES="${APPROVED_PHYSICAL_GPU_INDEX}"
  export CUBLAS_WORKSPACE_CONFIG="${REQUIRED_CUBLAS_WORKSPACE_CONFIG}"
  export GPU_EXECUTION_AMENDMENT_SHA256
  GPU_EXECUTION_AMENDMENT_SHA256="$(sha256sum "${GPU_AMENDMENT_FILE}" | awk '{print $1}')"
  echo "CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo "cublas_workspace_config=${CUBLAS_WORKSPACE_CONFIG}"
  echo "cuda_determinism_environment_validated=true"
  echo "logical_cuda_device=${LOGICAL_CUDA_DEVICE}"
  print_recovery_identity_preflight
  print_recovery_pairing_preflight
  verify_logical_cuda_device
  run_seed0_recovery_variant "base" 3 6 "current_gine_control"
  run_seed0_recovery_variant "corrected_full_cem_K3_R6" 3 6 "corrected_current_evaluation"
  run_seed0_recovery_variant "reconstruction_gine_cc_lenbin_R11" 3 11 "explicit_nonexact_reconstruction"
}

run_pilot_variant() {
  local variant="$1"
  local path_radius="$2"
  local cycle_radius="$3"
  local scientific_label="$4"
  run_molhiv_gpu --track unified_cem --variant "${variant}" --study_id molhiv_pilot_v3_seeds012 --comparison_group_id molhiv_pilot_v3_seeds012 --treatment_axis variant --backbone GINE --protocol_override pilot_v3 --exclude_from_performance_claims --decision_allowed --test_descriptive_only --expected_run_count 9 --scientific_label "${scientific_label}" --require_complete_cache --cache_schema_version 3 --cache_scope full_dataset --seeds 0 1 2 --epochs 50 --checkpoint_every 1 --skip_completed --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 --lr 0.001 --weight_decay 0.0 --early_stopping_patience 10 --path_radius "${path_radius}" --cycle_radius "${cycle_radius}" --device cuda --approved_physical_gpu_index "${APPROVED_PHYSICAL_GPU_INDEX}" --physical_gpu_index "${APPROVED_PHYSICAL_GPU_INDEX}" --logical_cuda_index 0 --cuda_visible_devices "${CUDA_VISIBLE_DEVICES}" --gpu_execution_amendment_sha256 "${PILOT_APPROVAL_SHA256}" --gpu_execution_amendment_status validated --cublas_workspace_config "${CUBLAS_WORKSPACE_CONFIG}" --cuda_determinism_policy "${CUDA_DETERMINISM_POLICY}" --cuda_determinism_environment_validated --data_root "${REPO_ROOT}/datasets/ogb" --save_dir "${REPO_ROOT}/results/molhiv/pilot_v3_seeds012" --log_dir "${REPO_ROOT}/logs/molhiv/pilot_v3_seeds012" --cache_root "${REPO_ROOT}/cache/molhiv/prepared_v3" --progress_every 1000
}

run_pilot_seeds012_v3() {
  if [[ "${PREFLIGHT_ONLY}" == true ]]; then
    validate_pilot_approval_preflight
    cat <<'EOF'
study_id=molhiv_pilot_v3_seeds012
comparison_group_id=molhiv_pilot_v3_seeds012
protocol=pilot_v3
variants=base,corrected_full_cem_K3_R6,reconstruction_gine_cc_lenbin_R11
seeds=0,1,2
expected_run_count=9
full_training_budget=max_epochs=50 early_stopping_patience=10 checkpoint_every=1
physical_gpu_index=1
logical_cuda_device=cuda:0
cuda_visible_devices=1
cublas_workspace_config=:4096:8
cache_identities=corrected_full_cem_K3_R6:fea4abeb95de79d657280cf81a0277f262a5aae8f869a7404cd33098f732a5a8,reconstruction_gine_cc_lenbin_R11:70a7fbccd263eb8c825e53f491ebc432740c7868fd7fee0d43f11b812ea97929
matrix_variant=base seed=0 epochs=50 path_radius_K=3 cycle_radius_R=6
matrix_variant=base seed=1 epochs=50 path_radius_K=3 cycle_radius_R=6
matrix_variant=base seed=2 epochs=50 path_radius_K=3 cycle_radius_R=6
matrix_variant=corrected_full_cem_K3_R6 seed=0 epochs=50 path_radius_K=3 cycle_radius_R=6
matrix_variant=corrected_full_cem_K3_R6 seed=1 epochs=50 path_radius_K=3 cycle_radius_R=6
matrix_variant=corrected_full_cem_K3_R6 seed=2 epochs=50 path_radius_K=3 cycle_radius_R=6
matrix_variant=reconstruction_gine_cc_lenbin_R11 seed=0 epochs=50 path_radius_K=3 cycle_radius_R=11
matrix_variant=reconstruction_gine_cc_lenbin_R11 seed=1 epochs=50 path_radius_K=3 cycle_radius_R=11
matrix_variant=reconstruction_gine_cc_lenbin_R11 seed=2 epochs=50 path_radius_K=3 cycle_radius_R=11
summary_fixture_rows=3
aggregate_paired_effect_rows=2
seed_diagnostic_pair_rows=6
decision_policy=validation_only_no_test_delta_no_significance_claim_from_n3
result_root=results/molhiv/pilot_v3_seeds012/
log_root=logs/molhiv/pilot_v3_seeds012/
checkpoint_root=results/molhiv/pilot_v3_seeds012/checkpoints/
learning_curve_path=results/molhiv/learning_curves/pilot_v3_seeds012_learning_curves.csv
automatic_gpu_selection_allowed=false
gpu_fallback_allowed=false
cpu_fallback_allowed=false
pilot_execution_started=false
EOF
    exit 0
  fi
  if [[ "${HOST_GPU_PREFLIGHT_ONLY}" == true ]]; then
    validate_pilot_approval_preflight >/dev/null
    host_gpu1_preflight
    exit 0
  fi
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES="${APPROVED_PHYSICAL_GPU_INDEX}"
  export CUBLAS_WORKSPACE_CONFIG="${REQUIRED_CUBLAS_WORKSPACE_CONFIG}"
  export PILOT_APPROVAL_SHA256
  PILOT_APPROVAL_SHA256="$(sha256sum "${PILOT_APPROVAL_FILE}" | awk '{print $1}')"
  validate_pilot_approval_preflight
  require_clean_tracked_worktree
  print_source_identity
  host_gpu1_preflight
  echo "CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo "cublas_workspace_config=${CUBLAS_WORKSPACE_CONFIG}"
  echo "cuda_determinism_environment_validated=true"
  echo "logical_cuda_device=${LOGICAL_CUDA_DEVICE}"
  verify_logical_cuda_device
  run_pilot_variant "base" 3 6 "current_gine_control"
  run_pilot_variant "corrected_full_cem_K3_R6" 3 6 "corrected_current_evaluation"
  run_pilot_variant "reconstruction_gine_cc_lenbin_R11" 3 11 "explicit_nonexact_reconstruction"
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
  integration-seed0-v3)
    disabled_superseded_seed0_exit
    ;;
  integration-seed0-v3-recovery1)
    disabled_superseded_recovery1_exit
    ;;
  integration-seed0-v3-recovery2)
    run_seed0_recovery_integration
    ;;
  pilot-seeds012-v3)
    run_pilot_seeds012_v3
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
