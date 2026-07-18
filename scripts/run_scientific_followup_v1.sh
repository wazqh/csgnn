#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/data3/qhu/CSGNN
PYTHON=/data3/qhu/csgnn-venv/bin/python
PROTOCOL=configs/csgnn_scientific_followup_v1.yaml
ZINC_RECOVERY_RESULT=results/zinc/scientific_recovery_v1_k4_r6
ZINC_RECOVERY_CHECKPOINT=checkpoints/zinc/scientific_recovery_v1_k4_r6
ZINC_RECOVERY_LOG=logs/zinc/scientific_recovery_v1_k4_r6
ZINC_CONTROL_RESULT=results/zinc/scientific_followup_v1_k4_r6
ZINC_CONTROL_CHECKPOINT=checkpoints/zinc/scientific_followup_v1_k4_r6
ZINC_CONTROL_LOG=logs/zinc/scientific_followup_v1_k4_r6
MOLHIV_RESULT=results/molhiv/current_p_full_v1
MOLHIV_LOG=logs/molhiv/current_p_full_v1
MOLHIV_CACHE=cache/molhiv/prepared_v3
EXPECTED_PARENT=2fda32484871c489c28fb4371d2c67dae6b78eb8

: "${CSGNN_FOLLOWUP_EXPECTED_HEAD:?set CSGNN_FOLLOWUP_EXPECTED_HEAD to the committed follow-up HEAD}"
: "${CSGNN_FOLLOWUP_EXPECTED_TREE:?set CSGNN_FOLLOWUP_EXPECTED_TREE to the committed follow-up tree}"

cd "$REPO_ROOT"
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=/data3/qhu/CSGNN/codes
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/csgnn-scientific-followup-mpl
mkdir -p "$MPLCONFIGDIR"

test "$(git branch --show-current)" = experiment/zinc-scientific-recovery-v1
test "$(git rev-parse HEAD)" = "$CSGNN_FOLLOWUP_EXPECTED_HEAD"
test "$(git rev-parse 'HEAD^{tree}')" = "$CSGNN_FOLLOWUP_EXPECTED_TREE"
test "$(git rev-parse 'HEAD^')" = "$EXPECTED_PARENT"
test -z "$(git status --porcelain=v1)"

PROTOCOL_SHA=$(sha256sum "$PROTOCOL" | awk '{print $1}')
test -n "$PROTOCOL_SHA"

mkdir -p results/scientific_followup_v1/drivers
DRIVER_ROOT=results/scientific_followup_v1/drivers

run_logged() {
  local label=$1
  shift
  local stdout_log="$DRIVER_ROOT/${label}.stdout.log"
  local rc_log="$DRIVER_ROOT/${label}.rc"
  local rc=0
  test ! -e "$stdout_log"
  test ! -e "$rc_log"
  set +e
  "$@" 2>&1 | tee "$stdout_log"
  rc=${PIPESTATUS[0]}
  set -e
  printf '%s\n' "$rc" > "$rc_log"
  if (( rc != 0 )); then
    printf 'STOP: %s failed with rc=%s\n' "$label" "$rc" >&2
    exit "$rc"
  fi
}

run_logged molpcba_readiness \
  "$PYTHON" codes/scripts/aggregate_scientific_followup_v1.py molpcba-readiness --protocol "$PROTOCOL"

run_logged naphthalene_fused_ring \
  "$PYTHON" codes/scripts/render_naphthalene_fused_ring_v1.py \
    --output-dir results/scientific_followup_v1/naphthalene_fused_ring

ALL_CYCLE_MANIFEST=cache/csgnn/zinc_all_cycle_control_v1_k4_r6/manifest.json
if [[ -e cache/csgnn/zinc_all_cycle_control_v1_k4_r6 && ! -f "$ALL_CYCLE_MANIFEST" ]]; then
  printf 'STOP: partial all-cycle cache exists: %s\n' "cache/csgnn/zinc_all_cycle_control_v1_k4_r6" >&2
  exit 1
fi
if [[ -f "$ALL_CYCLE_MANIFEST" ]]; then
  run_logged zinc_all_cycle_cache_verify \
    "$PYTHON" codes/experiments/run_zinc_pilot_v3.py \
      --build-control-cache --protocol "$PROTOCOL" --device cpu
else
  run_logged zinc_all_cycle_cache_build \
    "$PYTHON" codes/experiments/run_zinc_pilot_v3.py \
      --build-control-cache --protocol "$PROTOCOL" --device cpu
fi

molhiv_cache_common=(
  --track unified_cem
  --study_id molhiv_current_p_full_v1
  --comparison_group_id molhiv_current_p_full_v1
  --treatment_axis variant
  --backbone GINE
  --protocol_override current_p_full_v1
  --scientific_protocol "$PROTOCOL"
  --cache_schema_version 3
  --cache_scope full_dataset
  --seeds 0
  --batch_size 32
  --hidden_dim 64
  --num_layers 3
  --dropout 0.0
  --lr 0.001
  --weight_decay 0.0
  --path_radius 3
  --cycle_radius 6
  --device cpu
  --data_root "$REPO_ROOT/datasets/ogb"
  --save_dir "$REPO_ROOT/$MOLHIV_RESULT/cache_build"
  --log_dir "$REPO_ROOT/$MOLHIV_LOG/cache_build"
  --cache_root "$REPO_ROOT/$MOLHIV_CACHE"
  --progress_every 1000
)

P_CACHE_DIR_GLOB="$MOLHIV_CACHE/bfs_exact_hops_2_3__cc_none"
if [[ -d "$P_CACHE_DIR_GLOB" ]]; then
  run_logged molhiv_p_cache_verify \
    "$PYTHON" codes/experiments/run_molhiv.py \
      "${molhiv_cache_common[@]}" --variant corrected_path_cem_K3 --validate_cache_only
else
  run_logged molhiv_p_cache_build \
    "$PYTHON" codes/experiments/run_molhiv.py \
      "${molhiv_cache_common[@]}" --variant corrected_path_cem_K3 \
      --precompute_cache_only --allow_full_v3_cache_build
fi

run_logged molhiv_full_cache_verify \
  "$PYTHON" codes/experiments/run_molhiv.py \
    "${molhiv_cache_common[@]}" --variant corrected_full_cem_K3_R6 --validate_cache_only

gpu0_ready() {
  local free_mib
  local pid
  local owner
  local blocked=0
  local ignored_users=${CSGNN_FOLLOWUP_IGNORED_GPU0_USERS:-jhlu}
  free_mib=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  while IFS= read -r pid; do
    pid=$(printf '%s' "$pid" | tr -d ' ')
    [[ -z "$pid" ]] && continue
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ' || true)
    [[ -n "$owner" ]] || owner=unknown
    if [[ ",${ignored_users}," != *",${owner},"* ]]; then
      printf '[%s] GPU0 blocked by pid=%s owner=%s\n' "$(date '+%F %T')" "$pid" "$owner"
      blocked=1
    else
      printf '[%s] GPU0 approved ignored process pid=%s owner=%s\n' "$(date '+%F %T')" "$pid" "$owner"
    fi
  done < <(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
  if (( blocked == 0 )) && (( free_mib >= 30000 )); then
    printf '[%s] GPU0 ready; free_mib=%s\n' "$(date '+%F %T')" "$free_mib"
    return 0
  fi
  printf '[%s] GPU0 not ready; free_mib=%s required=30000\n' "$(date '+%F %T')" "$free_mib"
  return 1
}

printf 'CPU preparation complete; polling GPU0 every 60 seconds without killing any process.\n'
while ! gpu0_ready; do
  sleep 60
done

test -z "$(git status --porcelain=v1)"
test "$(git rev-parse HEAD)" = "$CSGNN_FOLLOWUP_EXPECTED_HEAD"
test "$(git rev-parse 'HEAD^{tree}')" = "$CSGNN_FOLLOWUP_EXPECTED_TREE"

zinc_test_one() {
  local variant=$1
  local seed=$2
  local label="zinc_${variant}_seed_${seed}_test_once"
  local run_dir="$ZINC_RECOVERY_RESULT/$variant/seed_$seed"
  if [[ -f "$run_dir/test_completion.json" ]]; then
    run_logged "${label}_verify_skip" \
      "$PYTHON" codes/experiments/run_zinc_pilot_v3.py \
        --verify-test --protocol "$PROTOCOL" --variant "$variant" --seed "$seed" --device cuda:0 \
        --result-root "$ZINC_RECOVERY_RESULT" --checkpoint-root "$ZINC_RECOVERY_CHECKPOINT" --log-root "$ZINC_RECOVERY_LOG"
    return
  fi
  if [[ -e "$run_dir/test_inference_started.json" || -e "$run_dir/test_result.json" || -e "$run_dir/test_once_receipt.json" ]]; then
    printf 'STOP: post-test incomplete run requires manual audit: %s\n' "$run_dir" >&2
    exit 1
  fi
  run_logged "$label" \
    "$PYTHON" codes/experiments/run_zinc_pilot_v3.py \
      --test-once --protocol "$PROTOCOL" --variant "$variant" --seed "$seed" --device cuda:0 \
      --result-root "$ZINC_RECOVERY_RESULT" --checkpoint-root "$ZINC_RECOVERY_CHECKPOINT" --log-root "$ZINC_RECOVERY_LOG"
}

for seed in 3 4 5 6 7 8 9; do
  zinc_test_one hop_gine_geodesic "$seed"
  zinc_test_one full_csgnn_geodesic_cc "$seed"
done

run_logged zinc_ten_seed_test_aggregate \
  "$PYTHON" codes/scripts/aggregate_scientific_followup_v1.py zinc-test --protocol "$PROTOCOL"

zinc_control_one() {
  local variant=$1
  local seed=$2
  local label="zinc_${variant}_seed_${seed}_validation"
  local run_dir="$ZINC_CONTROL_RESULT/$variant/seed_$seed"
  local checkpoint_dir="$ZINC_CONTROL_CHECKPOINT/$variant/seed_$seed"
  if [[ -f "$run_dir/validation_completion.json" ]]; then
    run_logged "${label}_verify_skip" \
      "$PYTHON" codes/experiments/run_zinc_pilot_v3.py \
        --verify-validation --protocol "$PROTOCOL" --variant "$variant" --seed "$seed" --device cuda:0 \
        --result-root "$ZINC_CONTROL_RESULT" --checkpoint-root "$ZINC_CONTROL_CHECKPOINT" --log-root "$ZINC_CONTROL_LOG"
    return
  fi
  if [[ -e "$run_dir" || -e "$checkpoint_dir" ]]; then
    printf 'STOP: partial ZINC control run requires manual audit: %s seed %s\n' "$variant" "$seed" >&2
    exit 1
  fi
  run_logged "$label" \
    "$PYTHON" codes/experiments/run_zinc_pilot_v3.py \
      --train-validation-only --protocol "$PROTOCOL" --variant "$variant" --seed "$seed" --device cuda:0 \
      --result-root "$ZINC_CONTROL_RESULT" --checkpoint-root "$ZINC_CONTROL_CHECKPOINT" --log-root "$ZINC_CONTROL_LOG"
}

zinc_control_one base_gine 3
zinc_control_one cc_witness_gine 3
zinc_control_one base_gine 4
zinc_control_one cc_witness_gine 4
for seed in 0 1 2 3 4; do
  zinc_control_one full_shuffled_incidence "$seed"
done
for seed in 0 1 2; do
  zinc_control_one full_all_bounded_cycles "$seed"
done

run_logged zinc_control_validation_aggregate \
  "$PYTHON" codes/scripts/aggregate_scientific_followup_v1.py zinc-controls --protocol "$PROTOCOL"

molhiv_one() {
  local variant=$1
  local seed=$2
  local label="molhiv_${variant}_seed_${seed}"
  local canonical_variant
  case "$variant" in
    corrected_path_cem_K3) canonical_variant=corrected_path_cem ;;
    corrected_full_cem_K3_R6) canonical_variant=corrected_full_cem ;;
    *) printf 'STOP: unexpected MolHIV variant %s\n' "$variant" >&2; exit 1 ;;
  esac
  local completion_count
  completion_count=$(find "$MOLHIV_RESULT/checkpoints" -path "*/$canonical_variant/*/seed_$seed/completion.json" -type f 2>/dev/null | wc -l || true)
  if (( completion_count > 1 )); then
    printf 'STOP: duplicate MolHIV completions detected for %s seed %s\n' "$variant" "$seed" >&2
    exit 1
  fi
  local phase=train
  if (( completion_count == 1 )); then
    phase=verify_skip
  fi
  run_logged "${label}_${phase}" \
    "$PYTHON" codes/experiments/run_molhiv.py \
      --track unified_cem --variant "$variant" \
      --study_id molhiv_current_p_full_v1 --comparison_group_id molhiv_current_p_full_v1 \
      --treatment_axis variant --backbone GINE --protocol_override current_p_full_v1 \
      --scientific_protocol "$PROTOCOL" --final_run --expected_run_count 10 \
      --scientific_label current_molhiv_p_full_five_seed_v1 \
      --require_complete_cache --cache_schema_version 3 --cache_scope full_dataset \
      --seeds "$seed" --epochs 50 --checkpoint_every 1 --skip_completed \
      --batch_size 32 --hidden_dim 64 --num_layers 3 --dropout 0.0 \
      --lr 0.001 --weight_decay 0.0 --early_stopping_patience 10 \
      --path_radius 3 --cycle_radius 6 --device cuda \
      --physical_gpu_index 0 --logical_cuda_index 0 --cuda_visible_devices 0 \
      --cublas_workspace_config :4096:8 \
      --cuda_determinism_policy torch_deterministic_algorithms_cublas_workspace_config \
      --cuda_determinism_environment_validated \
      --data_root "$REPO_ROOT/datasets/ogb" \
      --save_dir "$REPO_ROOT/$MOLHIV_RESULT" \
      --log_dir "$REPO_ROOT/$MOLHIV_LOG/$variant/seed_$seed" \
      --cache_root "$REPO_ROOT/$MOLHIV_CACHE" --progress_every 1000
}

for seed in 0 1 2 3 4; do
  molhiv_one corrected_path_cem_K3 "$seed"
  molhiv_one corrected_full_cem_K3_R6 "$seed"
done

run_logged molhiv_five_seed_aggregate \
  "$PYTHON" codes/scripts/aggregate_scientific_followup_v1.py molhiv --protocol "$PROTOCOL"

run_logged preprocessing_end_to_end_cost_aggregate \
  "$PYTHON" codes/scripts/aggregate_scientific_followup_v1.py costs --protocol "$PROTOCOL"

printf '%s\n' SCIENTIFIC_FOLLOWUP_COMPLETE
