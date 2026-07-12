from __future__ import annotations

import os
import stat
import subprocess
import tempfile
from pathlib import Path

from scripts import validate_molhiv_seed0_gpu_amendment as amendment


ROOT = Path(__file__).resolve().parents[2]


def _payload():
    return amendment.load_yaml(ROOT / "configs" / "molhiv_seed0_gpu_execution_amendment.yaml")


def _expect_invalid(payload, text: str) -> None:
    try:
        amendment.validate_payload(payload, preflight_only=True)
    except ValueError as exc:
        assert text in str(exc)
    else:
        raise AssertionError(f"expected amendment validation failure containing {text!r}")


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _run_with_fake_host_tools(nvidia_smi: str, ps_script: str | None = None):
    (ROOT / "tmp" / "tests").mkdir(parents=True, exist_ok=True)
    tmp = tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests")
    bin_dir = Path(tmp.name)
    log_path = bin_dir / "calls.log"
    script = nvidia_smi.replace("__LOG__", str(log_path))
    _write_executable(bin_dir / "nvidia-smi", script)
    if ps_script is not None:
        _write_executable(bin_dir / "ps", ps_script)
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), "integration-seed0-v3-recovery2", "--host-gpu-preflight-only"],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        env=env,
    )
    calls = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    tmp.cleanup()
    return result, calls


def _nvidia_smi_fixture(*, memory: int = 0, util: int = 0, name: str = "NVIDIA A100-PCIE-40GB", compute: str = "") -> str:
    return f"""#!/usr/bin/env bash
echo "$*" >> "__LOG__"
case "$*" in
  *"-i 0"*|*"--id=0"*) echo "unexpected gpu0 inspection" >&2; exit 9 ;;
esac
if [[ "$*" == *"--query-gpu=uuid,name,memory.used,utilization.gpu"* ]]; then
  echo "GPU-uuid-1, {name}, {memory}, {util}"
  exit 0
fi
if [[ "$*" == *"--query-compute-apps=pid,used_memory"* ]]; then
  cat <<'EOF'
{compute}
EOF
  exit 0
fi
exit 1
"""


def test_valid_amendment_passes():
    result = amendment.validate_payload(_payload(), preflight_only=True)
    assert result["amendment_validation_status"] == "passed"
    assert result["approved_physical_gpu_index"] == 1
    assert result["logical_cuda_device"] == "cuda:0"
    assert result["matrix_preserved"] is True
    assert result["preflight_only_side_effects"]["invokes_cuda"] is False
    assert result["preflight_only_side_effects"]["invokes_nvidia_smi"] is False


def test_wrong_physical_index_rejected():
    payload = _payload()
    payload["approved_physical_gpu_index"] = 0
    _expect_invalid(payload, "approved_physical_gpu_index")


def test_selection_and_fallback_flags_rejected():
    for key in ("automatic_gpu_selection_allowed", "gpu_fallback_allowed", "cpu_fallback_allowed"):
        payload = _payload()
        payload[key] = True
        _expect_invalid(payload, key)


def test_pilot_final_general_approval_flags_rejected():
    for key in ("pilot_approved", "final_seed_approved", "general_gpu_training_approved"):
        payload = _payload()
        payload[key] = True
        _expect_invalid(payload, key)


def test_base_approval_digest_and_study_protocol_mismatch_rejected():
    payload = _payload()
    payload["base_approval_sha256"] = "0" * 64
    _expect_invalid(payload, "base_approval_sha256")
    payload = _payload()
    payload["approved_study_id"] = "other"
    _expect_invalid(payload, "approved_study_id")
    payload = _payload()
    payload["approved_protocol"] = "pilot"
    _expect_invalid(payload, "approved_protocol")


def test_exact_matrix_epoch_and_roots_remain_unchanged():
    base = amendment.base_validator.load_yaml(ROOT / "configs" / "molhiv_seed0_integration_approval.yaml")
    matrix = base["approved_matrix"]
    assert [row["variant"] for row in matrix["variants"]] == [
        "base",
        "corrected_full_cem_K3_R6",
        "reconstruction_gine_cc_lenbin_R11",
    ]
    assert matrix["seed_values"] == [0]
    assert matrix["max_epochs"] == 1
    script = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    assert "results/molhiv/integration_v3_seed0" in script
    assert "logs/molhiv/integration_v3_seed0" in script


def test_preflight_only_does_not_invoke_nvidia_smi_or_cuda():
    (ROOT / "tmp" / "tests").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        bin_dir = Path(tmp)
        _write_executable(bin_dir / "nvidia-smi", "#!/usr/bin/env bash\nexit 9\n")
        env = dict(os.environ)
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
        result = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), "integration-seed0-v3-recovery2", "--preflight-only"],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            env=env,
        )
    assert result.returncode == 0, result.stderr
    assert "physical_gpu_index=1" in result.stdout
    assert "logical_cuda_device=cuda:0" in result.stdout
    assert "cuda_available" not in result.stdout


def test_host_gpu_preflight_inspects_gpu1_only_and_not_dataset_or_cuda():
    result, calls = _run_with_fake_host_tools(_nvidia_smi_fixture())
    assert result.returncode == 0, result.stderr
    assert "-i 1" in calls
    assert "-i 0" not in calls
    assert "physical_gpu_name=NVIDIA A100-PCIE-40GB" in result.stdout
    assert "cuda_available" not in result.stdout
    assert "runs=" not in result.stdout


def test_foreign_process_on_gpu1_rejects_before_dataset_load():
    ps_script = "#!/usr/bin/env bash\necho 'lwang 01:02:03 python main_train.py'\n"
    result, calls = _run_with_fake_host_tools(_nvidia_smi_fixture(compute="2380693, 35096"), ps_script=ps_script)
    assert result.returncode == 3
    assert "-i 1" in calls
    assert "foreign_gpu1_process pid=2380693 owner=lwang" in result.stderr
    assert "runs=" not in result.stdout


def test_foreign_process_on_gpu0_does_not_reject():
    result, calls = _run_with_fake_host_tools(_nvidia_smi_fixture())
    assert result.returncode == 0, result.stderr
    assert "-i 0" not in calls


def test_excessive_gpu1_memory_unavailable_and_name_mismatch_reject():
    high_mem, _ = _run_with_fake_host_tools(_nvidia_smi_fixture(memory=9000))
    assert high_mem.returncode == 3
    assert "gpu1_threshold_rejected=true" in high_mem.stderr

    unavailable = "#!/usr/bin/env bash\necho \"$*\" >> \"__LOG__\"\nexit 1\n"
    missing, _ = _run_with_fake_host_tools(unavailable)
    assert missing.returncode == 3
    assert "gpu1_unavailable=true" in missing.stderr

    mismatch, _ = _run_with_fake_host_tools(_nvidia_smi_fixture(name="Other GPU"))
    assert mismatch.returncode == 3
    assert "physical_gpu_name_mismatch=true" in mismatch.stderr


def test_script_has_no_automatic_gpu_search_or_cpu_fallback():
    script = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    integration_block = script.split("run_seed0_recovery_integration()")[1].split("validate_route_preflight()")[0]
    assert "CUDA_VISIBLE_DEVICES=\"${APPROVED_PHYSICAL_GPU_INDEX}\"" in integration_block
    assert "APPROVED_PHYSICAL_GPU_INDEX=1" in script
    assert "--device cuda" in script
    assert "--device cpu" not in integration_block
    assert "CUDA_VISIBLE_DEVICES=0" not in script
    assert "for gpu" not in script.lower()
    assert "fallback" not in integration_block.lower()


def test_actual_mode_records_gpu_execution_metadata_in_runner_args():
    script = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    run_block = script.split("run_seed0_recovery_variant()")[1].split("run_seed0_integration()")[0]
    assert "--approved_physical_gpu_index" in run_block
    assert "--physical_gpu_index" in run_block
    assert "--logical_cuda_index 0" in run_block
    assert "--cuda_visible_devices" in run_block
    assert "--gpu_execution_amendment_sha256" in run_block
    assert "--gpu_execution_amendment_status validated" in run_block
    assert "--cublas_workspace_config" in run_block
    assert "--cuda_determinism_environment_validated" in run_block
