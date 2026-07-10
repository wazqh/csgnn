from __future__ import annotations

from pathlib import Path
import csv

from scripts import check_molecular_environment as envcheck


ROOT = Path(__file__).resolve().parents[2]


def test_preflight_detects_array_api_text():
    report = {"stderr": "AttributeError: _ARRAY_API not found"}
    assert "_ARRAY_API not found" in envcheck.has_forbidden_abi_text(report)


def test_preflight_detects_compiled_numpy_1x_warning():
    report = {"stderr": "A module that was compiled using NumPy 1.x cannot be run in NumPy 2.4.4"}
    assert "compiled using NumPy 1.x" in envcheck.has_forbidden_abi_text(report)


def test_preflight_detects_failed_rdkit_import():
    step = envcheck.capture_step("failed_import", lambda: (_ for _ in ()).throw(ImportError("rdkit failed")))
    assert not step["ok"]
    assert "ImportError" in step["error"]


def test_preflight_detects_failed_benzene_parse():
    step = envcheck.capture_step("failed_parse", lambda: (_ for _ in ()).throw(RuntimeError("RDKit failed to parse SMILES: c1ccccc1")))
    assert not step["ok"]
    assert "c1ccccc1" in step["error"]


def test_compatible_environment_returns_pass_when_rdkit_is_installed():
    distribution, _ = envcheck.installed_rdkit_distribution()
    if distribution == "none":
        return
    report = envcheck.build_report()
    assert report["environment_preflight_passed"]
    assert report["environment_abi_status"] == "compatible"


def test_version_metadata_is_recorded():
    report = envcheck.build_report()
    versions = report["versions"]
    for key in ("numpy", "rdkit_distribution", "rdkit_version", "ogb", "torch", "torch-geometric"):
        assert key in versions


def test_constraints_file_contains_exact_numpy_and_rdkit_versions():
    text = (ROOT / "environment" / "molhiv-constraints.txt").read_text(encoding="utf-8")
    assert "numpy==1.26.4" in text
    assert "rdkit-pypi==2022.9.5" in text
    assert "ogb==1.3.6" in text


def test_previous_abi_invalid_smoke_artifacts_are_absent_or_excluded():
    smoke_dir = ROOT / "results" / "molhiv" / "smoke"
    if not smoke_dir.exists():
        return
    run_paths = sorted(smoke_dir.glob("molhiv_smoke_runs*.csv"))
    assert run_paths
    for path in run_paths:
        for row in csv.DictReader(path.open(newline="", encoding="utf-8")):
            assert row.get("environment_abi_status") == "compatible"
            assert row.get("environment_preflight_passed") == "True"
            assert row.get("smoke_only") == "True"
            assert row.get("exclude_from_final_summary") == "True"
