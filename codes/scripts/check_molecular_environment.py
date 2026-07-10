from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import platform
import sys
import traceback
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


FORBIDDEN_ABI_STRINGS = [
    "_ARRAY_API not found",
    "compiled using NumPy 1.x",
    "numpy.core.multiarray failed to import",
    "dtype size changed",
    "binary incompatibility",
]


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "NOT INSTALLED"


def installed_rdkit_distribution() -> tuple[str, str]:
    rdkit = package_version("rdkit")
    rdkit_pypi = package_version("rdkit-pypi")
    if rdkit != "NOT INSTALLED" and rdkit_pypi != "NOT INSTALLED":
        return "conflict:rdkit+rdkit-pypi", f"rdkit={rdkit};rdkit-pypi={rdkit_pypi}"
    if rdkit != "NOT INSTALLED":
        return "rdkit", rdkit
    if rdkit_pypi != "NOT INSTALLED":
        return "rdkit-pypi", rdkit_pypi
    return "none", "NOT INSTALLED"


def capture_step(name: str, fn) -> dict[str, Any]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    result: dict[str, Any] = {"name": name, "ok": False, "stdout": "", "stderr": "", "error": ""}
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            payload = fn()
        result["ok"] = True
        result["payload"] = payload
    except BaseException as exc:
        result["error"] = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        result["traceback"] = traceback.format_exc()
    finally:
        result["stdout"] = stdout.getvalue()
        result["stderr"] = stderr.getvalue()
    return result


def has_forbidden_abi_text(report: dict[str, Any]) -> list[str]:
    text_parts = [json.dumps(report, sort_keys=True)]
    joined = "\n".join(text_parts)
    return [needle for needle in FORBIDDEN_ABI_STRINGS if needle in joined]


def import_modules() -> dict[str, str]:
    modules = [
        "numpy",
        "rdkit",
        "rdkit.Chem",
        "ogb.graphproppred",
        "torch",
        "torch_geometric",
        "pandas",
        "scipy",
        "sklearn",
    ]
    imported = {}
    for name in modules:
        module = importlib.import_module(name)
        imported[name] = getattr(module, "__version__", "imported")
    return imported


def molecule_checks() -> dict[str, Any]:
    from rdkit import Chem

    checks = {}
    for smiles in ["c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O"]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise RuntimeError(f"RDKit failed to parse SMILES: {smiles}")
        canonical = Chem.MolToSmiles(mol)
        round_trip = Chem.MolFromSmiles(canonical)
        if round_trip is None:
            raise RuntimeError(f"RDKit failed SMILES round-trip: {smiles} -> {canonical}")
        checks[smiles] = {
            "atoms": int(mol.GetNumAtoms()),
            "bonds": int(mol.GetNumBonds()),
            "rings": int(mol.GetRingInfo().NumRings()),
            "canonical": canonical,
            "round_trip_ok": True,
        }
    if checks["c1ccccc1"]["atoms"] != 6:
        raise RuntimeError("Benzene atom count is not 6")
    return checks


def build_report() -> dict[str, Any]:
    rdkit_distribution, rdkit_version = installed_rdkit_distribution()
    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "versions": {
            "numpy": package_version("numpy"),
            "rdkit": package_version("rdkit"),
            "rdkit-pypi": package_version("rdkit-pypi"),
            "rdkit_distribution": rdkit_distribution,
            "rdkit_version": rdkit_version,
            "ogb": package_version("ogb"),
            "torch": package_version("torch"),
            "torch-geometric": package_version("torch-geometric"),
            "pandas": package_version("pandas"),
            "scipy": package_version("scipy"),
            "scikit-learn": package_version("scikit-learn"),
        },
        "steps": [],
    }
    report["steps"].append(capture_step("imports", import_modules))
    report["steps"].append(capture_step("molecule_checks", molecule_checks))
    forbidden = has_forbidden_abi_text(report)
    report["forbidden_abi_strings_detected"] = forbidden
    report["environment_abi_status"] = "compatible" if not forbidden and all(step["ok"] for step in report["steps"]) else "incompatible"
    report["environment_preflight_passed"] = report["environment_abi_status"] == "compatible"
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check MolHIV molecular Python environment compatibility.")
    parser.add_argument("--output", default="")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report()
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.strict and not report["environment_preflight_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
