from __future__ import annotations

import importlib.util
import inspect
import sys
import traceback
from pathlib import Path


REQUIRED_TEST_FILES = {
    "test_csgnn_cycle_runtime_v2.py",
    "test_csgnn_zinc_pilot_v3.py",
    "test_csgnn_zinc_adapter_cache_v2.py",
    "test_csgnn_zinc_pilot_v2.py",
    "test_csgnn_zinc_pilot_v1.py",
    "test_csgnn_zinc_coverage_cost_v1.py",
    "test_csgnn_neural_architecture_v1.py",
    "test_csgnn_deterministic_cswl.py",
    "test_csgnn_paper_mainline.py",
    "test_csgnn_structural_compiler_v4.py",
    "test_molhiv_settings_lock.py",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load test module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    repo_root = _repo_root()
    sys.path.insert(0, str(repo_root / "codes"))
    test_dir = repo_root / "codes" / "tests"
    failures: list[tuple[Path, str, BaseException]] = []
    count = 0

    missing_required = REQUIRED_TEST_FILES - {path.name for path in test_dir.glob("test_*.py")}
    if missing_required:
        raise RuntimeError(f"Missing required test modules: {sorted(missing_required)}")

    for path in sorted(test_dir.glob("test_*.py")):
        module = _load_module(path)
        for name, fn in sorted(vars(module).items()):
            if not (name.startswith("test_") and callable(fn)):
                continue
            if inspect.signature(fn).parameters:
                print(f"SKIP {path.relative_to(repo_root)}:{name} parameterized")
                continue
            count += 1
            try:
                fn()
            except BaseException as exc:
                failures.append((path, name, exc))
                print(f"FAIL {path.relative_to(repo_root)}:{name}: {exc!r}")
                traceback.print_exc()
            else:
                print(f"PASS {path.relative_to(repo_root)}:{name}")

    print(f"tests_run={count} passed={count - len(failures)} failed={len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
