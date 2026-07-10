from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


EXPECTED_DENOMINATORS = {
    ("EXP", None): 600,
    ("SR25", None): 105,
    ("GRAPH8C", None): 61788286,
}


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def validate_rows(rows: list[dict], *, allow_smoke: bool = False) -> list[str]:
    errors: list[str] = []
    seen = set()
    for idx, row in enumerate(rows):
        key = (
            row.get("track"),
            row.get("protocol"),
            row.get("dataset"),
            row.get("dataset_name"),
            row.get("method", row.get("model")),
            row.get("seed"),
            row.get("epsilon"),
            row.get("K"),
            row.get("R"),
        )
        if key in seen:
            errors.append(f"duplicate row {idx}: {key}")
        seen.add(key)
        for field in ("track", "protocol", "dataset", "pair_protocol", "num_graphs", "num_candidate_pairs", "run_status"):
            if row.get(field, "") == "":
                errors.append(f"row {idx} missing {field}")
        if row.get("config_hash", "") == "":
            errors.append(f"row {idx} missing config_hash")
        if row.get("dataset") == "EXP":
            for field in ("data_source", "data_path", "data_sha256", "data_upstream_commit", "data_validation_status"):
                if row.get(field, "") == "":
                    errors.append(f"row {idx} missing EXP provenance field {field}")
            if row.get("data_validation_status") != "ok":
                errors.append(f"row {idx} EXP validation status is {row.get('data_validation_status')!r}")
        if row.get("run_status") == "checkpointed":
            errors.append(f"row {idx} is checkpointed, not complete")
        if row.get("track") == "unified_deterministic" and row.get("protocol") != "deterministic":
            errors.append(f"row {idx} mixes deterministic track/protocol")
        if row.get("track") == "legacy_reproduction" and row.get("protocol") != "legacy_neural":
            errors.append(f"row {idx} mixes legacy track/protocol")
        if not allow_smoke:
            expected = EXPECTED_DENOMINATORS.get((row.get("dataset"), None))
            if expected is not None and int(float(row.get("num_candidate_pairs", 0))) != expected:
                errors.append(f"row {idx} denominator {row.get('num_candidate_pairs')} != {expected}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Phase C synthetic result CSVs.")
    parser.add_argument("csv_paths", nargs="+")
    parser.add_argument("--allow_smoke", action="store_true")
    args = parser.parse_args()
    errors = []
    for csv_path in args.csv_paths:
        path = Path(csv_path)
        rows = _read(path)
        errors.extend(f"{path}: {error}" for error in validate_rows(rows, allow_smoke=args.allow_smoke))
    if errors:
        for error in errors:
            print(error)
        return 1
    print("synthetic_phase_c_validation=ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
