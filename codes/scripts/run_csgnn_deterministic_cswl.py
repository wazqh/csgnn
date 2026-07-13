from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn import deterministic_cswl as dc  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic CS-WL experiments.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--run-id", default="run")
    parser.add_argument("--semantic-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--run-all", action="store_true")
    mode.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--accept-from", nargs=2, metavar=("RUN1", "RUN2"))
    args = parser.parse_args(argv)

    if args.workers != 1:
        raise SystemExit("workers other than 1 are not approved until equality is tested")
    config = dc.load_config(args.config)
    if args.verify_existing:
        if args.accept_from:
            report = dc.accept_equal_runs(Path(args.accept_from[0]), Path(args.accept_from[1]), args.output_root)
        else:
            report = dc.verify_existing(args.output_root)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report.get("valid", True) is not False else 1
    report = dc.write_run_outputs(args.output_root, config, preflight_only=args.preflight_only, run_id=args.run_id)
    print(json.dumps(report["gate"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
