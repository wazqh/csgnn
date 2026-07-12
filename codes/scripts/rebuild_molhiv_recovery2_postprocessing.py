from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "codes"))

from csgnn.molhiv_recovery2_postprocessing import rebuild_postprocessing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild MolHIV Recovery2 postprocessed-v2 outputs from immutable artifacts.")
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = rebuild_postprocessing(args.source_root, args.output_root)
    print(json.dumps(result["audit"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
