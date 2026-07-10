#!/usr/bin/env bash
set -euo pipefail

cd /data3/qhu/CSGNN
echo "== active synthetic processes =="
pgrep -af "codes/experiments/run_synthetic.py" || true
echo "== latest checkpoint =="
find cache/synthetic_phase_c/checkpoints -type f -name '*.json' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 || true
echo "== latest log tail =="
latest_log="$(find logs/synthetic_phase_c -type f -name '*.log' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)"
if [[ -n "${latest_log}" ]]; then
  echo "${latest_log}"
  tail -40 "${latest_log}" || true
fi
echo "== completed output rows =="
find results/synthetic_phase_c -type f -name '*.csv' -print0 2>/dev/null | while IFS= read -r -d '' file; do
  rows=$(( $(wc -l < "${file}") - 1 ))
  echo "${rows} ${file}"
done | sort -nr | head -20
echo "== nvidia-smi =="
nvidia-smi || true
