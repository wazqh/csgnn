#!/usr/bin/env bash
set -euo pipefail

GPU_INDEX=0
MEM_THRESHOLD_MIB="${MEM_THRESHOLD_MIB:-5000}"
UTIL_THRESHOLD_PCT="${UTIL_THRESHOLD_PCT:-10}"
INTERVAL_SEC="${INTERVAL_SEC:-30}"

echo "Watching GPU ${GPU_INDEX}"
echo "Available when memory < ${MEM_THRESHOLD_MIB} MiB and utilization < ${UTIL_THRESHOLD_PCT}%"
echo "Press Ctrl+C to stop."
echo

while true; do
  line="$(
    nvidia-smi \
      --id="${GPU_INDEX}" \
      --query-gpu=memory.used,utilization.gpu \
      --format=csv,noheader,nounits 2>/dev/null
  )"

  mem_used="$(awk -F',' '{gsub(/ /,"",$1); print $1}' <<< "$line")"
  util_used="$(awk -F',' '{gsub(/ /,"",$2); print $2}' <<< "$line")"

  printf '[%s] GPU 0: memory=%s MiB, util=%s%%\n' \
    "$(date '+%F %T')" "$mem_used" "$util_used"

  if (( mem_used < MEM_THRESHOLD_MIB && util_used < UTIL_THRESHOLD_PCT )); then
    echo
    echo "GPU 0 is available."
    printf '\a\a\a'
    exit 0
  fi

  sleep "$INTERVAL_SEC"
done
