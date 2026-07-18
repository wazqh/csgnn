#!/usr/bin/env bash
set -euo pipefail

SESSION=${CSGNN_FOLLOWUP_TMUX_SESSION:-csgnn-scientific-followup-v1}
: "${CSGNN_FOLLOWUP_EXPECTED_HEAD:?set CSGNN_FOLLOWUP_EXPECTED_HEAD}"
: "${CSGNN_FOLLOWUP_EXPECTED_TREE:?set CSGNN_FOLLOWUP_EXPECTED_TREE}"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  printf 'tmux session already exists: %s\n' "$SESSION" >&2
  exit 1
fi

tmux new-session -d -s "$SESSION" \
  "cd /data3/qhu/CSGNN && CSGNN_FOLLOWUP_EXPECTED_HEAD='$CSGNN_FOLLOWUP_EXPECTED_HEAD' CSGNN_FOLLOWUP_EXPECTED_TREE='$CSGNN_FOLLOWUP_EXPECTED_TREE' CSGNN_FOLLOWUP_IGNORED_GPU0_USERS='${CSGNN_FOLLOWUP_IGNORED_GPU0_USERS:-jhlu}' exec bash scripts/run_scientific_followup_v1.sh"

printf 'started tmux session: %s\n' "$SESSION"
printf 'attach: tmux attach -t %s\n' "$SESSION"
printf 'driver logs: /data3/qhu/CSGNN/results/scientific_followup_v1/drivers\n'

