#!/usr/bin/env bash
set -euo pipefail

cd /data3/qhu/CSGNN

SESSION=csgnn-experiment-completion-v1
: "${CSGNN_EXPERIMENT_COMPLETION_EXPECTED_HEAD:?set exact committed experiment-completion HEAD}"
: "${CSGNN_EXPERIMENT_COMPLETION_EXPECTED_TREE:?set exact committed experiment-completion tree}"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  printf 'tmux session already exists: %s\n' "$SESSION" >&2
  exit 1
fi

tmux new-session -d -s "$SESSION" \
  "cd /data3/qhu/CSGNN && CSGNN_EXPERIMENT_COMPLETION_EXPECTED_HEAD=$CSGNN_EXPERIMENT_COMPLETION_EXPECTED_HEAD CSGNN_EXPERIMENT_COMPLETION_EXPECTED_TREE=$CSGNN_EXPERIMENT_COMPLETION_EXPECTED_TREE exec bash scripts/run_csgnn_experiment_completion_v1.sh"

tmux has-session -t "$SESSION"
printf 'Started tmux session: %s\n' "$SESSION"
printf 'Attach: tmux attach -t %s\n' "$SESSION"
printf 'Monitor: tail -f /data3/qhu/CSGNN/logs/zinc/all_cycle_extension_v1_k4_r6/drivers/*.stdout.log\n'
