#!/usr/bin/env bash
set -euo pipefail

cd /data3/qhu/CSGNN

: "${CSGNN_EXPANSION_EXPECTED_HEAD:?set CSGNN_EXPANSION_EXPECTED_HEAD to the committed expansion HEAD}"
: "${CSGNN_EXPANSION_EXPECTED_TREE:?set CSGNN_EXPANSION_EXPECTED_TREE to the committed expansion tree}"

SESSION_NAME=zinc-recovery-expansion-v1
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  printf 'TMUX_SESSION_ALREADY_EXISTS session=%s\n' "$SESSION_NAME" >&2
  exit 40
fi

printf -v launch_command \
  'cd %q && CSGNN_EXPANSION_EXPECTED_HEAD=%q CSGNN_EXPANSION_EXPECTED_TREE=%q exec bash %q' \
  /data3/qhu/CSGNN \
  "$CSGNN_EXPANSION_EXPECTED_HEAD" \
  "$CSGNN_EXPANSION_EXPECTED_TREE" \
  scripts/run_zinc_scientific_recovery_expansion_v1.sh

tmux new-session -d -s "$SESSION_NAME" "$launch_command"
printf 'TMUX_SESSION_STARTED session=%s\n' "$SESSION_NAME"
printf 'ATTACH_COMMAND=tmux attach -t %s\n' "$SESSION_NAME"
