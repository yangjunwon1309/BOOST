#!/usr/bin/env bash
set -euo pipefail

REPO="/home/yjw/BOOST"
PIXI="/home/yjw/.pixi/bin/pixi"
MANIFEST="/home/yjw/.cache/boost-sim-eval-v3/pixi.toml"
SESSION="simeval_v3_gc_soft"

if "${PIXI}" run --manifest-path "${MANIFEST}" tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}"
  exit 0
fi

"${PIXI}" run --manifest-path "${MANIFEST}" tmux new-session -d -s "${SESSION}" \
  "cd '${REPO}' && ./scripts/run_sim_eval_v3_gc_soft.sh"
echo "Started tmux session ${SESSION}. Attach with: ${PIXI} run --manifest-path '${MANIFEST}' tmux attach-session -t '${SESSION}'"
