#!/usr/bin/env bash
set -euo pipefail

BOOST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$BOOST_ROOT/configs/teleop/local.env"

cd "$BOOST_ROOT"
exec "$PATH_PYTHON" boost/teleop/path_streaming/pico_xr_manager.py \
  --vr-pose-debug-port 5566 \
  --vr-pose-debug-hz 90 \
  "$@"
