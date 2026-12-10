#!/usr/bin/env bash
set -euo pipefail

PATH_G1_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PATH_G1_ROOT/configs/teleop/local.env"
source "$PATH_G1_ROOT/scripts/ensure_televuer_tls.sh"
ensure_televuer_tls

cd "$PATH_G1_ROOT"
args=(
  --televuer-cert "${PATH_TELEVUER_CERT:-$HOME/.config/xr_teleoperate/cert.pem}"
  --televuer-key "${PATH_TELEVUER_KEY:-$HOME/.config/xr_teleoperate/key.pem}"
)
if [[ -n "${PATH_XR_INWARD_WRIST_ROLL_DEG:-}" ]]; then
  args+=(--inward-wrist-roll-deg "$PATH_XR_INWARD_WRIST_ROLL_DEG")
fi
if [[ -n "${PATH_TELEVUER_ROOT:-}" ]]; then
  args+=(--televuer-root "$PATH_TELEVUER_ROOT")
fi
exec "$PATH_PYTHON" boost/teleop/path_streaming/galaxy_xr_manager_thread_server.py "${args[@]}" "$@"
