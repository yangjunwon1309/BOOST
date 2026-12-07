#!/usr/bin/env bash
set -euo pipefail

BOOST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$BOOST_ROOT/configs/teleop/local.env"
export PATH_AUTO_ARM_XR_TRACKING=0

if [[ "${PIXI_PROJECT_ROOT:-}" != "$BOOST_ROOT" ]]; then
  echo "Run this stack through Pixi: pixi run -e thor-teleop path-teleop" >&2
  exit 2
fi
if [[ ! -t 0 ]]; then
  echo "PATH terminal controls need an interactive terminal (r/s/q)." >&2
  exit 2
fi

data_root="${BOOST_PATH_EXPERIMENT_DATA_ROOT:-$HOME/data/boost/path_wrist_experiments}"
mkdir -p "$data_root"

xr_pid=""
recorder_pid=""
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  for pid in "$xr_pid" "$recorder_pid"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$xr_pid" "$recorder_pid"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" 2>/dev/null || true
    fi
  done
  exit "$status"
}
trap cleanup EXIT INT TERM

cd "$BOOST_ROOT"
xr_device="${BOOST_XR_DEVICE:-pico}"
case "$xr_device" in
  pico)
    xr_manager=(bash scripts/run_pico_xr_manager.sh)
    ;;
  galaxy)
    xr_manager=(bash scripts/run_galaxy_xr_manager.sh)
    ;;
  *)
    echo "BOOST_XR_DEVICE must be 'pico' or 'galaxy' (got '$xr_device')." >&2
    exit 2
    ;;
esac
echo "Starting XR device manager: $xr_device"
"${xr_manager[@]}" &
xr_pid=$!
recorder_args=(
  --wifi-lcm-url "$WIFI_LCM_URL"
  --g1-lcm-url "$PATH_LCM_URL"
  --output "$data_root/path_wrist_experiment.csv"
  --dex1-dds-interface "$DEX1_DDS_INTERFACE"
  --teleimager-relay-config "$BOOST_TELEIMAGER_RELAY_CONFIG"
  --event-toggle
)
if [[ ${APRILTAG_ENDPOINT+x} ]]; then
  recorder_args+=(--apriltag-endpoint "$APRILTAG_ENDPOINT")
fi
if [[ ${BOOST_TASK+x} ]]; then
  recorder_args+=(--task "$BOOST_TASK")
fi
"$PATH_PYTHON" -u services/pose_service/tools/record_wrist_experiment_v11.py \
  "${recorder_args[@]}" &
recorder_pid=$!

echo "XR teleop stack ($xr_device) is starting. In this terminal: r=start/resume, s=record start/stop, q=stop and exit."
echo "Teleop experiment trials: $data_root/path_wrist_experiment_NNN/"
echo "Dex1-1 is controlled by the G1 bridge from PDU1 grip bits. Do not run dex1-publish at the same time."

bash scripts/run_state_machine_bridge.sh "$@"
