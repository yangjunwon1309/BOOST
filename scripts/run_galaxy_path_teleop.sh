#!/usr/bin/env bash
set -euo pipefail

BOOST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: pixi run -e thor-teleop path-teleop [--xr-device pico|galaxy] [--xr-input controller|hand] [--reuse-xr] [-- PATH_ARGS]

  --xr-device   Select Pico or Galaxy XR.
                Defaults to BOOST_XR_DEVICE, or pico when unset.
  --xr-input    Galaxy XR uses controllers by default. Select hand for pinch input.
  --reuse-xr    Use an existing manager on PATH_XR_HAND_ENDPOINT.
  -h, --help    Show this help. Use -- --help for PATH bridge options.
EOF
}

xr_device="${BOOST_XR_DEVICE:-pico}"
xr_input=controller
reuse_xr=0
path_args=()
while (( $# )); do
  case "$1" in
    --xr-device)
      if (( $# < 2 )); then
        echo "--xr-device requires pico or galaxy" >&2
        exit 2
      fi
      xr_device="$2"
      shift
      ;;
    --xr-device=*) xr_device="${1#*=}" ;;
    --xr-input)
      if (( $# < 2 )); then
        echo "--xr-input requires controller or hand" >&2
        exit 2
      fi
      xr_input="$2"
      shift
      ;;
    --xr-input=*) xr_input="${1#*=}" ;;
    --reuse-xr) reuse_xr=1 ;;
    -h|--help) usage; exit 0 ;;
    --)
      shift
      path_args+=("$@")
      break
      ;;
    *) path_args+=("$1") ;;
  esac
  shift
done
case "$xr_device" in
  pico) xr_manager=scripts/run_pico_xr_manager.sh ;;
  galaxy) xr_manager=scripts/run_galaxy_xr_manager.sh ;;
  *)
    echo "XR device must be pico or galaxy (got '$xr_device')" >&2
    exit 2
    ;;
esac
case "$xr_device:$xr_input" in
  galaxy:controller|galaxy:hand|pico:controller) ;;
  *)
    echo "Galaxy XR supports --xr-input controller or hand; Pico uses controller." >&2
    exit 2
    ;;
esac

source "$BOOST_ROOT/configs/teleop/local.env"
export PATH_AUTO_ARM_XR_TRACKING=0
export PATH_END_EFFECTOR_MODEL="${PATH_END_EFFECTOR_MODEL:-dex1}"
if [[ "$PATH_END_EFFECTOR_MODEL" == dex1 ]]; then
  export PATH_ARM_IK_URDF="${PATH_ARM_IK_URDF:-$BOOST_ROOT/assets/robot/g1_29dof_with_dex1.urdf}"
fi

if [[ "${PIXI_PROJECT_ROOT:-}" != "$BOOST_ROOT" ]]; then
  echo "Run this stack through Pixi: pixi run -e thor-teleop path-teleop" >&2
  exit 2
fi
if [[ ! -t 0 ]]; then
  echo "PATH terminal controls need an interactive terminal (r/s/q)." >&2
  exit 2
fi

xr_heartbeat() {
  "$PATH_PYTHON" - "$PATH_XR_HAND_ENDPOINT" "$xr_device" "$xr_input" "$1" <<'PY'
import sys
import time

import zmq

from boost.io.path_transport.zmq_wire import unpack_pose_message

endpoint, device, xr_input, seconds = sys.argv[1:]
with zmq.Context() as context, context.socket(zmq.SUB) as sub:
    sub.setsockopt(zmq.LINGER, 0)
    sub.setsockopt(zmq.CONFLATE, 1)
    sub.setsockopt(zmq.SUBSCRIBE, b"vr_pose_debug")
    sub.connect(endpoint)
    deadline = time.monotonic() + float(seconds)
    while (remaining := deadline - time.monotonic()) > 0 and sub.poll(int(remaining * 1000) + 1):
        try:
            fields = unpack_pose_message(sub.recv(), topic="vr_pose_debug")
        except (TypeError, ValueError):
            continue
        required = ("wrist_left_waist", "wrist_right_waist", "targets_valid")
        if not all(name in fields for name in required):
            continue
        detected = "galaxy" if "hand_landmarks_schema_version" in fields else "pico"
        if detected != device:
            raise SystemExit(f"{endpoint} is publishing {detected}, expected {device}.")
        mode = "controller" if detected == "pico" else {0: "hand", 1: "controller"}.get(
            fields.get("xr_input_mode", [0])[0], "unknown"
        )
        if mode != xr_input:
            raise SystemExit(f"{endpoint} is publishing {device} {mode}, expected {xr_input}. "
                             "Exit the old XR manager and start the requested mode.")
        print(f"[XR] {device} {mode} pose stream available at {endpoint}.", flush=True)
        break
    else:
        raise SystemExit(f"No {device} pose messages at {endpoint}. Check the XR manager before starting PATH.")
PY
}

cd "$BOOST_ROOT"
if (( reuse_xr )); then
  xr_heartbeat 3
else
  xr_port="$("$PATH_PYTHON" - "$PATH_XR_HAND_ENDPOINT" "$xr_device" <<'PY'
import socket
import sys
from urllib.parse import urlsplit

endpoint, device = sys.argv[1:]
try:
    url = urlsplit(endpoint)
    port = url.port
    if url.scheme != "tcp" or url.hostname not in {"127.0.0.1", "localhost"} or not port or url.path:
        raise ValueError
except ValueError:
    raise SystemExit("Set PATH_XR_HAND_ENDPOINT to a local tcp://127.0.0.1:PORT, or use --reuse-xr.")
ports = (port, 8012) if device == "galaxy" else (port,)
busy = []
for local_port in dict.fromkeys(ports):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("0.0.0.0", local_port))
        except OSError:
            busy.append(local_port)
if busy:
    terms = " or ".join(f"sport = :{local_port}" for local_port in busy)
    raise SystemExit(f"XR startup ports in use: {busy}. Inspect with ss -ltnp '( {terms} )'. "
                     "Use --reuse-xr for a working manager of the selected device.")
print(port)
PY
)"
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

if (( ! reuse_xr )); then
  echo "Starting XR device manager: $xr_device $xr_input"
  xr_manager_args=(--vr-pose-debug-port "$xr_port")
  if [[ "$xr_device" == galaxy ]]; then
    xr_manager_args+=(--xr-input "$xr_input")
  fi
  bash "$xr_manager" "${xr_manager_args[@]}" &
  xr_pid=$!
  # Galaxy sends a pose heartbeat even before a headset joins. Pico waits for
  # the headset's first body sample before opening its publisher.
  if [[ "$xr_device" == galaxy ]]; then
    xr_heartbeat 8
  fi
fi
recorder_args=(
  --wifi-lcm-url "$WIFI_LCM_URL"
  --g1-lcm-url "$PATH_LCM_URL"
  --output "$data_root/path_wrist_experiment.csv"
  --dex1-dds-interface "$DEX1_DDS_INTERFACE"
  --teleimager-relay-config "$BOOST_TELEIMAGER_RELAY_CONFIG"
  --xr-device "$xr_device"
  --xr-input "$xr_input"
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

echo "XR teleop stack ($xr_device $xr_input) is starting. In this terminal: r=start/resume, s=record start/stop, q=stop and exit."
echo "Teleop experiment trials: $data_root/path_wrist_experiment_NNN/"
echo "Dex1-1 is controlled by the G1 bridge from PDU1 grip bits. Do not run dex1-publish at the same time."

bash scripts/run_state_machine_bridge.sh "${path_args[@]}"
