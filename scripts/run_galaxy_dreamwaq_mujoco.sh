#!/usr/bin/env bash
set -euo pipefail

BOOST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export BOOST_ROOT
source "$BOOST_ROOT/configs/teleop/local.env"
source "$BOOST_ROOT/configs/sim/local.env"
cd "$BOOST_ROOT"

usage() {
  cat <<'EOF'
Run the captured box/table scene with G1 + Dex1, DreamWaQ, and PATH.
Use --hand-mppi-xr for the archived G1 + Revo2 teleoperation profile.

Usage: pixi run -e sim mujoco [--parcel-gray] [--no-xr] [--camera-preview] [--headless] [--viewer-keyboard] [--hand-mppi-xr]

Options:
  --parcel-gray  Load the textured, deformable gray parcel in the Dex1 scene.
  --no-xr     Start MuJoCo DreamWaQ and PATH/G1 bridges without a headset.
  --camera-preview Show head and wrist camera feeds below the main viewer.
  --headless  Run the physics loop without opening the MuJoCo viewer.
  --viewer-keyboard Enable the full MuJoCo UI and visual shortcuts.
  --hand-mppi-xr Enable Televuer hand tracking and the Mimic Revo2 DDS publisher.
  -h, --help  Show this help.
EOF
}

start_xr=1
headless=0
hand_mppi=0
viewer_keyboard=0
camera_preview=0
parcel_gray=0
while (($#)); do
  case "$1" in
    --no-xr) start_xr=0 ;;
    --headless) headless=1 ;;
    --viewer-keyboard) viewer_keyboard=1 ;;
    --camera-preview) camera_preview=1 ;;
    --parcel-gray) parcel_gray=1 ;;
    --hand-mppi-xr) hand_mppi=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if ((camera_preview && (headless || viewer_keyboard))); then
  echo "--camera-preview requires the default BOOST viewer; remove --headless and --viewer-keyboard." >&2
  exit 2
fi

if [[ "${PIXI_PROJECT_ROOT:-}" != "$BOOST_ROOT" ]]; then
  echo "Run this stack through Pixi: pixi run -e sim mujoco" >&2
  exit 2
fi
default_config="configs/sim/mujoco_dex1.yaml"
if ((hand_mppi)); then
  default_config="configs/sim/mujoco_revo2.yaml"
fi
sim_config="${MUJOCO_SIM_CONFIG:-$default_config}"
if [[ ! -f "$sim_config" ]]; then
  echo "MuJoCo sim config not found: $sim_config" >&2
  exit 2
fi
profile="$("$PATH_PYTHON" - "$sim_config" <<'PY'
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
print(config["hand_backend"])
print(config["hand_config"])
print(config.get("robot_urdf", ""))
print(config.get("dreamwaq_export", ""))
PY
)"
mapfile -t sim_profile <<< "$profile"
sim_hand_backend="${sim_profile[0]}"
dreamwaq_export="${MUJOCO_DREAMWAQ_EXPORT:-${sim_profile[3]:-}}"
if ((parcel_gray)) && [[ "$sim_hand_backend" != dex1 ]]; then
  echo "--parcel-gray requires the Dex1 profile." >&2
  exit 2
fi
if ((hand_mppi)) && [[ "$sim_hand_backend" != brainco_revo2 ]]; then
  echo "Revo2 hand MPPI requires configs/sim/mujoco_revo2.yaml." >&2
  exit 2
fi
path_dds_args=()
if [[ "$sim_hand_backend" == dex1 ]]; then
  export PATH_END_EFFECTOR_MODEL=dex1
  export PATH_ARM_IK_URDF="${PATH_ARM_IK_URDF:-$BOOST_ROOT/${sim_profile[2]}}"
  path_dds_args+=(--dex1-config "${sim_profile[1]}")
fi
if [[ -z "$dreamwaq_export" || ! -f "$dreamwaq_export/manifest.json" ]]; then
  echo "DreamWaQ export manifest not found for $sim_config: ${dreamwaq_export:-<unset>}" >&2
  exit 2
fi
if ((start_xr)); then
  source "$BOOST_ROOT/scripts/ensure_televuer_tls.sh"
  ensure_televuer_tls
  "$PATH_PYTHON" - <<'PY'
import socket
import sys

ports = (5566, 8012)
busy = []
for port in ports:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("0.0.0.0", port))
    except OSError:
        busy.append(port)
    finally:
        sock.close()

if busy:
    print(
        "Galaxy XR startup ports are already in use: "
        + ", ".join(map(str, busy))
        + ". Stop the old Televuer/PATH process; inspect owners with "
        + "`ss -ltnp '( sport = :5566 or sport = :8012 )`.",
        file=sys.stderr,
    )
    raise SystemExit(2)
PY
fi
if ((hand_mppi && !start_xr)); then
  echo "Televuer-to-Revo2 retargeting needs Galaxy XR hand tracking; remove --no-xr." >&2
  exit 2
fi

if ((hand_mppi)); then
  # In this MuJoCo-only hand-XR mode, enable arm tracking on the first fresh
  # hand-tracked Televuer wrist frame only after the operator presses r.
  surface_query_endpoint="${MUJOCO_SURFACE_QUERY_ENDPOINT:-tcp://127.0.0.1:5570}"
  PIXI_CLI="${PIXI_CLI:-$(command -v pixi || true)}"
  if [[ -z "$PIXI_CLI" && -x "$HOME/.pixi/bin/pixi" ]]; then
    PIXI_CLI="$HOME/.pixi/bin/pixi"
  fi
  if [[ -z "$PIXI_CLI" ]]; then
    echo "Pixi executable not found; set PIXI_CLI or add ~/.pixi/bin to PATH." >&2
    exit 2
  fi
fi
export PATH_AUTO_ARM_XR_TRACKING=0

"$PATH_PYTHON" -c 'import mujoco, unitree_sdk2py, pinocchio, casadi, lcm, onnxruntime, torch'

pids=()
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  for pid in "${pids[@]}"; do
    wait "$pid" 2>/dev/null || true
  done
  exit "$status"
}
trap cleanup EXIT INT TERM

start() {
  "$@" &
  last_started_pid=$!
  pids+=("$last_started_pid")
}

echo "Starting local simulation on DDS interface $SIM_DDS_INTERFACE, domain $SIM_DDS_DOMAIN_ID"
echo "LCM simulation transport: $PATH_LCM_URL"
echo "DreamWaQ policy runs in-process; the sim does not subscribe to or publish rt/lowcmd."
sim_args=(
  "$PATH_PYTHON" boost/sim/mujoco/run_dds_sim.py
  --config "$sim_config"
  --dreamwaq-export "$dreamwaq_export"
  --interface "$SIM_DDS_INTERFACE"
  --domain-id "$SIM_DDS_DOMAIN_ID"
)
if ((parcel_gray)); then
  sim_args+=(--scene "$BOOST_ROOT/boost/sim/mujoco/scene_29dof_with_dex1_box_parcel_gray.xml")
fi
if ((headless)); then
  sim_args+=(--headless)
fi
if ((viewer_keyboard)); then
  sim_args+=(--viewer-keyboard)
fi
if ((camera_preview)); then
  sim_args+=(--camera-preview)
fi
if ((hand_mppi)); then
  sim_args+=(--surface-query-endpoint "$surface_query_endpoint")
fi
start "${sim_args[@]}"
sleep 2
start "$PATH_PYTHON" boost/sim/mujoco/path_dds_bridge.py \
  --interface "$SIM_DDS_INTERFACE" --domain-id "$SIM_DDS_DOMAIN_ID" \
  --lcm-url "$PATH_LCM_URL" "${path_dds_args[@]}"
sleep 1
if ((hand_mppi)); then
  echo "Galaxy XR hand poses feed PATH arm IK; press r in the PATH terminal to start tracking."
  echo "Continuous Revo2 retargeting is enabled; PATH's legacy binary grip DDS publisher is disabled."
elif [[ "$sim_hand_backend" == brainco_revo2 ]]; then
  start "$PATH_PYTHON" boost/sim/mujoco/path_revo2_grip_bridge.py \
    --config "$sim_config" \
    --interface "$SIM_DDS_INTERFACE" --domain-id "$SIM_DDS_DOMAIN_ID"
fi
sleep 2
bash scripts/run_state_machine_bridge.sh <&0 &
pids+=("$!")
if ((start_xr)); then
  start bash scripts/run_galaxy_xr_manager.sh
  xr_manager_pid="$last_started_pid"
  sleep 1
  xr_manager_state="$(ps -o stat= -p "$xr_manager_pid" 2>/dev/null || true)"
  if [[ -z "$xr_manager_state" || "$xr_manager_state" == Z* ]]; then
    echo "Galaxy XR manager exited during startup; stopping the local stack." >&2
    exit 1
  fi
else
  echo "Galaxy XR is disabled; PATH is waiting for input on its configured ZMQ endpoints."
fi
if ((hand_mppi)); then
  sleep 1
  start "$PIXI_CLI" run -e hand python -m boost.control.hand_mppi.runner \
    --config configs/hands/brainco_revo2_mppi.yaml \
    --input-endpoint "${PATH_XR_HAND_ENDPOINT:-tcp://127.0.0.1:5566}" \
    --surface-query-endpoint "$surface_query_endpoint" \
    --interface "$SIM_DDS_INTERFACE" --domain-id "$SIM_DDS_DOMAIN_ID" \
    --publish
fi

echo "Stack is running. Press Ctrl-C to stop all local processes."
wait -n "${pids[@]}"
