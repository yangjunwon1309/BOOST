# G1 and Thor teleoperation bring-up

This is the deployment plan for the physical G1 stack; it is not a record of
completed hardware validation. MuJoCo commands in
[../boost/sim/README.md](../boost/sim/README.md) run locally and do not
connect to a physical robot.

For the short live bring-up sequence from multicast routing through USB cleanup
and Galaxy XR/Revo2 startup, see
[g1_thor_galaxy_xr_revo2_runbook.md](g1_thor_galaxy_xr_revo2_runbook.md).
For the AprilTag pose stream, Dex1-1 grippers, and PATH trial recording, see
[g1_thor_galaxy_xr_apriltag_runbook.md](g1_thor_galaxy_xr_apriltag_runbook.md).

## Mutually exclusive arm command routes

DreamWaQ is the sole G1 hardware writer to `rt/lowcmd`. Choose one source for
its `rt/arm_sdk` arm targets:

| Route | Thor/XR host | G1 host | Hand control |
| --- | --- | --- | --- |
| PATH + Dex1 | Pico by default or Galaxy XR; PATH publishes PDU1 arm and grip bits | BOOST bridge publishes `rt/arm_sdk` and Dex1 DDS; DreamWaQ publishes `rt/lowcmd` | Dex1 server on G1 PC2, default backend `dex1` |
| PATH + Revo2 | Galaxy XR/PATH publishes PDU1; Revo2 MPPI may publish hand targets | BOOST arm bridge publishes `rt/arm_sdk`; DreamWaQ publishes `rt/lowcmd` | Optional external BrainCo service and hand MPPI |
| Direct arm-only XR | `g1-arm-teleop` publishes `rt/arm_sdk` from Televuer + G1_29 IK | DreamWaQ body controller publishes `rt/lowcmd` | Disabled; no finger topics or commands |

Never run both arm publishers at once: the PATH adapter and direct XR process
both publish `rt/arm_sdk`. Do not start `g1_ws/g1_lowlevel_bridge`, another
body controller, or any other `rt/lowcmd` writer alongside DreamWaQ.

## Prepare Thor

Thor uses two ARM64 Pixi environments. thor-teleop keeps PATH, Galaxy XR/
Televuer, and the Pico manager on NumPy 1.26.4; Pico's XRoboToolkit SDK is
loaded from `PATH_XROBO_ROOT/build`. `thor` runs the JAX/MJX hand sampler on
NumPy 2 and CUDA 13. The desktop hand environment is x86_64/CUDA 12 and is not
used on Thor. XR pose/controller data travels over local ZMQ port 5566.

JetPack supplies the system CUDA driver. Check its compatibility with the
installed JAX CUDA 13 wheel before publishing hand targets. See NVIDIA's
[JetPack release notes](https://developer.nvidia.com/embedded/jetpack/downloads)
and the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

~~~bash
export PATH="$HOME/.pixi/bin:$PATH"
cd ~/BOOST
pixi install -e thor-teleop
pixi install -e thor
pixi run -e thor-teleop verify-thor-teleop
pixi run -e thor verify-thor
~~~

`verify-thor` requires ARM64 and a visible JAX CUDA device. Televuer and
Unitree SDK2 Python are Pixi dependencies. The direct arm-only route needs
`thor-teleop`; the separate Revo2 hand-MPPI sampler also uses the `thor`
environment. The G1 C++ bridge is needed for the PATH route and requires the
Unitree SDK2 C++ checkout already used on the robot.

## Prepare G1

The selected body runtime and backpack-trained export live under
external/dreamwaq_g1_29dof/; the active export is
new2_3_backpack_lower8cm_299999/exported. The target deployment retains upstream
filenames such as g1_homie.yaml and run_homie.py; these belong to the
DreamWaQ deployment package and do not indicate the retired BOOST HOMIE
controller.

From the BOOST checkout on G1, install the isolated runtime environments:

~~~bash
bash scripts/setup_dreamwaq_runtime.sh
bash scripts/setup_teleimager_runtime.sh
~~~

For the PATH route, build the arm bridge against the installed Unitree SDK2 C++ tree:

~~~bash
cd ~/BOOST
UNITREE_SDK2_ROOT=/path/to/unitree_sdk2 ./boost/io/g1_bridge/build.sh
~~~

Start Teleimager as the single camera owner:

~~~bash
bash scripts/run_g1_teleimager.sh
~~~

The combined DreamWaQ/PATH-controller launcher is gated. Check its config and
network interface, then enable hardware control when the robot is in the
supported posture and command ownership is confirmed:

~~~bash
BOOST_ALLOW_HARDWARE_CONTROL=1 \
G1_NETWORK_INTERFACE=eth0 \
bash scripts/run_g1_dreamwaq_controller.sh
~~~

DreamWaQ follows the target deployment START then A enable procedure. The
default NEW2-3 export has no explicit standing/walking input, so X does not
toggle its policy mode. This launcher starts the PATH adapter on `rt/arm_sdk`
and DreamWaQ as the sole `rt/lowcmd` owner. Start `dex1_1_gripper_server` on
G1 PC2 before this launcher; the default `G1_HAND_BACKEND=dex1` waits up to
five seconds for both hand state topics and stops startup if they are absent.
Set `G1_HAND_BACKEND=none` when running without Dex1. The bridge publishes
Dex1 commands itself and does not start the external Dex1 or Revo2 service.

For the direct arm-only route, start the alternative body-only launcher on G1:

~~~bash
BOOST_ALLOW_HARDWARE_CONTROL=1 \
G1_NETWORK_INTERFACE=eth0 \
bash scripts/run_g1_dreamwaq_body_controller.sh
~~~

Then on Thor, use `pixi run -e thor-teleop g1-arm-teleop`. This direct route
does not run PATH, `g1_lowlevel_bridge`, or Revo2 hand MPPI. Follow
[`g1_xr_arm_teleop.md`](g1_xr_arm_teleop.md) for XR TLS, camera, recording,
keyboard, and data schema details. The two G1 launchers are alternatives; do
not start both.

Install and start Unitree's external
[brainco_hand_service](https://github.com/unitreerobotics/brainco_hand_service)
on the G1 connected to the Revo2 serial cables. It subscribes to
rt/brainco/{left,right}/cmd and publishes
rt/brainco/{left,right}/state. Use DDS domain 0 and the interface connected
to Thor.

## Start Thor teleoperation

On Thor, start PATH in one interactive terminal:

~~~bash
cd ~/BOOST
pixi run -e thor-teleop path-teleop
~~~

Pico is selected by default. Connect the Pico XRoboToolkit app to Thor's
XRoboToolkit PC service and wait until PATH shows fresh wrist frames. Set
`BOOST_XR_DEVICE=galaxy` to use Galaxy XR/Televuer. Press `r` in the PATH
terminal to start/resume arm following, `s` to start a wrist experiment, `s`
again to stop and save, or `q` to stop and exit. Holding Pico trigger or grip
closes Dex1; releasing it opens the gripper. Each trial directory under
`$HOME/data/boost/path_wrist_experiments` contains `data.csv`, `summary.json`,
and the lossless head and wrist camera JPEGs plus `images_index.csv`. The CSV
records wrist targets/tracking, fresh BrainCo command/state error and debounced
per-finger contact, and upper-body torque estimates. Override the data root
with `BOOST_PATH_EXPERIMENT_DATA_ROOT`; use recorder `--no-images` only when
camera capture is not wanted.

For a Revo2 hand setup only, start Revo2 hand MPPI in a second Thor terminal:

~~~bash
cd ~/BOOST
BRAINCO_DDS_INTERFACE=eth0 pixi run -e thor hand-mppi-publish
~~~

Replace eth0 with Thor's interface connected to G1. Do not use lo for the
physical hand publisher. Keep Unitree DDS domain 0 consistent across Thor,
G1, and the BrainCo service.

The hand runner accepts Televuer frames only when their schema, finite 25 x 3
landmarks, timestamp, and 0.20 s freshness bound are valid. It publishes
bounded fresh targets directly; stale input stops publication and leaves
command-loss handling to the BrainCo service. PATH applies its timestamp and
receive-age checks before publishing arm targets. XR wrist goals also pass
through source-time outlier rejection, a 5 Hz SE(3) low-pass and bounded
startup/engagement/return references before IK.

PATH publishes 14 arm targets and the grip bits on LCM channel
G1_PATH_UPPER_COMMAND; the G1 adapter republishes arms on `rt/arm_sdk` and grip
commands on Dex1 DDS. Thor and G1 must permit the configured LCM multicast
group 239.255.76.67:7667. Revo2 topics are listed in
[protocols.md](protocols.md). Connect Pico through the XRoboToolkit app; for
Galaxy XR, open the Televuer URL printed by its manager using the Thor Wi-Fi
address reachable by the headset.

If G1 state does not appear in PATH, run the same read-only link report on both
hosts:

Thor:

~~~bash
PIXI_FROZEN=true pixi run -e thor-teleop bash scripts/diagnose_g1_teleop_links.sh 192.168.123.164
~~~

G1:

~~~bash
PATH_PYTHON="$HOME/miniconda3/envs/boost-py310/bin/python" bash scripts/diagnose_g1_teleop_links.sh 192.168.123.2
~~~

The report checks the wired route, listeners, running owners, and live LCM
counts for G1_ROBOT_STATE and G1_PATH_UPPER_COMMAND. On G1, set `PATH_PYTHON`
to the Conda/Pixi Python that imports `lcm` if the base Python does not.

## Bring-up checks

1. Confirm Thor and G1 use the intended robot interface and matching DDS domain.
2. Start the selected hand service; for Dex1, confirm fresh state from both hands.
3. Run the G1 bridge in dry-run; check state relay and PATH packet sequence.
4. Start Pico (or select Galaxy XR); confirm fresh wrist/controller frames.
5. Enable DreamWaQ control only after confirming command ownership and posture.

Do not run the MuJoCo simulator or its loopback publishers on the physical DDS
network. Check command age and ownership logs before enabling motion. Hardware
performance and physical bring-up remain unvalidated until these checks are
recorded on the robot.
