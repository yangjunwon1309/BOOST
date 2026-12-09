# MuJoCo + Galaxy XR runbook

The default MuJoCo scene uses the captured box and tabletop with a 29-DoF
G1 and two Dex1-1 grippers. DreamWaQ runs in-process, and PATH converts grip
bits to one-motor Dex1 commands over loopback DDS.
The default Dex1 profile loads the DreamWaQ export
`new3_4_backpack_440000/exported` from the `model_440000.pt` checkpoint.

```bash
export PIXI_FROZEN=true
pixi run -e sim setup-sim
pixi run -e sim mujoco-no-xr
```

Use `pixi run -e sim mujoco` to also start Galaxy XR. The default profile is
[`mujoco_dex1.yaml`](../configs/sim/mujoco_dex1.yaml). It points to the
[reconstructed scene](../boost/sim/mujoco/scene_29dof_with_dex1_box_parcel.xml)
and the [Dex1 G1 URDF](../assets/robot/g1_29dof_with_dex1.urdf) used for arm IK.
The room is placed with the floor at world Z = 0 and the box in front of G1.
The scene retains the photographed textures, deformable foam, original
AprilTag, and both spring-loaded box flaps. The URDF's mounted gripper
geometry comes from the G1 mode-15 Dex1-1 model, with one coupled jaw pair per side.
At launch, one parcel starts tag-up within a 7.5 cm radius on G1's right side
of the box. The spawn center is 43 cm right of the box center. Position and
yaw are sampled once per launch. With the MuJoCo window focused, press
`F5` to restore the parcel, box flaps, and foam to the start of that run.
G1 keeps its current pose.

## Archived G1 + Revo2 profile

The configuration `MUJOCO_SIM_CONFIG=configs/sim/mujoco_revo2.yaml` selects the
previous table-room scene. The `mujoco-hand-xr`, `mujoco-hand-test`, and
`mujoco-hand-motion-test` tasks continue to select Revo2 for hand MPPI.
The instructions below cover that Galaxy XR + Revo2 MPPI flow.

## One-time desktop setup

From the BOOST repository root:

```bash
git submodule update --init --recursive
export PIXI_FROZEN=true
pixi install -e sim
pixi run -e sim setup-sim
pixi install -e hand
```

On first launch, the XR launcher creates a Televuer TLS certificate and key
under `~/.config/xr_teleoperate/` if no readable pair is configured. The
headset may need to trust or import `cert.pem`.

## Start the live XR simulation

Run this in a terminal and leave it open while teleoperating:

```bash
export PIXI_FROZEN=true
pixi run -e sim mujoco-hand-xr
```

The MuJoCo viewer opens with the configured table-room scene. The desktop and
Galaxy XR headset must be on the same Wi-Fi/LAN. Find the desktop's LAN address
with:

```bash
hostname -I
```

On Galaxy XR, open the secure URL using the desktop's Wi-Fi address:

```text
https://<DESKTOP-LAN-IP>:8012
```

For example, if the desktop address is `192.168.1.42`, open
`https://192.168.1.42:8012`. Do not use `localhost` or `127.0.0.1` on the
headset; those refer to the headset itself. Port 8012 is Televuer's HTTPS web
service. Port 5566 carries Galaxy XR hand pose and landmark messages to PATH.

Wait until the headset reports live hand tracking, then press `r` in the PATH
terminal to start or resume arm following. PATH first confirms the G1 is in its
Q_READY pose. `[PATH-state]` should then report `teleop_tracking` and
`xr_wrist_fresh=True`. Press `s` to start a wrist experiment and again to stop
and save it; press `q` to stop and exit. Revo2 finger targets are handled by
hand MPPI in parallel. Wrist goals pass through XR outlier rejection, a weak
SE(3) low-pass, and bounded startup/engagement/return references before IK.
Trial folders contain the control CSV and summary; on Thor they also contain
the lossless TIM2 head and wrist camera streams and Revo2 hand telemetry.

Focus the MuJoCo window to move G1 in both `mujoco` and `mujoco-no-xr`.
W/S moves forward/back, A/D moves left/right, Q/R changes yaw, and O/P
changes speed. Direction keys latch and switch DreamWaQ to walking mode.
Space cancels movement and returns to standing. Enter teleop session keys
in the launcher terminal. Use the mouse to orbit, pan, and zoom in the
default viewer. Pass `--viewer-keyboard` to reopen the full MuJoCo UI with
its visual shortcuts and overlay.

Add `--camera-preview` to `mujoco` or `mujoco-no-xr` to show the live left
and right head and wrist cameras in the Dex1 scene. The previews appear under
the main viewport and use the same movement keys as the default viewer.

## Stop the stack

Press **Ctrl+C** in the launcher terminal. The launcher stops the simulator,
Televuer, PATH, and hand-MPPI child processes together.

## If startup says ports are already in use

Inspect the listeners first:

```bash
ss -ltnp '( sport = :5566 or sport = :8012 )'
```

If they are stale Televuer/PATH processes from an earlier run, stop the owners
of these dedicated ports and verify they are free:

```bash
sudo fuser -k -TERM 5566/tcp 8012/tcp
sleep 1
ss -ltnp '( sport = :5566 or sport = :8012 )'
```

No listener rows after the `ss` header means the ports are free. `fuser` is
provided by Ubuntu's `psmisc` package. Only stop processes you have identified
as stale Televuer/PATH owners. The launcher checks these ports before startup
and reports occupied port numbers; it does not kill existing processes. Once
the ports are free, rerun `pixi run -e sim mujoco-hand-xr`.

## Local test without Galaxy XR

To check the simulated stand and hand MPPI from an editable JSON pose without
Televuer or PATH, run:

```bash
pixi run -e sim mujoco-hand-test
```

See [the simulation overview](../boost/sim/README.md) for scene and transport
details.
