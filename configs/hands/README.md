# Hand configuration

`dex1_1.yaml` configures the live Dex1-1 publisher and recorder contact
estimate. The one-axis gripper uses output-shaft radians (`0` is closed after
the server's closed-position calibration). On G1 PC2, the user runs
`sudo ./dex1_1_gripper_server --network eth0`; when calibration is needed,
run `sudo ./dex1_1_gripper_server --network eth0 -c` with the gripper closed.
On Thor, run
`DEX1_DDS_INTERFACE=eth0 pixi run -e thor-teleop dex1-publish` beside
`path-teleop`.

The v4 recorder stores Dex1 command and state as flat scalar columns and keeps
the `left_hand_json`/`right_hand_json` contact estimate snapshots. The initial
contact thresholds are in `dex1_1.yaml` and can be recalibrated from the
recorded `err` values.

`brainco_revo2.yaml` and the BrainCo Revo2 six-DoF limits, normalization,
fingertip frames, and contact thresholds remain for their existing controller
and simulation paths.
