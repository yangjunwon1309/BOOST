# Hand configuration

`dex1_1.yaml` configures the Dex1-1 control mapping and recorder contact
estimate. The one-axis gripper uses output-shaft radians (`0` is closed after
the server's closed-position calibration). On G1 PC2, the user runs
`sudo ./dex1_1_gripper_server --network eth0`; when calibration is needed,
run `sudo ./dex1_1_gripper_server --network eth0 -c` with the gripper closed.
On Thor, `path-teleop` passes the Televuer pinch landmarks through its PATH
bridge and publishes `MotorCmds_` on `rt/dex1/{left,right}/cmd`. Do not run the
standalone `dex1-publish` at the same time; it writes those same topics. Use
`dex1-dry-run` to inspect the mapping and measured state without publishing.

The v4 recorder stores Dex1 command and state as flat scalar columns and keeps
the `left_hand_json`/`right_hand_json` contact estimate snapshots. The initial
contact thresholds are in `dex1_1.yaml` and can be recalibrated from the
recorded `err` values.

`brainco_revo2.yaml` and the BrainCo Revo2 six-DoF limits, normalization,
fingertip frames, and contact thresholds remain for their existing controller
and simulation paths.
