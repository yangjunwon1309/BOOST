# Hand configuration

`dex1_1.yaml` configures the recorder contact estimate and the standalone
Python Dex1 publisher. The live PATH-to-Dex1 route uses the G1 C++ bridge's
Dex1 backend. The one-axis gripper uses output-shaft radians (`0` is closed
after the server's closed-position calibration). On G1 PC2, the user runs
`sudo ./dex1_1_gripper_server --network eth0`; when calibration is needed,
run `sudo ./dex1_1_gripper_server --network eth0 -c` with the gripper closed.
Pico trigger/grip state is carried in PDU1 to the G1 bridge, which publishes
`MotorCmds_` on `rt/dex1/{left,right}/cmd`. Do not run `dex1-publish` while the
G1 bridge Dex1 backend is active; it writes those same topics. The standalone
publisher and `dex1-dry-run` remain available for their separate use.

The v4 recorder stores Dex1 command and state as flat scalar columns and keeps
the `left_hand_json`/`right_hand_json` contact estimate snapshots. The initial
contact thresholds are in `dex1_1.yaml` and can be recalibrated from the
recorded `err` values.

`brainco_revo2.yaml` and the BrainCo Revo2 six-DoF limits, normalization,
fingertip frames, and contact thresholds remain for their existing controller
and simulation paths.
