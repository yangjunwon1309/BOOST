# Teleop configuration

`local.env` and `zmq_topics.yaml` hold the PATH runtime settings used by the
launch scripts. Live Galaxy XR teleoperation records Dex1-1 command/state from
`rt/dex1/{left,right}/{cmd,state}` on `DEX1_DDS_INTERFACE` (default `eth0`).
The recorder listens for `G1_ROBOT_STATE`, `G1_PATH_UPPER_COMMAND`, and
`PATH_V11_WRIST_IPOPT_VISUAL`; its v4 CSV keeps flat joint, wrist pose, EE
tracking/speed/distance, Dex1, hand-contact, and camera-index columns.

On G1 PC2, the user runs `sudo ./dex1_1_gripper_server --network eth0`. When
calibration is needed, run `sudo ./dex1_1_gripper_server --network eth0 -c`
with the gripper closed. On Thor, `path-teleop` enables the bridge's Dex1 DDS
publisher using `DEX1_DDS_INTERFACE` (default `eth0`). Do not run the standalone
`dex1-publish` at the same time, since both publish to the same Dex1 command
topics. Set `BOOST_TASK` only when a language instruction should be written into
`summary.json`; an unset or empty value records an empty task.
