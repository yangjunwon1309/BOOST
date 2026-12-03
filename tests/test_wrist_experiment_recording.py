from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from boost.io.path_transport.g1_direct_protocol import (
    pack_robot_state,
    pack_upper_command,
    unpack_robot_state,
    unpack_upper_command,
)
from services.pose_service.tools.record_wrist_experiment_v11 import (
    ARM_JOINT_NAMES_14,
    CSV_FIELDS,
    JOINT_NAMES_29,
    SCHEMA_VERSION,
    UPPER_BODY_JOINT_NAMES,
    ArmCommandCache,
    CameraImageWriter,
    Dex1TelemetryCache,
    ExperimentRecorder,
    RobotStateCache,
    parse_args,
)
from teleimager.recording_protocol import RecordingFrame, decode_recording_frame, encode_recording_frame


def _caches(received: float | None = None):
    state_q = [float(index) for index in range(29)]
    robot_packet = pack_robot_state(
        sequence=11,
        lowstate_sequence=12,
        timestamp_us=123456,
        mode_machine=0,
        base_quat_wxyz=[1.0, 0.0, 0.0, 0.0],
        base_gyro=[0.1, 0.2, 0.3],
        base_accel=[0.4, 0.5, 0.6],
        torso_quat_wxyz=None,
        torso_gyro=None,
        torso_accel=None,
        q=state_q,
        dq=[value + 100.0 for value in state_q],
        tau_est=[value + 200.0 for value in state_q],
    )
    arm_q = [float(300 + index) for index in range(14)]
    arm_packet = pack_upper_command(
        sequence=21,
        timestamp_us=654321,
        q_arm=arm_q,
        dq_arm=[value + 100.0 for value in arm_q],
        tau_arm=[value + 200.0 for value in arm_q],
    )
    now = time.monotonic() if received is None else received
    robot = RobotStateCache(max_age_sec=0.1)
    robot.update(unpack_robot_state(robot_packet), received_monotonic=now)
    arm = ArmCommandCache(max_age_sec=0.1)
    arm.update(unpack_upper_command(arm_packet), received_monotonic=now)
    dex1 = {side: Dex1TelemetryCache(max_age_sec=0.25) for side in ("left", "right")}
    return robot, arm, dex1


def _recorder(tmp_path: Path, *, task: str = "") -> ExperimentRecorder:
    robot, arm, dex1 = _caches()
    return ExperimentRecorder(
        tmp_path / "path_wrist_experiment_001",
        sample_hz=50.0,
        flush_every=1,
        robot_state=robot,
        arm_command=arm,
        dex1=dex1,
        contact_config={
            "command_error_on": 0.12,
            "command_error_off": 0.06,
            "minimum_duration_sec": 0.10,
            "stale_after_sec": 0.25,
        },
        teleimager_relay_config=tmp_path / "unused.yaml",
        task=task,
        no_images=True,
    )


def test_schema_v4_uses_flat_joint_pose_ee_and_dex1_columns() -> None:
    assert SCHEMA_VERSION == 4
    assert not any("ipopt" in field or "belief" in field for field in CSV_FIELDS)
    for joint in UPPER_BODY_JOINT_NAMES:
        assert f"q_{joint}" in CSV_FIELDS
        assert f"dq_{joint}" in CSV_FIELDS
        assert f"tau_est_{joint}" in CSV_FIELDS
    for joint in ARM_JOINT_NAMES_14:
        assert f"cmd_q_{joint}" in CSV_FIELDS
    for side in ("left", "right"):
        assert f"dex1_{side}_q" in CSV_FIELDS
        assert f"dex1_{side}_cmd_q" in CSV_FIELDS
        assert f"{side}_ee_speed_mps" in CSV_FIELDS
        assert f"{side}_ee_sample_interval_s" in CSV_FIELDS
        assert f"{side}_ee_distance_increment_m" in CSV_FIELDS
        assert f"{side}_tracking_position_error_m" in CSV_FIELDS
        assert f"{side}_tracking_orientation_error_deg" in CSV_FIELDS
        assert f"{side}_ee_distance_m" in CSV_FIELDS
        assert f"{side}_hand_json" in CSV_FIELDS
    assert len(JOINT_NAMES_29) == 29


def test_packed_state_and_command_values_follow_joint_order(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    recorder.dex1["left"].update_command(0.4, 5.0, 0.05, time.monotonic())
    recorder.dex1["left"].update_state(0.6, 0.01, 0.02, time.monotonic())
    recorder.update_hand_command("left", 0.4, time.monotonic())
    recorder.update_hand_state("left", 0.6, 0.01, 0.02, time.monotonic())
    recorder.on_ipopt(
        {
            "state": "teleop",
            "hands": {
                "left": {
                    "measured_wrist_position_m": [0.1, 0.2, 0.3],
                    "measured_wrist_rotation": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                    "ipopt_wrist_target_m": [0.2, 0.2, 0.3],
                    "ipopt_wrist_rotation": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                },
                "right": {},
            },
        }
    )
    summary = recorder.close()
    with (tmp_path / "path_wrist_experiment_001" / "data.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        row = next(csv.DictReader(stream))

    assert row["schema_version"] == "4"
    assert row["teleop_state"] == "teleop"
    assert row["robot_state_valid"] == "1"
    assert row["arm_cmd_valid"] == "1"
    assert row["q_left_hip_pitch_joint"] == "0.0"
    assert row["q_right_wrist_yaw_joint"] == "28.0"
    assert row[f"cmd_q_{ARM_JOINT_NAMES_14[0]}"] == "300.0"
    assert row[f"cmd_q_{ARM_JOINT_NAMES_14[-1]}"] == "313.0"
    assert row["left_wrist_valid"] == "1"
    assert row["left_wrist_pos_x"] == "0.1"
    assert row["left_wrist_rot_22"] == "1"
    assert row["left_tracking_position_error_m"] == "0.1"
    assert row["left_tracking_orientation_error_deg"] == "0.0"
    assert row["left_ee_speed_mps"] == ""
    assert row["left_ee_distance_increment_m"] == "0.0"
    assert row["right_wrist_valid"] == "0"
    assert row["right_wrist_pos_x"] == ""
    assert row["right_tracking_position_error_m"] == ""
    assert row["dex1_left_q"] == "0.6"
    assert row["dex1_left_cmd_q"] == "0.4"
    left_hand = json.loads(row["left_hand_json"])
    assert left_hand["q_cmd"] == [0.4]
    assert left_hand["q_meas"] == [0.6]
    assert left_hand["err"][0] == pytest.approx(0.2)
    assert summary["wrist_pose_frame"] == "pelvis"
    assert summary["joint_names_29"] == list(JOINT_NAMES_29)
    assert summary["task"] == ""
    assert summary["valid_fraction"]["left_wrist"] == 1.0


def test_ee_speed_interval_and_cumulative_distance_are_preserved(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    first = recorder._ee_record(
        {"measured_wrist_position_m": [0.0, 0.0, 0.0]}, "left", 1.0
    )
    second = recorder._ee_record(
        {"measured_wrist_position_m": [0.3, 0.0, 0.0]}, "left", 1.1
    )
    recorder.close()

    assert first["distance_increment_m"] == 0.0
    assert second["sample_interval_s"] == pytest.approx(0.1)
    assert second["distance_increment_m"] == pytest.approx(0.3)
    assert second["speed_mps"] == pytest.approx(3.0)
    assert recorder.distance_m["left"] == pytest.approx(0.3)


def test_missing_or_stale_sources_have_invalid_flags_and_blank_values() -> None:
    robot, arm, dex1 = _caches(received=10.0)
    robot_row = robot.record(10.101)
    arm_row = arm.record(10.101)
    dex1["left"].update_command(0.7, 5.0, 0.05, 10.0)
    dex1["left"].update_state(0.6, 0.0, 0.0, 10.0)
    dex_row = dex1["left"].record("left", 10.251)

    assert robot_row["robot_state_valid"] == 0
    assert robot_row["q_left_hip_pitch_joint"] is None
    assert arm_row["arm_cmd_valid"] == 0
    assert arm_row[f"cmd_q_{ARM_JOINT_NAMES_14[0]}"] is None
    assert dex_row["dex1_left_cmd_valid"] == 0
    assert dex_row["dex1_left_cmd_q"] is None
    assert dex_row["dex1_left_valid"] == 0
    assert dex_row["dex1_left_q"] is None


def test_task_may_be_omitted_or_empty_and_trial_summary_stores_empty_string(
    tmp_path: Path, monkeypatch
) -> None:
    for task_arg, output_name in (([], "omitted"), (["--task", ""], "empty")):
        monkeypatch.setattr(
            sys,
            "argv",
            ["recorder", "--wifi-lcm-url", "memq://", "--output", str(tmp_path / "x.csv")]
            + task_arg,
        )
        args = parse_args()
        assert args.task == ""
        recorder = _recorder(tmp_path / f"{output_name}", task=args.task)
        summary = recorder.close()
        assert (recorder.trial_dir / "data.csv").exists()
        assert json.loads(recorder.summary_path.read_text(encoding="utf-8"))["task"] == ""
        assert summary["task"] == ""


def test_fake_tim2_frame_is_saved_as_original_jpeg_and_indexed(tmp_path: Path) -> None:
    jpeg = b"\xff\xd8boost-test\xff\xd9"
    packet = encode_recording_frame(
        RecordingFrame(
            sequence=17,
            capture_wall_time_us=123456,
            capture_monotonic_time_ns=789012,
            width=640,
            height=480,
            jpeg=jpeg,
        )
    )
    decoded = decode_recording_frame(packet)
    frame = SimpleNamespace(
        jpg=decoded.jpeg,
        sequence=decoded.sequence,
        capture_wall_time_us=decoded.capture_wall_time_us,
        capture_monotonic_time_ns=decoded.capture_monotonic_time_ns,
        receive_monotonic_ns=345678,
        width=decoded.width,
        height=decoded.height,
    )
    trial_dir = tmp_path / "path_wrist_experiment_001"
    writer = CameraImageWriter(trial_dir)
    writer.on_frame("left_wrist_camera", frame)
    summary = writer.close()

    image_path = trial_dir / "images" / "left_wrist" / "17.jpg"
    assert image_path.read_bytes() == jpeg
    with (trial_dir / "images_index.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        {
            "camera": "left_wrist",
            "sequence": "17",
            "capture_wall_time_us": "123456",
            "capture_monotonic_time_ns": "789012",
            "receive_monotonic_ns": "345678",
            "width": "640",
            "height": "480",
            "file": "images/left_wrist/17.jpg",
        }
    ]
    assert summary["left_wrist"]["saved_frames"] == 1
