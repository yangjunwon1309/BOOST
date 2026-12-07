from __future__ import annotations

from types import ModuleType

import numpy as np
from scipy.spatial.transform import Rotation

from boost.io.path_transport.zmq_wire import unpack_pose_message
from boost.teleop.path_streaming import pico_xr_manager


class _StopAfterChecks:
    def __init__(self, checks: int) -> None:
        self.checks = checks
        self.count = 0

    def is_set(self) -> bool:
        self.count += 1
        return self.count > self.checks

    def wait(self, _timeout: float | None = None) -> bool:
        return False


class _Socket:
    def __init__(self) -> None:
        self.messages: list[bytes] = []

    def setsockopt(self, *_args) -> None:
        pass

    def bind(self, _endpoint: str) -> None:
        pass

    def send(self, message: bytes) -> None:
        self.messages.append(message)

    def close(self) -> None:
        pass


class _Context:
    def __init__(self) -> None:
        self.publisher = _Socket()

    def socket(self, _socket_type: int) -> _Socket:
        return self.publisher

    def term(self) -> None:
        pass


def _pose7(position: tuple[float, float, float], rotation_xyz: tuple[float, float, float]):
    return np.asarray(
        [*position, *Rotation.from_euler("xyz", rotation_xyz).as_quat()],
        dtype=np.float64,
    )


def test_pico_publisher_fields_and_device_timestamp_deduplication(monkeypatch) -> None:
    fake_xrt = ModuleType("xrobotoolkit_sdk")
    fake_xrt.get_left_controller_pose = lambda: _pose7((0.2, 0.3, 0.4), (0.1, 0.2, 0.3))
    fake_xrt.get_right_controller_pose = lambda: _pose7((-0.2, 0.3, 0.4), (-0.1, 0.2, -0.3))
    fake_xrt.get_headset_pose = lambda: _pose7((0.0, 0.0, 0.1), (0.0, 0.0, 0.0))
    fake_xrt.get_left_trigger = lambda: 0.61
    fake_xrt.get_right_trigger = lambda: 0.12
    fake_xrt.get_left_grip = lambda: 0.23
    fake_xrt.get_right_grip = lambda: 0.84
    fake_xrt.is_body_data_available = lambda: True
    fake_xrt.get_time_stamp_ns = lambda: 987654321
    monkeypatch.setattr(pico_xr_manager, "xrt", fake_xrt)

    context = _Context()
    monkeypatch.setattr(pico_xr_manager.zmq, "Context", lambda: context)
    reader = pico_xr_manager.PicoReader()
    reader._stop = _StopAfterChecks(3)
    reader._run()
    sample = reader.get_latest()
    assert sample is not None
    assert sample["timestamp_ns"] == 987654321
    publisher = pico_xr_manager.PicoVrPoseDebugPublisher(
        reader=reader,
    )
    publisher._stop = _StopAfterChecks(3)
    publisher._run()

    assert len(context.publisher.messages) == 1
    fields = unpack_pose_message(context.publisher.messages[0], topic="vr_pose_debug")
    assert tuple(fields) == (
        "wrist_left_waist",
        "wrist_right_waist",
        "targets_valid",
        "frame_index",
        "timestamp_monotonic",
        "pico_dt",
        "pico_fps",
        "ee_frame_offset_m",
        "stream_mode",
        "session_id",
        "arm_reference_mode",
        "left_trigger",
        "right_trigger",
        "left_grip",
        "right_grip",
    )
    assert fields["targets_valid"].tolist() == [True]
    assert fields["stream_mode"].tolist() == [7]
    assert fields["session_id"].tolist() == [1]
    assert fields["frame_index"].tolist() == [987654321]
    assert fields["left_trigger"].tolist() == [np.float32(0.61)]
    assert fields["right_trigger"].tolist() == [np.float32(0.12)]
    assert fields["left_grip"].tolist() == [np.float32(0.23)]
    assert fields["right_grip"].tolist() == [np.float32(0.84)]


def test_pico_targets_match_path_g1_pose7_transform_formula() -> None:
    poses = (
        _pose7((0.15, 0.35, 0.55), (0.2, -0.1, 0.4)),
        _pose7((-0.25, 0.4, 0.6), (-0.3, 0.15, -0.2)),
        _pose7((0.02, -0.03, 0.12), (0.05, 0.1, -0.15)),
    )
    left, right, valid = pico_xr_manager.xr_waist_targets_se3(
        *(pico_xr_manager._pose7_to_se3(pose)[0] for pose in poses)
    )

    t_robot_openxr = np.array(
        [[0, 0, -1, 0], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    t_openxr_robot = np.array(
        [[0, -1, 0, 0], [0, 0, 1, 0], [-1, 0, 0, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    waist_offset_xyz = np.array([0.15, 0.0, 0.45], dtype=np.float64)

    def path_g1_pose7_to_openxr(pose7: np.ndarray) -> np.ndarray:
        pose = np.asarray(pose7, dtype=np.float64).reshape(7)
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        transform[:3, 3] = pose[:3]
        return transform

    head = path_g1_pose7_to_openxr(poses[2])
    head_robot = t_robot_openxr @ head @ t_openxr_robot
    expected = []
    for pose in poses[:2]:
        arm_robot = t_robot_openxr @ path_g1_pose7_to_openxr(pose) @ t_openxr_robot
        arm_robot[:3, 3] = arm_robot[:3, 3] - head_robot[:3, 3] + waist_offset_xyz
        expected.append(arm_robot)

    assert valid
    np.testing.assert_allclose(left, expected[0], atol=1.0e-9, rtol=0.0)
    np.testing.assert_allclose(right, expected[1], atol=1.0e-9, rtol=0.0)
