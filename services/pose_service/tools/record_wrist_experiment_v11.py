#!/usr/bin/env python3
"""Record PATH wrist, Dex1 gripper, G1 state and wrist camera data.

The recorder runs on Thor, receives PATH/G1 LCM and read-only Dex1 DDS telemetry,
and stores each trial as a directory containing a 50 Hz CSV plus TIM2 JPEGs.
The head camera may use a separate local Teleimager server from the G1 wrists.

Example:
  python services/pose_service/tools/record_wrist_experiment_v11.py \
    --wifi-lcm-url 'udpm://239.255.77.67:7667?ttl=1' \
    --output records/path_wrist_experiment.csv

Use --event-toggle to start and stop successive numbered trials when PATH's
terminal s key emits a recording edge.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import re
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from boost.control.dex1.contact_state import Dex1ContactStateEstimator

try:
    import lcm
except ModuleNotFoundError:  # Keep --help usable outside the deployment image.
    lcm = None

# The recorder may be invoked by absolute path or from a deployment shell
# whose current directory is not on sys.path. It needs the pose service package
# and repository-local BOOST modules.
_SCRIPT_PATH = Path(__file__).resolve()
sys.path.insert(0, str(_SCRIPT_PATH.parents[1]))
_BOOST_ROOT = _SCRIPT_PATH.parents[3]
sys.path.insert(0, str(_BOOST_ROOT))
sys.path.insert(0, str(_BOOST_ROOT / "external" / "g1_arm_teleop"))
sys.path.insert(0, str(_BOOST_ROOT / "external" / "teleimager" / "src"))


SCHEMA_VERSION = 4
SIDES = ("left", "right")
SPEED_MAX_GAP_SEC = 0.25
# measured_tf is FK from the URDF pelvis root; the arm model locks waist joints.
WRIST_POSE_FRAME = "pelvis"
CAMERAS = {
    "head_camera": "head",
    "left_wrist_camera": "left_wrist",
    "right_wrist_camera": "right_wrist",
}
# G1_29 SDK ordering: 12 lower-body joints, waist, then both arms.
LOWER_BODY_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)
UPPER_BODY_JOINT_NAMES = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
JOINT_NAMES_29 = LOWER_BODY_JOINT_NAMES + UPPER_BODY_JOINT_NAMES
ARM_JOINT_NAMES_14 = UPPER_BODY_JOINT_NAMES[3:]

CSV_FIELDS = (
    "schema_version",
    "recorded_timestamp_us",
    "recorded_monotonic_ns",
    "elapsed_s",
    "teleop_state",
    "robot_state_valid",
    "robot_state_age_ms",
    "robot_state_seq",
    "robot_state_timestamp_us",
    *(f"{prefix}_{joint}" for prefix in ("q", "dq", "tau_est") for joint in JOINT_NAMES_29),
    "base_quat_w",
    "base_quat_x",
    "base_quat_y",
    "base_quat_z",
    "base_gyro_x",
    "base_gyro_y",
    "base_gyro_z",
    "base_accel_x",
    "base_accel_y",
    "base_accel_z",
    "arm_cmd_valid",
    "arm_cmd_age_ms",
    "arm_cmd_seq",
    "arm_cmd_timestamp_us",
    *(f"{prefix}_{joint}" for prefix in ("cmd_q", "cmd_dq", "cmd_tau") for joint in ARM_JOINT_NAMES_14),
    *(field for side in SIDES for field in (
        f"{side}_wrist_valid",
        f"{side}_wrist_pos_x",
        f"{side}_wrist_pos_y",
        f"{side}_wrist_pos_z",
        *(f"{side}_wrist_rot_{row}{col}" for row in range(3) for col in range(3)),
    )),
    *(field for side in SIDES for field in (
        f"dex1_{side}_cmd_valid",
        f"dex1_{side}_cmd_age_ms",
        f"dex1_{side}_cmd_q",
        f"dex1_{side}_cmd_kp",
        f"dex1_{side}_cmd_kd",
        f"dex1_{side}_valid",
        f"dex1_{side}_age_ms",
        f"dex1_{side}_q",
        f"dex1_{side}_dq",
        f"dex1_{side}_tau_est",
    )),
    "head_seq",
    "head_capture_us",
    "head_capture_monotonic_ns",
    "left_wrist_seq",
    "left_wrist_capture_us",
    "left_wrist_capture_monotonic_ns",
    "right_wrist_seq",
    "right_wrist_capture_us",
    "right_wrist_capture_monotonic_ns",
    *(field for side in SIDES for field in (
        f"{side}_ee_speed_mps",
        f"{side}_ee_sample_interval_s",
        f"{side}_ee_distance_increment_m",
        f"{side}_tracking_position_error_m",
        f"{side}_tracking_orientation_error_deg",
        f"{side}_ee_distance_m",
    )),
    "ee_distance_total_m",
    "left_hand_json",
    "right_hand_json",
)

APRILTAG_FIELDS = (
    "recv_wall_time_us",
    "recv_monotonic_ns",
    "camera",
    "frame_sequence",
    "capture_wall_time_us",
    "capture_monotonic_time_ns",
    "detect_wall_time_us",
    "tag_id",
    "object_id",
    "p_x",
    "p_y",
    "p_z",
    "q_w",
    "q_x",
    "q_y",
    "q_z",
    "reproj_px",
)


def _default_apriltag_endpoint() -> str:
    import yaml

    topics_path = _BOOST_ROOT / "configs" / "teleop" / "zmq_topics.yaml"
    topics = yaml.safe_load(topics_path.read_text(encoding="utf-8"))
    return str(topics["apriltag_poses"]["connect"])


class ApriltagSubscriber:
    """Bounded, non-conflating event queue for AprilTag pose messages."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = str(endpoint)
        self._queue: queue.Queue = queue.Queue(maxsize=1000)
        self._state_lock = threading.Lock()
        self._active_trial: int | None = None
        self._queue_dropped: dict[int, int] = {}
        self._received_count = 0
        self._running = threading.Event()
        self._socket = None
        self._thread: threading.Thread | None = None
        if self.endpoint:
            self._running.set()
            self._thread = threading.Thread(
                target=self._run,
                name="apriltag-subscriber",
                daemon=True,
            )
            self._thread.start()

    @property
    def thread(self) -> threading.Thread | None:
        return self._thread

    @property
    def received_count(self) -> int:
        with self._state_lock:
            return self._received_count

    def set_active_trial(self, trial_token: int | None) -> None:
        with self._state_lock:
            self._active_trial = trial_token

    def _accept_packet(
        self,
        topic: bytes,
        payload: bytes,
        recv_wall_time_us: int | None = None,
        recv_monotonic_ns: int | None = None,
    ) -> None:
        if topic != b"apriltag_poses":
            return
        recv_wall_time_us = (
            time.time_ns() // 1_000
            if recv_wall_time_us is None else int(recv_wall_time_us)
        )
        recv_monotonic_ns = (
            time.monotonic_ns()
            if recv_monotonic_ns is None else int(recv_monotonic_ns)
        )
        with self._state_lock:
            try:
                message = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return
            if not isinstance(message, dict) or not isinstance(message.get("detections"), list):
                return
            trial_token = self._active_trial
            self._received_count += 1
            try:
                self._queue.put_nowait(
                    (trial_token, recv_wall_time_us, recv_monotonic_ns, message)
                )
            except queue.Full:
                if trial_token is not None:
                    self._queue_dropped[trial_token] = (
                        self._queue_dropped.get(trial_token, 0) + 1
                    )

    def _run(self) -> None:
        import zmq

        context = zmq.Context.instance()
        self._socket = context.socket(zmq.SUB)
        self._socket.setsockopt(zmq.SUBSCRIBE, b"apriltag_poses")
        self._socket.setsockopt(zmq.RCVTIMEO, 200)
        try:
            self._socket.connect(self.endpoint)
            while self._running.is_set():
                try:
                    parts = self._socket.recv_multipart()
                except zmq.Again:
                    continue
                recv_wall_time_us = time.time_ns() // 1_000
                recv_monotonic_ns = time.monotonic_ns()
                if len(parts) == 2:
                    self._accept_packet(
                        parts[0], parts[1], recv_wall_time_us, recv_monotonic_ns
                    )
        except Exception as error:
            print(
                f"[experiment-recorder] AprilTag subscription stopped: {error}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            self._running.clear()
            self._socket.close(linger=0)

    def drain_for_trial(self, trial_token: int | None) -> list[tuple[int, int, dict[str, Any]]]:
        events = []
        while True:
            try:
                queued_token, recv_wall_us, recv_monotonic_ns, message = self._queue.get_nowait()
            except queue.Empty:
                break
            self._queue.task_done()
            if trial_token is not None and queued_token == trial_token:
                events.append((recv_wall_us, recv_monotonic_ns, message))
        return events

    def queue_dropped_for_trial(self, trial_token: int) -> int:
        with self._state_lock:
            return self._queue_dropped.get(trial_token, 0)

    def close(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _vector(value: Any, size: int) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        return None
    result = [_number(item) for item in value]
    return None if any(item is None for item in result) else result


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _rotation_error_deg(target: list[float] | None, measured: list[float] | None) -> float | None:
    if target is None or measured is None:
        return None
    try:
        target_matrix = np.asarray(target, dtype=np.float64).reshape(3, 3)
        measured_matrix = np.asarray(measured, dtype=np.float64).reshape(3, 3)
        cosine = (float(np.trace(target_matrix @ measured_matrix.T)) - 1.0) / 2.0
    except (TypeError, ValueError):
        return None
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def _next_indexed_output(template: Path) -> Path:
    """Allocate the next ``prefix_NNN/`` trial directory without overwriting."""
    match = re.fullmatch(r"(?P<prefix>.*?)(?:_(?P<index>\d+))?", template.stem)
    if match is None or not match.group("prefix"):
        raise ValueError("--output must have a non-empty CSV filename stem")
    prefix = match.group("prefix")
    requested_index = match.group("index")
    width = max(3, len(requested_index or ""))
    highest_index = int(requested_index) - 1 if requested_index else 0
    candidate_pattern = re.compile(rf"{re.escape(prefix)}_(\d+)$")
    if template.parent.exists():
        for candidate in template.parent.iterdir():
            candidate_stem = (
                candidate.name
                if candidate.is_dir()
                else candidate.stem if candidate.is_file() and candidate.suffix.lower() == ".csv" else ""
            )
            found = candidate_pattern.fullmatch(candidate_stem)
            if found is not None:
                highest_index = max(highest_index, int(found.group(1)))
                width = max(width, len(found.group(1)))
    return template.parent / f"{prefix}_{highest_index + 1:0{width}d}"


class RobotStateCache:
    """Latest GST1 state packet and its local monotonic receive time."""

    def __init__(self, max_age_sec: float) -> None:
        self.max_age_sec = float(max_age_sec)
        self._lock = threading.Lock()
        self._state: dict[str, Any] | None = None
        self._received_monotonic: float | None = None

    def update(self, state: Any, received_monotonic: float | None = None) -> None:
        arrays = {
            "q": np.asarray(state.q, dtype=np.float64).reshape(-1),
            "dq": np.asarray(state.dq, dtype=np.float64).reshape(-1),
            "tau_est": np.asarray(state.tau_est, dtype=np.float64).reshape(-1),
            "base_quat_wxyz": np.asarray(state.base_quat_wxyz, dtype=np.float64).reshape(-1),
            "base_gyro": np.asarray(state.base_gyro, dtype=np.float64).reshape(-1),
            "base_accel": np.asarray(state.base_accel, dtype=np.float64).reshape(-1),
        }
        expected_sizes = {"q": 29, "dq": 29, "tau_est": 29, "base_quat_wxyz": 4, "base_gyro": 3, "base_accel": 3}
        for name, values in arrays.items():
            if values.size != expected_sizes[name] or not np.isfinite(values).all():
                raise ValueError(f"G1 robot-state {name} must contain finite values of the expected size")
        state_data = {
            **{name: [float(value) for value in values] for name, values in arrays.items()},
            "sequence": int(state.sequence),
            "timestamp_us": int(state.timestamp_us),
        }
        with self._lock:
            self._state = state_data
            self._received_monotonic = (
                time.monotonic() if received_monotonic is None else float(received_monotonic)
            )

    def record(self, now: float) -> dict[str, Any]:
        with self._lock:
            state = self._state
            received = self._received_monotonic
        age_ms = None if received is None else max(0.0, 1000.0 * (now - received))
        valid = state is not None and age_ms is not None and age_ms <= 1000.0 * self.max_age_sec
        row: dict[str, Any] = {
            "robot_state_valid": int(valid),
            "robot_state_age_ms": age_ms,
            "robot_state_seq": state["sequence"] if valid else None,
            "robot_state_timestamp_us": state["timestamp_us"] if valid else None,
        }
        for prefix, source in (("q", "q"), ("dq", "dq"), ("tau_est", "tau_est")):
            values = state[source] if valid else [None] * len(JOINT_NAMES_29)
            row.update({f"{prefix}_{joint}": value for joint, value in zip(JOINT_NAMES_29, values)})
        for prefix, source, labels in (
            ("base_quat", "base_quat_wxyz", ("w", "x", "y", "z")),
            ("base_gyro", "base_gyro", ("x", "y", "z")),
            ("base_accel", "base_accel", ("x", "y", "z")),
        ):
            values = state[source] if valid else [None] * len(labels)
            row.update({f"{prefix}_{label}": value for label, value in zip(labels, values)})
        return row


class ArmCommandCache:
    """Latest PDU1 arm command packet and its local monotonic receive time."""

    def __init__(self, max_age_sec: float) -> None:
        self.max_age_sec = float(max_age_sec)
        self._lock = threading.Lock()
        self._command: dict[str, Any] | None = None
        self._received_monotonic: float | None = None

    def update(self, command: Any, received_monotonic: float | None = None) -> None:
        arrays = {
            "q_arm": np.asarray(command.q_arm, dtype=np.float64).reshape(-1),
            "dq_arm": np.asarray(command.dq_arm, dtype=np.float64).reshape(-1),
            "tau_arm": np.asarray(command.tau_arm, dtype=np.float64).reshape(-1),
        }
        for name, values in arrays.items():
            if values.size != 14 or not np.isfinite(values).all():
                raise ValueError(f"G1 arm command {name} must contain 14 finite values")
        command_data = {
            **{name: [float(value) for value in values] for name, values in arrays.items()},
            "sequence": int(command.sequence),
            "timestamp_us": int(command.timestamp_us),
        }
        with self._lock:
            self._command = command_data
            self._received_monotonic = (
                time.monotonic() if received_monotonic is None else float(received_monotonic)
            )

    def record(self, now: float) -> dict[str, Any]:
        with self._lock:
            command = self._command
            received = self._received_monotonic
        age_ms = None if received is None else max(0.0, 1000.0 * (now - received))
        valid = command is not None and age_ms is not None and age_ms <= 1000.0 * self.max_age_sec
        row: dict[str, Any] = {
            "arm_cmd_valid": int(valid),
            "arm_cmd_age_ms": age_ms,
            "arm_cmd_seq": command["sequence"] if valid else None,
            "arm_cmd_timestamp_us": command["timestamp_us"] if valid else None,
        }
        for prefix, source in (("cmd_q", "q_arm"), ("cmd_dq", "dq_arm"), ("cmd_tau", "tau_arm")):
            values = command[source] if valid else [None] * len(ARM_JOINT_NAMES_14)
            row.update({f"{prefix}_{joint}": value for joint, value in zip(ARM_JOINT_NAMES_14, values)})
        return row


class Dex1TelemetryCache:
    """Latest one-axis Dex1 command and state data for one gripper side."""

    def __init__(self, max_age_sec: float) -> None:
        self.max_age_sec = float(max_age_sec)
        self._lock = threading.Lock()
        self.command: tuple[float, float, float] | None = None
        self.command_received_monotonic: float | None = None
        self.state: tuple[float, float, float] | None = None
        self.state_received_monotonic: float | None = None

    def update_command(
        self, q_cmd: float, kp: float, kd: float, received_monotonic: float
    ) -> None:
        values = tuple(float(value) for value in (q_cmd, kp, kd))
        if not np.isfinite(values).all():
            raise ValueError("Dex1 command must contain finite q, kp, and kd")
        with self._lock:
            self.command = values
            self.command_received_monotonic = float(received_monotonic)

    def update_state(
        self, q: float, dq: float, tau_est: float, received_monotonic: float
    ) -> None:
        values = tuple(float(value) for value in (q, dq, tau_est))
        if not np.isfinite(values).all():
            raise ValueError("Dex1 state must contain finite q, dq, and tau_est")
        with self._lock:
            self.state = values
            self.state_received_monotonic = float(received_monotonic)

    def latest(self) -> dict[str, Any]:
        with self._lock:
            return {
                "command": self.command,
                "command_received_monotonic": self.command_received_monotonic,
                "state": self.state,
                "state_received_monotonic": self.state_received_monotonic,
            }

    def record(self, side: str, now: float) -> dict[str, Any]:
        latest = self.latest()
        command_age = (
            None if latest["command_received_monotonic"] is None
            else max(0.0, now - latest["command_received_monotonic"])
        )
        state_age = (
            None if latest["state_received_monotonic"] is None
            else max(0.0, now - latest["state_received_monotonic"])
        )
        command_valid = (
            latest["command"] is not None
            and command_age is not None
            and command_age <= self.max_age_sec
        )
        state_valid = (
            latest["state"] is not None
            and state_age is not None
            and state_age <= self.max_age_sec
        )
        command = latest["command"] if command_valid else (None, None, None)
        state = latest["state"] if state_valid else (None, None, None)
        return {
            f"dex1_{side}_cmd_valid": int(command_valid),
            f"dex1_{side}_cmd_age_ms": None if command_age is None else command_age * 1000.0,
            f"dex1_{side}_cmd_q": command[0],
            f"dex1_{side}_cmd_kp": command[1],
            f"dex1_{side}_cmd_kd": command[2],
            f"dex1_{side}_valid": int(state_valid),
            f"dex1_{side}_age_ms": None if state_age is None else state_age * 1000.0,
            f"dex1_{side}_q": state[0],
            f"dex1_{side}_dq": state[1],
            f"dex1_{side}_tau_est": state[2],
        }


class CameraImageWriter:
    """Bounded asynchronous JPEG sink; the control/LCM thread only enqueues."""

    INDEX_FIELDS = (
        "camera", "sequence", "capture_wall_time_us", "capture_monotonic_time_ns",
        "receive_monotonic_ns", "width", "height", "file",
    )

    def __init__(self, trial_dir: Path, *, queue_size: int = 256) -> None:
        self.trial_dir = trial_dir
        self.images_dir = trial_dir / "images"
        for name in CAMERAS.values():
            (self.images_dir / name).mkdir(parents=True, exist_ok=True)
        self.index_file = (trial_dir / "images_index.csv").open(
            "x", newline="", encoding="utf-8"
        )
        self.index_writer = csv.DictWriter(self.index_file, fieldnames=self.INDEX_FIELDS)
        self.index_writer.writeheader()
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, queue_size))
        self._lock = threading.Lock()
        self._closed = False
        self._latest: dict[str, dict[str, int] | None] = {
            name: None for name in CAMERAS.values()
        }
        self._received = {name: 0 for name in CAMERAS.values()}
        self._saved = {name: 0 for name in CAMERAS.values()}
        self._queue_dropped = {name: 0 for name in CAMERAS.values()}
        self._write_errors = {name: 0 for name in CAMERAS.values()}
        self._sequence_gaps = {name: 0 for name in CAMERAS.values()}
        self._last_sequence: dict[str, int | None] = {name: None for name in CAMERAS.values()}
        self._saved_receive_ns: dict[str, list[int]] = {name: [] for name in CAMERAS.values()}
        self._writer = threading.Thread(target=self._run, name="path-image-writer", daemon=True)
        self._writer.start()

    def on_frame(self, camera_name: str, frame: Any) -> None:
        label = CAMERAS.get(camera_name)
        if label is None:
            return
        metadata = {
            "sequence": int(frame.sequence),
            "capture_wall_time_us": int(frame.capture_wall_time_us),
            "capture_monotonic_time_ns": int(frame.capture_monotonic_time_ns),
            "receive_monotonic_ns": int(frame.receive_monotonic_ns),
            "width": int(frame.width),
            "height": int(frame.height),
        }
        with self._lock:
            if self._closed:
                return
            previous = self._last_sequence[label]
            if previous is not None and metadata["sequence"] > previous + 1:
                self._sequence_gaps[label] += metadata["sequence"] - previous - 1
            self._last_sequence[label] = metadata["sequence"]
            self._latest[label] = metadata
            self._received[label] += 1
        item = (label, metadata, bytes(frame.jpg))
        try:
            self._queue.put_nowait(item)
            return
        except queue.Full:
            pass
        try:
            discarded = self._queue.get_nowait()
            if discarded is not None:
                with self._lock:
                    self._queue_dropped[discarded[0]] += 1
            self._queue.task_done()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            with self._lock:
                self._queue_dropped[label] += 1

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            label, metadata, jpeg = item
            relative = Path("images") / label / f"{metadata['sequence']}.jpg"
            try:
                (self.trial_dir / relative).write_bytes(jpeg)
                self.index_writer.writerow(
                    {
                        "camera": label,
                        **metadata,
                        "file": relative.as_posix(),
                    }
                )
                with self._lock:
                    self._saved[label] += 1
                    self._saved_receive_ns[label].append(metadata["receive_monotonic_ns"])
            except Exception as error:
                with self._lock:
                    self._write_errors[label] += 1
                print(
                    f"[experiment-recorder] image write failed for {label}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                self._queue.task_done()

    def latest_columns(self) -> dict[str, int | None]:
        with self._lock:
            latest = {name: value for name, value in self._latest.items()}
        result: dict[str, int | None] = {}
        for label, prefix in (("head", "head"), ("left_wrist", "left_wrist"), ("right_wrist", "right_wrist")):
            frame = latest[label]
            result[f"{prefix}_seq"] = None if frame is None else frame["sequence"]
            result[f"{prefix}_capture_us"] = None if frame is None else frame["capture_wall_time_us"]
            result[f"{prefix}_capture_monotonic_ns"] = (
                None if frame is None else frame["capture_monotonic_time_ns"]
            )
        return result

    def metrics(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            received = dict(self._received)
            saved = dict(self._saved)
            queue_dropped = dict(self._queue_dropped)
            write_errors = dict(self._write_errors)
            gaps = dict(self._sequence_gaps)
            times = {name: list(value) for name, value in self._saved_receive_ns.items()}
        result = {}
        for camera in CAMERAS.values():
            stamps = times[camera]
            elapsed = (stamps[-1] - stamps[0]) / 1e9 if len(stamps) > 1 else 0.0
            result[camera] = {
                "received_frames": received[camera],
                "saved_frames": saved[camera],
                "dropped_frames": queue_dropped[camera] + write_errors[camera] + gaps[camera],
                "queue_dropped_frames": queue_dropped[camera],
                "write_errors": write_errors[camera],
                "sequence_gaps": gaps[camera],
                "average_fps": (max(0, len(stamps) - 1) / elapsed) if elapsed > 0.0 else 0.0,
            }
        return result

    def close(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            already_closed = self._closed
            self._closed = True
        if already_closed:
            return self.metrics()
        self._queue.join()
        self._queue.put(None)
        self._writer.join()
        self.index_file.flush()
        self.index_file.close()
        return self.metrics()


class ExperimentRecorder:
    def __init__(
        self,
        trial_dir: Path,
        *,
        sample_hz: float,
        flush_every: int,
        robot_state: RobotStateCache,
        arm_command: ArmCommandCache,
        dex1: dict[str, Dex1TelemetryCache],
        contact_config: dict[str, Any],
        teleimager_relay_config: Path,
        task: str = "",
        xr_device: str | None = None,
        xr_input: str | None = None,
        wrist_pose_frame: str = WRIST_POSE_FRAME,
        no_images: bool = False,
        apriltag_endpoint: str = "",
        trial_token: int = 0,
    ) -> None:
        trial_dir.parent.mkdir(parents=True, exist_ok=True)
        trial_dir.mkdir(parents=False, exist_ok=False)
        self.trial_dir = trial_dir
        self.output = trial_dir / "data.csv"
        self.apriltag_output = trial_dir / "apriltag.csv"
        self.summary_path = trial_dir / "summary.json"
        self.file = self.output.open("x", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=CSV_FIELDS)
        self.writer.writeheader()
        self.apriltag_file = self.apriltag_output.open("x", newline="", encoding="utf-8")
        self.apriltag_writer = csv.DictWriter(
            self.apriltag_file, fieldnames=APRILTAG_FIELDS
        )
        self.apriltag_writer.writeheader()
        self.apriltag_endpoint = str(apriltag_endpoint)
        self.trial_token = int(trial_token)
        self.apriltag_messages = 0
        self.apriltag_queue_dropped = 0
        self.apriltag_per_camera: dict[str, dict[str, int]] = {}
        self.apriltag_per_tag: dict[str, dict[str, Any]] = {}
        self.sample_period_sec = 1.0 / max(1.0, sample_hz)
        self.flush_every = max(1, flush_every)
        self.robot_state = robot_state
        self.arm_command = arm_command
        self.dex1 = dex1
        self.task = str(task)
        self.xr_device = xr_device
        self.xr_input = xr_input
        self.wrist_pose_frame = str(wrist_pose_frame)
        self.last_record_monotonic: float | None = None
        self.started_monotonic = time.monotonic()
        self.last_ee: dict[str, tuple[list[float], float]] = {}
        self.distance_m = {side: 0.0 for side in SIDES}
        self.samples = 0
        self.valid_counts = {
            key: 0 for key in (
                "robot_state", "arm_cmd", "left_wrist", "right_wrist",
                "dex1_left", "dex1_right", "dex1_left_cmd", "dex1_right_cmd",
            )
        }
        self.hand_contact = {
            side: Dex1ContactStateEstimator(
                tau_on=float(contact_config.get("command_error_on", 0.12)),
                tau_off=float(contact_config.get("command_error_off", 0.06)),
                minimum_duration_s=float(contact_config.get("minimum_duration_sec", 0.10)),
                stale_after_s=float(contact_config.get("stale_after_sec", 0.25)),
            )
            for side in SIDES
        }
        self._hand_lock = threading.Lock()
        self.image_writer: CameraImageWriter | None = None
        self.image_client: Any | None = None
        self.image_endpoints: dict[str, tuple[str, int]] = {}
        self.image_warning_deadline = time.monotonic() + 3.0
        self.image_warning_printed = False
        if not no_images:
            self._start_image_input(teleimager_relay_config)

    def _start_image_input(self, relay_path: Path) -> None:
        self.image_writer = CameraImageWriter(self.trial_dir)
        try:
            from boost.io.teleimager_config import load_teleimager_config
            from teleop.utils.recording_image_client import RecordingImageClient

            camera_config, camera_hosts, camera_path, head_config_path = (
                load_teleimager_config(relay_path, tuple(CAMERAS))
            )

            enabled = tuple(
                name for name, value in camera_config.items()
                if name in CAMERAS and isinstance(value, dict) and value.get("enable_recording_zmq", False)
            )
            missing = sorted(set(CAMERAS) - set(enabled))
            if missing:
                print(
                    f"[experiment-recorder] warning: no TIM2 stream configured for {', '.join(missing)}",
                    flush=True,
                )
            self.image_endpoints = {
                name: (camera_hosts[name], int(camera_config[name]["recording_zmq_port"]))
                for name in enabled
            }
            self.image_client = RecordingImageClient(
                camera_hosts,
                camera_config,
                decode_cameras=(),
                cameras=enabled,
                frame_callback=self.image_writer.on_frame,
                subscriber_hwm=256,
            )
            print(
                "[experiment-recorder] TIM2 JPEG capture subscriptions: "
                + ", ".join(
                    f"{name}={host}:{port}"
                    for name, (host, port) in self.image_endpoints.items()
                )
                + f"; G1 config={camera_path}"
                + (f"; head config={head_config_path}" if head_config_path else ""),
                flush=True,
            )
        except Exception as error:
            print(
                f"[experiment-recorder] warning: camera input unavailable; CSV and hand recording continue ({error})",
                file=sys.stderr,
                flush=True,
            )
            self.image_client = None

    def update_hand_command(self, side: str, q_cmd: float, received: float) -> None:
        with self._hand_lock:
            self.hand_contact[side].update_command(q_cmd, received)

    def update_hand_state(
        self, side: str, q_meas: float, dq_meas: float, tau_est: float, received: float
    ) -> None:
        with self._hand_lock:
            self.hand_contact[side].update_state(q_meas, dq_meas, tau_est, received)

    def _ee_record(self, hand: dict[str, Any], side: str, now: float) -> dict[str, Any]:
        position = _vector(hand.get("measured_wrist_position_m"), 3)
        rotation = _vector(hand.get("measured_wrist_rotation"), 9)
        speed_mps: float | None = None
        sample_interval_s: float | None = None
        distance_increment_m = 0.0
        previous = self.last_ee.get(side)
        if position is not None and previous is not None:
            previous_position, previous_time = previous
            sample_interval_s = now - previous_time
            distance_increment_m = math.dist(position, previous_position)
            self.distance_m[side] += distance_increment_m
            if 0.0 < sample_interval_s <= SPEED_MAX_GAP_SEC:
                speed_mps = distance_increment_m / sample_interval_s
        if position is not None:
            self.last_ee[side] = (position, now)
        target_position = _vector(hand.get("ipopt_wrist_target_m"), 3)
        tracking_error_m = (
            None if position is None or target_position is None else math.dist(position, target_position)
        )
        return {
            "position_m": position,
            "orientation": rotation,
            "speed_mps": speed_mps,
            "sample_interval_s": sample_interval_s,
            "distance_increment_m": distance_increment_m,
            "tracking_position_error_m": tracking_error_m,
            "tracking_orientation_error_deg": _rotation_error_deg(
                _vector(hand.get("ipopt_wrist_rotation"), 9), rotation
            ),
        }

    @staticmethod
    def _wrist_record(side: str, hand: dict[str, Any]) -> dict[str, Any]:
        position = _vector(hand.get("measured_wrist_position_m"), 3)
        rotation = _vector(hand.get("measured_wrist_rotation"), 9)
        valid = position is not None and rotation is not None
        row: dict[str, Any] = {f"{side}_wrist_valid": int(valid)}
        for axis, value in zip(("x", "y", "z"), position or (None, None, None)):
            row[f"{side}_wrist_pos_{axis}"] = value if valid else None
        for index, value in enumerate(rotation or (None,) * 9):
            row[f"{side}_wrist_rot_{index // 3}{index % 3}"] = value if valid else None
        return row

    def _warn_if_camera_streams_missing(self, now: float) -> None:
        if (
            self.image_writer is None
            or self.image_warning_printed
            or now < self.image_warning_deadline
        ):
            return
        metrics = self.image_writer.metrics()
        missing = [name for name, stats in metrics.items() if stats["received_frames"] == 0]
        if missing:
            health = self.image_client.health() if self.image_client is not None else {}
            details = []
            for name in missing:
                config_name = {
                    "head": "head_camera",
                    "left_wrist": "left_wrist_camera",
                    "right_wrist": "right_wrist_camera",
                }[name]
                endpoint = self.image_endpoints.get(config_name)
                endpoint_text = f"{endpoint[0]}:{endpoint[1]}" if endpoint else "not configured"
                stream_health = health.get(config_name, {})
                error = stream_health.get("error") or stream_health.get("last_packet_error")
                details.append(
                    f"{name}@{endpoint_text}"
                    + (f" ({error})" if error else " (waiting for frames)")
                )
            print(
                "[experiment-recorder] warning: no TIM2 frames received for "
                + ", ".join(details)
                + "; continuing to wait while CSV recording continues",
                flush=True,
            )
        self.image_warning_printed = True

    def on_ipopt(self, payload: dict[str, Any]) -> None:
        now = time.monotonic()
        self._warn_if_camera_streams_missing(now)
        if self.last_record_monotonic is not None and now - self.last_record_monotonic < self.sample_period_sec:
            return
        self.last_record_monotonic = now
        hands = payload.get("hands") if isinstance(payload.get("hands"), dict) else {}
        elapsed_s = now - self.started_monotonic
        row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "recorded_timestamp_us": time.time_ns() // 1_000,
            "recorded_monotonic_ns": time.monotonic_ns(),
            "elapsed_s": elapsed_s,
            "teleop_state": payload.get("state"),
        }
        robot_row = self.robot_state.record(now)
        arm_row = self.arm_command.record(now)
        row.update(robot_row)
        row.update(arm_row)
        self.valid_counts["robot_state"] += int(robot_row["robot_state_valid"])
        self.valid_counts["arm_cmd"] += int(arm_row["arm_cmd_valid"])
        for side in SIDES:
            ipopt_hand = hands.get(side, {})
            ee = self._ee_record(ipopt_hand, side, now)
            wrist_row = self._wrist_record(side, ipopt_hand)
            row.update(wrist_row)
            self.valid_counts[f"{side}_wrist"] += int(wrist_row[f"{side}_wrist_valid"])
            row.update(self.dex1[side].record(side, now))
            row[f"{side}_ee_speed_mps"] = ee["speed_mps"]
            row[f"{side}_ee_sample_interval_s"] = ee["sample_interval_s"]
            row[f"{side}_ee_distance_increment_m"] = ee["distance_increment_m"]
            row[f"{side}_tracking_position_error_m"] = ee["tracking_position_error_m"]
            row[f"{side}_tracking_orientation_error_deg"] = ee[
                "tracking_orientation_error_deg"
            ]
            row[f"{side}_ee_distance_m"] = self.distance_m[side]
            with self._hand_lock:
                hand_json = self.hand_contact[side].snapshot(now)
            row[f"{side}_hand_json"] = _json(hand_json)
            self.valid_counts[f"dex1_{side}"] += int(row[f"dex1_{side}_valid"])
            self.valid_counts[f"dex1_{side}_cmd"] += int(row[f"dex1_{side}_cmd_valid"])
        row["ee_distance_total_m"] = sum(self.distance_m.values())
        if self.image_writer is not None:
            row.update(self.image_writer.latest_columns())
        else:
            row.update({field: None for field in CSV_FIELDS if field.endswith(("_seq", "_capture_us", "_capture_monotonic_ns"))})
        self.writer.writerow(row)
        self.samples += 1
        if self.samples % self.flush_every == 0:
            self.file.flush()

    def set_apriltag_queue_dropped(self, count: int) -> None:
        self.apriltag_queue_dropped = int(count)

    def record_apriltag_message(
        self,
        message: dict[str, Any],
        recv_wall_time_us: int,
        recv_monotonic_ns: int,
    ) -> None:
        camera = str(message.get("camera", ""))
        common = {
            "recv_wall_time_us": int(recv_wall_time_us),
            "recv_monotonic_ns": int(recv_monotonic_ns),
            "camera": camera,
            "frame_sequence": message.get("frame_sequence"),
            "capture_wall_time_us": message.get("capture_wall_time_us"),
            "capture_monotonic_time_ns": message.get("capture_monotonic_time_ns"),
            "detect_wall_time_us": message.get("detect_wall_time_us"),
        }
        detections = message["detections"]
        if not detections:
            self.apriltag_writer.writerow(
                {**common, **{field: "" for field in APRILTAG_FIELDS[7:]}}
            )
        for detection in detections:
            position = detection.get("p", [])
            quaternion = detection.get("q_wxyz", [])
            row = {
                **common,
                "tag_id": detection.get("tag_id", ""),
                "object_id": detection.get("object_id", ""),
                "p_x": position[0] if len(position) > 0 else "",
                "p_y": position[1] if len(position) > 1 else "",
                "p_z": position[2] if len(position) > 2 else "",
                "q_w": quaternion[0] if len(quaternion) > 0 else "",
                "q_x": quaternion[1] if len(quaternion) > 1 else "",
                "q_y": quaternion[2] if len(quaternion) > 2 else "",
                "q_z": quaternion[3] if len(quaternion) > 3 else "",
                "reproj_px": detection.get("reproj_px", ""),
            }
            self.apriltag_writer.writerow(row)
        self.apriltag_file.flush()
        self.apriltag_messages += 1
        camera_stats = self.apriltag_per_camera.setdefault(
            camera, {"messages": 0, "detections": 0}
        )
        camera_stats["messages"] += 1
        camera_stats["detections"] += len(detections)
        for detection in detections:
            tag_id = str(detection.get("tag_id", ""))
            tag_stats = self.apriltag_per_tag.setdefault(
                tag_id,
                {"object_id": str(detection.get("object_id", "")), "detections": 0},
            )
            tag_stats["detections"] += 1

    def close(self) -> dict[str, Any]:
        camera_summary = {}
        if self.image_client is not None:
            self.image_client.close()
        if self.image_writer is not None:
            camera_summary = self.image_writer.close()
        self.file.flush()
        self.file.close()
        self.apriltag_file.flush()
        self.apriltag_file.close()
        now = time.monotonic()
        summary = {
            "schema_version": SCHEMA_VERSION,
            "end_effector": "dex1_1",
            "task": self.task,
            "xr_device": self.xr_device,
            "xr_input": self.xr_input,
            "samples": self.samples,
            "elapsed_s": now - self.started_monotonic,
            "ee_distance_left_m": self.distance_m["left"],
            "ee_distance_right_m": self.distance_m["right"],
            "ee_distance_total_m": sum(self.distance_m.values()),
            "hand_contact": {
                side: self.hand_contact[side].summary(now) for side in SIDES
            },
            "joint_names_29": list(JOINT_NAMES_29),
            "arm_joint_names_14": list(ARM_JOINT_NAMES_14),
            "upper_body_joint_names_17": list(UPPER_BODY_JOINT_NAMES),
            "wrist_pose_frame": self.wrist_pose_frame,
            "sources": {
                "robot_state": "G1_ROBOT_STATE",
                "arm_command": "G1_PATH_UPPER_COMMAND",
                "dex1_cmd": "rt/dex1/{side}/cmd",
                "dex1_state": "rt/dex1/{side}/state",
                "row_clock": "PATH_V11_WRIST_IPOPT_VISUAL",
            },
            "valid_fraction": {
                key: (count / self.samples if self.samples else 0.0)
                for key, count in self.valid_counts.items()
            },
            "cameras": camera_summary,
            "apriltag": {
                "endpoint": self.apriltag_endpoint,
                "messages": self.apriltag_messages,
                "queue_dropped": self.apriltag_queue_dropped,
                "per_camera": self.apriltag_per_camera,
                "per_tag": self.apriltag_per_tag,
            },
        }
        self.summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wifi-lcm-url", required=True)
    parser.add_argument(
        "--g1-lcm-url",
        default=os.environ.get("G1_LCM_URL", "udpm://239.255.76.67:7667?ttl=1"),
        help="G1 direct-LCM URL used for robot state and arm command packets.",
    )
    parser.add_argument("--robot-state-channel", default="G1_ROBOT_STATE")
    parser.add_argument("--robot-state-max-age-ms", type=float, default=100.0)
    parser.add_argument("--output", type=Path, required=True,
                        help="CSV path template; each trial is saved in a numbered directory.")
    parser.add_argument("--sample-hz", type=float, default=50.0)
    parser.add_argument("--overwrite", action="store_true",
                        help="Deprecated and rejected: trial directories are never overwritten.")
    parser.add_argument("--duration-sec", type=float, default=0.0)
    parser.add_argument("--flush-every", type=int, default=25)
    parser.add_argument(
        "--event-toggle",
        action="store_true",
        help="Start/stop numbered trial directories from PATH terminal-s events.",
    )
    parser.add_argument(
        "--record-control-channel",
        default="PATH_V11_WRIST_EXPERIMENT_RECORD_CONTROL",
    )
    parser.add_argument(
        "--dex1-dds-interface",
        default=os.environ.get("DEX1_DDS_INTERFACE", ""),
        help="DDS NIC for Dex1 command/state telemetry; defaults to DEX1_DDS_INTERFACE.",
    )
    parser.add_argument("--dex1-max-age-ms", type=float, default=250.0)
    parser.add_argument(
        "--arm-command-channel", default="G1_PATH_UPPER_COMMAND"
    )
    parser.add_argument("--arm-command-max-age-ms", type=float, default=100.0)
    parser.add_argument("--task", default="", help="Language instruction stored in summary.json.")
    parser.add_argument("--xr-device", choices=("pico", "galaxy"), help="XR source stored in summary.json.")
    parser.add_argument("--xr-input", choices=("controller", "hand"), help="XR input mode stored in summary.json.")
    parser.add_argument(
        "--hand-config",
        type=Path,
        default=_BOOST_ROOT / "configs" / "hands" / "dex1_1.yaml",
    )
    parser.add_argument(
        "--teleimager-relay-config",
        type=Path,
        default=_BOOST_ROOT / "configs" / "teleop" / "teleimager_relay.yaml",
    )
    parser.add_argument(
        "--apriltag-endpoint",
        default=_default_apriltag_endpoint(),
        help="AprilTag ZMQ endpoint; an empty string disables subscription.",
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Disable TIM2 JPEG recording but continue the control/hand CSV.",
    )
    return parser.parse_args()


class Dex1DDSObserver:
    """Read-only subscriptions to Dex1 command and measured-state topics."""

    def __init__(self, interface: str, topics: dict[str, dict[str, str]], on_command, on_state) -> None:
        if not interface:
            raise RuntimeError("DEX1_DDS_INTERFACE is empty")
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_

        ChannelFactoryInitialize(0, interface)
        self.subscribers = []
        for side in SIDES:
            command_sub = ChannelSubscriber(topics[side]["cmd"], MotorCmds_)
            command_sub.Init(self._command_callback(side, on_command), 1)
            state_sub = ChannelSubscriber(topics[side]["state"], MotorStates_)
            state_sub.Init(self._state_callback(side, on_state), 1)
            self.subscribers.extend((command_sub, state_sub))

    @staticmethod
    def _command_callback(side: str, callback):
        def receive(message) -> None:
            try:
                commands = message.cmds
                if len(commands) < 1:
                    return
                command = commands[0]
                q_cmd, kp, kd = float(command.q), float(command.kp), float(command.kd)
                if np.isfinite((q_cmd, kp, kd)).all():
                    callback(side, q_cmd, kp, kd, time.monotonic())
            except (AttributeError, TypeError, ValueError):
                return
        return receive

    @staticmethod
    def _state_callback(side: str, callback):
        def receive(message) -> None:
            try:
                states = message.states
                if len(states) < 1:
                    return
                state = states[0]
                q, dq, tau = float(state.q), float(state.dq), float(state.tau_est)
                if np.isfinite((q, dq, tau)).all():
                    callback(side, q, dq, tau, time.monotonic())
            except (AttributeError, TypeError, ValueError):
                return
        return receive


def main() -> int:
    args = parse_args()
    if lcm is None:
        raise SystemExit("python-lcm is required; use the thor-teleop Pixi environment.")
    if args.overwrite:
        raise SystemExit("--overwrite is not supported; trial directories are never overwritten")
    if args.event_toggle and float(args.duration_sec) > 0.0:
        raise SystemExit("--duration-sec cannot be used with --event-toggle; press s again to stop")
    if float(args.robot_state_max_age_ms) <= 0.0:
        raise SystemExit("--robot-state-max-age-ms must be positive")
    if float(args.arm_command_max_age_ms) <= 0.0:
        raise SystemExit("--arm-command-max-age-ms must be positive")
    if float(args.dex1_max_age_ms) <= 0.0:
        raise SystemExit("--dex1-max-age-ms must be positive")

    try:
        import yaml
        from boost.io.path_transport.g1_direct_protocol import (
            unpack_robot_state,
            unpack_upper_command,
        )
        from remote_offload.wrist_d405_protocol_v11 import (
            WRIST_EXPERIMENT_RECORD_CONTROL_CHANNEL,
            WRIST_IPOPT_VISUAL_CHANNEL,
            unpack_experiment_record_control,
            unpack_ipopt_visual,
        )
        hand_config = yaml.safe_load(args.hand_config.read_text(encoding="utf-8"))
        contact_config = hand_config.get("contact_detection", {})
    except Exception as error:
        raise SystemExit(f"recorder dependency/configuration error: {error}") from error

    def stop_on_sigterm(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_on_sigterm)
    robot_state = RobotStateCache(
        max_age_sec=float(args.robot_state_max_age_ms) / 1000.0,
    )
    arm_command = ArmCommandCache(
        max_age_sec=float(args.arm_command_max_age_ms) / 1000.0,
    )
    dex1 = {
        side: Dex1TelemetryCache(max_age_sec=float(args.dex1_max_age_ms) / 1000.0)
        for side in SIDES
    }
    bus = lcm.LCM(args.wifi_lcm_url)
    g1_bus = bus if args.g1_lcm_url == args.wifi_lcm_url else lcm.LCM(args.g1_lcm_url)
    recorder: ExperimentRecorder | None = None
    recorder_lock = threading.Lock()
    apriltag_subscriber = ApriltagSubscriber(args.apriltag_endpoint)
    completed_trials = 0
    trial_token_counter = 0
    last_control_key: tuple[int, int] | None = None

    def print_summary(summary: dict[str, Any], summary_path: Path) -> None:
        print(
            "[experiment-recorder] "
            f"samples={summary['samples']} elapsed={summary['elapsed_s']:.2f}s "
            f"ee_distance_total={summary['ee_distance_total_m']:.3f}m "
            f"summary={summary_path}",
            flush=True,
        )
        for camera, stats in summary.get("cameras", {}).items():
            print(
                f"[experiment-recorder] camera={camera} fps={stats['average_fps']:.1f} "
                f"saved={stats['saved_frames']} dropped={stats['dropped_frames']}",
                flush=True,
            )

    def close_trial() -> None:
        nonlocal recorder, completed_trials
        with recorder_lock:
            current = recorder
            if current is not None:
                apriltag_subscriber.set_active_trial(None)
                for recv_wall_us, recv_monotonic_ns, message in (
                    apriltag_subscriber.drain_for_trial(current.trial_token)
                ):
                    current.record_apriltag_message(
                        message, recv_wall_us, recv_monotonic_ns
                    )
                current.set_apriltag_queue_dropped(
                    apriltag_subscriber.queue_dropped_for_trial(current.trial_token)
                )
            recorder = None
        if current is None:
            return
        summary = current.close()
        completed_trials += 1
        print_summary(summary, current.summary_path)

    def start_trial() -> Path:
        nonlocal recorder, trial_token_counter
        trial_dir = _next_indexed_output(args.output)
        trial_token_counter += 1
        current = ExperimentRecorder(
            trial_dir,
            sample_hz=float(args.sample_hz),
            flush_every=int(args.flush_every),
            robot_state=robot_state,
            arm_command=arm_command,
            dex1=dex1,
            contact_config=contact_config,
            teleimager_relay_config=args.teleimager_relay_config,
            task=args.task,
            xr_device=args.xr_device,
            xr_input=args.xr_input,
            wrist_pose_frame=WRIST_POSE_FRAME,
            no_images=bool(args.no_images),
            apriltag_endpoint=args.apriltag_endpoint,
            trial_token=trial_token_counter,
        )
        with recorder_lock:
            for side in SIDES:
                latest = dex1[side].latest()
                if latest["command"] is not None:
                    current.update_hand_command(
                        side,
                        latest["command"][0],
                        latest["command_received_monotonic"],
                    )
                if latest["state"] is not None:
                    current.update_hand_state(
                        side,
                        latest["state"][0],
                        latest["state"][1],
                        latest["state"][2],
                        latest["state_received_monotonic"],
                    )
            apriltag_subscriber.drain_for_trial(None)
            recorder = current
            apriltag_subscriber.set_active_trial(current.trial_token)
        print(f"[experiment-recorder] recording started: {trial_dir}", flush=True)
        return trial_dir

    def on_ipopt(_channel: str, data: bytes) -> None:
        try:
            payload = unpack_ipopt_visual(data)
            with recorder_lock:
                if recorder is not None:
                    recorder.on_ipopt(payload)
        except Exception as error:
            print(f"[experiment-recorder] IPOPT packet rejected: {error}", file=sys.stderr)

    def on_robot_state(_channel: str, data: bytes) -> None:
        try:
            robot_state.update(unpack_robot_state(data))
        except Exception as error:
            print(f"[experiment-recorder] robot-state packet rejected: {error}", file=sys.stderr)

    def on_arm_command(_channel: str, data: bytes) -> None:
        try:
            arm_command.update(unpack_upper_command(data))
        except Exception as error:
            print(f"[experiment-recorder] arm-command packet rejected: {error}", file=sys.stderr)

    def on_hand_command(
        side: str, q_cmd: float, kp: float, kd: float, received: float
    ) -> None:
        with recorder_lock:
            dex1[side].update_command(q_cmd, kp, kd, received)
            if recorder is not None:
                recorder.update_hand_command(side, q_cmd, received)

    def on_hand_state(
        side: str, q: float, dq: float, tau: float, received: float
    ) -> None:
        with recorder_lock:
            dex1[side].update_state(q, dq, tau, received)
            if recorder is not None:
                recorder.update_hand_state(side, q, dq, tau, received)

    def on_record_control(_channel: str, data: bytes) -> None:
        nonlocal last_control_key
        try:
            control = unpack_experiment_record_control(data)
            control_key = (
                int(control["sequence"]), int(control["published_timestamp_us"])
            )
            if control_key == last_control_key:
                return
            last_control_key = control_key
            with recorder_lock:
                active = recorder is not None
            if active:
                close_trial()
                print("[experiment-recorder] terminal s: stopped; waiting for next trial", flush=True)
            else:
                trial_dir = start_trial()
                print(f"[experiment-recorder] terminal s: started {trial_dir}", flush=True)
        except Exception as error:
            print(f"[experiment-recorder] record-control packet rejected: {error}", file=sys.stderr)

    bus.subscribe(WRIST_IPOPT_VISUAL_CHANNEL, on_ipopt)
    g1_bus.subscribe(args.robot_state_channel, on_robot_state)
    g1_bus.subscribe(args.arm_command_channel, on_arm_command)
    observer = None
    try:
        observer = Dex1DDSObserver(
            str(args.dex1_dds_interface), hand_config["topics"], on_hand_command, on_hand_state
        )
        print(
            "[experiment-recorder] Dex1 DDS read-only telemetry subscribed on "
            f"{args.dex1_dds_interface}: rt/dex1/{{left,right}}/{{cmd,state}}",
            flush=True,
        )
    except Exception as error:
        print(
            f"[experiment-recorder] warning: Dex1 hand telemetry unavailable; "
            f"Dex1 values will have valid=0 ({error})",
            file=sys.stderr,
            flush=True,
        )

    if args.event_toggle:
        if args.record_control_channel != WRIST_EXPERIMENT_RECORD_CONTROL_CHANNEL:
            print(
                "[experiment-recorder] warning: non-default record-control channel; "
                "the state machine must use the same channel",
                flush=True,
            )
        bus.subscribe(args.record_control_channel, on_record_control)
        print(
            "[experiment-recorder] waiting for PATH terminal s; "
            f"next output={_next_indexed_output(args.output)}",
            flush=True,
        )
    else:
        start_trial()

    print(
        "[experiment-recorder] G1 robot state and arm command listening "
        f"channel={args.robot_state_channel} url={args.g1_lcm_url} "
        f"robot_state_max_age={float(args.robot_state_max_age_ms):.1f}ms "
        f"arm_command_channel={args.arm_command_channel} "
        f"arm_command_max_age={float(args.arm_command_max_age_ms):.1f}ms",
        flush=True,
    )
    deadline = (
        None if float(args.duration_sec) <= 0.0 else time.monotonic() + float(args.duration_sec)
    )
    try:
        while deadline is None or time.monotonic() < deadline:
            bus.handle_timeout(20)
            with recorder_lock:
                current = recorder
                if current is None:
                    apriltag_subscriber.drain_for_trial(None)
                else:
                    for recv_wall_us, recv_monotonic_ns, message in (
                        apriltag_subscriber.drain_for_trial(current.trial_token)
                    ):
                        current.record_apriltag_message(
                            message, recv_wall_us, recv_monotonic_ns
                        )
                    current.set_apriltag_queue_dropped(
                        apriltag_subscriber.queue_dropped_for_trial(current.trial_token)
                    )
            if g1_bus is not bus:
                for _ in range(32):
                    if g1_bus.handle_timeout(0) <= 0:
                        break
    except KeyboardInterrupt:
        pass
    except OSError as error:
        if "lcm_handle_timeout() returned -1" not in str(error):
            raise
    close_trial()
    apriltag_subscriber.close()
    return 0 if completed_trials else 1


if __name__ == "__main__":
    raise SystemExit(main())
