"""Decode Televuer hand landmark frames published by PATH."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from boost.io.path_transport.zmq_wire import unpack_pose_message


SIDES = ("left", "right")


def _scalar(payload: dict[str, np.ndarray], name: str) -> Any:
    value = np.asarray(payload[name])
    if value.size != 1:
        raise ValueError(f"{name} must contain one value, got shape {value.shape}")
    return value.reshape(-1)[0].item()


@dataclass(frozen=True)
class TelevuerFrame:
    sequence: int
    timestamp_monotonic: float
    hands: dict[str, np.ndarray | None]
    wrist_poses_waist: dict[str, np.ndarray | None]


def decode_televuer_frame(
    raw: bytes,
    *,
    topic: str,
    expected_schema_version: int,
    expected_coordinate_frame: int,
    expected_joint_count: int,
    stale_timeout_sec: float,
    future_tolerance_sec: float,
) -> TelevuerFrame:
    """Parse and validate PATH's versioned hand-landmark fields."""
    payload = unpack_pose_message(raw, topic=topic)
    required = {
        "hand_landmarks_schema_version",
        "hand_landmarks_coordinate_frame",
        "hand_landmarks_sequence",
        "hand_landmarks_timestamp_monotonic",
        "hand_landmarks_valid",
        "hand_landmarks_left",
        "hand_landmarks_right",
    }
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"PATH message has no Televuer hand fields: {sorted(missing)}")

    schema = int(_scalar(payload, "hand_landmarks_schema_version"))
    frame = int(_scalar(payload, "hand_landmarks_coordinate_frame"))
    if schema != expected_schema_version:
        raise ValueError(f"unsupported Televuer hand schema {schema}")
    if frame != expected_coordinate_frame:
        raise ValueError(f"unexpected Televuer coordinate frame {frame}")

    sequence = int(_scalar(payload, "hand_landmarks_sequence"))
    timestamp = float(_scalar(payload, "hand_landmarks_timestamp_monotonic"))
    now = time.monotonic()
    if (
        not np.isfinite(timestamp)
        or timestamp > now + future_tolerance_sec
        or now - timestamp > stale_timeout_sec
    ):
        raise ValueError("Televuer timestamp is invalid, stale, or from the future")

    valid = np.asarray(payload["hand_landmarks_valid"], dtype=bool).reshape(-1)
    if valid.shape != (2,):
        raise ValueError(f"hand validity must be [left,right], got {valid.shape}")

    hands: dict[str, np.ndarray | None] = {}
    for index, side in enumerate(SIDES):
        points = np.asarray(payload[f"hand_landmarks_{side}"], dtype=np.float32)
        if points.shape != (expected_joint_count, 3):
            raise ValueError(
                f"{side} hand must have shape ({expected_joint_count}, 3), got {points.shape}"
            )
        hands[side] = (
            points.copy() if valid[index] and np.isfinite(points).all() else None
        )

    wrist_poses: dict[str, np.ndarray | None] = {"left": None, "right": None}
    try:
        targets_valid = bool(np.asarray(payload.get("targets_valid", [False])).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        targets_valid = False
    if targets_valid:
        for side in SIDES:
            try:
                pose = np.asarray(payload[f"wrist_{side}_waist"], dtype=np.float64).reshape(4, 4)
            except (KeyError, TypeError, ValueError):
                continue
            rotation = pose[:3, :3]
            if (
                np.isfinite(pose).all()
                and np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1.0e-4)
                and np.allclose(rotation @ rotation.T, np.eye(3), atol=2.0e-3)
                and abs(float(np.linalg.det(rotation)) - 1.0) <= 2.0e-3
            ):
                wrist_poses[side] = pose.copy()

    return TelevuerFrame(sequence, timestamp, hands, wrist_poses)
