"""Binary LCM protocol between PATH on Thor and the G1 arm SDK bridge.

PATH sends only the 14 arm joints. The G1 bridge owns arm SDK publication and
robot-state telemetry; DreamWaQ merges arm targets with the lower-body policy.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Sequence

import numpy as np


NUM_MOTORS = 29
ARM_START = 15
ARM_COUNT = 14

UPPER_COMMAND_CHANNEL = "G1_PATH_UPPER_COMMAND"
ROBOT_STATE_CHANNEL = "G1_ROBOT_STATE"

# ASCII "PDU1" in a little-endian uint32.
PATH_UPPER_COMMAND_MAGIC = 0x31554450
PATH_UPPER_COMMAND_VERSION = 1
PATH_UPPER_COMMAND_LPF_VERSION = 2
ROBOT_STATE_MAGIC = 0x31545347
ROBOT_STATE_VERSION = 1
ROBOT_STATE_FLAG_HAS_TORSO_IMU = 1 << 0
ROBOT_STATE_FLAG_ARM_LPF_OVERRIDE = 1 << 1
ROBOT_STATE_FLAG_HAS_DEX1_TARGETS = 1 << 2
ROBOT_STATE_FLAG_DEX1_LEFT_CLOSED = 1 << 3
ROBOT_STATE_FLAG_DEX1_RIGHT_CLOSED = 1 << 4

FLAG_LEFT_GRIP = 1 << 1
FLAG_RIGHT_GRIP = 1 << 2

_UPPER_PACKET = struct.Struct("<IHHQq42f")
_UPPER_PACKET_LPF = struct.Struct("<IHHQq43f")
_STATE_PACKET = struct.Struct("<IHHQQqB107f")


def _float_vector(values: Sequence[float] | np.ndarray, size: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.size != size or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return array


def grip_flags(*, left_grip: bool, right_grip: bool) -> int:
    return (FLAG_LEFT_GRIP if left_grip else 0) | (FLAG_RIGHT_GRIP if right_grip else 0)


def validate_arm_smoothing_tau(value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= np.finfo(np.float32).max:
        raise ValueError("arm smoothing tau must be finite and nonnegative (seconds)")
    return value


def pack_upper_command(
    *,
    sequence: int,
    timestamp_us: int,
    q_arm: Sequence[float] | np.ndarray,
    dq_arm: Sequence[float] | np.ndarray,
    tau_arm: Sequence[float] | np.ndarray,
    left_grip: bool = False,
    right_grip: bool = False,
    arm_smoothing_tau: float | None = None,
) -> bytes:
    q = _float_vector(q_arm, ARM_COUNT, "q_arm")
    dq = _float_vector(dq_arm, ARM_COUNT, "dq_arm")
    tau = _float_vector(tau_arm, ARM_COUNT, "tau_arm")
    packet, version = _UPPER_PACKET, PATH_UPPER_COMMAND_VERSION
    joints = q.tolist() + dq.tolist() + tau.tolist()
    if arm_smoothing_tau is not None:
        packet, version = _UPPER_PACKET_LPF, PATH_UPPER_COMMAND_LPF_VERSION
        joints.append(validate_arm_smoothing_tau(arm_smoothing_tau))
    return packet.pack(
        PATH_UPPER_COMMAND_MAGIC,
        version,
        grip_flags(left_grip=left_grip, right_grip=right_grip),
        int(sequence),
        int(timestamp_us),
        *joints,
    )


@dataclass(frozen=True)
class RobotState:
    sequence: int
    timestamp_us: int
    base_gyro: np.ndarray
    base_accel: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    tau_est: np.ndarray
    base_quat_wxyz: np.ndarray
    lowstate_sequence: int = 0
    mode_machine: int = 0
    arm_lpf_override_supported: bool = False
    dex1_grip_targets: tuple[bool, bool] | None = None


@dataclass(frozen=True)
class UpperCommand:
    sequence: int
    timestamp_us: int
    q_arm: np.ndarray
    dq_arm: np.ndarray
    tau_arm: np.ndarray
    left_grip: bool
    right_grip: bool
    arm_smoothing_tau: float | None = None


def unpack_upper_command(packet: bytes) -> UpperCommand:
    """Decode PATH's 14-joint command packet and optional LPF time constant."""
    has_lpf = len(packet) == _UPPER_PACKET_LPF.size
    if not has_lpf and len(packet) != _UPPER_PACKET.size:
        raise ValueError(f"unexpected upper command packet size {len(packet)}")
    layout = _UPPER_PACKET_LPF if has_lpf else _UPPER_PACKET
    expected_version = PATH_UPPER_COMMAND_LPF_VERSION if has_lpf else PATH_UPPER_COMMAND_VERSION
    values = layout.unpack(packet)
    magic, version, flags = values[:3]
    if magic != PATH_UPPER_COMMAND_MAGIC or version != expected_version:
        raise ValueError(
            f"unexpected upper command header magic=0x{magic:08x} version={version}"
        )
    sequence = int(values[3])
    timestamp_us = int(values[4])
    if flags & ~(FLAG_LEFT_GRIP | FLAG_RIGHT_GRIP):
        raise ValueError(f"upper command contains unsupported flags 0x{flags:04x}")
    arms = np.asarray(values[5:5 + 3 * ARM_COUNT], dtype=np.float32)
    if not np.isfinite(arms).all():
        raise ValueError("upper command contains non-finite values")
    return UpperCommand(
        sequence=sequence,
        timestamp_us=timestamp_us,
        q_arm=arms[:ARM_COUNT].copy(),
        dq_arm=arms[ARM_COUNT : 2 * ARM_COUNT].copy(),
        tau_arm=arms[2 * ARM_COUNT :].copy(),
        left_grip=bool(flags & FLAG_LEFT_GRIP),
        right_grip=bool(flags & FLAG_RIGHT_GRIP),
        arm_smoothing_tau=validate_arm_smoothing_tau(values[-1]) if has_lpf else None,
    )


def pack_robot_state(
    *,
    sequence: int,
    lowstate_sequence: int,
    timestamp_us: int,
    mode_machine: int,
    base_quat_wxyz: Sequence[float] | np.ndarray,
    base_gyro: Sequence[float] | np.ndarray,
    base_accel: Sequence[float] | np.ndarray,
    torso_quat_wxyz: Sequence[float] | np.ndarray | None,
    torso_gyro: Sequence[float] | np.ndarray | None,
    torso_accel: Sequence[float] | np.ndarray | None,
    q: Sequence[float] | np.ndarray,
    dq: Sequence[float] | np.ndarray,
    tau_est: Sequence[float] | np.ndarray,
    dex1_grip_targets: tuple[bool, bool] | None = None,
) -> bytes:
    """Encode the packed GST1 telemetry format consumed by PATH and DreamWaQ."""
    has_torso_imu = torso_quat_wxyz is not None
    torso_quat = _float_vector(
        (0.0,) * 4 if torso_quat_wxyz is None else torso_quat_wxyz, 4, "torso_quat"
    )
    torso_angular = _float_vector(
        (0.0,) * 3 if torso_gyro is None else torso_gyro, 3, "torso_gyro"
    )
    torso_linear = _float_vector(
        (0.0,) * 3 if torso_accel is None else torso_accel, 3, "torso_accel"
    )
    values = (
        _float_vector(base_quat_wxyz, 4, "base_quat_wxyz").tolist()
        + _float_vector(base_gyro, 3, "base_gyro").tolist()
        + _float_vector(base_accel, 3, "base_accel").tolist()
        + torso_quat.tolist()
        + torso_angular.tolist()
        + torso_linear.tolist()
        + _float_vector(q, NUM_MOTORS, "q").tolist()
        + _float_vector(dq, NUM_MOTORS, "dq").tolist()
        + _float_vector(tau_est, NUM_MOTORS, "tau_est").tolist()
    )
    flags = ROBOT_STATE_FLAG_HAS_TORSO_IMU if has_torso_imu else 0
    if dex1_grip_targets is not None:
        left, right = dex1_grip_targets
        flags |= ROBOT_STATE_FLAG_HAS_DEX1_TARGETS
        if left:
            flags |= ROBOT_STATE_FLAG_DEX1_LEFT_CLOSED
        if right:
            flags |= ROBOT_STATE_FLAG_DEX1_RIGHT_CLOSED
    return _STATE_PACKET.pack(
        ROBOT_STATE_MAGIC,
        ROBOT_STATE_VERSION,
        flags,
        int(sequence),
        int(lowstate_sequence),
        int(timestamp_us),
        int(mode_machine),
        *values,
    )


def unpack_robot_state(packet: bytes) -> RobotState:
    if len(packet) != _STATE_PACKET.size:
        raise ValueError(f"robot state packet size {len(packet)} != {_STATE_PACKET.size}")
    values = _STATE_PACKET.unpack(packet)
    magic, version, flags = values[:3]
    if magic != 0x31545347 or version != 1:  # GST1
        raise ValueError(f"unexpected robot state header magic=0x{magic:08x} version={version}")
    sequence = int(values[3])
    timestamp_us = int(values[5])
    floats = np.asarray(values[7:], dtype=np.float64)
    dex1_grip_targets = None
    if flags & ROBOT_STATE_FLAG_HAS_DEX1_TARGETS:
        dex1_grip_targets = (bool(flags & ROBOT_STATE_FLAG_DEX1_LEFT_CLOSED),
                             bool(flags & ROBOT_STATE_FLAG_DEX1_RIGHT_CLOSED))
    return RobotState(
        sequence=sequence,
        timestamp_us=timestamp_us,
        base_quat_wxyz=floats[0:4].copy(),
        base_gyro=floats[4:7].copy(),
        base_accel=floats[7:10].copy(),
        q=floats[20:49].copy(),
        dq=floats[49:78].copy(),
        tau_est=floats[78:107].copy(),
        lowstate_sequence=int(values[4]),
        mode_machine=int(values[6]),
        arm_lpf_override_supported=bool(flags & ROBOT_STATE_FLAG_ARM_LPF_OVERRIDE),
        dex1_grip_targets=dex1_grip_targets,
    )
