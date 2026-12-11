from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from boost.io.path_transport.g1_direct_protocol import (
    pack_robot_state,
    pack_upper_command,
    unpack_robot_state,
    unpack_upper_command,
)
from boost.teleop.path_streaming.path_state_machine_bridge import (
    TerminalKeyInput,
    hand_control_from_fields,
)


def _pico_grip_active():
    bridge_path = (
        Path(__file__).resolve().parents[1]
        / "boost"
        / "teleop"
        / "path_streaming"
        / "path_state_machine_bridge.py"
    )
    tree = ast.parse(bridge_path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "pico_grip_active"
    )
    namespace = {
        "args": SimpleNamespace(pico_hand_timeout_sec=0.20),
        "latest_hand_us": 0,
        "latest_hand_meta": {},
    }
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(bridge_path), "exec"), namespace)
    return namespace["pico_grip_active"], namespace


def test_pico_trigger_grip_threshold_and_packet_timeout() -> None:
    grip_active, state = _pico_grip_active()
    state["latest_hand_us"] = 1_000_000

    state["latest_hand_meta"] = {"left_trigger": 0.6}
    assert grip_active("left", 1_000_001)
    state["latest_hand_meta"] = {"left_trigger": 0.4}
    assert not grip_active("left", 1_000_001)
    state["latest_hand_meta"] = {"left_grip": 0.6}
    assert grip_active("left", 1_000_001)
    assert not grip_active("left", 1_200_001)


def test_hand_control_fields_and_pdu1_grip_flag_round_trip() -> None:
    fields = {
        "left_trigger": np.array([0.6], dtype=np.float32),
        "right_trigger": np.array([0.4], dtype=np.float32),
        "left_grip": np.array([0.1], dtype=np.float32),
        "right_grip": np.array([0.7], dtype=np.float32),
    }
    assert hand_control_from_fields(fields) == pytest.approx({
        "left_trigger": 0.6,
        "right_trigger": 0.4,
        "left_grip": 0.1,
        "right_grip": 0.7,
    })

    packet = pack_upper_command(
        sequence=7,
        timestamp_us=123456,
        q_arm=np.zeros(14),
        dq_arm=np.zeros(14),
        tau_arm=np.zeros(14),
        left_grip=True,
        right_grip=False,
    )
    command = unpack_upper_command(packet)
    assert command.left_grip
    assert not command.right_grip
    assert len(packet) == 192 and command.arm_smoothing_tau is None


@pytest.mark.parametrize("key", ["z", "Z"])
def test_path_terminal_ready_key(monkeypatch, key):
    keyboard = TerminalKeyInput(enabled=False)
    keyboard.enabled = True
    monkeypatch.setattr("sys.stdin", SimpleNamespace(read=lambda _: key))
    monkeypatch.setattr("select.select", lambda *args: ([object()], [], []))
    assert keyboard.poll_command() == TerminalKeyInput.READY


@pytest.mark.parametrize("targets", [None, (False, False), (False, True), (True, False), (True, True)])
def test_robot_state_preserves_dex1_grip_targets(targets):
    packet = pack_robot_state(
        sequence=7, lowstate_sequence=3, timestamp_us=123456, mode_machine=0,
        base_quat_wxyz=[1., 0., 0., 0.], base_gyro=np.zeros(3), base_accel=np.zeros(3),
        torso_quat_wxyz=None, torso_gyro=None, torso_accel=None,
        q=np.zeros(29), dq=np.zeros(29), tau_est=np.zeros(29), dex1_grip_targets=targets,
    )
    assert len(packet) == 461
    assert unpack_robot_state(packet).dex1_grip_targets == targets


@pytest.mark.parametrize("tau", [0.0, 0.02])
def test_upper_command_optional_lpf_round_trip(tau):
    joints = np.arange(14, dtype=np.float32)
    packet = pack_upper_command(sequence=7, timestamp_us=123456, q_arm=joints,
                                dq_arm=joints + 1, tau_arm=joints + 2,
                                left_grip=True, arm_smoothing_tau=tau)
    command = unpack_upper_command(packet)
    assert len(packet) == 196
    assert command.arm_smoothing_tau == pytest.approx(tau)
    assert command.left_grip and not command.right_grip
    np.testing.assert_array_equal(command.q_arm, joints)
    np.testing.assert_array_equal(command.dq_arm, joints + 1)
    np.testing.assert_array_equal(command.tau_arm, joints + 2)
    with pytest.raises(ValueError, match="header"):
        unpack_upper_command(packet[:-4])
