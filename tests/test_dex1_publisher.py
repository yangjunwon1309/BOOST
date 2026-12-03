from __future__ import annotations

import pytest

from boost.control.dex1.publisher import (
    Dex1CommandOutput,
    Dex1SideController,
    map_pinch_distance_cm,
)


def _config():
    return {
        "input": {
            "thumb_tip_index": 4,
            "index_tip_index": 9,
            "stale_timeout_sec": 0.20,
        },
        "mapping": {
            "pinch_cm_min": 5.0,
            "pinch_cm_max": 7.0,
            "q_closed": 0.0,
            "q_open": 5.4,
            "filter_weights": [0.5, 0.3, 0.2],
            "max_step_from_state": 0.18,
        },
        "state": {"max_age_sec": 0.25},
    }


def _hand(distance_cm: float):
    points = [[0.0, 0.0, 0.0] for _ in range(25)]
    points[9] = [distance_cm / 100.0, 0.0, 0.0]
    return points


def test_pinch_distance_maps_to_closed_midpoint_and_open() -> None:
    mapping = _config()["mapping"]
    assert map_pinch_distance_cm(5.0, mapping) == 0.0
    assert map_pinch_distance_cm(4.0, mapping) == 0.0
    assert map_pinch_distance_cm(6.0, mapping) == pytest.approx(2.7)
    assert map_pinch_distance_cm(7.0, mapping) == pytest.approx(5.4)
    assert map_pinch_distance_cm(8.0, mapping) == pytest.approx(5.4)


def test_weighted_filter_uses_latest_first_weights() -> None:
    controller = Dex1SideController(_config())
    controller.update_hand(_hand(6.0), 1.0)
    assert controller.q_filt == pytest.approx(2.7)
    controller.update_hand(_hand(7.0), 1.01)
    assert controller.q_filt == pytest.approx(4.05)


def test_command_is_clipped_to_measured_state_step() -> None:
    controller = Dex1SideController(_config())
    controller.update_state(2.0, 0.0, 0.0, 1.0)
    controller.update_hand(_hand(7.0), 1.0)
    assert controller.tick(1.0) == pytest.approx(2.18)


def test_stale_hand_frame_holds_last_command() -> None:
    controller = Dex1SideController(_config())
    controller.update_state(0.5, 0.0, 0.0, 1.0)
    controller.update_hand(_hand(7.0), 1.0)
    command = controller.tick(1.0)
    assert command == pytest.approx(0.68)
    assert controller.tick(1.21) == command


def test_publisher_waits_for_fresh_state_and_holds_measurement_before_hand() -> None:
    controller = Dex1SideController(_config())
    controller.update_state(0.8, 0.0, 0.0, 1.0)
    assert controller.tick(1.251) is None
    controller.update_state(0.9, 0.0, 0.0, 1.3)
    assert controller.tick(1.3) == pytest.approx(0.9)


def test_first_hand_frame_moves_from_measured_position() -> None:
    controller = Dex1SideController(_config())
    controller.update_state(0.8, 0.0, 0.0, 2.0)
    assert controller.tick(2.0) == pytest.approx(0.8)
    controller.update_hand(_hand(5.0), 2.0)
    assert controller.tick(2.0) == pytest.approx(0.62)


def test_dds_output_accepts_an_injected_fake_publisher() -> None:
    class FakeMotor:
        pass

    class FakeMotorCmds:
        def __init__(self, cmds):
            self.cmds = cmds

    class FakePublisher:
        def __init__(self):
            self.messages = []

        def Write(self, message):
            self.messages.append(message)

    publisher = FakePublisher()
    output = Dex1CommandOutput(
        {"left": publisher},
        motor_cmds_type=FakeMotorCmds,
        motor_cmd_type=FakeMotor,
        command_config={"mode": 1, "kp": 5.0, "kd": 0.05},
    )
    output.publish("left", 1.25)

    assert len(publisher.messages) == 1
    assert len(publisher.messages[0].cmds) == 1
    command = publisher.messages[0].cmds[0]
    assert (command.mode, command.q, command.dq, command.tau, command.kp, command.kd) == (
        1, 1.25, 0.0, 0.0, 5.0, 0.05
    )
