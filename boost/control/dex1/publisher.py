"""Map Televuer pinch distance to single-axis Dex1-1 gripper commands."""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import yaml
import zmq

from boost.io.path_transport.televuer_hand_frame import decode_televuer_frame


ROOT = Path(__file__).resolve().parents[3]
SIDES = ("left", "right")


def map_pinch_distance_cm(distance_cm: float, mapping: dict[str, Any]) -> float:
    """Linearly map thumb/index pinch distance to the configured gripper range."""
    distance = float(distance_cm)
    pinch_min = float(mapping["pinch_cm_min"])
    pinch_max = float(mapping["pinch_cm_max"])
    q_closed = float(mapping["q_closed"])
    q_open = float(mapping["q_open"])
    if not all(math.isfinite(value) for value in (distance, pinch_min, pinch_max, q_closed, q_open)):
        raise ValueError("pinch mapping values must be finite")
    if pinch_max <= pinch_min:
        raise ValueError("pinch_cm_max must be greater than pinch_cm_min")
    fraction = float(np.clip((distance - pinch_min) / (pinch_max - pinch_min), 0.0, 1.0))
    return q_closed + fraction * (q_open - q_closed)


class Dex1SideController:
    """Keep one side's latest target, measured state, and held command."""

    def __init__(self, config: dict[str, Any]) -> None:
        input_config = config["input"]
        mapping = config["mapping"]
        state_config = config["state"]
        self.thumb_tip_index = int(input_config["thumb_tip_index"])
        self.index_tip_index = int(input_config["index_tip_index"])
        self.mapping = dict(mapping)
        self.filter_weights = tuple(float(value) for value in mapping["filter_weights"])
        if len(self.filter_weights) != 3 or not all(
            math.isfinite(value) and value >= 0.0 for value in self.filter_weights
        ) or sum(self.filter_weights) <= 0.0:
            raise ValueError("filter_weights must contain three finite nonnegative values")
        self.max_step = float(mapping["max_step_from_state"])
        self.max_state_age = float(state_config["max_age_sec"])
        self.stale_timeout_sec = float(input_config["stale_timeout_sec"])
        self._raw_history: deque[float] = deque(maxlen=len(self.filter_weights))
        self.q_meas: float | None = None
        self.dq_meas: float | None = None
        self.tau_est: float | None = None
        self.state_received_monotonic: float | None = None
        self.ever_had_fresh_state = False
        self.d_cm: float | None = None
        self.q_raw: float | None = None
        self.q_filt: float | None = None
        self.last_hand_timestamp: float | None = None
        self.q_cmd: float | None = None
        self._lock = threading.Lock()

    def update_state(self, q: float, dq: float, tau_est: float, received_monotonic: float) -> None:
        values = tuple(float(value) for value in (q, dq, tau_est, received_monotonic))
        if not all(math.isfinite(value) for value in values):
            return
        with self._lock:
            self.q_meas, self.dq_meas, self.tau_est, self.state_received_monotonic = values

    def update_hand(self, points: np.ndarray, timestamp_monotonic: float) -> None:
        points = np.asarray(points, dtype=np.float64)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or max(self.thumb_tip_index, self.index_tip_index) >= points.shape[0]
            or not np.isfinite(points).all()
        ):
            raise ValueError("hand landmarks are invalid for the configured pinch indices")
        timestamp = float(timestamp_monotonic)
        if not math.isfinite(timestamp):
            raise ValueError("hand timestamp must be finite")
        distance_m = float(np.linalg.norm(points[self.thumb_tip_index] - points[self.index_tip_index]))
        distance_cm = 100.0 * distance_m
        q_raw = map_pinch_distance_cm(distance_cm, self.mapping)
        with self._lock:
            self.d_cm = distance_cm
            self.q_raw = q_raw
            self.last_hand_timestamp = timestamp
            self._raw_history.appendleft(q_raw)
            history = list(self._raw_history)
            while len(history) < len(self.filter_weights):
                history.append(history[-1])
            self.q_filt = sum(weight * value for weight, value in zip(self.filter_weights, history))

    def state_is_fresh(self, now: float) -> bool:
        return bool(
            self.state_received_monotonic is not None
            and 0.0 <= now - self.state_received_monotonic <= self.max_state_age
        )

    def tick(self, now: float) -> float | None:
        now = float(now)
        with self._lock:
            state_fresh = (
                self.state_received_monotonic is not None
                and 0.0 <= now - self.state_received_monotonic <= self.max_state_age
            )
            if state_fresh:
                self.ever_had_fresh_state = True
            if not self.ever_had_fresh_state or self.q_meas is None:
                return None

            if self.q_filt is None:
                if state_fresh:
                    self.q_cmd = self.q_meas
                elif self.q_cmd is None:
                    self.q_cmd = self.q_meas
            elif (
                self.q_filt is not None
                and self.last_hand_timestamp is not None
                and 0.0 <= now - self.last_hand_timestamp <= self.stale_timeout_sec
            ):
                anchor = self.q_meas
                self.q_cmd = float(
                    np.clip(self.q_filt, anchor - self.max_step, anchor + self.max_step)
                )
            return self.q_cmd

    def debug_values(self) -> tuple[float | None, float | None, float | None, float | None]:
        with self._lock:
            return self.d_cm, self.q_raw, self.q_cmd, self.q_meas


class Dex1CommandOutput:
    """Write one-motor MotorCmds messages through injected DDS publishers."""

    def __init__(
        self,
        publishers: dict[str, Any],
        *,
        motor_cmds_type: Any,
        motor_cmd_type: Any,
        command_config: dict[str, Any],
    ) -> None:
        self.publishers = publishers
        self.motor_cmds_type = motor_cmds_type
        self.motor_cmd_type = motor_cmd_type
        self.command_config = command_config

    def publish(self, side: str, q_cmd: float) -> None:
        motor = self.motor_cmd_type()
        motor.mode = int(self.command_config["mode"])
        motor.q = float(q_cmd)
        motor.dq = 0.0
        motor.tau = 0.0
        motor.kp = float(self.command_config["kp"])
        motor.kd = float(self.command_config["kd"])
        self.publishers[side].Write(self.motor_cmds_type([motor]))


class Dex1DDS:
    """Read each Dex1 state and optionally publish command messages."""

    def __init__(
        self,
        interface: str,
        topics: dict[str, dict[str, str]],
        controllers: dict[str, Dex1SideController],
        *,
        publish: bool,
        command_config: dict[str, Any],
    ) -> None:
        if not interface:
            raise RuntimeError("DEX1_DDS_INTERFACE is empty")
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_

        ChannelFactoryInitialize(0, interface)
        self.subscribers = []
        self.command_output = None
        publishers = {}
        if publish:
            for side in SIDES:
                publisher = ChannelPublisher(topics[side]["cmd"], MotorCmds_)
                publisher.Init()
                publishers[side] = publisher
            self.command_output = Dex1CommandOutput(
                publishers,
                motor_cmds_type=MotorCmds_,
                motor_cmd_type=unitree_go_msg_dds__MotorCmd_,
                command_config=command_config,
            )

        for side in SIDES:
            subscriber = ChannelSubscriber(topics[side]["state"], MotorStates_)
            subscriber.Init(self._state_callback(controllers[side]), 1)
            self.subscribers.append(subscriber)

    @staticmethod
    def _state_callback(controller: Dex1SideController):
        def receive(message: Any) -> None:
            try:
                states = message.states
                if len(states) < 1:
                    return
                motor = states[0]
                controller.update_state(
                    float(motor.q),
                    float(motor.dq),
                    float(motor.tau_est),
                    time.monotonic(),
                )
            except (AttributeError, TypeError, ValueError):
                return

        return receive

    def publish(self, side: str, q_cmd: float) -> None:
        if self.command_output is not None:
            self.command_output.publish(side, q_cmd)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Publish Dex1 DDS commands.")
    parser.add_argument("--side", choices=("left", "right", "both"), default="both")
    return parser.parse_args(argv)


def _format_debug(side: str, values: tuple[float | None, float | None, float | None, float | None]) -> str:
    labels = ("d_cm", "q_raw", "q_cmd", "q_meas")
    parts = [side]
    for label, value in zip(labels, values):
        parts.append(f"{label}={'--' if value is None else f'{value:.3f}'}")
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = ROOT / "configs" / "hands" / "dex1_1.yaml"
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    input_config = config["input"]
    controllers = {side: Dex1SideController(config) for side in SIDES}
    selected_sides = SIDES if args.side == "both" else (args.side,)
    interface = os.environ.get("DEX1_DDS_INTERFACE", "")
    dds = Dex1DDS(
        interface,
        config["topics"],
        controllers,
        publish=bool(args.publish),
        command_config=config["command"],
    )

    endpoint = (
        os.environ.get("HAND_INPUT_ENDPOINT")
        or os.environ.get("PATH_XR_HAND_ENDPOINT")
        or "tcp://127.0.0.1:5566"
    )
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.setsockopt(zmq.LINGER, 0)
    subscriber.setsockopt(zmq.CONFLATE, 1)
    subscriber.setsockopt(zmq.RCVHWM, 1)
    topic = str(input_config["topic"])
    subscriber.setsockopt(zmq.SUBSCRIBE, topic.encode("utf-8"))
    subscriber.connect(endpoint)
    poller = zmq.Poller()
    poller.register(subscriber, zmq.POLLIN)

    stop = False

    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    old_sigint = signal.signal(signal.SIGINT, request_stop)
    old_sigterm = signal.signal(signal.SIGTERM, request_stop)
    update_period = 1.0 / float(config["command"]["rate_hz"])
    next_tick = time.monotonic()
    next_dry_run_log = next_tick
    next_state_warning = {side: next_tick for side in selected_sides}
    last_sequence: int | None = None
    last_timestamp: float | None = None
    last_input_error = ""
    print(
        f"[dex1] DDS interface={interface} publish={bool(args.publish)} "
        f"side={args.side}; ZMQ input={endpoint}/{topic}",
        flush=True,
    )
    try:
        while not stop:
            now = time.monotonic()
            timeout_ms = max(0, int(max(0.0, next_tick - now) * 1000.0))
            events = dict(poller.poll(timeout=timeout_ms))
            if subscriber in events:
                raw = subscriber.recv()
                try:
                    frame = decode_televuer_frame(
                        raw,
                        topic=topic,
                        expected_schema_version=int(input_config["schema_version"]),
                        expected_coordinate_frame=int(input_config["coordinate_frame"]),
                        expected_joint_count=int(input_config["joint_count"]),
                        stale_timeout_sec=float(input_config["stale_timeout_sec"]),
                        future_tolerance_sec=float(input_config["future_tolerance_sec"]),
                    )
                    if frame.sequence != last_sequence and (
                        last_timestamp is None or frame.timestamp_monotonic > last_timestamp
                    ):
                        last_input_error = ""
                        last_sequence = frame.sequence
                        last_timestamp = frame.timestamp_monotonic
                        for side in selected_sides:
                            points = frame.hands[side]
                            if points is not None:
                                controllers[side].update_hand(points, frame.timestamp_monotonic)
                except (KeyError, TypeError, ValueError) as error:
                    message = str(error)
                    if message != last_input_error:
                        print(f"[dex1] hand frame rejected: {message}", flush=True)
                        last_input_error = message

            now = time.monotonic()
            if now < next_tick:
                continue
            next_tick = now + update_period
            for side in selected_sides:
                controller = controllers[side]
                q_cmd = controller.tick(now)
                if q_cmd is None:
                    if now >= next_state_warning[side]:
                        print(
                            f"[dex1] {side} waiting for fresh {config['topics'][side]['state']} state",
                            file=sys.stderr,
                            flush=True,
                        )
                        next_state_warning[side] = now + 1.0
                    continue
                if args.publish:
                    dds.publish(side, q_cmd)
            if not args.publish and now >= next_dry_run_log:
                for side in selected_sides:
                    print(_format_debug(side, controllers[side].debug_values()), flush=True)
                next_dry_run_log = now + 1.0
    finally:
        for side in selected_sides:
            controller = controllers[side]
            if args.publish and controller.q_cmd is not None:
                dds.publish(side, controller.q_cmd)
        subscriber.close(0)
        context.term()
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
