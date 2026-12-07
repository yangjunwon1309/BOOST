#!/usr/bin/env python3
"""Publish Pico controller wrist targets and grip input for PATH."""

from __future__ import annotations

import argparse
import subprocess
import threading
import time
from enum import Enum

import numpy as np
import zmq

try:
    import xrobotoolkit_sdk as xrt
except ImportError:
    xrt = None

from boost.io.path_transport.zmq_wire import pack_pose_message
from boost.teleop.path_streaming.xr_source_v15 import (
    _pose7_to_se3,
    xr_waist_targets_se3,
)


class StreamMode(Enum):
    TRACKING = 7


def get_controller_inputs() -> tuple[float, float, float, float]:
    """Fetch the Pico controller trigger and grip values."""
    return (
        float(xrt.get_left_trigger()),
        float(xrt.get_right_trigger()),
        float(xrt.get_left_grip()),
        float(xrt.get_right_grip()),
    )


class PicoReader:
    """Track new Pico body-data frames using the device timestamp."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._fps_ema = 0.0
        self._last_stamp_ns: int | None = None
        self._latest: dict[str, float | int] | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    def get_latest(self) -> dict[str, float | int] | None:
        with self._lock:
            return None if self._latest is None else dict(self._latest)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if not xrt.is_body_data_available():
                    time.sleep(0.001)
                    continue
                stamp_ns = int(xrt.get_time_stamp_ns())
                previous_stamp_ns = self._last_stamp_ns
                if previous_stamp_ns is not None and stamp_ns == previous_stamp_ns:
                    time.sleep(0.000001)
                    continue
                device_dt = (
                    0.0
                    if previous_stamp_ns is None
                    else (stamp_ns - previous_stamp_ns) * 1.0e-9
                )
                if device_dt > 0.0:
                    instant_fps = 1.0 / device_dt
                    self._fps_ema = (
                        instant_fps
                        if self._fps_ema == 0.0
                        else 0.9 * self._fps_ema + 0.1 * instant_fps
                    )
                self._last_stamp_ns = stamp_ns
                sample = {
                    "timestamp_monotonic": time.monotonic(),
                    "timestamp_ns": stamp_ns,
                    "dt": device_dt,
                    "fps": self._fps_ema,
                }
                with self._lock:
                    self._latest = sample
            except Exception as error:
                print(f"[PicoReader] read error: {error}", flush=True)


class PicoVrPoseDebugPublisher:
    """Publish Pico wrist targets and trigger/grip fields on PATH's ZMQ topic."""

    def __init__(
        self,
        *,
        reader: PicoReader,
        port: int = 5566,
        publish_hz: float = 90.0,
    ) -> None:
        self.reader = reader
        self.port = int(port)
        self.publish_hz = min(90.0, max(50.0, float(publish_hz)))
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="pico-vr-pose-publisher",
            daemon=True,
        )
        self._targets_valid = False
        self._controller_inputs = (0.0, 0.0, 0.0, 0.0)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        context = zmq.Context()
        socket = context.socket(zmq.PUB)
        socket.setsockopt(zmq.SNDHWM, 2)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(f"tcp://*:{self.port}")
        period = 1.0 / self.publish_hz
        deadline = time.monotonic()
        next_report = deadline
        last_timestamp_ns = -1
        print(f"[PicoXR] publishing tcp://*:{self.port}/vr_pose_debug", flush=True)
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                sample = self.reader.get_latest()
                timestamp_ns = int(sample.get("timestamp_ns", 0)) if sample else 0
                if (
                    sample is not None
                    and timestamp_ns > 0
                    and timestamp_ns != last_timestamp_ns
                ):
                    try:
                        left_xr, left_ok = _pose7_to_se3(xrt.get_left_controller_pose())
                        right_xr, right_ok = _pose7_to_se3(xrt.get_right_controller_pose())
                        head_xr, head_ok = _pose7_to_se3(xrt.get_headset_pose())
                        left, right, targets_valid = xr_waist_targets_se3(
                            left_xr,
                            right_xr,
                            head_xr,
                            left_ok=left_ok,
                            right_ok=right_ok,
                            head_ok=head_ok,
                        )
                        self._controller_inputs = get_controller_inputs()
                        self._targets_valid = bool(targets_valid)
                        left_target = (
                            left.reshape(-1).astype(np.float32)
                            if targets_valid
                            else np.full(16, np.nan, dtype=np.float32)
                        )
                        right_target = (
                            right.reshape(-1).astype(np.float32)
                            if targets_valid
                            else np.full(16, np.nan, dtype=np.float32)
                        )
                        left_trigger, right_trigger, left_grip, right_grip = (
                            self._controller_inputs
                        )
                        socket.send(
                            pack_pose_message(
                                {
                                    "wrist_left_waist": left_target,
                                    "wrist_right_waist": right_target,
                                    "targets_valid": np.array(
                                        [targets_valid], dtype=bool
                                    ),
                                    "frame_index": np.array(
                                        [timestamp_ns], dtype=np.int64
                                    ),
                                    "timestamp_monotonic": np.array(
                                        [sample["timestamp_monotonic"]],
                                        dtype=np.float64,
                                    ),
                                    "pico_dt": np.array([sample["dt"]], dtype=np.float32),
                                    "pico_fps": np.array(
                                        [sample["fps"]], dtype=np.float32
                                    ),
                                    "ee_frame_offset_m": np.array(
                                        [0.05], dtype=np.float32
                                    ),
                                    "stream_mode": np.array(
                                        [StreamMode.TRACKING.value], dtype=np.int32
                                    ),
                                    "session_id": np.array([1], dtype=np.int32),
                                    "arm_reference_mode": np.array([0], dtype=np.int32),
                                    "left_trigger": np.array(
                                        [left_trigger], dtype=np.float32
                                    ),
                                    "right_trigger": np.array(
                                        [right_trigger], dtype=np.float32
                                    ),
                                    "left_grip": np.array(
                                        [left_grip], dtype=np.float32
                                    ),
                                    "right_grip": np.array(
                                        [right_grip], dtype=np.float32
                                    ),
                                },
                                topic="vr_pose_debug",
                            )
                        )
                        last_timestamp_ns = timestamp_ns
                    except Exception as error:
                        print(f"[PicoXR] skipped frame: {error}", flush=True)

                if now >= next_report:
                    left_trigger, right_trigger, left_grip, right_grip = (
                        self._controller_inputs
                    )
                    fps = 0.0 if sample is None else float(sample["fps"])
                    print(
                        f"[PicoXR] fps={fps:.1f} "
                        f"targets_valid={int(self._targets_valid)} "
                        f"trigger L/R={left_trigger:.2f}/{right_trigger:.2f} "
                        f"grip L/R={left_grip:.2f}/{right_grip:.2f}",
                        flush=True,
                    )
                    next_report = now + 2.0

                deadline += period
                delay = deadline - time.monotonic()
                if delay > 0.0:
                    self._stop.wait(delay)
                elif delay < -period:
                    deadline = time.monotonic()
        finally:
            socket.close()
            context.term()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vr-pose-debug-port", type=int, default=5566)
    parser.add_argument("--vr-pose-debug-hz", type=float, default=90.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if xrt is None:
        raise ImportError(
            "XRoboToolkit SDK not available. Check PATH_XROBO_ROOT/build and its "
            "Python module path before running the Pico manager."
        )
    subprocess.Popen(["bash", "/opt/apps/roboticsservice/runService.sh"])
    xrt.init()
    print("[PicoXR] waiting for body tracking data...", flush=True)
    while not xrt.is_body_data_available():
        print("[PicoXR] waiting for body data...", flush=True)
        time.sleep(1.0)

    reader = PicoReader()
    reader.start()
    publisher = PicoVrPoseDebugPublisher(
        reader=reader,
        port=args.vr_pose_debug_port,
        publish_hz=args.vr_pose_debug_hz,
    )
    publisher.start()
    print(
        "[PicoXR] terminal r/s/q controls PATH tracking and recording; "
        "trigger or grip >= 0.5 closes Dex1",
        flush=True,
    )
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        return 0
    finally:
        publisher.stop()
        reader.stop()


if __name__ == "__main__":
    raise SystemExit(main())
