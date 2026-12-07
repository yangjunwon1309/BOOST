#!/usr/bin/env python3
"""Calibrate a configured camera from its live TIM2 stream and update AprilTag YAML.

The UVC cameras used on G1 do not expose a calibrated camera matrix. This CLI
estimates intrinsics from known-size AprilTags in multiple views. Hold a flat,
accurately printed tag in front of the camera, vary its position, distance and
tilt, and press Enter to capture each view.
"""

from __future__ import annotations

import argparse
import re
import shutil
import struct
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
import zmq

from boost.perception.apriltag.tracker import create_detector


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/perception/apriltag.yaml"
DEFAULT_PORTS = {
    "left_wrist_camera": 55559,
    "right_wrist_camera": 55560,
    "head_camera": 55558,
}
DEFAULT_HOSTS = {
    "left_wrist_camera": "192.168.123.164",
    "right_wrist_camera": "192.168.123.164",
    "head_camera": "127.0.0.1",
}
TIM2_HEADER = struct.Struct("<4sHHQQQIII")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=tuple(DEFAULT_PORTS), required=True)
    parser.add_argument("--host", help="Stream host; defaults to G1 for wrists and localhost for head")
    parser.add_argument("--port", type=int, help="TIM2 port; defaults to the selected camera stream")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="AprilTag YAML to update")
    parser.add_argument("--min-views", type=int, default=15, help="Minimum accepted tag observations")
    parser.add_argument("--timeout", type=float, default=5.0, help="Seconds to wait for each frame")
    parser.add_argument("--apply", action="store_true", help="Write the result to the YAML after calibration")
    return parser.parse_args()


def decode_tim2(packet: bytes) -> tuple[int, int, bytes]:
    if len(packet) < TIM2_HEADER.size:
        raise ValueError("TIM2 packet is shorter than its header")
    magic, version, _flags, _sequence, _wall_us, _mono_ns, width, height, jpeg_size = (
        TIM2_HEADER.unpack_from(packet)
    )
    if magic != b"TIM2" or version != 1:
        raise ValueError("Unsupported TIM2 frame")
    jpeg = packet[TIM2_HEADER.size:]
    if len(jpeg) != jpeg_size:
        raise ValueError("TIM2 JPEG length does not match its header")
    return width, height, jpeg


def receive_frame(socket: zmq.Socket, timeout: float) -> tuple[int, int, np.ndarray]:
    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)
    events = dict(poller.poll(max(1, int(timeout * 1000))))
    if socket not in events:
        raise TimeoutError("No TIM2 frame arrived; check the camera server, host, and port")
    width, height, jpeg = decode_tim2(socket.recv())
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Could not decode the G1 JPEG frame")
    if image.shape[:2] != (height, width):
        raise ValueError(f"TIM2 says {width}x{height}, decoded image is {image.shape[1]}x{image.shape[0]}")
    return width, height, image


def marker_object_points(size_m: float) -> np.ndarray:
    half = float(size_m) / 2.0
    return np.asarray(
        ((-half, half, 0.0), (half, half, 0.0), (half, -half, 0.0), (-half, -half, 0.0)),
        dtype=np.float32,
    )


def patch_camera_block(text: str, camera_name: str, values: dict[str, Any]) -> str:
    lines = text.splitlines(keepends=True)
    cameras_index = next(
        (i for i, line in enumerate(lines) if re.fullmatch(r"cameras:\s*(?:\r?\n)?", line)),
        None,
    )
    if cameras_index is None:
        raise ValueError("AprilTag YAML has no top-level cameras section")

    start = next(
        (i for i in range(cameras_index + 1, len(lines)) if lines[i].rstrip("\r\n") == f"  {camera_name}:"),
        None,
    )
    if start is None:
        raise ValueError(f"AprilTag YAML has no cameras.{camera_name} section")
    end = next(
        (
            i for i in range(start + 1, len(lines))
            if re.fullmatch(r"  [A-Za-z0-9_]+:\s*(?:\r?\n)?", lines[i])
            or not lines[i].startswith((" ", "\t")) and lines[i].strip()
        ),
        len(lines),
    )

    replacements = {
        "fx": f"    fx: {values['fx']:.10g}\n",
        "fy": f"    fy: {values['fy']:.10g}\n",
        "cx": f"    cx: {values['cx']:.10g}\n",
        "cy": f"    cy: {values['cy']:.10g}\n",
        "dist": "    dist: [" + ", ".join(f"{v:.10g}" for v in values["dist"]) + "]\n",
    }
    seen: set[str] = set()
    for i in range(start + 1, end):
        match = re.match(r"^    (fx|fy|cx|cy|dist):", lines[i])
        if match and match.group(1) in replacements:
            key = match.group(1)
            lines[i] = replacements[key]
            seen.add(key)
    missing = set(replacements) - seen
    if missing:
        raise ValueError(f"cameras.{camera_name} is missing YAML fields: {', '.join(sorted(missing))}")
    return "".join(lines)


def write_result(config_path: Path, camera_name: str, values: dict[str, Any]) -> Path:
    original = config_path.read_text(encoding="utf-8")
    updated = patch_camera_block(original, camera_name, values)
    backup = config_path.with_name(
        f"{config_path.name}.{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.bak"
    )
    shutil.copy2(config_path, backup)
    config_path.write_text(updated, encoding="utf-8")
    return backup


def calibrate(args: argparse.Namespace) -> dict[str, Any]:
    if args.min_views < 5:
        raise ValueError("--min-views must be at least 5")
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    camera = raw.get("cameras", {}).get(args.camera)
    if not isinstance(camera, dict):
        raise ValueError(f"{config_path} has no cameras.{args.camera} entry")
    tags = {int(tag_id): float(item["size_m"]) for tag_id, item in raw["tags"].items()}
    family = raw.get("family", "tag36h11")
    dictionary, detector = create_detector(family)
    del dictionary  # detector retains the OpenCV dictionary

    host = args.host or DEFAULT_HOSTS[args.camera]
    port = args.port or DEFAULT_PORTS[args.camera]
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.setsockopt(zmq.RCVHWM, 1)
    socket.setsockopt(zmq.CONFLATE, 1)
    socket.connect(f"tcp://{host}:{port}")

    object_views: list[np.ndarray] = []
    image_views: list[np.ndarray] = []
    frame_size: tuple[int, int] | None = None
    try:
        width, height, image = receive_frame(socket, args.timeout)
        expected = (int(camera["width"]), int(camera["height"]))
        if (width, height) != expected:
            raise ValueError(
                f"Camera stream is {width}x{height}, but {args.camera} in YAML is "
                f"{expected[0]}x{expected[1]}"
            )
        crop = camera.get("crop")
        if crop is None:
            x0, y0, fit_width, fit_height = 0, 0, width, height
        else:
            x0, y0, fit_width, fit_height = (int(value) for value in crop)
        frame_size = (fit_width, fit_height)
        print(f"Connected to {args.camera}: tcp://{host}:{port}, stream={width}x{height}")
        if crop is not None:
            print(f"Calibrating configured crop x={x0}:{x0 + fit_width}, y={y0}:{y0 + fit_height}")
        print("Use a flat printed AprilTag with its configured physical size.")
        print("Move it to varied positions, distances, and tilts; Enter captures, q calibrates.")

        while True:
            command = input(f"Accepted tag views {len(image_views)}/{args.min_views} > ").strip().lower()
            if command == "q":
                if len(image_views) < args.min_views:
                    print(f"Need at least {args.min_views} marker views; continue capturing.")
                    continue
                break
            width, height, image = receive_frame(socket, args.timeout)
            if (width, height) != expected:
                raise ValueError(f"Camera stream changed size to {width}x{height}; expected {expected}")
            calibration_image = image[y0:y0 + fit_height, x0:x0 + fit_width]
            corners, ids, _rejected = detector.detectMarkers(calibration_image)
            if ids is None:
                print("No configured AprilTag detected; move a configured tag into view and retry.")
                continue
            accepted = 0
            for marker_corners, marker_id_raw in zip(corners, ids.reshape(-1)):
                marker_id = int(marker_id_raw)
                size_m = tags.get(marker_id)
                if size_m is None:
                    continue
                image_points = np.asarray(marker_corners, dtype=np.float32).reshape(4, 1, 2)
                object_views.append(marker_object_points(size_m))
                image_views.append(image_points)
                accepted += 1
            if accepted:
                print(f"Captured {accepted} configured marker(s); total views={len(image_views)}")
            else:
                print(f"Detected tag IDs {ids.reshape(-1).tolist()}, none are listed in {config_path}")
    finally:
        socket.close(0)
        context.term()

    assert frame_size is not None
    rms, matrix, distortion, _rvecs, _tvecs = cv2.calibrateCamera(
        object_views,
        image_views,
        frame_size,
        None,
        None,
    )
    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if dist.size < 5:
        dist = np.pad(dist, (0, 5 - dist.size))
    values = {
        "fx": float(matrix[0, 0]),
        "fy": float(matrix[1, 1]),
        # The tracker crops the stream after calibration. Store the principal
        # point in source-stream coordinates so it can subtract crop x0/y0.
        "cx": float(matrix[0, 2] + x0),
        "cy": float(matrix[1, 2] + y0),
        "dist": [float(value) for value in dist[:5]],
    }
    print(f"RMS reprojection error: {rms:.3f} px")
    for key in ("fx", "fy", "cx", "cy"):
        print(f"{key}: {values[key]:.8f}")
    print("dist: [" + ", ".join(f"{v:.8g}" for v in values["dist"]) + "]")
    if rms > 1.5:
        print("Warning: RMS is high; collect more views with varied angles and distances.", file=sys.stderr)
    if args.apply:
        backup = write_result(config_path, args.camera, values)
        print(f"Updated {config_path}; backup: {backup}")
    else:
        print("Not written. Re-run with --apply to update the YAML.")
    return values


def main() -> int:
    args = parse_args()
    try:
        calibrate(args)
    except (OSError, ValueError, RuntimeError, TimeoutError, zmq.ZMQError, cv2.error) as error:
        print(f"intrinsic calibration failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
