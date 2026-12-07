"""Estimate configured AprilTag poses from Teleimager TIM2 streams."""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from boost.io.teleimager_config import load_teleimager_config


BOOST_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = BOOST_ROOT / "configs" / "perception" / "apriltag.yaml"
SUPPORTED_FAMILIES = ("tag16h5", "tag25h9", "tag36h10", "tag36h11")
sys.path.insert(0, str(BOOST_ROOT / "external" / "g1_arm_teleop"))
sys.path.insert(0, str(BOOST_ROOT / "external" / "teleimager" / "src"))
OPENCV_DICTIONARIES = {
    "tag16h5": "DICT_APRILTAG_16h5",
    "tag25h9": "DICT_APRILTAG_25h9",
    "tag36h10": "DICT_APRILTAG_36h10",
    "tag36h11": "DICT_APRILTAG_36h11",
}


def _opencv():
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required for AprilTag tracking") from error
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "cv2.aruco is unavailable; use the configured opencv-python-headless environment"
        )
    return cv2


def load_tracker_config(path: str | Path) -> dict[str, Any]:
    import yaml

    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("AprilTag config must be a mapping")
    family = config.get("family")
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"family must be one of {', '.join(SUPPORTED_FAMILIES)}")
    rate_hz = _finite_number(config.get("rate_hz"), "rate_hz")
    if rate_hz <= 0:
        raise ValueError("rate_hz must be positive")
    publish = config.get("publish")
    if not isinstance(publish, dict) or not publish.get("bind") or not publish.get("topic"):
        raise ValueError("publish must define bind and topic")

    tags = config.get("tags")
    if not isinstance(tags, dict) or not tags:
        raise ValueError("tags must contain at least one configured tag id")
    clean_tags: dict[int, dict[str, Any]] = {}
    for raw_id, values in tags.items():
        try:
            tag_id = int(raw_id)
        except (TypeError, ValueError) as error:
            raise ValueError(f"tag id must be an integer: {raw_id!r}") from error
        if not isinstance(values, dict) or not values.get("object_id"):
            raise ValueError(f"tag {tag_id} must define object_id and size_m")
        size_m = _finite_number(values.get("size_m"), f"tags.{tag_id}.size_m")
        if size_m <= 0:
            raise ValueError(f"tags.{tag_id}.size_m must be positive")
        clean_tags[tag_id] = {"object_id": str(values["object_id"]), "size_m": size_m}
    config["tags"] = clean_tags

    cameras = config.get("cameras")
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError("cameras must contain at least one camera")
    for name, camera in cameras.items():
        if not isinstance(camera, dict):
            raise ValueError(f"cameras.{name} must be a mapping")
        for field in ("width", "height"):
            value = camera.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"cameras.{name}.{field} must be a positive integer")
        missing = [key for key in ("fx", "fy", "cx", "cy") if camera.get(key) is None]
        if missing:
            raise ValueError(
                f"cameras.{name} intrinsic is incomplete: {', '.join(missing)} is null"
            )
        for key in ("fx", "fy", "cx", "cy"):
            if _finite_number(camera[key], f"cameras.{name}.{key}") <= 0 and key in ("fx", "fy"):
                raise ValueError(f"cameras.{name}.{key} must be positive")
        dist = camera.get("dist")
        if not isinstance(dist, list) or len(dist) != 5:
            raise ValueError(f"cameras.{name}.dist must contain k1, k2, p1, p2, k3")
        camera["dist"] = [_finite_number(value, f"cameras.{name}.dist") for value in dist]
        crop = camera.get("crop")
        if crop is not None:
            if (
                not isinstance(crop, list)
                or len(crop) != 4
                or any(isinstance(value, bool) or not isinstance(value, int) for value in crop)
            ):
                raise ValueError(f"cameras.{name}.crop must be null or [x0, y0, w, h]")
            x0, y0, width, height = crop
            if x0 < 0 or y0 < 0 or width <= 0 or height <= 0:
                raise ValueError(f"cameras.{name}.crop has invalid bounds")
            if x0 + width > camera["width"] or y0 + height > camera["height"]:
                raise ValueError(f"cameras.{name}.crop exceeds the configured stream size")
    return config


def _finite_number(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def rotate_intrinsics_180(camera: dict[str, Any]) -> dict[str, Any]:
    """Return sensor intrinsics expressed in a 180-degree rotated image."""
    result = dict(camera)
    result["cx"] = camera["width"] - 1 - camera["cx"]
    result["cy"] = camera["height"] - 1 - camera["cy"]
    return result


def prepare_image_and_intrinsics(
    bgr: np.ndarray, camera: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    height, width = bgr.shape[:2]
    if (width, height) != (camera["width"], camera["height"]):
        raise ValueError(
            f"TIM2 image is {width}x{height}, configured as "
            f"{camera['width']}x{camera['height']}"
        )
    fx, fy = float(camera["fx"]), float(camera["fy"])
    cx, cy = float(camera["cx"]), float(camera["cy"])
    image = bgr
    crop = camera.get("crop")
    if crop is not None:
        x0, y0, crop_width, crop_height = crop
        image = bgr[y0:y0 + crop_height, x0:x0 + crop_width]
        cx -= x0
        cy -= y0
    matrix = np.asarray(
        ((fx, 0.0, cx), (0.0, fy, cy), (0.0, 0.0, 1.0)), dtype=np.float64
    )
    return image, matrix


def matrix_to_quaternion_wxyz(matrix: np.ndarray) -> list[float]:
    """Convert a proper rotation matrix to a sign-canonical WXYZ quaternion."""
    m = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(m))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (m[2, 1] - m[1, 2]) / scale
        y = (m[0, 2] - m[2, 0]) / scale
        z = (m[1, 0] - m[0, 1]) / scale
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        scale = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / scale
        x = 0.25 * scale
        y = (m[0, 1] + m[1, 0]) / scale
        z = (m[0, 2] + m[2, 0]) / scale
    elif m[1, 1] > m[2, 2]:
        scale = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / scale
        x = (m[0, 1] + m[1, 0]) / scale
        y = 0.25 * scale
        z = (m[1, 2] + m[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / scale
        x = (m[0, 2] + m[2, 0]) / scale
        y = (m[1, 2] + m[2, 1]) / scale
        z = 0.25 * scale
    quaternion = np.asarray((w, x, y, z), dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0.0:
        quaternion *= -1.0
    return [float(value) for value in quaternion]


def create_detector(family: str):
    cv2 = _opencv()
    dictionary_name = OPENCV_DICTIONARIES[family]
    dictionary_id = getattr(cv2.aruco, dictionary_name, None)
    if dictionary_id is None:
        raise RuntimeError(f"OpenCV aruco does not provide {dictionary_name}")
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    return dictionary, cv2.aruco.ArucoDetector(
        dictionary, cv2.aruco.DetectorParameters()
    )


def detect_frame(
    bgr: np.ndarray,
    camera_name: str,
    camera_config: dict[str, Any],
    tags: dict[int, dict[str, Any]],
    family: str,
    detector: Any,
) -> list[dict[str, Any]]:
    cv2 = _opencv()
    image, camera_matrix = prepare_image_and_intrinsics(bgr, camera_config)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _rejected = detector.detectMarkers(gray)
    if ids is None:
        return []
    distortion = np.asarray(camera_config["dist"], dtype=np.float64)
    detections = []
    for marker_corners, raw_id in zip(corners, ids.reshape(-1)):
        tag_id = int(raw_id)
        tag = tags.get(tag_id)
        if tag is None:
            continue
        size = float(tag["size_m"])
        half = size / 2.0
        object_points = np.asarray(
            (
                (-half, half, 0.0),
                (half, half, 0.0),
                (half, -half, 0.0),
                (-half, -half, 0.0),
            ),
            dtype=np.float64,
        )
        image_points = np.asarray(marker_corners, dtype=np.float64).reshape(4, 2)
        solved, rotation_vector, translation = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not solved:
            continue
        projected, _ = cv2.projectPoints(
            object_points,
            rotation_vector,
            translation,
            camera_matrix,
            distortion,
        )
        reprojection_error = float(
            np.linalg.norm(projected.reshape(4, 2) - image_points, axis=1).mean()
        )
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        detections.append(
            {
                "tag_id": tag_id,
                "object_id": tag["object_id"],
                "family": family,
                "size_m": size,
                "p": [float(value) for value in translation.reshape(3)],
                "q_wxyz": matrix_to_quaternion_wxyz(rotation_matrix),
                "reproj_px": reprojection_error,
                "corners_px": [
                    [float(value) for value in corner] for corner in image_points
                ],
            }
        )
    return detections


def _publish(socket, lock: threading.Lock, topic: str, payload: dict[str, Any]) -> None:
    packet = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    with lock:
        socket.send_multipart((topic.encode("utf-8"), packet))


class AprilTagTracker:
    def __init__(self, config: dict[str, Any], *, dry_run: bool = False) -> None:
        self.config = config
        self.dry_run = dry_run
        self.stop_event = threading.Event()
        self.publish_lock = threading.Lock()
        self.publish_socket = None
        self.image_client = None
        self.threads: list[threading.Thread] = []

    def start(self) -> None:
        import zmq

        camera_names = tuple(self.config["cameras"])
        camera_config, camera_hosts, g1_config_path, head_config_path = (
            load_teleimager_config(
                BOOST_ROOT / "configs" / "teleop" / "teleimager_relay.yaml",
                camera_names,
            )
        )
        disabled = [
            name for name in camera_names
            if not isinstance(camera_config.get(name), dict)
            or not camera_config[name].get("enable_recording_zmq", False)
        ]
        if disabled:
            raise RuntimeError(
                "no TIM2 recording stream enabled for configured cameras: "
                + ", ".join(disabled)
            )

        # Fail before opening image subscriptions if this OpenCV build lacks aruco.
        detectors = {}
        for name in camera_names:
            _dictionary, detectors[name] = create_detector(self.config["family"])
        from teleop.utils.recording_image_client import RecordingImageClient

        self.image_client = RecordingImageClient(
            camera_hosts,
            camera_config,
            decode_cameras=camera_names,
            cameras=camera_names,
        )
        if not self.dry_run:
            context = zmq.Context.instance()
            self.publish_socket = context.socket(zmq.PUB)
            self.publish_socket.bind(self.config["publish"]["bind"])
        print(
            "[apriltag-tracker] TIM2 streams="
            + ", ".join(
                f"{name}={camera_hosts[name]}:{camera_config[name]['recording_zmq_port']}"
                for name in camera_names
            )
            + f"; G1 config={g1_config_path}"
            + (f"; head config={head_config_path}" if head_config_path else ""),
            flush=True,
        )
        for camera_name in camera_names:
            thread = threading.Thread(
                target=self._camera_loop,
                args=(camera_name, self.config["cameras"][camera_name], detectors[camera_name]),
                name=f"apriltag-{camera_name}",
                daemon=True,
            )
            self.threads.append(thread)
            thread.start()

    def _camera_loop(self, camera_name: str, camera: dict[str, Any], detector: Any) -> None:
        assert self.image_client is not None
        period = 1.0 / float(self.config["rate_hz"])
        last_sequence = None
        next_allowed = time.monotonic()
        report_started = time.monotonic()
        report_frames = 0
        latest_detections: list[dict[str, Any]] = []
        latest_latency_ms: float | None = None
        while not self.stop_event.is_set():
            now = time.monotonic()
            if now < next_allowed:
                self.stop_event.wait(min(0.01, next_allowed - now))
                continue
            frame = self.image_client.get_frame(camera_name)
            if frame is None or frame.sequence == last_sequence:
                if self.dry_run and now - report_started >= 1.0:
                    elapsed = max(now - report_started, 1e-9)
                    self._report(
                        camera_name,
                        report_frames / elapsed,
                        latest_detections,
                        latest_latency_ms,
                    )
                    report_started = now
                    report_frames = 0
                self.stop_event.wait(0.005)
                continue
            last_sequence = frame.sequence
            frame_started = time.monotonic()
            try:
                detections = detect_frame(
                    frame.bgr,
                    camera_name,
                    camera,
                    self.config["tags"],
                    self.config["family"],
                    detector,
                )
                detected_wall_time_us = time.time_ns() // 1_000
                payload = {
                    "schema_version": 1,
                    "camera": camera_name,
                    "frame_sequence": int(frame.sequence),
                    "capture_wall_time_us": int(frame.capture_wall_time_us),
                    "capture_monotonic_time_ns": int(frame.capture_monotonic_time_ns),
                    "detect_wall_time_us": int(detected_wall_time_us),
                    "detections": detections,
                }
                if self.publish_socket is not None:
                    _publish(
                        self.publish_socket,
                        self.publish_lock,
                        self.config["publish"]["topic"],
                        payload,
                    )
                latest_detections = detections
                latest_latency_ms = max(
                    0.0,
                    (detected_wall_time_us - int(frame.capture_wall_time_us)) / 1000.0,
                )
                report_frames += 1
            except Exception as error:
                print(
                    f"[apriltag-tracker] {camera_name} frame {frame.sequence} failed: {error}",
                    file=sys.stderr,
                    flush=True,
                )
            next_allowed = max(next_allowed + period, frame_started + period)
            now = time.monotonic()
            if self.dry_run and now - report_started >= 1.0:
                elapsed = max(now - report_started, 1e-9)
                self._report(
                    camera_name,
                    report_frames / elapsed,
                    latest_detections,
                    latest_latency_ms,
                )
                report_started = now
                report_frames = 0

    @staticmethod
    def _report(
        camera_name: str,
        fps: float,
        detections: list[dict[str, Any]],
        latency_ms: float | None,
    ) -> None:
        details = "; ".join(
            f"tag_id={item['tag_id']} |p|={np.linalg.norm(item['p']):.4f}m "
            f"reproj_px={item['reproj_px']:.3f}"
            for item in detections
        ) or "tag_id=none"
        latency = "n/a" if latency_ms is None else f"{latency_ms:.1f}"
        print(
            f"[apriltag-dry-run] camera={camera_name} fps={fps:.1f} "
            f"detections={len(detections)} {details} latency_ms={latency}",
            flush=True,
        )

    def close(self) -> None:
        self.stop_event.set()
        if self.image_client is not None:
            self.image_client.close()
        for thread in self.threads:
            thread.join(timeout=1.0)
        if self.publish_socket is not None:
            self.publish_socket.close(linger=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_tracker_config(args.config)
        tracker = AprilTagTracker(config, dry_run=args.dry_run)
        tracker.start()
    except Exception as error:
        raise SystemExit(f"AprilTag tracker configuration/startup failed: {error}") from error

    def stop(_signum, _frame):
        tracker.stop_event.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while not tracker.stop_event.wait(0.2):
            if any(not thread.is_alive() for thread in tracker.threads):
                tracker.stop_event.set()
    finally:
        tracker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
