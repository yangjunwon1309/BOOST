from __future__ import annotations

import math

import numpy as np
import pytest

from boost.perception.apriltag.tracker import (
    create_detector,
    detect_frame,
    load_tracker_config,
    matrix_to_quaternion_wxyz,
    prepare_image_and_intrinsics,
    rotate_intrinsics_180,
)


@pytest.fixture
def cv2_module():
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "aruco"):
        pytest.fail("cv2.aruco is required by the configured AprilTag tracker")
    return cv2


def _camera_config() -> dict:
    return {
        "width": 640,
        "height": 480,
        "fx": 500.0,
        "fy": 500.0,
        "cx": 320.0,
        "cy": 240.0,
        "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
        "crop": None,
    }


def _synthetic_marker(cv2, marker_id: int, tilt_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    camera = _camera_config()
    camera_matrix = np.asarray(
        ((camera["fx"], 0.0, camera["cx"]),
         (0.0, camera["fy"], camera["cy"]),
         (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    square_size = 0.04
    half = square_size / 2.0
    object_points = np.asarray(
        ((-half, half, 0.0), (half, half, 0.0),
         (half, -half, 0.0), (-half, -half, 0.0)),
        dtype=np.float64,
    )
    tilt = math.radians(tilt_deg)
    rotation_x = np.asarray(
        ((1.0, 0.0, 0.0),
         (0.0, math.cos(math.pi), -math.sin(math.pi)),
         (0.0, math.sin(math.pi), math.cos(math.pi))),
        dtype=np.float64,
    )
    rotation_y = np.asarray(
        ((math.cos(tilt), 0.0, math.sin(tilt)),
         (0.0, 1.0, 0.0),
         (-math.sin(tilt), 0.0, math.cos(tilt))),
        dtype=np.float64,
    )
    rotation = rotation_x @ rotation_y
    rotation_vector, _ = cv2.Rodrigues(rotation)
    translation = np.asarray((0.015, -0.008, 0.3), dtype=np.float64).reshape(3, 1)
    image_points, _ = cv2.projectPoints(
        object_points,
        rotation_vector,
        translation,
        camera_matrix,
        np.zeros(5, dtype=np.float64),
    )
    source_size = 240
    source_corners = np.asarray(
        ((0.0, 0.0), (source_size - 1.0, 0.0),
         (source_size - 1.0, source_size - 1.0), (0.0, source_size - 1.0)),
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(
        source_corners, image_points.reshape(4, 2).astype(np.float32)
    )
    dictionary, _ = create_detector("tag36h11")
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, source_size)
    gray = cv2.warpPerspective(
        marker,
        transform,
        (camera["width"], camera["height"]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), rotation, translation.reshape(3)


def _quaternion_angle_deg(left: list[float], right: list[float]) -> float:
    cosine = min(1.0, abs(sum(a * b for a, b in zip(left, right))))
    return math.degrees(2.0 * math.acos(cosine))


@pytest.mark.parametrize("tilt_deg", (0.0, 30.0))
def test_ippe_square_pose_from_synthetic_marker(cv2_module, tilt_deg: float) -> None:
    cv2 = cv2_module
    image, expected_rotation, expected_position = _synthetic_marker(cv2, 0, tilt_deg)
    _dictionary, detector = create_detector("tag36h11")
    detections = detect_frame(
        image,
        "left_wrist_camera",
        _camera_config(),
        {0: {"object_id": "cup", "size_m": 0.04}},
        "tag36h11",
        detector,
    )

    assert len(detections) == 1
    result = detections[0]
    assert np.linalg.norm(np.asarray(result["p"]) - expected_position) < 0.005
    expected_quaternion = matrix_to_quaternion_wxyz(expected_rotation)
    assert _quaternion_angle_deg(result["q_wxyz"], expected_quaternion) < 2.0
    assert result["reproj_px"] >= 0.0
    assert len(result["corners_px"]) == 4


def test_crop_shifts_intrinsic_principal_point(cv2_module) -> None:
    camera = _camera_config()
    camera.update(width=128, height=96, cx=60.0, cy=40.0, crop=[32, 8, 64, 80])
    image, matrix = prepare_image_and_intrinsics(
        np.zeros((96, 128, 3), dtype=np.uint8), camera
    )

    assert image.shape[:2] == (80, 64)
    assert matrix[0, 2] == pytest.approx(28.0)
    assert matrix[1, 2] == pytest.approx(32.0)


def test_180_degree_intrinsics_transform() -> None:
    camera = _camera_config()
    rotated = rotate_intrinsics_180(camera)

    assert rotated["cx"] == pytest.approx(319.0)
    assert rotated["cy"] == pytest.approx(239.0)
    assert rotated["fx"] == camera["fx"]
    assert rotated["fy"] == camera["fy"]


def test_configured_tag_filter_ignores_unlisted_ids(cv2_module) -> None:
    cv2 = cv2_module
    image, _rotation, _position = _synthetic_marker(cv2, 1, 0.0)
    _dictionary, detector = create_detector("tag36h11")

    detections = detect_frame(
        image,
        "left_wrist_camera",
        _camera_config(),
        {0: {"object_id": "cup", "size_m": 0.04}},
        "tag36h11",
        detector,
    )

    assert detections == []


def test_null_intrinsic_is_a_startup_error(tmp_path) -> None:
    config_path = tmp_path / "apriltag.yaml"
    config_path.write_text(
        """family: tag36h11
rate_hz: 15.0
publish: {bind: 'tcp://*:5568', topic: apriltag_poses}
tags: {0: {object_id: cup, size_m: 0.04}}
cameras:
  left_wrist_camera:
    width: 640
    height: 480
    fx: null
    fy: 500
    cx: 320
    cy: 240
    dist: [0, 0, 0, 0, 0]
    crop: null
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fx is null"):
        load_tracker_config(config_path)
