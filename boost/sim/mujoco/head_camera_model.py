"""Real gray head-camera intrinsics and optional wide-render remapping."""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[3]
ROBOT_XML_PATH = ROOT / "boost/sim/mujoco/g1_29dof_with_dex1.xml"
APRILTAG_CONFIG_PATH = ROOT / "configs/perception/apriltag.yaml"
NATIVE_CAMERA = "head_camera_left"
WIDE_CAMERA = "head_camera_left_wide"
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
WIDE_WIDTH = 880
WIDE_HEIGHT = 620
FOCAL_WIDE_PX = 341.7959
MAX_DT_PX = 15.0


def intrinsics() -> tuple[np.ndarray, np.ndarray]:
    with APRILTAG_CONFIG_PATH.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    camera = config["cameras"]["head_camera"]
    crop = camera["crop"]
    if crop != [640, 0, 640, 480]:
        raise ValueError(f"unexpected head_camera crop: {crop!r}")
    values = np.asarray([
        camera["fx"], camera["fy"], camera["cx"] - crop[0], camera["cy"],
        *camera["dist"],
    ], dtype=np.float64)
    expected = np.asarray([
        341.7959, 340.7084, 369.2033, 210.1468,
        0.094049584969, -0.115406529761, 0.000798247666,
        0.003372323242, 0.038475465611,
    ], dtype=np.float64)
    if values.shape != expected.shape or not np.allclose(values, expected, atol=1e-4, rtol=0.0):
        raise ValueError(f"apriltag.yaml head intrinsics differ from the calibration spec: {values}")
    matrix = np.asarray([
        [values[0], 0.0, values[2]],
        [0.0, values[1], values[3]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return matrix, values[4:].copy()


def wide_fovy_degrees() -> float:
    return math.degrees(2.0 * math.atan((WIDE_HEIGHT / 2.0) / FOCAL_WIDE_PX))


def make_remap() -> tuple[np.ndarray, np.ndarray, int]:
    matrix, distortion = intrinsics()
    x, y = np.meshgrid(np.arange(IMAGE_WIDTH, dtype=np.float64),
                        np.arange(IMAGE_HEIGHT, dtype=np.float64))
    pixels = np.column_stack((x.ravel(), y.ravel())).reshape(-1, 1, 2)
    normalized = cv2.undistortPoints(pixels, matrix, distortion).reshape(-1, 2)
    map_x = (FOCAL_WIDE_PX * normalized[:, 0] + WIDE_WIDTH / 2.0 - 0.5).reshape(
        IMAGE_HEIGHT, IMAGE_WIDTH,
    ).astype(np.float32)
    map_y = (FOCAL_WIDE_PX * normalized[:, 1] + WIDE_HEIGHT / 2.0 - 0.5).reshape(
        IMAGE_HEIGHT, IMAGE_WIDTH,
    ).astype(np.float32)
    outside = ((map_x < 0.0) | (map_x > WIDE_WIDTH - 1.0)
               | (map_y < 0.0) | (map_y > WIDE_HEIGHT - 1.0))
    return map_x, map_y, int(outside.sum())


def remap_rgb(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    frame = cv2.remap(np.asarray(image), map_x, map_y, interpolation=cv2.INTER_LINEAR)
    if frame.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
        raise ValueError(f"remapped head RGB has unexpected shape: {frame.shape}")
    return frame


def remap_mask(mask: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    frame = cv2.remap(np.asarray(mask), map_x, map_y, interpolation=cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if frame.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(f"remapped head mask has unexpected shape: {frame.shape}")
    return frame


def read_native_camera_pose(xml_path: Path = ROBOT_XML_PATH) -> tuple[np.ndarray, np.ndarray]:
    root = ET.parse(xml_path).getroot()
    body = next((item for item in root.iter("body") if item.get("name") == "torso_link"), None)
    camera = next((item for item in body.findall("camera")
                   if item.get("name") == NATIVE_CAMERA), None) if body is not None else None
    if camera is None:
        raise ValueError(f"{xml_path} does not define {NATIVE_CAMERA} under torso_link")
    pos = np.fromstring(camera.attrib["pos"], sep=" ", dtype=np.float64)
    quat = np.fromstring(camera.attrib["quat"], sep=" ", dtype=np.float64)
    if pos.shape != (3,) or quat.shape != (4,) or not np.isfinite(pos).all() or not np.isfinite(quat).all():
        raise ValueError(f"invalid {NATIVE_CAMERA} pose in {xml_path}")
    return pos, quat


def add_wide_camera(root: ET.Element, *, marker_xyz_torso: np.ndarray | None = None) -> None:
    bodies = {item.get("name"): item for item in root.iter("body")}
    torso = bodies.get("torso_link")
    if torso is None:
        raise ValueError("robot XML is missing torso_link")
    native = [item for item in torso.findall("camera") if item.get("name") == NATIVE_CAMERA]
    if len(native) != 1:
        raise ValueError(f"expected one {NATIVE_CAMERA} under torso_link, found {len(native)}")
    base = native[0]
    attributes = {
        "name": WIDE_CAMERA,
        "pos": base.attrib["pos"],
        "quat": base.attrib["quat"],
        "fovy": f"{wide_fovy_degrees():.12g}",
    }
    existing = [item for item in torso.findall("camera") if item.get("name") == WIDE_CAMERA]
    if existing:
        if len(existing) != 1 or any(existing[0].get(key) != value
                                     for key, value in attributes.items()):
            raise ValueError(f"existing {WIDE_CAMERA} does not match the required wide pinhole camera")
    else:
        ET.SubElement(torso, "camera", attributes)
    if marker_xyz_torso is not None:
        if any(item.get("name") == "head_camera_calib_c0_marker" for item in root.iter("geom")):
            raise ValueError("temporary C0 marker already exists in robot XML")
        ET.SubElement(torso, "geom", {
            "name": "head_camera_calib_c0_marker", "type": "sphere",
            "pos": " ".join(f"{value:.12g}" for value in marker_xyz_torso),
            "size": "0.004", "mass": "0", "density": "0",
            "contype": "0", "conaffinity": "0", "rgba": "1 0 0 1",
        })


def camera_signature(pos: np.ndarray, quat_wxyz: np.ndarray) -> str:
    matrix, distortion = intrinsics()
    payload = {
        "native_camera": NATIVE_CAMERA,
        "wide_camera": WIDE_CAMERA,
        "torso_link_pose_pos": np.asarray(pos, dtype=np.float64).tolist(),
        "torso_link_pose_quat_wxyz": np.asarray(quat_wxyz, dtype=np.float64).tolist(),
        "K": matrix.tolist(), "dist": distortion.tolist(),
        "wide_render": [WIDE_WIDTH, WIDE_HEIGHT, FOCAL_WIDE_PX],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


def resolve_calibration(value: str, calibration_path: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if value == "none":
        return None, {"mode": "none", "applied": False, "path": None, "sha256": None,
                      "delta_p_mm": None, "delta_r_deg": None}
    if value == "auto":
        if not calibration_path.is_file():
            return None, {"mode": "auto", "applied": False, "path": str(calibration_path),
                          "sha256": None, "delta_p_mm": None, "delta_r_deg": None}
        path = calibration_path
        mode = "auto"
    else:
        path = Path(value).expanduser().resolve()
        mode = "path"
        if not path.is_file():
            raise FileNotFoundError(f"head camera calibration does not exist: {path}")
    raw = path.read_bytes()
    calibration = json.loads(raw)
    delta_p = calibration.get("delta_p_mm")
    delta_r = calibration.get("delta_r_deg")
    metadata = {
        "mode": mode, "applied": True, "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "delta_p_mm": delta_p, "delta_r_deg": delta_r,
    }
    return calibration, metadata


class HeadCameraRenderer:
    """Render at wide pinhole resolution and remap to the fixed real camera model."""

    def __init__(self, model: mujoco.MjModel, mode: str, calibration_path: Path,
                 *, legacy_renderer: mujoco.Renderer | None = None):
        self.model = model
        self.calibration, self.metadata = resolve_calibration(mode, calibration_path)
        self.legacy_renderer = legacy_renderer
        self.wide_renderer = None
        self.map_x = self.map_y = None
        self.camera = NATIVE_CAMERA
        if self.calibration is None:
            return
        native_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, NATIVE_CAMERA))
        wide_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, WIDE_CAMERA))
        if native_id < 0 or wide_id < 0:
            raise ValueError(f"model must contain {NATIVE_CAMERA} and {WIDE_CAMERA}")
        if int(model.cam_bodyid[native_id]) != int(model.cam_bodyid[wide_id]):
            raise ValueError("native and wide head cameras are not attached to the same body")
        native_pos = np.asarray(model.cam_pos[native_id], dtype=np.float64).copy()
        native_quat = np.asarray(model.cam_quat[native_id], dtype=np.float64).copy()
        if (not np.allclose(model.cam_pos[wide_id], native_pos, atol=1e-9, rtol=0.0)
                or not np.allclose(model.cam_quat[wide_id], native_quat, atol=1e-9, rtol=0.0)):
            raise ValueError("wide camera mount differs from the native camera before calibration")
        expected = camera_signature(native_pos, native_quat)
        actual = self.calibration.get("signature")
        if actual != expected:
            raise ValueError(f"head camera calibration signature mismatch: {actual} != {expected}")
        pos = np.asarray(self.calibration["calibrated_pos_torso_m"], dtype=np.float64)
        quat = np.asarray(self.calibration["calibrated_quat_torso_wxyz"], dtype=np.float64)
        if pos.shape != (3,) or quat.shape != (4,) or not np.isfinite(pos).all() or not np.isfinite(quat).all():
            raise ValueError("head camera calibration pose has invalid shape or values")
        model.cam_pos[wide_id] = pos
        model.cam_quat[wide_id] = quat / np.linalg.norm(quat)
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), WIDE_WIDTH)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), WIDE_HEIGHT)
        self.map_x, self.map_y, outside = make_remap()
        if outside != 0:
            raise ValueError(f"wide head render remap has {outside} pixels outside the render")
        self.camera = WIDE_CAMERA
        self.wide_renderer = mujoco.Renderer(model, height=WIDE_HEIGHT, width=WIDE_WIDTH)

    def render(self, data: mujoco.MjData) -> np.ndarray:
        if self.wide_renderer is None:
            renderer = self.legacy_renderer
            owned = False
            if renderer is None:
                renderer = mujoco.Renderer(self.model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
                owned = True
            try:
                renderer.update_scene(data, camera=NATIVE_CAMERA)
                frame = np.asarray(renderer.render(), dtype=np.uint8)
            finally:
                if owned:
                    renderer.close()
            if frame.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
                raise ValueError(f"native head render has unexpected shape: {frame.shape}")
            return frame
        self.wide_renderer.update_scene(data, camera=WIDE_CAMERA)
        wide = np.asarray(self.wide_renderer.render(), dtype=np.uint8)
        if wide.shape != (WIDE_HEIGHT, WIDE_WIDTH, 3):
            raise ValueError(f"wide head render has unexpected shape: {wide.shape}")
        return remap_rgb(wide, self.map_x, self.map_y)

    def close(self) -> None:
        if self.wide_renderer is not None:
            self.wide_renderer.close()
            self.wide_renderer = None
