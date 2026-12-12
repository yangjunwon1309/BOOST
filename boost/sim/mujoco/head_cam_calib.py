"""Fit the gray real/sim head-camera extrinsic from static real rows."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

for _thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import cv2
import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from boost.perception.dataset_config import ANALYSIS_ROOT, BOOST_DATASET, DATA_ROOT
from boost.perception.policy_learning.v2_common import V2_ROOT
from boost.perception.policy_learning.v3_common import V3_ROOT
from boost.sim.mujoco import head_camera_model as camera_model
from boost.sim.mujoco.sim_eval_v2_common import (
    HAND_CONFIG_PATH, JOINT_NAMES_29, ROBOT_XML_PATH, SIM_CONFIG_PATH,
    _joint_qpos_address, load_yaml,
)


ROWS_PATH = V2_ROOT / "data/rows.npz"
ROW_FRAME_PATH = V3_ROOT / "head_cache/row_frame.npy"
FRAMES_PATH = V3_ROOT / "head_cache/frames.npz"
CALIBRATION_PATH = V3_ROOT / "head_cam_calib.json"
OVERLAY_ROOT = ANALYSIS_ROOT / "head_cam_calib"
REPORT_PATH = Path(__file__).resolve().parents[3] / "docs/reports/boost_sim_gray_head_cam_calib.md"
RIGHT_ARM_JOINT_NAMES = tuple(name for name in JOINT_NAMES_29 if name.startswith("right_shoulder")
                              or name in {
                                  "right_elbow_joint", "right_wrist_roll_joint",
                                  "right_wrist_pitch_joint", "right_wrist_yaw_joint",
                              })
LEFT_ARM_JOINT_NAMES = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
)
PHASES = (0, 1, 2)
FRAMES_PER_PHASE = 20
VALIDATION_STRIDE = 4
SPEED_THRESHOLD_RAD_S = 0.2
MAX_POSITION_M = 0.06
MAX_ROTATION_RAD = math.radians(12.0)
cv2.setNumThreads(1)
HAND_MAPPING = load_yaml(HAND_CONFIG_PATH)["mapping"]
DEX1_STROKE = load_yaml(SIM_CONFIG_PATH)["dex1_stroke"]


@dataclass(frozen=True)
class CalibFrame:
    global_row: int
    trial: str
    row: int
    phase: int
    q29: np.ndarray
    grip_q: float
    real_bgr: np.ndarray
    distance_transform: np.ndarray


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _safe_trial_path(trial: str) -> Path:
    root = DATA_ROOT.resolve()
    path = (root / trial).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"trial path escapes the gray SSD root: {trial!r}")
    return path


def _farthest_point_ids(points: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all() or len(values) < count:
        raise ValueError(f"farthest-point input is invalid or too small: {values.shape}")
    selected = np.empty(count, dtype=np.int64)
    selected[0] = int(rng.integers(len(values)))
    nearest_sq = np.sum((values - values[selected[0]]) ** 2, axis=1)
    nearest_sq[selected[0]] = -1.0
    for index in range(1, count):
        selected[index] = int(np.argmax(nearest_sq))
        distances = np.sum((values - values[selected[index]]) ** 2, axis=1)
        nearest_sq = np.minimum(nearest_sq, distances)
        nearest_sq[selected[:index + 1]] = -1.0
    return selected


def _head_image_path(trial_root: Path, sequence: int, index_cache: dict[Path, dict[int, str]]) -> Path:
    index_path = trial_root / "images_index.csv"
    if index_path not in index_cache:
        mapping = {}
        for item in _csv_rows(index_path):
            if item.get("camera") == "head":
                value = int(item.get("frame_sequence", item.get("sequence", -1)))
                if value >= 0:
                    mapping[value] = item["image_file"] if "image_file" in item else item["file"]
        index_cache[index_path] = mapping
    try:
        relative = index_cache[index_path][int(sequence)]
    except KeyError as exc:
        raise ValueError(f"head sequence {sequence} is absent from {index_path}") from exc
    path = (trial_root / relative).resolve()
    if not path.is_relative_to(trial_root.resolve()):
        raise ValueError(f"head image path escapes trial directory: {relative!r}")
    return path


def _real_distance_transform(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.shape != (camera_model.IMAGE_HEIGHT, 1280, 3):
        raise ValueError(f"upright gray head JPEG must be 1280x480 BGR: {image_bgr.shape}")
    crop = image_bgr[:, 640:1280]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    return cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)


def _select_frames() -> tuple[list[CalibFrame], dict[str, Any]]:
    missing = [str(path) for path in (ROWS_PATH, ROW_FRAME_PATH, FRAMES_PATH)
               if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"head camera calibration input files are missing: {missing}")
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        names = saved["trial_names"].astype(str)
        row_trial = np.asarray(saved["row_trial"], dtype=np.int64)
        row_ids = np.asarray(saved["row_ids"], dtype=np.int64)
        phases = np.asarray(saved["phase"], dtype=np.int64)
        q29 = np.asarray(saved["q29"], dtype=np.float64)
        hand_p = np.asarray(saved["hand_p"], dtype=np.float64)
        state_raw = np.asarray(saved["state_raw"], dtype=np.float64)
    row_frame = np.load(ROW_FRAME_PATH, mmap_mode="r", allow_pickle=False)
    with np.load(FRAMES_PATH, allow_pickle=False) as saved:
        frame_trials = saved["trial"].astype(str)
        frame_sequences = np.asarray(saved["sequence"], dtype=np.int64)
    n = len(row_ids)
    if (row_trial.shape != (n,) or phases.shape != (n,) or q29.shape != (n, 29)
            or hand_p.shape != (n, 3) or state_raw.shape != (n, 156)
            or row_frame.shape != (n,) or np.any(row_trial < 0)
            or np.any(row_trial >= len(names)) or np.any(phases > 2)
            or np.any(row_frame < 0) or np.any(row_frame >= len(frame_sequences))):
        raise ValueError("policy_v2 rows and policy_v3 head frame links have inconsistent shapes/ranges")
    if (not np.array_equal(names[row_trial], frame_trials[row_frame])
            or not np.isfinite(q29).all() or not np.isfinite(hand_p).all()
            or not np.isfinite(state_raw).all()):
        raise ValueError("real row pose/frame linkage contains non-finite or mismatched inputs")

    by_phase: dict[int, list[int]] = {phase: [] for phase in PHASES}
    image_index_cache: dict[Path, dict[int, str]] = {}
    trial_q29_checks: list[dict[str, Any]] = []
    selected_by_phase: dict[int, list[int]] = {}
    rng = np.random.default_rng(0)
    for tid, trial in enumerate(names):
        global_rows = np.flatnonzero(row_trial == tid)
        if not len(global_rows):
            continue
        trial_root = _safe_trial_path(str(trial))
        csv_path = trial_root / "data.csv"
        source_rows = _csv_rows(csv_path)
        ids = row_ids[global_rows]
        if np.any(ids < 0) or np.any(ids >= len(source_rows)):
            raise ValueError(f"row_ids for {trial} do not index its data.csv")
        valid_global = []
        for global_row in global_rows:
            source = source_rows[int(row_ids[global_row])]
            try:
                source_q = np.asarray([float(source[f"q_{name}"]) for name in JOINT_NAMES_29], dtype=np.float64)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{trial}/data.csv is missing finite q29 columns") from exc
            if not np.isfinite(source_q).all():
                continue
            diff = float(np.max(np.abs(source_q - q29[global_row])))
            if diff > 1e-5:
                raise ValueError(f"q29 row alignment differs for {trial}/{row_ids[global_row]}: {diff}")
            trial_q29_checks.append({"trial": str(trial), "row": int(row_ids[global_row]),
                                     "max_abs_diff_rad": diff})
            try:
                right_dq = np.asarray([float(source[f"dq_{name}"]) for name in RIGHT_ARM_JOINT_NAMES])
                left_dq = np.asarray([float(source[f"dq_{name}"]) for name in LEFT_ARM_JOINT_NAMES])
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{trial}/data.csv is missing arm velocity columns") from exc
            if not np.isfinite(right_dq).all() or not np.isfinite(left_dq).all():
                continue
            if (np.linalg.norm(right_dq) < SPEED_THRESHOLD_RAD_S
                    and np.linalg.norm(left_dq) < SPEED_THRESHOLD_RAD_S):
                valid_global.append(int(global_row))
        for phase in PHASES:
            by_phase[phase].extend(index for index in valid_global if int(phases[index]) == phase)

    selected_global: list[int] = []
    for phase in PHASES:
        candidates = np.asarray(by_phase[phase], dtype=np.int64)
        if len(candidates) < FRAMES_PER_PHASE:
            raise ValueError(
                f"phase {phase} has only {len(candidates)} static rows; needs {FRAMES_PER_PHASE}"
            )
        local = _farthest_point_ids(hand_p[candidates], FRAMES_PER_PHASE, rng)
        chosen = candidates[local]
        selected_by_phase[phase] = chosen.astype(int).tolist()
        selected_global.extend(chosen.astype(int).tolist())

    selected = []
    image_paths = []
    for index in selected_global:
        tid = int(row_trial[index])
        trial = str(names[tid])
        trial_root = _safe_trial_path(trial)
        sequence = int(frame_sequences[int(row_frame[index])])
        path = _head_image_path(trial_root, sequence, image_index_cache)
        image_paths.append(path)
        selected.append({"global_row": int(index), "trial": trial,
                         "row": int(row_ids[index]), "phase": int(phases[index]),
                         "sequence": sequence, "image": str(path)})

    frames: list[CalibFrame] = []
    for item in selected:
        image = cv2.imread(item["image"], cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read selected head JPEG: {item['image']}")
        dt = _real_distance_transform(image)
        index = int(item["global_row"])
        grip = float(state_raw[index, 145])
        if not np.isfinite(grip):
            raise ValueError(f"Dex1 measured q is non-finite at {item['trial']}/{item['row']}")
        frames.append(CalibFrame(index, item["trial"], item["row"], item["phase"],
                                 q29[index].copy(), grip, image[:, 640:1280].copy(), dt))
    validation_indices = [index for index in range(len(frames)) if (index + 1) % VALIDATION_STRIDE == 0]
    fit_indices = [index for index in range(len(frames)) if index not in set(validation_indices)]
    if len(frames) != 60 or len(fit_indices) != 45 or len(validation_indices) != 15:
        raise ValueError(f"frame split differs from 45/15: total={len(frames)} fit={len(fit_indices)} val={len(validation_indices)}")
    selection_summary = {
        "candidate_static_rows_by_phase": {str(key): len(value) for key, value in by_phase.items()},
        "selected_rows_by_phase": {str(key): value for key, value in selected_by_phase.items()},
        "fit_count": len(fit_indices), "validation_count": len(validation_indices),
        "fit_frame_indices": fit_indices, "validation_frame_indices": validation_indices,
        "frames": selected,
        "max_selected_q29_source_difference_rad": max(
            (item["max_abs_diff_rad"] for item in trial_q29_checks), default=0.0,
        ),
        "selected_q29_data_csv_check_count": len(trial_q29_checks),
        "selection": "static arm velocity norms <0.2 rad/s; phase-wise FPS on hand_p; seed 0; every 4th selected frame held out",
    }
    return frames, selection_summary


def _temporary_robot_model(*, c0_marker: bool = False) -> tuple[mj.MjModel, np.ndarray, np.ndarray, int | None]:
    root = ET.parse(ROBOT_XML_PATH).getroot()
    native_pos, native_quat = camera_model.read_native_camera_pose()
    marker_id = None
    marker_xyz_torso = None
    if c0_marker:
        rotation = Rotation.from_quat(native_quat, scalar_first=True).as_matrix()
        marker_xyz_torso = native_pos + rotation @ np.asarray([0.1, -0.05, -0.5])
    camera_model.add_wide_camera(root, marker_xyz_torso=marker_xyz_torso)
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".xml", prefix=".head_calib_",
                                     dir=ROBOT_XML_PATH.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        stream.write(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    try:
        model = mj.MjModel.from_xml_path(str(temp_path))
    finally:
        temp_path.unlink(missing_ok=True)
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), camera_model.WIDE_WIDTH)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), camera_model.WIDE_HEIGHT)
    native_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera_model.NATIVE_CAMERA))
    wide_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera_model.WIDE_CAMERA))
    if native_id < 0 or wide_id < 0:
        raise ValueError("compiled G1 robot model lacks the native or wide head camera")
    if c0_marker:
        marker_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "head_camera_calib_c0_marker"))
        if marker_id < 0:
            raise ValueError("C0 robot marker was not compiled")
    return model, np.asarray(model.cam_pos[native_id], dtype=np.float64).copy(), \
        np.asarray(model.cam_quat[native_id], dtype=np.float64).copy(), marker_id


def _set_robot_configuration(model: mj.MjModel, data: mj.MjData, q29: np.ndarray,
                             grip_q: float, *, root_xyz: np.ndarray | None = None) -> None:
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    free_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "floating_base_joint"))
    if free_id < 0:
        raise ValueError("robot model is missing floating_base_joint")
    free_qpos = int(model.jnt_qposadr[free_id])
    if root_xyz is not None:
        data.qpos[free_qpos:free_qpos + 3] = root_xyz
    for name, value in zip(JOINT_NAMES_29, np.asarray(q29, dtype=np.float64), strict=True):
        data.qpos[_joint_qpos_address(model, name)] = value
    q_closed, q_open = float(HAND_MAPPING["q_closed"]), float(HAND_MAPPING["q_open"])
    closed_m, open_m = float(DEX1_STROKE["closed_m"]), float(DEX1_STROKE["open_m"])
    meters_per_rad = (open_m - closed_m) / (q_open - q_closed)
    for side, q in (("right", grip_q), ("left", q_open)):
        target = float(np.clip(closed_m + (q - q_closed) * meters_per_rad,
                               min(closed_m, open_m), max(closed_m, open_m)))
        for finger in (1, 2):
            name = f"{side}_dex1_finger_joint_{finger}"
            data.qpos[_joint_qpos_address(model, name)] = target
    mj.mj_forward(model, data)


def _robot_root_xyz(model: mj.MjModel) -> np.ndarray:
    pelvis = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    free_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "floating_base_joint"))
    if pelvis < 0 or free_id < 0:
        raise ValueError("robot model is missing pelvis or floating_base_joint")
    base = mj.MjData(model)
    base.qpos[:] = model.qpos0
    mj.mj_forward(model, base)
    free_qpos = int(model.jnt_qposadr[free_id])
    return (np.asarray(model.qpos0[free_qpos:free_qpos + 3], dtype=np.float64)
            - np.asarray(base.xpos[pelvis], dtype=np.float64))


def _robot_geom_ids(model: mj.MjModel) -> np.ndarray:
    pelvis = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    if pelvis < 0:
        raise ValueError("robot model is missing pelvis")
    root = int(model.body_rootid[pelvis])
    return np.asarray([geom for geom in range(model.ngeom)
                       if int(model.body_rootid[int(model.geom_bodyid[geom])]) == root], dtype=np.int32)


def _segmentation(renderer: mj.Renderer, model: mj.MjModel, data: mj.MjData,
                  camera: str, geom_ids: np.ndarray) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    segmented = np.asarray(renderer.render())
    if segmented.ndim != 3 or segmented.shape[2] != 2:
        raise ValueError(f"MuJoCo segmentation output has unexpected shape: {segmented.shape}")
    return (((segmented[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM))
             & np.isin(segmented[:, :, 0], geom_ids)).astype(np.uint8) * 255)


def _contour_mask(mask: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))


def _mask_cost(mask: np.ndarray, distance_transform: np.ndarray) -> float:
    ys, xs = np.nonzero(_contour_mask(mask))
    if len(xs) == 0:
        raise ValueError("rendered robot silhouette has no contour pixels")
    return float(np.minimum(distance_transform[ys, xs], camera_model.MAX_DT_PX).mean())


def _set_wide_pose(model: mj.MjModel, wide_id: int, pos0: np.ndarray,
                   rot0: Rotation, theta: np.ndarray) -> None:
    values = np.asarray(theta, dtype=np.float64)
    model.cam_pos[wide_id] = pos0 + values[:3]
    rotation = Rotation.from_rotvec(values[3:]) * rot0
    model.cam_quat[wide_id] = rotation.as_quat(scalar_first=True)


class SilhouetteObjective:
    def __init__(self, model: mj.MjModel, frames: list[CalibFrame], *, camera: str,
                 render_width: int, render_height: int, map_x: np.ndarray | None,
                 map_y: np.ndarray | None):
        self.model = model
        self.frames = frames
        self.data = mj.MjData(model)
        self.camera = camera
        self.map_x, self.map_y = map_x, map_y
        self.geom_ids = _robot_geom_ids(model)
        self.renderer = mj.Renderer(model, width=render_width, height=render_height)
        self.renderer.enable_segmentation_rendering()
        self.camera_parameters: tuple[int, np.ndarray, Rotation] | None = None
        pelvis = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
        free_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "floating_base_joint"))
        base = mj.MjData(model)
        base.qpos[:] = model.qpos0
        mj.mj_forward(model, base)
        free_qpos = int(model.jnt_qposadr[free_id])
        self.root_xyz = (np.asarray(model.qpos0[free_qpos:free_qpos + 3], dtype=np.float64)
                         - np.asarray(base.xpos[pelvis], dtype=np.float64))
        self.evaluations = 0

    def close(self) -> None:
        self.renderer.close()

    def render_mask(self, frame: CalibFrame) -> np.ndarray:
        _set_robot_configuration(self.model, self.data, frame.q29, frame.grip_q,
                                 root_xyz=self.root_xyz)
        wide = _segmentation(self.renderer, self.model, self.data, self.camera, self.geom_ids)
        if self.map_x is not None:
            wide = camera_model.remap_mask(wide, self.map_x, self.map_y)
        return wide

    def one(self, frame: CalibFrame) -> float:
        return _mask_cost(self.render_mask(frame), frame.distance_transform)

    def mean(self, frames: list[CalibFrame]) -> float:
        return float(np.mean([self.one(frame) for frame in frames], dtype=np.float64))

    def bind_camera_parameters(self, wide_id: int, pos0: np.ndarray, rot0: Rotation) -> None:
        self.camera_parameters = (wide_id, pos0.copy(), rot0)

    def objective(self, theta: np.ndarray, frames: list[CalibFrame]) -> float:
        values = np.asarray(theta, dtype=np.float64)
        violation = np.maximum(np.abs(values[:3]) - MAX_POSITION_M, 0.0).sum()
        violation += np.maximum(np.abs(values[3:]) - MAX_ROTATION_RAD, 0.0).sum()
        if violation > 0.0:
            return float(1_000_000.0 + violation * 1_000_000.0)
        if self.camera_parameters is None:
            raise RuntimeError("Powell objective has no wide-camera parameter binding")
        wide_id, pos0, rot0 = self.camera_parameters
        _set_wide_pose(self.model, wide_id, pos0, rot0, values)
        self.evaluations += 1
        value = self.mean(frames)
        if self.evaluations % 5 == 0:
            print(f"objective evaluation={self.evaluations} J={value:.5f}", flush=True)
        return value


def _overlay(real_bgr: np.ndarray, native_mask: np.ndarray, fitted_mask: np.ndarray) -> np.ndarray:
    output = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB)
    native_contour = _contour_mask(native_mask)
    fitted_contour = _contour_mask(fitted_mask)
    output[native_contour > 0] = (255, 0, 0)
    output[fitted_contour > 0] = (0, 255, 0)
    return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)


def run_c0() -> dict[str, Any]:
    matrix, distortion = camera_model.intrinsics()
    map_x, map_y, outside = camera_model.make_remap()
    if outside != 0:
        raise ValueError(f"wide-render remap has {outside} pixels outside the render")
    model, pos, quat, marker_id = _temporary_robot_model(c0_marker=True)
    if marker_id is None:
        raise RuntimeError("C0 marker is unavailable")
    data = mj.MjData(model)
    free_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "floating_base_joint"))
    free_qpos = int(model.jnt_qposadr[free_id])
    pelvis = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    base = mj.MjData(model)
    base.qpos[:] = model.qpos0
    mj.mj_forward(model, base)
    root_xyz = (np.asarray(model.qpos0[free_qpos:free_qpos + 3], dtype=np.float64)
                - np.asarray(base.xpos[pelvis], dtype=np.float64))
    _set_robot_configuration(model, data, np.zeros(29, dtype=np.float64),
                             float(HAND_MAPPING["q_open"]), root_xyz=root_xyz)
    # Keep the temporary marker's geom ID and detect its segmentation pixels.
    wide_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera_model.WIDE_CAMERA))
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), camera_model.WIDE_WIDTH)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), camera_model.WIDE_HEIGHT)
    renderer = mj.Renderer(model, width=camera_model.WIDE_WIDTH, height=camera_model.WIDE_HEIGHT)
    renderer.enable_segmentation_rendering()
    try:
        renderer.update_scene(data, camera=wide_id)
        segmented = np.asarray(renderer.render())
    finally:
        renderer.close()
    wide_mask = ((segmented[:, :, 0] == marker_id)
                 & (segmented[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM))).astype(np.uint8) * 255
    mapped = camera_model.remap_mask(wide_mask, map_x, map_y)
    ys, xs = np.nonzero(mapped)
    if len(xs) == 0:
        raise ValueError("C0 marker is not visible in the remapped image")
    center = np.asarray([xs.mean(), ys.mean()], dtype=np.float64)
    expected, _ = cv2.projectPoints(
        np.asarray([[0.1, 0.05, 0.5]], dtype=np.float64), np.zeros(3), np.zeros(3),
        matrix, distortion,
    )
    pixel_error = np.abs(center - expected.reshape(2))
    result = {
        "pass": bool(np.max(pixel_error) <= 1.0), "expected_pixel": expected.reshape(2).tolist(),
        "rendered_marker_centroid": center.tolist(), "absolute_pixel_error": pixel_error.tolist(),
        "max_abs_pixel_error": float(np.max(pixel_error)), "tolerance_px": 1.0,
        "wide_render": [camera_model.WIDE_WIDTH, camera_model.WIDE_HEIGHT],
        "fovy_deg": camera_model.wide_fovy_degrees(), "map_outside_count": outside,
        "camera_pose": {"pos_torso_m": pos.tolist(), "quat_torso_wxyz": quat.tolist()},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not result["pass"]:
        raise ValueError(f"C0 failed: max pixel error {result['max_abs_pixel_error']:.4f} > 1 px")
    return result


def _frame_dict(frame: CalibFrame) -> dict[str, Any]:
    return {"global_row": frame.global_row, "trial": frame.trial,
            "row": frame.row, "phase": frame.phase}


def _load_saved_validation_frame(selection: dict[str, Any]) -> CalibFrame:
    """Load one already-selected validation frame without rerunning FPS selection."""
    frame_records = selection.get("frames")
    validation_indices = selection.get("validation_frame_indices")
    if not isinstance(frame_records, list) or not isinstance(validation_indices, list) or not validation_indices:
        raise ValueError("calibration JSON does not contain its selected validation frames")
    selected_index = int(validation_indices[0])
    if selected_index < 0 or selected_index >= len(frame_records):
        raise ValueError(f"saved validation frame index is out of range: {selected_index}")
    item = frame_records[selected_index]
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        names = saved["trial_names"].astype(str)
        row_trial = np.asarray(saved["row_trial"], dtype=np.int64)
        row_ids = np.asarray(saved["row_ids"], dtype=np.int64)
        phases = np.asarray(saved["phase"], dtype=np.int64)
        q29 = np.asarray(saved["q29"], dtype=np.float64)
        state_raw = np.asarray(saved["state_raw"], dtype=np.float64)
    global_row = int(item["global_row"])
    if global_row < 0 or global_row >= len(row_ids):
        raise ValueError(f"saved validation global row is out of range: {global_row}")
    trial_index = int(row_trial[global_row])
    if (trial_index < 0 or trial_index >= len(names)
            or str(names[trial_index]) != str(item["trial"])
            or int(row_ids[global_row]) != int(item["row"])
            or int(phases[global_row]) != int(item["phase"])):
        raise ValueError("saved validation frame metadata no longer matches policy_v2 rows")
    trial_root = _safe_trial_path(str(item["trial"]))
    image_path = Path(str(item["image"])).resolve()
    if not image_path.is_relative_to(trial_root):
        raise ValueError(f"saved head image is outside its trial directory: {image_path}")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read saved validation head JPEG: {image_path}")
    if (q29.shape[1:] != (29,) or state_raw.shape[1:] != (156,)
            or not np.isfinite(q29[global_row]).all()
            or not np.isfinite(state_raw[global_row, 145])):
        raise ValueError("saved validation row has invalid q29 or Dex1 state")
    return CalibFrame(
        global_row=global_row, trial=str(item["trial"]), row=int(item["row"]),
        phase=int(item["phase"]), q29=q29[global_row].copy(),
        grip_q=float(state_raw[global_row, 145]), real_bgr=image[:, 640:1280].copy(),
        distance_transform=_real_distance_transform(image),
    )


def _read_start_records() -> dict[int, dict[str, Any]]:
    path = OVERLAY_ROOT / "starts.json"
    if not path.is_file():
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    records = document.get("starts", [])
    result = {}
    for item in records:
        index = int(item["start_index"])
        if index in result:
            raise ValueError(f"duplicate Powell start record: {index}")
        result[index] = item
    return result


def _write_start_records(records: dict[int, dict[str, Any]]) -> None:
    OVERLAY_ROOT.mkdir(parents=True, exist_ok=True)
    path = OVERLAY_ROOT / "starts.json"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    document = {"stage": "head_cam_calib", "method": "Powell", "starts": [
        records[index] for index in sorted(records)
    ]}
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(document, stream, ensure_ascii=False, sort_keys=True, indent=2,
                      allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_head_cam_calib(start_indices: list[int] | None = None) -> dict[str, Any]:
    if BOOST_DATASET != "gray":
        raise ValueError(f"head_cam_calib requires BOOST_DATASET=gray, got {BOOST_DATASET!r}")
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f"gray SSD data root is not readable: {DATA_ROOT}")
    if CALIBRATION_PATH.exists():
        raise FileExistsError(
            f"head_cam_calib outputs already exist; refusing overwrite: {CALIBRATION_PATH}, {OVERLAY_ROOT}"
        )
    if OVERLAY_ROOT.exists() and any(path.name != "starts.json" for path in OVERLAY_ROOT.iterdir()):
        raise FileExistsError(f"head camera calibration output directory is not resumable: {OVERLAY_ROOT}")
    stage_started = time.perf_counter()
    frames, selection = _select_frames()
    fit_frames = [frames[index] for index in selection["fit_frame_indices"]]
    val_frames = [frames[index] for index in selection["validation_frame_indices"]]
    matrix, distortion = camera_model.intrinsics()
    map_x, map_y, outside = camera_model.make_remap()
    if outside != 0:
        raise ValueError(f"wide-render remap has {outside} pixels outside the render")

    model, pos0, quat0, _ = _temporary_robot_model()
    rot0 = Rotation.from_quat(quat0, scalar_first=True)
    wide_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera_model.WIDE_CAMERA))
    native = SilhouetteObjective(
        model, frames, camera=camera_model.NATIVE_CAMERA,
        render_width=camera_model.IMAGE_WIDTH, render_height=camera_model.IMAGE_HEIGHT,
        map_x=None, map_y=None,
    )
    wide = SilhouetteObjective(
        model, frames, camera=camera_model.WIDE_CAMERA,
        render_width=camera_model.WIDE_WIDTH, render_height=camera_model.WIDE_HEIGHT,
        map_x=map_x, map_y=map_y,
    )
    wide.bind_camera_parameters(wide_id, pos0, rot0)
    # The two renderer helpers share one compiled model and data vectors; run them serially.
    try:
        theta0 = np.zeros(6, dtype=np.float64)
        _set_wide_pose(model, wide_id, pos0, rot0, theta0)
        j_native = native.mean(fit_frames)
        j_remap0 = wide.mean(fit_frames)

        rng = np.random.default_rng(0)
        starts = [theta0]
        for _ in range(8):
            starts.append(np.r_[rng.uniform(-0.03, 0.03, 3),
                                rng.uniform(-math.radians(5), math.radians(5), 3)])
        selected_indices = list(range(1, 10)) if start_indices is None else list(start_indices)
        if (not selected_indices or len(selected_indices) != len(set(selected_indices))
                or any(index < 1 or index > len(starts) for index in selected_indices)):
            raise ValueError(f"invalid Powell start indices: {selected_indices}")
        bounds = [(-MAX_POSITION_M, MAX_POSITION_M)] * 3 + [
            (-MAX_ROTATION_RAD, MAX_ROTATION_RAD),
        ] * 3
        records = _read_start_records()
        completed_this_run = []
        best = None
        for start_index in selected_indices:
            start = starts[start_index - 1]
            print(f"Powell start {start_index}/9 theta={start.tolist()}", flush=True)
            result = minimize(
                lambda value: wide.objective(value, fit_frames), start,
                method="Powell", bounds=bounds,
            )
            record = {
                "start_index": start_index,
                "start": start.astype(float).tolist(), "theta": np.asarray(result.x).astype(float).tolist(),
                "J": float(result.fun), "success": bool(result.success),
                "message": str(result.message), "nfev": int(result.nfev), "nit": int(result.nit),
            }
            if start_index in records:
                record["previous_attempt"] = records[start_index]
            records[start_index] = record
            _write_start_records(records)
            completed_this_run.append((start_index, result))
            print(f"Powell start {start_index}/9 done theta={record['theta']} "
                  f"J={result.fun:.5f} nfev={result.nfev}", flush=True)
            if best is None or float(result.fun) < float(best.fun):
                best = result
        if best is None or not np.isfinite(best.fun):
            raise RuntimeError("Powell did not return a finite camera fit")
        theta = np.asarray(best.x, dtype=np.float64)
        _set_wide_pose(model, wide_id, pos0, rot0, theta)
        j_fit = wide.mean(fit_frames)
        j_val = wide.mean(val_frames)
        per_val = [{**_frame_dict(frame), "J": wide.one(frame)} for frame in val_frames]
        per_native = [{**_frame_dict(frame), "J_native": native.one(frame),
                       "J_remap0": wide.one(frame),
                       "J_fit": _mask_cost(wide.render_mask(frame), frame.distance_transform)}
                      for frame in val_frames]
        delta_rotation = theta[3:].copy()
        calibrated_pos = pos0 + theta[:3]
        calibrated_rot = Rotation.from_rotvec(delta_rotation) * rot0
        calibrated_quat = calibrated_rot.as_quat(scalar_first=True)
        signature = camera_model.camera_signature(pos0, quat0)

        OVERLAY_ROOT.mkdir(parents=True, exist_ok=True)
        overlay_paths = []
        for frame in val_frames:
            _set_wide_pose(model, wide_id, pos0, rot0, np.zeros(6, dtype=np.float64))
            native_mask = native.render_mask(frame)
            _set_wide_pose(model, wide_id, pos0, rot0, theta)
            fit_mask = wide.render_mask(frame)
            overlay = _overlay(frame.real_bgr, native_mask, fit_mask)
            trial = re.sub(r"[^A-Za-z0-9_.-]+", "_", frame.trial)
            out = OVERLAY_ROOT / f"overlay_{trial}_{frame.row}.png"
            if out.exists() or not cv2.imwrite(str(out), overlay):
                raise OSError(f"could not create calibration overlay: {out}")
            overlay_paths.append(str(out))
        result_doc = {
            "stage": "head_cam_calib", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "signature": signature,
            "original_pos_torso_m": pos0.astype(float).tolist(),
            "original_quat_torso_wxyz": quat0.astype(float).tolist(),
            "calibrated_pos_torso_m": calibrated_pos.astype(float).tolist(),
            "calibrated_quat_torso_wxyz": calibrated_quat.astype(float).tolist(),
            "delta_p_mm": (theta[:3] * 1000.0).astype(float).tolist(),
            "delta_r_deg": np.degrees(theta[3:]).astype(float).tolist(),
            "theta": theta.astype(float).tolist(),
            "K": matrix.astype(float).tolist(), "dist": distortion.astype(float).tolist(),
            "wide_render": {
                "camera": camera_model.WIDE_CAMERA, "width": camera_model.WIDE_WIDTH,
                "height": camera_model.WIDE_HEIGHT, "f_w_px": camera_model.FOCAL_WIDE_PX,
                "fovy_deg": camera_model.wide_fovy_degrees(),
                "principal_point": "center", "camera_axis_mapping": "OpenCV [x,y,z] -> MuJoCo [x,-y,-z]",
            },
            "map_outside_count": outside,
            "scores_px": {
                "J_native": j_native, "J_remap0": j_remap0,
                "J_fit": j_fit, "J_val": j_val,
                "J_val_per_frame": per_val, "validation_comparison": per_native,
            },
            "optimization": {
                "method": "Powell", "requested_start_count": len(selected_indices),
                "completed_start_count": len(records),
                "starts": [records[index] for index in sorted(records)],
                "selected_start": int(min(completed_this_run, key=lambda item: float(item[1].fun))[0]),
                "seed": 0, "bounds_position_m_axiswise": MAX_POSITION_M,
                "bounds_rotation_deg_axiswise": math.degrees(MAX_ROTATION_RAD),
            },
            "selection": selection,
            "overlays": overlay_paths,
            "wall_time_s": float(time.perf_counter() - stage_started),
        }
        CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CALIBRATION_PATH.open("x", encoding="utf-8") as stream:
            json.dump(result_doc, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"calibration_path": str(CALIBRATION_PATH), "scores_px": result_doc["scores_px"],
                          "delta_p_mm": result_doc["delta_p_mm"],
                          "delta_r_deg": result_doc["delta_r_deg"],
                          "wall_time_s": result_doc["wall_time_s"]}, ensure_ascii=False, indent=2), flush=True)
        return result_doc
    finally:
        native.close()
        wide.close()


def run_client_checks(calibration_path: Path = CALIBRATION_PATH) -> dict[str, Any]:
    if not calibration_path.is_file():
        raise FileNotFoundError(f"head camera calibration is missing: {calibration_path}")
    doc = json.loads(calibration_path.read_text(encoding="utf-8"))
    frame = _load_saved_validation_frame(doc["selection"])

    # C1: compare the pre-change native render to the client helper's `none` path.
    from boost.sim.mujoco.sim_eval_v2_common import compile_walk_model
    model, _contact = compile_walk_model("gray")
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), camera_model.WIDE_WIDTH)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), camera_model.WIDE_HEIGHT)
    data = mj.MjData(model)
    data.qpos[:] = model.qpos0
    for name, value in zip(JOINT_NAMES_29, frame.q29, strict=True):
        data.qpos[_joint_qpos_address(model, name)] = value
    q_closed, q_open = float(HAND_MAPPING["q_closed"]), float(HAND_MAPPING["q_open"])
    closed_m, open_m = float(DEX1_STROKE["closed_m"]), float(DEX1_STROKE["open_m"])
    target = float(np.clip(closed_m + (frame.grip_q - q_closed)
                           * (open_m - closed_m) / (q_open - q_closed),
                           min(closed_m, open_m), max(closed_m, open_m)))
    for finger in (1, 2):
        data.qpos[_joint_qpos_address(model, f"right_dex1_finger_joint_{finger}")] = target
        data.qpos[_joint_qpos_address(model, f"left_dex1_finger_joint_{finger}")] = open_m
    mj.mj_forward(model, data)
    baseline_renderer = mj.Renderer(model, height=480, width=640)
    none_camera = camera_model.HeadCameraRenderer(
        model, "none", calibration_path, legacy_renderer=baseline_renderer,
    )
    baseline_renderer.update_scene(data, camera=camera_model.NATIVE_CAMERA)
    baseline = np.asarray(baseline_renderer.render(), dtype=np.uint8)
    none_output = none_camera.render(data)
    c1_diff = int(np.max(np.abs(baseline.astype(np.int16) - none_output.astype(np.int16))))
    baseline_renderer.close()

    # C2: independently load the saved calibration into a gray client model and
    # compare one held-out frame's score with the same frame's stage score.
    calibrated = camera_model.HeadCameraRenderer(
        model, "auto" if calibration_path == CALIBRATION_PATH else str(calibration_path),
        CALIBRATION_PATH,
    )
    wide_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera_model.WIDE_CAMERA))
    pos0 = np.asarray(doc["original_pos_torso_m"], dtype=np.float64)
    quat0 = np.asarray(doc["original_quat_torso_wxyz"], dtype=np.float64)
    _set_wide_pose(model, wide_id, pos0, Rotation.from_quat(quat0, scalar_first=True),
                   np.asarray(doc["theta"], dtype=np.float64))
    mj.mj_forward(model, data)
    if calibrated.wide_renderer is None:
        raise RuntimeError("C2 calibration helper did not enable the wide renderer")
    calibrated.wide_renderer.enable_segmentation_rendering()
    _set_robot_configuration(model, data, frame.q29, frame.grip_q,
                             root_xyz=_robot_root_xyz(model))
    dt = frame.distance_transform
    mask = _segmentation(calibrated.wide_renderer, model, data,
                         camera_model.WIDE_CAMERA, _robot_geom_ids(model))
    remap_x, remap_y, outside = camera_model.make_remap()
    mask = camera_model.remap_mask(mask, remap_x, remap_y)
    c2_recomputed = _mask_cost(mask, dt)
    validation_scores = doc["scores_px"]["J_val_per_frame"]
    stored = next((item for item in validation_scores
                   if item["trial"] == frame.trial and int(item["row"]) == frame.row), None)
    if stored is None:
        raise ValueError("C2 selected validation frame is absent from calibration scores")
    c2_reference = float(stored["J"])
    c2_diff = abs(c2_recomputed - c2_reference)
    calibrated.close()
    c2_pass = c2_diff <= 0.5
    result = {
        "C1": {"pass": c1_diff == 0, "max_abs_byte_diff": c1_diff, "tolerance": 0},
        "C2": {"pass": c2_pass, "frame": _frame_dict(frame),
               "J_val_frame_recomputed_px": c2_recomputed,
               "J_val_frame_stage_px": c2_reference,
               "absolute_difference_px": c2_diff, "tolerance_px": 0.5,
               "aggregate_J_val_px": float(doc["scores_px"]["J_val"])},
        "map_outside_count": outside,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not result["C1"]["pass"] or not result["C2"]["pass"]:
        raise ValueError(f"head camera client check failed: {result}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-c0", action="store_true")
    parser.add_argument("--check-client", action="store_true")
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_PATH)
    parser.add_argument("--start-index", type=int, default=None,
                        help="run one 1-based Powell start, retaining its theta/J in starts.json")
    args = parser.parse_args()
    if args.check_c0 and args.check_client:
        parser.error("choose one check")
    if args.check_c0:
        run_c0()
    elif args.check_client:
        run_client_checks(args.calibration.expanduser().resolve())
    else:
        run_head_cam_calib(None if args.start_index is None else [args.start_index])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
