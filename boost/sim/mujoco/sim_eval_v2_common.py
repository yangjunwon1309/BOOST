"""Shared notebook-side setup for the offline MuJoCo evaluation v2."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mujoco as mj
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


REPO = Path(__file__).resolve().parents[3]
DATA_ROOT = Path("/media/yjw/Extreme SSD/box_parcel_orange")
PREP_ROOT = Path("/home/yjw/data/boost/derived/prep_v1")
V1_ROOT = PREP_ROOT / "policy_v1"
V2_ROOT = PREP_ROOT / "policy_v2"
SIM_EVAL_ROOT = PREP_ROOT / "sim_eval_v2"
ADAPTATION_ROOT = Path("/home/yjw/data/boost/sim_real_check/adaptation")
PAIRS_PATH = ADAPTATION_ROOT / "pairs.json"
SCENE_PATH = REPO / "boost/sim/mujoco/scene_29dof_with_dex1_box_parcel.xml"
GRAY_SCENE_PATH = REPO / "boost/sim/mujoco/scene_29dof_with_dex1_box_parcel_gray.xml"
ROBOT_XML_PATH = REPO / "boost/sim/mujoco/g1_29dof_with_dex1.xml"
ROBOT_URDF_PATH = REPO / "assets/robot/g1_29dof_with_dex1.urdf"
OBJECTS_PATH = REPO / "configs/perception/objects.yaml"
CAMERA_EXTRINSICS_PATH = REPO / "configs/perception/camera_extrinsics.yaml"
ARM_PD_PATH = REPO / "configs/sim/dreamwaq_g1_mujoco.yaml"
SIM_CONFIG_PATH = REPO / "configs/sim/mujoco_dex1.yaml"
HAND_CONFIG_PATH = REPO / "configs/hands/dex1_1.yaml"

JOINT_NAMES_29 = tuple((
    "left_hip_pitch_joint left_hip_roll_joint left_hip_yaw_joint left_knee_joint "
    "left_ankle_pitch_joint left_ankle_roll_joint right_hip_pitch_joint right_hip_roll_joint "
    "right_hip_yaw_joint right_knee_joint right_ankle_pitch_joint right_ankle_roll_joint "
    "waist_yaw_joint waist_roll_joint waist_pitch_joint left_shoulder_pitch_joint "
    "left_shoulder_roll_joint left_shoulder_yaw_joint left_elbow_joint left_wrist_roll_joint "
    "left_wrist_pitch_joint left_wrist_yaw_joint right_shoulder_pitch_joint "
    "right_shoulder_roll_joint right_shoulder_yaw_joint right_elbow_joint "
    "right_wrist_roll_joint right_wrist_pitch_joint right_wrist_yaw_joint"
).split())
RIGHT_ARM_JOINT_NAMES = tuple((
    "right_shoulder_pitch_joint right_shoulder_roll_joint right_shoulder_yaw_joint "
    "right_elbow_joint right_wrist_roll_joint right_wrist_pitch_joint right_wrist_yaw_joint"
).split())
LEFT_DEX_JOINT_NAMES = ("left_dex1_finger_joint_1", "left_dex1_finger_joint_2")
RIGHT_DEX_JOINT_NAMES = ("right_dex1_finger_joint_1", "right_dex1_finger_joint_2")
ARM_ACTUATOR_NAMES = tuple(name.removesuffix("_joint") for name in RIGHT_ARM_JOINT_NAMES)
BODY_Q_COLUMNS = tuple(f"q_{name}" for name in JOINT_NAMES_29)
ARM_COMMAND_COLUMNS = tuple(f"cmd_q_{name}" for name in RIGHT_ARM_JOINT_NAMES)

CAMERA_NAMES = ("head_camera_left", "right_wrist_camera")
BOX_TAG = np.eye(4, dtype=np.float64)
BOX_TAG[:3, :3] = Rotation.from_euler("z", -90.0, degrees=True).as_matrix()
BOX_TAG[:3, 3] = [0.671098937967, -0.000259552329, 0.76585]
TAG_CORNERS = 0.025 * np.asarray(
    [[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype=np.float64,
)
TAG_K = np.asarray(
    [[341.795947078, 0, 369.203311383], [0, 340.708398136, 210.146764792], [0, 0, 1]],
    dtype=np.float64,
)
TAG_D = np.asarray(
    [0.094049584969, -0.115406529761, 0.000798247666, 0.003372323242, 0.038475465611],
    dtype=np.float64,
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


def _tag_pose_candidates(corners: np.ndarray) -> list[tuple[np.ndarray, float]]:
    transformed = np.asarray([639.0, 479.0], dtype=np.float64) - np.asarray(corners, dtype=np.float64)
    _, rvecs, tvecs, errors = cv2.solvePnPGeneric(
        TAG_CORNERS, transformed.astype(np.float64), TAG_K, TAG_D,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    output = []
    for rvec, tvec, error in zip(rvecs, tvecs, np.ravel(errors)):
        xyz = np.asarray(tvec, dtype=np.float64).reshape(3)
        if xyz[2] > 0.0:
            output.append((_transform(cv2.Rodrigues(rvec)[0], xyz), float(error)))
    return output


class _PinModel:
    def __init__(self):
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(ROBOT_URDF_PATH))
        self.data = self.model.createData()
        self.joint_ids = {name: int(self.model.getJointId(name)) for name in JOINT_NAMES_29}
        if any(value == 0 for value in self.joint_ids.values()):
            raise RuntimeError("Pinocchio G1 URDF is missing one or more expected 29 joints")
        self.q_indices = np.asarray([
            int(self.model.joints[self.joint_ids[name]].idx_q) for name in JOINT_NAMES_29
        ], dtype=np.int64)
        self.torso_frame = int(self.model.getFrameId("torso_link"))
        self.hand_frame = int(self.model.getFrameId("right_dex1_base_link"))
        if self.torso_frame >= len(self.model.frames) or self.hand_frame >= len(self.model.frames):
            raise RuntimeError("Pinocchio model is missing torso_link or right_dex1_base_link")

    def _forward(self, q29: np.ndarray) -> np.ndarray:
        q = self.pin.neutral(self.model)
        q[self.q_indices] = np.asarray(q29, dtype=np.float64)
        self.pin.forwardKinematics(self.model, self.data, q)
        self.pin.updateFramePlacements(self.model, self.data)
        return q

    def frame(self, q29: np.ndarray, frame_id: int) -> np.ndarray:
        self._forward(q29)
        return np.asarray(self.data.oMf[frame_id].homogeneous, dtype=np.float64).copy()


def _pose_in_robot_base(q29: np.ndarray, frame: str, pin_model: _PinModel) -> np.ndarray:
    frame_id = pin_model.torso_frame if frame == "torso_link" else pin_model.hand_frame
    return pin_model.frame(q29, frame_id)


@dataclass
class InitialState:
    trial: str
    trial_number: int
    split: str
    pair_id: int
    start_elapsed_s: float
    head_sequence: int
    row: dict[str, str]
    q29: np.ndarray
    T_world_base: np.ndarray
    T_world_parcel: np.ndarray
    pair_base_position_error_m: float
    pair_parcel_position_error_m: float
    base_tag_reprojection_px: float
    parcel_tag_reprojection_px: float
    rows: list[dict[str, str]]
    start_row_index: int


def _decode_detections(path: Path) -> dict[int, dict[int, dict[str, Any]]]:
    result: dict[int, dict[int, dict[str, Any]]] = {}
    for item in read_rows(path):
        sequence = int(item["frame_sequence"])
        detections = json.loads(item["detections_json"])
        result[sequence] = {int(det["tag_id"]): det for det in detections}
    return result


def _world_transforms(q29: np.ndarray, row: dict[str, str], pair: dict[str, Any],
                      detections: dict[int, dict[int, dict[str, Any]]],
                      pin_model: _PinModel, objects: dict, camera_extrinsics: dict) -> tuple:
    sequence = int(pair["_head_sequence"])
    if sequence not in detections or not {0, 1}.issubset(detections[sequence]):
        raise RuntimeError(f"pair {pair.get('id')} has no tag 0/1 offline detections at {sequence}")
    T_base_torso = _pose_in_robot_base(q29, "torso_link", pin_model)
    head_camera = camera_extrinsics["head_camera"]["T_parent_cam"]
    T_torso_camera = np.eye(4, dtype=np.float64)
    T_torso_camera[:3, 3] = np.asarray(head_camera["xyz_m"], dtype=np.float64)
    T_torso_camera[:3, :3] = Rotation.from_quat(
        np.asarray(head_camera["quat_wxyz"], dtype=np.float64), scalar_first=True,
    ).as_matrix()
    T_base_camera = T_base_torso @ T_torso_camera

    box_candidates = _tag_pose_candidates(detections[sequence][0]["corners_px"])
    base_candidates = []
    for T_camera_box_tag, error in box_candidates:
        T_world_camera = BOX_TAG @ np.linalg.inv(T_camera_box_tag)
        T_world_base = T_world_camera @ np.linalg.inv(T_base_camera)
        rotvec_norm = float(Rotation.from_matrix(T_world_base[:3, :3]).magnitude())
        score = error + 1.4 * rotvec_norm + 2.0 * abs(float(T_world_base[2, 3]) - 0.78)
        if (-0.3 < T_world_base[0, 3] < 0.45 and abs(T_world_base[1, 3]) < 0.45
                and 0.55 < T_world_base[2, 3] < 1.02):
            base_candidates.append((score, T_world_base, error, T_world_camera))
    if not base_candidates:
        raise RuntimeError(f"pair {pair.get('id')} cannot reconstruct a valid base from the box tag")
    _, T_world_base_fit, box_error, T_world_camera = min(base_candidates, key=lambda value: value[0])
    pair_base = np.asarray(pair["pelvis_xyz_m"], dtype=np.float64)
    base_position_error = float(np.linalg.norm(T_world_base_fit[:3, 3] - pair_base))
    T_world_base = T_world_base_fit.copy()
    T_world_base[:3, 3] = pair_base

    parcel_config = objects["objects"]["parcel_orange"]["T_obj_tag"]
    T_object_tag = np.eye(4, dtype=np.float64)
    T_object_tag[:3, :3] = Rotation.from_quat(
        np.asarray(parcel_config["quat_wxyz"], dtype=np.float64), scalar_first=True,
    ).as_matrix()
    # build_pairs.py overwrites the tag translation with this site position after its render fit.
    T_object_tag[:3, 3] = [-0.00019278, 0.0048762, 0.05415417]
    parcel_candidates = []
    for T_camera_parcel_tag, error in _tag_pose_candidates(detections[sequence][1]["corners_px"]):
        T_world_tag = T_world_camera @ T_camera_parcel_tag
        T_world_parcel = T_world_tag @ np.linalg.inv(T_object_tag)
        if (error <= 2.5 and 0.28 < T_world_parcel[0, 3] < 1.60
                and abs(T_world_parcel[1, 3]) < 0.85 and 0.69 < T_world_parcel[2, 3] < 1.8):
            score = error + 0.30 * (1.0 - T_world_parcel[2, 2])
            parcel_candidates.append((score, T_world_parcel, error))
    if not parcel_candidates:
        raise RuntimeError(f"pair {pair.get('id')} cannot reconstruct a valid parcel from tag 1")
    _, T_world_parcel_fit, parcel_error = min(parcel_candidates, key=lambda value: value[0])
    pair_parcel = np.asarray(pair["parcel_xyz_m"], dtype=np.float64)
    parcel_position_error = float(np.linalg.norm(T_world_parcel_fit[:3, 3] - pair_parcel))
    T_world_parcel = T_world_parcel_fit.copy()
    T_world_parcel[:3, 3] = pair_parcel
    return (T_world_base, T_world_parcel, base_position_error, parcel_position_error,
            float(box_error), float(parcel_error))


def _trial_from_pair(pair: dict, split: dict, pin_model: _PinModel,
                     objects: dict, camera_extrinsics: dict) -> InitialState:
    trial = str(pair["trial"])
    trial_root = DATA_ROOT / trial
    rows = read_rows(trial_root / "data.csv")
    index_rows = read_rows(trial_root / "images_index.csv")
    head_paths = {str(item["file"]): int(item["sequence"]) for item in index_rows
                  if item["camera"] == "head"}
    head_file = str(pair["files"][0])
    if head_file not in head_paths:
        by_name = {Path(name).name: sequence for name, sequence in head_paths.items()}
        sequence = by_name.get(Path(head_file).name)
    else:
        sequence = head_paths[head_file]
    if sequence is None:
        raise RuntimeError(f"head image in pairs.json is missing from images_index.csv: {trial}/{head_file}")
    row_index = next((i for i, item in enumerate(rows)
                      if item.get("head_seq", "") and int(item["head_seq"]) == sequence), None)
    if row_index is None:
        raise RuntimeError(f"pairs.json head frame {sequence} has no matching data.csv row: {trial}")
    row = rows[row_index]
    q29 = np.asarray([float(row[column]) for column in BODY_Q_COLUMNS], dtype=np.float64)
    detections = _decode_detections(trial_root / "apriltag_head_offline.csv")
    pair_with_sequence = dict(pair)
    pair_with_sequence["_head_sequence"] = sequence
    T_world_base, T_world_parcel, base_error, parcel_error, box_px, parcel_px = _world_transforms(
        q29, row, pair_with_sequence, detections, pin_model, objects, camera_extrinsics,
    )
    names = split["train_trials"] if trial in split["train_trials"] else split["held_out_trials"]
    if trial not in names:
        raise RuntimeError(f"pair trial is missing from the saved v2 split: {trial}")
    number = int(trial.rsplit("_", 1)[1])
    return InitialState(
        trial=trial, trial_number=number,
        split="train" if trial in split["train_trials"] else "held_out",
        pair_id=int(pair["id"]), start_elapsed_s=float(row["elapsed_s"]),
        head_sequence=sequence, row=row, q29=q29, T_world_base=T_world_base,
        T_world_parcel=T_world_parcel, pair_base_position_error_m=base_error,
        pair_parcel_position_error_m=parcel_error, base_tag_reprojection_px=box_px,
        parcel_tag_reprojection_px=parcel_px, rows=rows, start_row_index=int(row_index),
    )


def load_initial_states() -> list[InitialState]:
    if not DATA_ROOT.is_dir():
        raise RuntimeError(f"required data root is not mounted: {DATA_ROOT}")
    if not PAIRS_PATH.is_file():
        raise RuntimeError(f"sim-real pair manifest is missing: {PAIRS_PATH}")
    split_path = V1_ROOT / "split.json"
    if not split_path.is_file():
        raise RuntimeError(f"policy_v1 split is missing: {split_path}")
    pairs = json.loads(PAIRS_PATH.read_text(encoding="utf-8"))
    with split_path.open(encoding="utf-8") as stream:
        split = json.load(stream)
    if len(pairs) != 90:
        raise RuntimeError(f"pairs.json expected 90 matched rows, got {len(pairs)}")
    first_open: dict[str, dict] = {}
    for item in pairs:
        if item.get("phase") != "early_open":
            continue
        trial = str(item["trial"])
        if trial not in first_open or float(item["elapsed_s"]) < float(first_open[trial]["elapsed_s"]):
            first_open[trial] = item
    if len(first_open) != 16:
        raise RuntimeError(f"pairs.json has no first early_open frame for {16-len(first_open)} trials")
    pin_model = _PinModel()
    objects = load_yaml(OBJECTS_PATH)
    camera_extrinsics = load_yaml(CAMERA_EXTRINSICS_PATH)
    return [
        _trial_from_pair(first_open[trial], split, pin_model, objects, camera_extrinsics)
        for trial in sorted(first_open, key=lambda value: int(value.rsplit("_", 1)[1]))
    ]


def _write_compile_xml(
    freeze_body: bool = True, *, scene_path: Path = SCENE_PATH,
    table_frame_local_offset: np.ndarray | None = None,
    table_dz: float = 0.0,
    fix_gray_right_flap: bool = False,
    include_wide_head_camera: bool = False,
) -> tuple[Path, Path, list[str], list[Path]]:
    robot_tree = ET.parse(ROBOT_XML_PATH)
    robot_root = robot_tree.getroot()
    # Older worktrees do not have these policy cameras in the tracked robot XML;
    # the current scene commit does. Validate existing definitions and only add
    # the missing cameras to this temporary compile copy.
    bodies = {element.get("name"): element for element in robot_root.iter("body")}
    camera_specs = {
        "torso_link": {
            "name": "head_camera_left",
            "pos": "0.092978839059 0.01753 0.465225339059",
            "quat": "0.659252482101 0.255707185749 -0.255707185749 -0.659252482101",
            "focalpixel": "341.795947078 340.708398136",
            "principalpixel": "-49.703311383 29.353235208",
            "resolution": "640 480",
            "sensorsize": "0.0064 0.0048",
        },
        "right_dex1_base_link": {
            "name": "right_wrist_camera",
            "pos": "0.068743 0 0.047476",
            "xyaxes": "0 -1 0 0.500001060363 0 0.866024791582",
            "focalpixel": "320.5116342 328.4650586",
            "principalpixel": "27.6015134 -34.59975187",
            "resolution": "640 480",
            "sensorsize": "0.0064 0.0048",
        },
    }
    for body_name, attributes in camera_specs.items():
        body = bodies.get(body_name)
        if body is None:
            raise RuntimeError(f"desktop camera mount body is absent from the laptop model: {body_name}")
        existing = [camera for camera in body.findall("camera")
                    if camera.get("name") == attributes["name"]]
        if len(existing) > 1:
            raise RuntimeError(f"robot XML has duplicate {attributes['name']} cameras on {body_name}")
        if existing:
            camera = existing[0]
            for key, expected_text in attributes.items():
                if key == "name":
                    continue
                actual_text = camera.get(key)
                if actual_text is None:
                    raise RuntimeError(f"{attributes['name']} is missing camera attribute {key}")
                try:
                    actual = np.asarray([float(value) for value in actual_text.split()], dtype=np.float64)
                    expected = np.asarray([float(value) for value in expected_text.split()], dtype=np.float64)
                except ValueError as exc:
                    raise RuntimeError(f"{attributes['name']} has non-numeric {key}: {actual_text!r}") from exc
                if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-9, rtol=0.0):
                    raise RuntimeError(
                        f"{attributes['name']} {key} differs from camera_specs: "
                        f"xml={actual_text!r}, expected={expected_text!r}"
                    )
        else:
            duplicate_elsewhere = [camera for camera in robot_root.iter("camera")
                                   if camera.get("name") == attributes["name"]]
            if duplicate_elsewhere:
                raise RuntimeError(f"{attributes['name']} exists on a different body in the robot XML")
            ET.SubElement(body, "camera", attributes)
    if include_wide_head_camera:
        torso = bodies.get("torso_link")
        native = next((camera for camera in torso.findall("camera")
                       if camera.get("name") == "head_camera_left"), None) if torso is not None else None
        if native is None:
            raise RuntimeError("wide head camera requires head_camera_left under torso_link")
        focal_wide = 341.7959
        wide_height = 620
        fovy = math.degrees(2.0 * math.atan((wide_height / 2.0) / focal_wide))
        attributes = {
            "name": "head_camera_left_wide", "pos": native.attrib["pos"],
            "quat": native.attrib["quat"], "fovy": f"{fovy:.12g}",
        }
        existing = [camera for camera in torso.findall("camera")
                    if camera.get("name") == attributes["name"]]
        if existing:
            if len(existing) != 1 or any(existing[0].get(key) != value
                                         for key, value in attributes.items()):
                raise RuntimeError("head_camera_left_wide differs from the required camera")
        else:
            ET.SubElement(torso, "camera", attributes)
    locked_joint_names: list[str] = []
    if freeze_body:
        equality = robot_root.find("equality")
        if equality is None:
            raise RuntimeError("G1 MuJoCo XML has no equality section")
        locked_joint_names = [
            name for name in (*JOINT_NAMES_29, *LEFT_DEX_JOINT_NAMES)
            if name not in RIGHT_ARM_JOINT_NAMES
        ]
        for name in locked_joint_names:
            ET.SubElement(equality, "joint", {
                "name": f"sim_eval_lock_{name}", "joint1": name,
                "polycoef": "0 0 0 0 0",
            })
        ET.SubElement(equality, "weld", {
            "name": "sim_eval_pelvis_weld", "body1": "world", "body2": "pelvis",
            "relpose": "0 0 0 1 0 0 0",
        })

    scene_path = Path(scene_path).resolve()
    if fix_gray_right_flap and scene_path != GRAY_SCENE_PATH.resolve():
        raise ValueError("gray right-flap adjustment is only valid for the gray scene")
    scene_tree = ET.parse(scene_path)
    scene_root = scene_tree.getroot()
    robot_temp = None
    scene_temp = None
    support_temps: list[Path] = []
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".xml", prefix="sim_eval_v2_robot_",
            dir=scene_path.parent, delete=False,
        ) as stream:
            robot_temp = Path(stream.name)
            robot_tree.write(stream, encoding="utf-8", xml_declaration=True)
        for element in scene_root.findall("include"):
            if Path(element.get("file", "")).name == ROBOT_XML_PATH.name:
                element.set("file", robot_temp.name)
                break
        else:
            raise RuntimeError("scene XML does not include the expected G1 Dex1 model")
        if table_frame_local_offset is not None or fix_gray_right_flap:
            local_offset = (np.asarray(table_frame_local_offset, dtype=np.float64)
                            if table_frame_local_offset is not None else np.zeros(3, dtype=np.float64))
            world_include = next((element for element in scene_root.findall("include")
                                  if Path(element.get("file", "")).name == "world.xml"), None)
            if world_include is None:
                raise RuntimeError("gray scene has no world.xml include for table adjustment")
            original_world = (scene_path.parent / world_include.get("file", "")).resolve()
            world_tree = ET.parse(original_world)
            world_root = world_tree.getroot()
            bodies = {element.get("name"): element for element in world_root.iter("body")}
            if table_frame_local_offset is not None:
                if local_offset.shape != (3,) or not np.all(np.isfinite(local_offset)):
                    raise ValueError("table frame offset must be a finite 3-vector")
                for body_name in ("fixed_worktable", "fixed_open_cardboard_box"):
                    body = bodies.get(body_name)
                    if body is None:
                        raise RuntimeError(f"world.xml is missing {body_name}")
                    position = np.fromstring(body.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
                    if position.shape != (3,):
                        raise RuntimeError(f"world.xml has invalid {body_name} position")
                    body.set("pos", " ".join(f"{value:.17g}" for value in position + local_offset))
                legs = [element for element in world_root.iter("geom")
                        if (element.get("name") or "").startswith("table_leg_")]
                if len(legs) != 4:
                    raise RuntimeError(f"world.xml must contain four table_leg_* geoms, got {len(legs)}")
                for geom in legs:
                    size = np.fromstring(geom.get("size", ""), sep=" ", dtype=np.float64)
                    position = np.fromstring(geom.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
                    if size.shape != (3,) or position.shape != (3,):
                        raise RuntimeError(f"world.xml has invalid {geom.get('name')} position/size")
                    size[2] += float(table_dz) / 2.0
                    if size[2] <= 0.0:
                        raise ValueError("table height adjustment would make a table leg non-positive")
                    geom.set("size", " ".join(f"{value:.17g}" for value in size))
                    geom.set("pos", " ".join(
                        f"{value:.17g}" for value in position - local_offset / 2.0
                    ))
            if fix_gray_right_flap:
                flap = bodies.get("box_flap_right_body")
                if flap is None:
                    raise RuntimeError("gray world.xml is missing box_flap_right_body")
                if len([geom for geom in flap.findall("geom")
                        if geom.get("name") in ("box_flap_right", "box_flap_right_visual")]) != 2:
                    raise RuntimeError("right box flap must retain both expected geoms")
                for joint in list(flap.findall("joint")):
                    if joint.get("name") == "box_flap_right_hinge":
                        flap.remove(joint)
                flap.set("pos", "0.1025 0 0.1135")
                flap.set("quat", "0.70710678 0 0.70710678 0")
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=".xml", prefix="sim_eval_v2_world_",
                dir=original_world.parent, delete=False,
            ) as stream:
                world_temp = Path(stream.name)
                support_temps.append(world_temp)
                world_tree.write(stream, encoding="utf-8", xml_declaration=True)
            world_include.set("file", Path(os.path.relpath(world_temp, scene_path.parent)).as_posix())
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".xml", prefix="sim_eval_v2_scene_",
            dir=scene_path.parent, delete=False,
        ) as stream:
            scene_temp = Path(stream.name)
            scene_tree.write(stream, encoding="utf-8", xml_declaration=True)
        return scene_temp, robot_temp, locked_joint_names, support_temps
    except Exception:
        if robot_temp is not None:
            robot_temp.unlink(missing_ok=True)
        if scene_temp is not None:
            scene_temp.unlink(missing_ok=True)
        for path in support_temps:
            path.unlink(missing_ok=True)
        raise


def configure_contact_model(model: mj.MjModel, profile: str) -> dict:
    if profile == "gray_native":
        finger_pad_names = ("right_dex1_finger_pad_1", "right_dex1_finger_pad_2")
        finger_pads = []
        for name in finger_pad_names:
            geom_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name))
            if geom_id < 0:
                raise RuntimeError(f"gray-native model is missing contact geom {name}")
            finger_pads.append({
                "name": name,
                "condim": int(model.geom_condim[geom_id]),
                "friction": model.geom_friction[geom_id].astype(float).tolist(),
                "solref": model.geom_solref[geom_id].astype(float).tolist(),
                "solimp": model.geom_solimp[geom_id].astype(float).tolist(),
                "margin": float(model.geom_margin[geom_id]),
                "radius": None,
            })
        flex_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "parcel_gray"))
        if flex_id < 0:
            raise RuntimeError("gray-native model has no parcel_gray flex")
        flex_values = {}
        for name, values in (
            ("condim", model.flex_condim), ("friction", model.flex_friction),
            ("solref", model.flex_solref), ("solimp", model.flex_solimp),
            ("margin", model.flex_margin), ("radius", model.flex_radius),
        ):
            value = np.asarray(values[flex_id])
            flex_values[name] = value.astype(float).tolist() if value.ndim else float(value)
        return {
            "profile": "gray_native", "mutated": False,
            "cone": "elliptic" if model.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC else "pyramidal",
            "noslip_iterations": int(model.opt.noslip_iterations),
            "right_finger_pad_values": finger_pads,
            "parcel_gray_flex_id": flex_id,
            "parcel_gray_flex_values": flex_values,
        }
    if profile not in ("v0", "soft"):
        raise ValueError(f"unknown contact profile: {profile}")
    changed = []
    targets = []
    parcel_body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "parcel_orange")
    right_fingers = {
        mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_finger_link_1"),
        mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_finger_link_2"),
    }
    if parcel_body < 0 or min(right_fingers) < 0:
        raise RuntimeError("sim model is missing parcel or right Dex1 finger bodies")
    if profile == "soft":
        model.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        model.opt.noslip_iterations = 0
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        if body_id not in right_fingers | {parcel_body}:
            continue
        if int(model.geom_contype[geom_id]) == 0 and int(model.geom_conaffinity[geom_id]) == 0:
            continue
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, geom_id) or f"geom_{geom_id}"
        before = {
            "condim": int(model.geom_condim[geom_id]),
            "friction": model.geom_friction[geom_id].astype(float).tolist(),
            "solref": model.geom_solref[geom_id].astype(float).tolist(),
            "solimp": model.geom_solimp[geom_id].astype(float).tolist(),
            "margin": float(model.geom_margin[geom_id]),
        }
        if profile == "soft":
            model.geom_condim[geom_id] = 6
            model.geom_friction[geom_id] = [1.5, 0.02, 0.002]
            model.geom_solref[geom_id] = [0.02, 1.0]
            model.geom_solimp[geom_id] = [0.8, 0.95, 0.003, 0.5, 2.0]
            model.geom_margin[geom_id] = 0.002
        after = {
            "condim": int(model.geom_condim[geom_id]),
            "friction": model.geom_friction[geom_id].astype(float).tolist(),
            "solref": model.geom_solref[geom_id].astype(float).tolist(),
            "solimp": model.geom_solimp[geom_id].astype(float).tolist(),
            "margin": float(model.geom_margin[geom_id]),
        }
        entry = {"name": name, "before": before, "after": after}
        targets.append(entry)
        if before != after:
            changed.append(entry)
    if not targets:
        raise RuntimeError("soft contact profile found no collision geoms to change")
    cone = "elliptic" if model.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC else "pyramidal"
    return {"profile": profile, "target_geom_values": targets, "changed_geoms": changed,
            "cone": cone, "noslip_iterations": int(model.opt.noslip_iterations)}


def compile_model(
    profile: str, freeze_body: bool = True, *, scene_path: Path = SCENE_PATH,
    table_frame_local_offset: np.ndarray | None = None,
    table_dz: float = 0.0,
    fix_gray_right_flap: bool = False,
    include_wide_head_camera: bool = False,
) -> tuple[mj.MjModel, dict, list[str]]:
    scene_path = Path(scene_path).resolve()
    scene_temp, robot_temp, locked_joints, support_temps = _write_compile_xml(
        freeze_body=freeze_body, scene_path=scene_path,
        table_frame_local_offset=table_frame_local_offset, table_dz=table_dz,
        fix_gray_right_flap=fix_gray_right_flap,
        include_wide_head_camera=include_wide_head_camera,
    )
    try:
        model = mj.MjModel.from_xml_path(str(scene_temp))
    finally:
        scene_temp.unlink(missing_ok=True)
        robot_temp.unlink(missing_ok=True)
        for path in support_temps:
            path.unlink(missing_ok=True)
    if include_wide_head_camera:
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 880)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), 620)
    contact = configure_contact_model(model, profile)
    required = [*CAMERA_NAMES, "table_overview"]
    camera_ids = {name: int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, name)) for name in required}
    contact["available_cameras"] = {
        mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, index) or "": index
        for index in range(model.ncam)
    }
    contact["missing_policy_cameras"] = [name for name in CAMERA_NAMES if camera_ids[name] < 0]
    contact["video_camera"] = "table_overview" if camera_ids["table_overview"] >= 0 else None
    contact["video_camera_id"] = camera_ids["table_overview"]
    if camera_ids["table_overview"] < 0:
        raise RuntimeError("sim scene has no table_overview camera for S1 videos")
    return model, contact, locked_joints


def compile_walk_model(scene: str = "orange", table_dz: float = 0.0) -> tuple[mj.MjModel, dict]:
    """Compile a walk scene, optionally translating the gray table and box in world Z."""
    if scene not in ("orange", "gray"):
        raise ValueError("scene must be orange or gray")
    table_dz = float(table_dz)
    if not np.isfinite(table_dz):
        raise ValueError("table_dz must be finite")
    if scene == "orange" and table_dz != 0.0:
        raise ValueError("table_dz is only supported for the gray scene")
    scene_path = SCENE_PATH if scene == "orange" else GRAY_SCENE_PATH
    profile = "soft" if scene == "orange" else "gray_native"
    local_offset = None
    if scene == "gray" and table_dz != 0.0:
        baseline, _, _ = compile_model(
            profile, freeze_body=False, scene_path=scene_path,
            include_wide_head_camera=(scene == "gray"),
        )
        baseline_data = mj.MjData(baseline)
        mj.mj_forward(baseline, baseline_data)
        frame_id = int(mj.mj_name2id(baseline, mj.mjtObj.mjOBJ_BODY, "measured_table_frame"))
        if frame_id < 0:
            raise RuntimeError("gray scene is missing measured_table_frame")
        frame_rotation = np.asarray(baseline_data.xmat[frame_id], dtype=np.float64).reshape(3, 3)
        local_offset = frame_rotation.T @ np.asarray([0.0, 0.0, table_dz], dtype=np.float64)
        del baseline_data, baseline
    model, contact, locked_joints = compile_model(
        profile, freeze_body=False, scene_path=scene_path,
        table_frame_local_offset=local_offset, table_dz=table_dz,
        fix_gray_right_flap=(scene == "gray"),
        include_wide_head_camera=(scene == "gray"),
    )
    if locked_joints:
        raise RuntimeError("walk model unexpectedly contains body-lock joints")
    equality_names = [
        mj.mj_id2name(model, mj.mjtObj.mjOBJ_EQUALITY, index) or ""
        for index in range(model.neq)
    ]
    if any(name.startswith("sim_eval_lock_") or name == "sim_eval_pelvis_weld"
           for name in equality_names):
        raise RuntimeError("walk model unexpectedly contains v3 evaluation equalities")
    if scene == "gray":
        if int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "parcel_gray")) < 0:
            raise RuntimeError("gray walk model has no parcel_gray flex")
        if any(int(model.eq_type[index]) == int(mj.mjtEq.mjEQ_WELD)
               for index in range(model.neq)):
            raise RuntimeError("gray walk model unexpectedly contains a weld")
    contact["table_dz_m"] = table_dz
    return model, contact


def _compile_walk_model_from_hello(hello: dict[str, Any]) -> tuple[mj.MjModel, dict, float]:
    """Compile the same walk scene/configuration advertised by a simulator hello."""
    if not isinstance(hello, dict) or hello.get("scene") not in ("orange", "gray"):
        raise ValueError("simulator hello must identify an orange or gray scene")
    if "table_dz_m" not in hello:
        raise ValueError("simulator hello is missing table_dz_m")
    table_dz = float(hello["table_dz_m"])
    if not np.isfinite(table_dz):
        raise ValueError("simulator hello has a non-finite table_dz_m")
    model, contact = compile_walk_model(str(hello["scene"]), table_dz=table_dz)
    return model, contact, table_dz


def model_signature(model: mj.MjModel) -> str:
    """Hash the compiled dimensions, object names, timestep, and contact values."""
    payload = {
        "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
        "nbody": int(model.nbody), "ngeom": int(model.ngeom), "ncam": int(model.ncam),
        "timestep": float(model.opt.timestep), "cone": int(model.opt.cone),
        "bodies": [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, i) or ""
                   for i in range(model.nbody)],
        "body_pos": model.body_pos.tolist(),
        "body_quat": model.body_quat.tolist(),
        "geoms": [mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, i) or ""
                  for i in range(model.ngeom)],
        "geom_pos": model.geom_pos.tolist(),
        "geom_quat": model.geom_quat.tolist(),
        "geom_size": model.geom_size.tolist(),
        "joints": [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i) or ""
                   for i in range(model.njnt)],
        "cameras": [mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, i) or ""
                    for i in range(model.ncam)],
        "geom_params": [
            {
                "condim": int(model.geom_condim[i]),
                "friction": model.geom_friction[i].tolist(),
                "solref": model.geom_solref[i].tolist(),
                "solimp": model.geom_solimp[i].tolist(),
                "margin": float(model.geom_margin[i]),
            }
            for i in range(model.ngeom)
        ],
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _joint_qpos_address(model: mj.MjModel, name: str) -> int:
    joint_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name))
    if joint_id < 0:
        raise RuntimeError(f"MuJoCo model is missing joint {name}")
    return int(model.jnt_qposadr[joint_id])


def _joint_dof_address(model: mj.MjModel, name: str) -> int:
    joint_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name))
    return int(model.jnt_dofadr[joint_id])


def _actuator_id(model: mj.MjModel, name: str) -> int:
    actuator_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, name))
    if actuator_id < 0:
        raise RuntimeError(f"MuJoCo model is missing actuator {name}")
    return actuator_id


def _configure_equalities(model: mj.MjModel, data: mj.MjData,
                          state: InitialState, locked_joints: list[str]) -> dict:
    free_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "floating_base_joint"))
    if free_id < 0:
        raise RuntimeError("MuJoCo model is missing floating_base_joint")
    root_address = int(model.jnt_qposadr[free_id])
    quat_wxyz = Rotation.from_matrix(state.T_world_base[:3, :3]).as_quat(scalar_first=True)
    # The weld row stores the desired body2 pose relative to body1 in columns 0:7.
    weld_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_EQUALITY, "sim_eval_pelvis_weld"))
    if weld_id < 0:
        raise RuntimeError("MuJoCo model is missing the runtime pelvis weld")
    model.eq_data[weld_id, :7] = np.concatenate((state.T_world_base[:3, 3], quat_wxyz))
    locked_values = dict(zip(JOINT_NAMES_29, state.q29.tolist()))
    locked_values.update({
        "left_dex1_finger_joint_1": float(state.row["dex1_left_q"]),
        "left_dex1_finger_joint_2": float(state.row["dex1_left_q"]),
    })
    hand_config = load_yaml(HAND_CONFIG_PATH)
    sim_config = load_yaml(SIM_CONFIG_PATH)
    dex1_mapping = hand_config["mapping"]
    dex1_closed_rad = float(dex1_mapping["q_closed"])
    dex1_open_rad = float(dex1_mapping["q_open"])
    stroke = sim_config["dex1_stroke"]
    closed_m = float(stroke["closed_m"])
    open_m = float(stroke["open_m"])
    meters_per_rad = (open_m - closed_m) / (dex1_open_rad - dex1_closed_rad)
    for side in ("left", "right"):
        motor_q = float(state.row[f"dex1_{side}_q"])
        target = closed_m + (motor_q - dex1_closed_rad) * meters_per_rad
        target = float(np.clip(target, closed_m, open_m))
        for joint_name in (f"{side}_dex1_finger_joint_1", f"{side}_dex1_finger_joint_2"):
            locked_values[joint_name] = target
    for joint_name in locked_joints:
        equality_id = int(mj.mj_name2id(
            model, mj.mjtObj.mjOBJ_EQUALITY, f"sim_eval_lock_{joint_name}",
        ))
        if equality_id < 0:
            raise RuntimeError(f"MuJoCo model lacks equality constraint for {joint_name}")
        model.eq_data[equality_id, 0] = float(locked_values[joint_name])
        model.eq_data[equality_id, 1:5] = 0.0
    data.eq_active[:] = 1
    return {"root_qpos_address": root_address, "weld_equality_id": weld_id,
            "joint_lock_count": len(locked_joints)}


def initialize_data(model: mj.MjModel, data: mj.MjData, state: InitialState,
                    locked_joints: list[str]) -> dict:
    mj.mj_resetData(model, data)
    data.qpos[:] = model.qpos0
    lock_info = _configure_equalities(model, data, state, locked_joints)
    root = lock_info["root_qpos_address"]
    data.qpos[root:root + 3] = state.T_world_base[:3, 3]
    data.qpos[root + 3:root + 7] = Rotation.from_matrix(
        state.T_world_base[:3, :3],
    ).as_quat(scalar_first=True)
    for name, q in zip(JOINT_NAMES_29, state.q29):
        data.qpos[_joint_qpos_address(model, name)] = q
    parcel_joint = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "parcel_orange_free"))
    if parcel_joint < 0:
        raise RuntimeError("MuJoCo model is missing parcel_orange_free")
    parcel_q = int(model.jnt_qposadr[parcel_joint])
    data.qpos[parcel_q:parcel_q + 3] = state.T_world_parcel[:3, 3]
    data.qpos[parcel_q + 3:parcel_q + 7] = Rotation.from_matrix(
        state.T_world_parcel[:3, :3],
    ).as_quat(scalar_first=True)
    hand_config = load_yaml(HAND_CONFIG_PATH)
    sim_config = load_yaml(SIM_CONFIG_PATH)
    mapping = hand_config["mapping"]
    stroke = sim_config["dex1_stroke"]
    scale = (float(stroke["open_m"]) - float(stroke["closed_m"])) / (
        float(mapping["q_open"]) - float(mapping["q_closed"])
    )
    for side in ("left", "right"):
        target = float(stroke["closed_m"]) + (
            float(state.row[f"dex1_{side}_q"]) - float(mapping["q_closed"])
        ) * scale
        for finger in (1, 2):
            name = f"{side}_dex1_finger_joint_{finger}"
            data.qpos[_joint_qpos_address(model, name)] = np.clip(
                target, float(stroke["closed_m"]), float(stroke["open_m"]),
            )
    mj.mj_forward(model, data)
    return lock_info


def contact_profile_record(model: mj.MjModel, contact: dict) -> dict:
    hand_cfg = load_yaml(SIM_CONFIG_PATH)
    right_actuator = _actuator_id(model, "right_dex1_motor")
    parcel_body = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "parcel_orange"))
    return {
        **contact,
        "parcel_mass_kg": float(model.body_mass[parcel_body]),
        "dex1_actuator": {
            "name": "right_dex1_motor",
            "kp": float(hand_cfg["hand_pd"]["kp"]),
            "kd": float(hand_cfg["hand_pd"]["kd"]),
            "forcerange_nm": model.actuator_ctrlrange[right_actuator].astype(float).tolist(),
            "native_forcerange_nm": model.actuator_forcerange[right_actuator].astype(float).tolist(),
            "native_forcelimited": bool(model.actuator_forcelimited[right_actuator]),
            "joint_actuatorfrcrange": model.jnt_actfrcrange[
                int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, RIGHT_DEX_JOINT_NAMES[0]))
            ].astype(float).tolist(),
        },
    }


def set_qpos_body(model: mj.MjModel, data: mj.MjData, body_name: str,
                  transform: np.ndarray) -> None:
    body_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_name))
    if body_id < 0:
        raise RuntimeError(f"MuJoCo model is missing body {body_name}")
    # This helper is for reporting only; MuJoCo body world poses are in mjData.
    _ = data, transform, body_id


def transform_error(reference: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    position = float(np.linalg.norm(reference[:3, 3] - actual[:3, 3]))
    rotation = float(Rotation.from_matrix(reference[:3, :3].T @ actual[:3, :3]).magnitude())
    return position, rotation


def pin_fk_world(pin_model: _PinModel, state: InitialState) -> np.ndarray:
    return state.T_world_base @ pin_model.frame(state.q29, pin_model.hand_frame)


def mujoco_body_pose(model: mj.MjModel, data: mj.MjData, name: str) -> np.ndarray:
    body_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name))
    if body_id < 0:
        raise RuntimeError(f"MuJoCo model is missing body {name}")
    return _transform(data.xmat[body_id].reshape(3, 3).copy(), data.xpos[body_id].copy())


def _arm_gains() -> tuple[np.ndarray, np.ndarray]:
    config = load_yaml(ARM_PD_PATH)
    kp = np.asarray(config["kps"], dtype=np.float64)[22:29]
    kd = np.asarray(config["kds"], dtype=np.float64)[22:29]
    if kp.shape != (7,) or kd.shape != (7,):
        raise RuntimeError("existing G1 simulation config does not provide seven right-arm gains")
    return kp, kd


def arm_pd_control(model: mj.MjModel, data: mj.MjData, target_q: np.ndarray) -> None:
    kp, kd = _arm_gains()
    for index, joint_name in enumerate(RIGHT_ARM_JOINT_NAMES):
        actuator_id = _actuator_id(model, ARM_ACTUATOR_NAMES[index])
        qpos = _joint_qpos_address(model, joint_name)
        dof = _joint_dof_address(model, joint_name)
        torque = kp[index] * (float(target_q[index]) - data.qpos[qpos]) - kd[index] * data.qvel[dof]
        lo, hi = model.actuator_ctrlrange[actuator_id]
        data.ctrl[actuator_id] = np.clip(torque, lo, hi)


def dex1_control(model: mj.MjModel, data: mj.MjData, command_q: float) -> None:
    hand_config = load_yaml(HAND_CONFIG_PATH)
    sim_config = load_yaml(SIM_CONFIG_PATH)
    mapping = hand_config["mapping"]
    stroke = sim_config["dex1_stroke"]
    target = float(stroke["closed_m"]) + (
        float(command_q) - float(mapping["q_closed"])
    ) * ((float(stroke["open_m"]) - float(stroke["closed_m"])) /
         (float(mapping["q_open"]) - float(mapping["q_closed"])))
    target = float(np.clip(target, float(stroke["closed_m"]), float(stroke["open_m"])))
    kp = float(sim_config["hand_pd"]["kp"])
    kd = float(sim_config["hand_pd"]["kd"])
    joint_name = RIGHT_DEX_JOINT_NAMES[0]
    actuator_id = _actuator_id(model, "right_dex1_motor")
    qpos = _joint_qpos_address(model, joint_name)
    dof = _joint_dof_address(model, joint_name)
    torque = kp * (target - data.qpos[qpos]) - kd * data.qvel[dof]
    lo, hi = model.actuator_ctrlrange[actuator_id]
    data.ctrl[actuator_id] = np.clip(torque, lo, hi)


def command_at_time(rows: list[dict[str, str]], start_index: int,
                    absolute_time: float) -> tuple[np.ndarray, float]:
    times = np.asarray([float(row["elapsed_s"]) for row in rows], dtype=np.float64)
    arm = np.full((len(rows), 7), np.nan, dtype=np.float64)
    grip = np.full(len(rows), np.nan, dtype=np.float64)
    for index, row in enumerate(rows):
        try:
            arm[index] = [float(row[key]) for key in ARM_COMMAND_COLUMNS]
            grip[index] = float(row["dex1_right_cmd_q"])
            valid = row.get("arm_cmd_valid", "1") == "1" and row.get("dex1_right_cmd_valid", "1") == "1"
            if not valid:
                arm[index] = np.nan
                grip[index] = np.nan
        except (ValueError, KeyError):
            continue
    valid_rows = np.flatnonzero(np.isfinite(times) & np.all(np.isfinite(arm), axis=1) & np.isfinite(grip))
    valid_rows = valid_rows[valid_rows >= start_index]
    if len(valid_rows) < 2:
        raise RuntimeError("trial has fewer than two valid recorded right-arm/Dex1 command rows after start")
    valid_times = times[valid_rows]
    target_arm = np.asarray([
        np.interp(absolute_time, valid_times, arm[valid_rows, col]) for col in range(7)
    ], dtype=np.float64)
    target_grip = float(np.interp(absolute_time, valid_times, grip[valid_rows]))
    return target_arm, target_grip


def model_configuration_record(model: mj.MjModel, profile: dict) -> dict:
    dt = float(model.opt.timestep)
    return {
        "scene": str(SCENE_PATH.relative_to(REPO)),
        "profile": profile,
        "physics_timestep_s": dt,
        "control_hz": 25,
        "max_control_cycles": 750,
        "frozen_dofs": [*([name for name in JOINT_NAMES_29 if name not in RIGHT_ARM_JOINT_NAMES]),
                        *LEFT_DEX_JOINT_NAMES],
        "active_dofs": [*RIGHT_ARM_JOINT_NAMES, *RIGHT_DEX_JOINT_NAMES],
        "arm_kp": _arm_gains()[0].astype(float).tolist(),
        "arm_kd": _arm_gains()[1].astype(float).tolist(),
    }

