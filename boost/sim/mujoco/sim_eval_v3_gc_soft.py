"""Sequential, health-monitored GC v2 MuJoCo evaluation with soft contact."""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from boost.perception.image_graph_theia_t.embedding import (
    EXPECTED_FEATURE_DIM,
    TOKEN_COUNT,
    _prepare_image,
    _read_image_index,
    _safe_image_path,
    load_theia_model,
    pool_spatial_tokens,
)
from boost.perception.image_graph_theia_t.common import OUTPUT_ROOT as IMAGE_GRAPH_ROOT
from boost.perception.image_graph_theia_t.graph_right import _link_rows
from boost.perception.policy_learning.flow_model import flow_sample
from boost.perception.policy_learning.ik import G1Dex1Model
from boost.perception.policy_learning.v2_dataset import NORM_PATH, ROWS_PATH
from boost.perception.policy_learning.v2_runtime import (
    _load_norm,
    _load_policy,
    _state_from_pooled,
)
from boost.perception.policy_learning.v2_common import V2_ROOT
from boost.sim.mujoco.sim_eval_v2_common import (
    ARM_ACTUATOR_NAMES,
    ARM_PD_PATH,
    BODY_Q_COLUMNS,
    CAMERA_NAMES,
    DATA_ROOT,
    HAND_CONFIG_PATH,
    JOINT_NAMES_29,
    PAIRS_PATH,
    PREP_ROOT,
    RIGHT_ARM_JOINT_NAMES,
    SIM_CONFIG_PATH,
    _PinModel,
    _actuator_id,
    _joint_dof_address,
    _joint_qpos_address,
    compile_model,
    contact_profile_record,
    initialize_data,
    load_initial_states,
    load_yaml,
    model_configuration_record,
    mujoco_body_pose,
    pin_fk_world,
    read_rows,
    transform_error,
)
from boost.sim.mujoco.sim_eval_v2_s1 import _run_rest_check

from .sim_eval_v3_runtime import (
    GpuHealthMonitor,
    gpu_sample,
    preflight_gpu_and_kernel,
    process_rss_bytes,
    write_json_atomic,
)


OUTPUT_ROOT = PREP_ROOT / "sim_eval_v3_gc_soft"
EPISODES_ROOT = OUTPUT_ROOT / "episodes"
VIDEOS_ROOT = OUTPUT_ROOT / "videos"
HARD_CHECKS_PATH = OUTPUT_ROOT / "hard_checks.json"
RUN_SUMMARY_PATH = OUTPUT_ROOT / "run_summary.json"
INTERMEDIATE_REPORT_PATH = OUTPUT_ROOT / "intermediate_report.md"
REPORT_PATH = Path(__file__).resolve().parents[3] / "docs/reports/boost_sim_eval_v3_gc_soft.md"

PROFILE = "soft"
CONTROL_HZ = 25
CONTROL_DT = 1.0 / CONTROL_HZ
PHYSICS_DT = 0.002
PHYSICS_STEPS_PER_CYCLE = round(CONTROL_DT / PHYSICS_DT)
MAX_CYCLES = 750
GC_INTERVAL_CYCLES = 5
LIFT_THRESHOLD_M = 0.03
SUCCESS_OPEN_SECONDS = 1.0
VIDEO_EPISODE_INDICES = {0, 8}
INPUT_CHECK_PAIR_IDS = {0, 1, 2, 3}
GC_CHECKPOINT = V2_ROOT / "gc/ema_100000.pt"
GC_Z_DIM = 7
GC_CONDITION_DIM = 164
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 480
VIDEO_FPS = 25


class HardCheckFailure(RuntimeError):
    def __init__(self, name: str, result: dict[str, Any]):
        self.name = name
        self.result = result
        super().__init__(f"hard check failed: {name}")


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot encode {type(value).__name__}")


def _atomic_replace_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_replace_json(path: Path, value: dict[str, Any]) -> None:
    _atomic_replace_text(path, json.dumps(
        value, ensure_ascii=False, indent=2, default=_jsonable, allow_nan=False,
    ) + "\n")


def _percentiles(values: list[float] | np.ndarray, points=(50, 90)) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    return {f"p{point}": float(np.percentile(array, point)) if len(array) else None
            for point in points} | {"count": int(len(array))}


def _rotation_r6(rotation: np.ndarray) -> np.ndarray:
    return np.swapaxes(np.asarray(rotation, dtype=np.float64)[:, :2], 0, 1).reshape(6)


def _joint_vector(model: mj.MjModel, data: mj.MjData, names: tuple[str, ...], *, velocity: bool) -> np.ndarray:
    if velocity:
        return np.asarray([data.qvel[_joint_dof_address(model, name)] for name in names], dtype=np.float64)
    return np.asarray([data.qpos[_joint_qpos_address(model, name)] for name in names], dtype=np.float64)


def _q29_from_sim(model: mj.MjModel, data: mj.MjData) -> np.ndarray:
    return _joint_vector(model, data, JOINT_NAMES_29, velocity=False)


def _surface_geom_ids(model: mj.MjModel) -> tuple[list[int], list[int]]:
    base_body = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
    parcel_body = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "parcel_orange"))
    if base_body < 0 or parcel_body < 0:
        raise RuntimeError("sim model lacks right_dex1_base_link or parcel_orange")
    base_geoms = [index for index in range(model.ngeom)
                  if int(model.geom_bodyid[index]) == base_body
                  and (int(model.geom_contype[index]) != 0 or int(model.geom_conaffinity[index]) != 0)]
    parcel_geoms = [index for index in range(model.ngeom)
                    if int(model.geom_bodyid[index]) == parcel_body
                    and (int(model.geom_contype[index]) != 0 or int(model.geom_conaffinity[index]) != 0)]
    if not base_geoms or not parcel_geoms:
        raise RuntimeError(f"surface-distance geoms missing: base={base_geoms}, parcel={parcel_geoms}")
    return base_geoms, parcel_geoms


def _surface_distance(model: mj.MjModel, data: mj.MjData,
                      base_geoms: list[int], parcel_geoms: list[int]) -> float:
    distances = []
    fromto = np.zeros(6, dtype=np.float64)
    for base_geom in base_geoms:
        for parcel_geom in parcel_geoms:
            distances.append(float(mj.mj_geomDistance(
                model, data, base_geom, parcel_geom, 10.0, fromto,
            )))
    if not distances or not np.all(np.isfinite(distances)):
        raise RuntimeError("MuJoCo returned no finite Dex1-base/parcel surface distance")
    return min(distances)


def _finger_center_and_parcel_center(model: mj.MjModel, data: mj.MjData) -> tuple[np.ndarray, np.ndarray]:
    finger_ids = [int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)) for name in (
        "right_dex1_finger_link_1", "right_dex1_finger_link_2",
    )]
    parcel_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "parcel_orange"))
    if min(finger_ids) < 0 or parcel_id < 0:
        raise RuntimeError("sim model lacks Dex1 finger or parcel body")
    finger_center = (data.xpos[finger_ids[0]] + data.xpos[finger_ids[1]]) * 0.5
    return finger_center.copy(), data.xpos[parcel_id].copy()


def _contact_statistics(model: mj.MjModel, data: mj.MjData,
                        finger_body_ids: set[int], parcel_body_id: int) -> tuple[int, float]:
    count = 0
    max_normal_force = 0.0
    force = np.zeros(6, dtype=np.float64)
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        body1 = int(model.geom_bodyid[int(contact.geom1)])
        body2 = int(model.geom_bodyid[int(contact.geom2)])
        if ((body1 in finger_body_ids and body2 == parcel_body_id)
                or (body2 in finger_body_ids and body1 == parcel_body_id)):
            count += 1
            mj.mj_contactForce(model, data, contact_index, force)
            max_normal_force = max(max_normal_force, abs(float(force[0])))
    return count, max_normal_force


def _proprio_from_sim(model: mj.MjModel, data: mj.MjData,
                      hand_config: dict, sim_config: dict) -> np.ndarray:
    arm_q = _joint_vector(model, data, RIGHT_ARM_JOINT_NAMES, velocity=False)
    arm_dq = _joint_vector(model, data, RIGHT_ARM_JOINT_NAMES, velocity=True)
    waist_names = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
    waist_q = _joint_vector(model, data, waist_names, velocity=False)
    dex_joint = "right_dex1_finger_joint_1"
    dex_qpos = float(data.qpos[_joint_qpos_address(model, dex_joint)])
    dex_dq = float(data.qvel[_joint_dof_address(model, dex_joint)])
    mapping = hand_config["mapping"]
    stroke = sim_config["dex1_stroke"]
    q_closed = float(mapping["q_closed"])
    q_open = float(mapping["q_open"])
    closed_m = float(stroke["closed_m"])
    open_m = float(stroke["open_m"])
    metres_per_rad = (open_m - closed_m) / (q_open - q_closed)
    dex_q = q_closed + (dex_qpos - closed_m) / metres_per_rad
    dex_qd = dex_dq / metres_per_rad

    pelvis_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    hand_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
    if pelvis_id < 0 or hand_id < 0:
        raise RuntimeError("sim model lacks pelvis or right Dex1 base")
    pelvis_rotation = data.xmat[pelvis_id].reshape(3, 3)
    hand_rotation = data.xmat[hand_id].reshape(3, 3)
    hand_position = pelvis_rotation.T @ (data.xpos[hand_id] - data.xpos[pelvis_id])
    hand_local_rotation = pelvis_rotation.T @ hand_rotation
    values = np.r_[arm_q, arm_dq, waist_q, dex_q, dex_qd, hand_position,
                   _rotation_r6(hand_local_rotation)].astype(np.float32)
    if values.shape != (28,) or not np.all(np.isfinite(values)):
        raise RuntimeError(f"sim proprioception is invalid: shape={values.shape}")
    return values


def _render_rgb(renderer: mj.Renderer, data: mj.MjData, camera: str) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    frame = np.asarray(renderer.render(), dtype=np.uint8)
    if frame.shape != (480, 640, 3):
        raise RuntimeError(f"unexpected {camera} render shape: {frame.shape}")
    return frame


def _encode_theia_pair(model, head_rgb: np.ndarray, wrist_rgb: np.ndarray) -> dict[str, np.ndarray]:
    resized = [
        cv2.resize(head_rgb, (224, 224), interpolation=cv2.INTER_AREA),
        cv2.resize(wrist_rgb, (224, 224), interpolation=cv2.INTER_AREA),
    ]
    tensor = torch.from_numpy(np.stack(resized)).to(device="cuda", dtype=torch.uint8)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        tokens = model.forward_feature(tensor)
    if tokens.ndim != 3 or tuple(tokens.shape[:2]) != (2, TOKEN_COUNT):
        raise RuntimeError(f"Theia token shape differs: {tuple(tokens.shape)}")
    if int(tokens.shape[2]) != EXPECTED_FEATURE_DIM:
        raise RuntimeError(f"Theia token dimension differs: {tokens.shape[2]}")
    pooled = pool_spatial_tokens(tokens.float().cpu().numpy()).astype(np.float32)
    if pooled.shape != (2, 768) or not np.all(np.isfinite(pooled)):
        raise RuntimeError(f"Theia pooled feature shape or values are invalid: {pooled.shape}")
    return {"head_pooled": pooled[0], "right_wrist_pooled": pooled[1]}


def _gc_prediction(state_normalized: np.ndarray, zhat_raw: np.ndarray, mprev: int,
                   model, device: torch.device, norm: dict[str, np.ndarray],
                   kinematics: G1Dex1Model, q_now29: np.ndarray) -> dict[str, Any]:
    z_mean = np.asarray(norm["z_mean"], dtype=np.float32)
    z_std = np.asarray(norm["z_std"], dtype=np.float32)
    zhat_normalized = ((np.asarray(zhat_raw, dtype=np.float32) - z_mean) / z_std
                       if mprev else np.zeros(GC_Z_DIM, dtype=np.float32))
    condition_array = np.r_[state_normalized, int(bool(mprev)) * zhat_normalized,
                            float(bool(mprev))].astype(np.float32)
    if condition_array.shape != (GC_CONDITION_DIM,):
        raise RuntimeError(f"GC condition has shape {condition_array.shape}")
    condition = torch.as_tensor(condition_array[None], dtype=torch.float32, device=device)
    with torch.inference_mode():
        z_normalized = flow_sample(model, condition, steps=10)[0].cpu().numpy()
    z = z_normalized * z_std + z_mean
    current_transform = kinematics.forward(np.asarray(q_now29, dtype=np.float64))
    delta = np.eye(4, dtype=np.float64)
    delta[:3, :3] = Rotation.from_rotvec(z[3:6].astype(np.float64)).as_matrix()
    delta[:3, 3] = z[:3]
    target_transform = current_transform @ delta
    solution = kinematics.ik_right_arm(q_now29, target_transform)
    fractions = np.arange(1, GC_INTERVAL_CYCLES + 1, dtype=np.float64) / GC_INTERVAL_CYCLES
    return {
        "z": z.astype(np.float32), "target_transform": target_transform,
        "current_transform": current_transform, "solution": solution,
        "fractions": fractions,
    }


def _pair_image_inputs(pair: dict[str, Any], row_time_ns: int,
                       time_align: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    trial_root = (DATA_ROOT / str(pair["trial"])).resolve()
    if not trial_root.is_relative_to(DATA_ROOT.resolve()):
        raise RuntimeError(f"pair trial escapes data root: {pair['trial']}")
    with np.load(IMAGE_GRAPH_ROOT / "emb" / f"{pair['trial']}.npz", allow_pickle=False) as saved:
        embeddings = {key: saved[key].copy() for key in saved.files
                      if key.startswith(("head_", "right_wrist_"))}
    indexed = _read_image_index(trial_root / "images_index.csv")
    frames = []
    for camera in ("head", "right_wrist"):
        offset = int(time_align["per_trial"][str(pair["trial"])][camera]["offset_ns"])
        sequence, valid = _link_rows(
            trial_root, np.asarray([row_time_ns], dtype=np.int64), camera, offset,
            {"sequence": embeddings[f"{camera}_frame_sequence"],
             "features": embeddings[f"{camera}_pooled"]},
        )
        if not bool(valid[0]):
            raise RuntimeError(f"policy row has no valid aligned {camera} frame: {pair['trial']}/{row_time_ns}")
        sequence_to_path = {int(item["frame_sequence"]): item["image_file"] for item in indexed[camera]}
        if int(sequence[0]) not in sequence_to_path:
            raise RuntimeError(f"aligned {camera} sequence is absent from image index: {sequence[0]}")
        path = _safe_image_path(trial_root, sequence_to_path[int(sequence[0])])
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"cannot read pair input image: {path}")
        prepared = _prepare_image(image, camera)
        if prepared is None:
            raise RuntimeError(f"pair image dimensions are unsupported: {path} {image.shape}")
        frames.append(prepared)
    return frames[0], frames[1]


def _source_row_for_pair(pair: dict[str, Any]) -> int:
    trial_root = (DATA_ROOT / str(pair["trial"])).resolve()
    if not trial_root.is_relative_to(DATA_ROOT.resolve()):
        raise RuntimeError(f"pair trial escapes data root: {pair['trial']}")
    head_sequence = int(pair["sequences"]["head"])
    for row_index, row in enumerate(read_rows(trial_root / "data.csv")):
        if row.get("head_seq", "") and int(row["head_seq"]) == head_sequence:
            return row_index
    raise RuntimeError(f"pairs.json head sequence {head_sequence} has no data.csv row: {pair['trial']}")


def _pair_global_row(pair: dict[str, Any], rows: dict[str, np.ndarray]) -> int:
    trial_names = np.asarray(rows["trial_names"]).astype(str)
    row_trial = np.asarray(rows["row_trial"], dtype=np.int32)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    lookup = {(trial_names[int(tid)], int(row)): index
              for index, (tid, row) in enumerate(zip(row_trial, row_ids))}
    key = (str(pair["trial"]), int(pair["_source_row"]))
    if key not in lookup:
        raise RuntimeError(f"pairs.json row does not map to policy_v2 data: {key}")
    return lookup[key]


def _input_equality_check(theia_model, gc_model, device: torch.device,
                          norm: dict[str, np.ndarray], kinematics: G1Dex1Model) -> dict[str, Any]:
    pairs = json.loads(PAIRS_PATH.read_text(encoding="utf-8"))
    selected = sorted((item for item in pairs if int(item["id"]) in INPUT_CHECK_PAIR_IDS),
                      key=lambda item: int(item["id"]))
    if len(selected) != 4 or {int(item["id"]) for item in selected} != INPUT_CHECK_PAIR_IDS:
        raise RuntimeError("input equality check requires pair ids 0, 1, 2, and 3")
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        rows = {key: saved[key].copy() for key in (
            "states", "state_raw", "row_trial", "row_ids", "trial_names",
            "row_times_ns", "q29", "zhat_raw", "mprev",
        )}
    norm_values = norm
    time_align = json.loads((IMAGE_GRAPH_ROOT / "graph" / "time_align.json").read_text(encoding="utf-8"))
    state_diffs = []
    goal_position_diffs_mm = []
    goal_rotation_diffs_deg = []
    per_pair = []
    for pair in selected:
        # Pair input images are real frames; they are checked against the unadapted
        # real-row state. mean_shift is applied to live MuJoCo observations only.
        pair_row = dict(pair)
        pair_row["_source_row"] = _source_row_for_pair(pair)
        global_row = _pair_global_row(pair_row, rows)
        head_rgb, wrist_rgb = _pair_image_inputs(
            pair, int(rows["row_times_ns"][global_row]), time_align,
        )
        pooled = _encode_theia_pair(theia_model, head_rgb, wrist_rgb)
        observation = {
            **pooled, "proprio": rows["state_raw"][global_row, 128:].astype(np.float32),
        }
        state_recomputed = _state_from_pooled(observation, norm_values, "raw")
        state_reference = rows["states"][global_row].astype(np.float32)
        state_diff = float(np.max(np.abs(state_recomputed - state_reference)))
        mprev = int(bool(rows["mprev"][global_row]))
        zhat = rows["zhat_raw"][global_row].astype(np.float32)
        q29 = rows["q29"][global_row].astype(np.float64)
        predicted_recomputed = _gc_prediction(
            state_recomputed, zhat, mprev, gc_model, device, norm_values, kinematics, q29,
        )
        predicted_reference = _gc_prediction(
            state_reference, zhat, mprev, gc_model, device, norm_values, kinematics, q29,
        )
        position_error = float(np.linalg.norm(
            predicted_recomputed["target_transform"][:3, 3]
            - predicted_reference["target_transform"][:3, 3]
        ) * 1000.0)
        rotation_error = math.degrees(float(Rotation.from_matrix(
            predicted_reference["target_transform"][:3, :3].T
            @ predicted_recomputed["target_transform"][:3, :3]
        ).magnitude()))
        state_diffs.append(state_diff)
        goal_position_diffs_mm.append(position_error)
        goal_rotation_diffs_deg.append(rotation_error)
        per_pair.append({
            "pair_id": int(pair["id"]), "trial": str(pair["trial"]),
            "row": int(pair_row["_source_row"]), "max_abs_state_difference": state_diff,
            "gc_T_goal_position_difference_mm": position_error,
            "gc_T_goal_rotation_difference_deg": rotation_error,
        })
    result = {
        "pass": max(state_diffs) <= 0.01 and max(goal_position_diffs_mm) <= 1.0,
        "calib_mode_for_real_reference_rows": "raw",
        "calib_mode_for_live_sim_observations": "mean_shift",
        "epsilon": 0,
        "pair_ids": sorted(INPUT_CHECK_PAIR_IDS), "per_pair": per_pair,
        "max_abs_state_difference": max(state_diffs),
        "max_gc_T_goal_position_difference_mm": max(goal_position_diffs_mm),
        "max_gc_T_goal_rotation_difference_deg": max(goal_rotation_diffs_deg),
        "limits": {"state_max_abs": 0.01, "gc_T_goal_position_mm": 1.0},
    }
    return result


def _hard_checks(states: list, input_check: dict[str, Any], gpu_check: dict[str, Any],
                 monitor: GpuHealthMonitor | None = None) -> tuple[dict, mj.MjModel, dict, list[str]]:
    if HARD_CHECKS_PATH.is_file():
        saved = json.loads(HARD_CHECKS_PATH.read_text(encoding="utf-8"))
        if saved.get("hard_pass") is not True:
            raise HardCheckFailure("saved_preflight", saved)
        model, contact, locked_joints = compile_model(PROFILE)
        contact_record = contact_profile_record(model, contact)
        return saved, model, contact_record, locked_joints
    if abs(PHYSICS_DT - 0.002) > 1e-12 or PHYSICS_STEPS_PER_CYCLE != 20:
        raise RuntimeError("v3 requires the existing 25 Hz / 2 ms sim timing")
    model, contact, locked_joints = compile_model(PROFILE)
    contact_record = contact_profile_record(model, contact)
    config_record = model_configuration_record(model, contact_record)
    if input_check.get("pass") is not True:
        hard = {
            "stage": "v3_preflight", "profile": PROFILE,
            "gpu_preflight": gpu_check, "input_equality": input_check,
            "qpos_mapping": {"pass": None}, "soft_rest_check": None,
            "contact_configuration": contact_record,
            "sim_configuration": config_record, "hard_pass": False,
            "worker_count": 1, "gpu_process_count_max": 1,
        }
        write_json_atomic(HARD_CHECKS_PATH, hard)
        raise HardCheckFailure("input_equality", hard)
    pin_model = _PinModel()
    mapping = []
    max_position_error = 0.0
    max_rotation_error = 0.0
    for state in states:
        data = mj.MjData(model)
        initialize_data(model, data, state, locked_joints)
        sim_pose = mujoco_body_pose(model, data, "right_dex1_base_link")
        pin_pose = pin_fk_world(pin_model, state)
        position, rotation = transform_error(pin_pose, sim_pose)
        max_position_error = max(max_position_error, position)
        max_rotation_error = max(max_rotation_error, rotation)
        mapping.append({
            "trial": state.trial, "pair_id": state.pair_id,
            "position_error_mm": position * 1000.0,
            "rotation_error_deg": math.degrees(rotation),
        })
    mapping_pass = max_position_error <= 0.001 and max_rotation_error <= math.radians(0.5)
    from boost.sim.mujoco.sim_eval_v2_s1 import _run_rest_check
    rest = _run_rest_check(model, PROFILE, contact_record, locked_joints, states[0])
    hard = {
        "stage": "v3_preflight", "profile": PROFILE,
        "gpu_preflight": gpu_check, "input_equality": input_check,
        "qpos_mapping": {
            "pass": bool(mapping_pass), "initial_state_count": len(mapping),
            "position_error_mm_max": max_position_error * 1000.0,
            "rotation_error_deg_max": math.degrees(max_rotation_error),
            "limits": {"position_mm": 1.0, "rotation_deg": 0.5},
            "per_trial": mapping,
        },
        "soft_rest_check": rest,
        "contact_configuration": contact_record,
        "sim_configuration": config_record,
        "hard_pass": bool(gpu_check.get("pass") is True and input_check.get("pass") is True
                           and mapping_pass and rest.get("no_nan") is True),
        "worker_count": 1, "gpu_process_count_max": 1,
    }
    if not hard["hard_pass"]:
        write_json_atomic(HARD_CHECKS_PATH, hard)
        raise HardCheckFailure("qpos_mapping_or_soft_rest", hard)
    if monitor is not None and monitor.stop_episode.is_set():
        hard["health_stop_during_preflight"] = monitor.stop_reason
        write_json_atomic(HARD_CHECKS_PATH, hard)
        raise HardCheckFailure("health_stop_during_preflight", hard)
    write_json_atomic(HARD_CHECKS_PATH, hard)
    return hard, model, contact_record, locked_joints


def _make_proprio_control_config() -> dict[str, Any]:
    arm = load_yaml(ARM_PD_PATH)
    sim = load_yaml(SIM_CONFIG_PATH)
    hand = load_yaml(HAND_CONFIG_PATH)
    return {
        "arm_kp": np.asarray(arm["kps"], dtype=np.float64)[22:29],
        "arm_kd": np.asarray(arm["kds"], dtype=np.float64)[22:29],
        "hand_kp": float(sim["hand_pd"]["kp"]),
        "hand_kd": float(sim["hand_pd"]["kd"]),
        "hand_config": hand, "sim_config": sim,
    }


def _apply_control(model: mj.MjModel, data: mj.MjData, command: np.ndarray,
                   control: dict[str, Any]) -> None:
    arm_command = np.asarray(command[:7], dtype=np.float64)
    kp, kd = control["arm_kp"], control["arm_kd"]
    if arm_command.shape != (7,) or kp.shape != (7,) or kd.shape != (7,):
        raise RuntimeError("right-arm PD control has an invalid 7-joint shape")
    for index, joint_name in enumerate(RIGHT_ARM_JOINT_NAMES):
        actuator = _actuator_id(model, ARM_ACTUATOR_NAMES[index])
        qpos = _joint_qpos_address(model, joint_name)
        dof = _joint_dof_address(model, joint_name)
        torque = kp[index] * (float(arm_command[index]) - data.qpos[qpos]) - kd[index] * data.qvel[dof]
        lower, upper = model.actuator_ctrlrange[actuator]
        data.ctrl[actuator] = np.clip(torque, lower, upper)

    hand_cfg = control["hand_config"]["mapping"]
    stroke = control["sim_config"]["dex1_stroke"]
    q_closed, q_open = float(hand_cfg["q_closed"]), float(hand_cfg["q_open"])
    closed_m, open_m = float(stroke["closed_m"]), float(stroke["open_m"])
    target_m = closed_m + (float(command[7]) - q_closed) * ((open_m - closed_m) / (q_open - q_closed))
    target_m = float(np.clip(target_m, closed_m, open_m))
    joint_name = "right_dex1_finger_joint_1"
    actuator = _actuator_id(model, "right_dex1_motor")
    qpos = _joint_qpos_address(model, joint_name)
    dof = _joint_dof_address(model, joint_name)
    torque = control["hand_kp"] * (target_m - data.qpos[qpos]) - control["hand_kd"] * data.qvel[dof]
    lower, upper = model.actuator_ctrlrange[actuator]
    data.ctrl[actuator] = np.clip(torque, lower, upper)


def _command_is_closed(command_q: float, hand_config: dict[str, Any]) -> bool:
    mapping = hand_config["mapping"]
    midpoint = (float(mapping["q_closed"]) + float(mapping["q_open"])) * 0.5
    return float(command_q) <= midpoint


def _command_endpoint(command_q: float, hand_config: dict[str, Any]) -> str | None:
    return "closed" if _command_is_closed(command_q, hand_config) else "open"


def _write_video_ffmpeg(path: Path, frames: list[np.ndarray]) -> dict[str, Any]:
    if not frames:
        raise RuntimeError(f"requested video has no frames: {path}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg with libx264 is not available in PATH")
    if path.exists():
        return {"path": str(path), "reused_existing": True, "frame_count": len(frames)}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.mp4")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-r", str(VIDEO_FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-threads", "1", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", str(temporary),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE)
    try:
        assert process.stdin is not None
        for frame in frames:
            if frame.shape != (VIDEO_HEIGHT, VIDEO_WIDTH, 3) or frame.dtype != np.uint8:
                raise RuntimeError(f"invalid video frame: {frame.shape} {frame.dtype}")
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        status = process.wait()
        if status != 0:
            raise RuntimeError(f"ffmpeg libx264 exited {status}: {stderr.decode(errors='replace')}")
        if path.exists():
            raise FileExistsError(f"refusing to overwrite episode video: {path}")
        os.replace(temporary, path)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        temporary.unlink(missing_ok=True)
    return {"path": str(path), "reused_existing": False, "frame_count": len(frames)}


def _initial_payload(state, index: int) -> dict[str, Any]:
    return {
        "episode_index": int(index), "trial": state.trial, "trial_number": state.trial_number,
        "split": state.split, "pair_id": state.pair_id,
        "head_sequence": state.head_sequence, "start_elapsed_s": state.start_elapsed_s,
        "q29": state.q29.tolist(), "T_world_base": state.T_world_base.tolist(),
        "T_world_parcel": state.T_world_parcel.tolist(),
    }


def _episode_path(index: int) -> Path:
    return EPISODES_ROOT / f"episode_{index:02d}.json"


def _video_path(index: int) -> Path:
    return VIDEOS_ROOT / f"episode_{index:02d}.mp4"


def _episode_index(item: dict[str, Any]) -> int:
    value = item.get("episode_index")
    if value is None:
        value = item.get("initial_state", {}).get("episode_index", -1)
    return int(value)


def _resume_episode(index: int, state) -> dict[str, Any] | None:
    path = _episode_path(index)
    if not path.is_file():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    expected = _initial_payload(state, index)
    if saved.get("status") != "complete" or saved.get("initial_state") != expected:
        raise RuntimeError(f"existing episode output is incomplete or has different inputs: {path}")
    if index in VIDEO_EPISODE_INDICES and not _video_path(index).is_file():
        raise RuntimeError(f"completed video episode is missing its video: {_video_path(index)}")
    saved.setdefault("episode_index", index)
    return saved


def _closed_relative_position(model: mj.MjModel, data: mj.MjData,
                              hand_body_id: int, parcel_body_id: int) -> np.ndarray:
    hand_rotation = data.xmat[hand_body_id].reshape(3, 3)
    return hand_rotation.T @ (data.xpos[parcel_body_id] - data.xpos[hand_body_id])


def _run_episode(index: int, state, *, model: mj.MjModel, locked_joints: list[str],
                 renderer: mj.Renderer, theia_model, gc_model,
                 device: torch.device, norm: dict[str, np.ndarray],
                 kinematics: G1Dex1Model, policy_rows: dict[str, np.ndarray],
                 control: dict[str, Any], monitor: GpuHealthMonitor | None,
                 base_geoms: list[int], parcel_geoms: list[int],
                 data: mj.MjData | None = None, viewer=None,
                 result_path: Path | None = None,
                 checkpoint_path: Path | None = None,
                 checkpoint_step: int = 100000,
                 capture_video: bool | None = None,
                 realtime: bool = False,
                 log_decisions: bool = False) -> dict[str, Any]:
    payload = _initial_payload(state, index)
    if data is None:
        data = mj.MjData(model)
        initialize_data(model, data, state, locked_joints)
    mj.mj_forward(model, data)
    parcel_body_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "parcel_orange"))
    hand_body_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
    finger_body_ids = {
        int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_finger_link_1")),
        int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_finger_link_2")),
    }
    if min(parcel_body_id, hand_body_id, *finger_body_ids) < 0:
        raise RuntimeError("sim model is missing an episode diagnostic body")
    parcel_initial = data.xpos[parcel_body_id].copy()
    initial_grip_command = float(state.row["dex1_right_cmd_q"])
    last_grip_endpoint = _command_endpoint(initial_grip_command, control["hand_config"])
    trial_names = policy_rows["trial_names"].astype(str)
    row_trial = np.asarray(policy_rows["row_trial"], dtype=np.int32)
    row_lookup = {
        (str(trial_names[int(tid)]), int(row)): index
        for index, (tid, row) in enumerate(zip(row_trial, policy_rows["row_ids"]))
    }
    if (state.trial, state.start_row_index) not in row_lookup:
        raise RuntimeError(f"initial row is absent from v2 policy state rows: {state.trial}/{state.start_row_index}")
    global_row = row_lookup[(state.trial, state.start_row_index)]
    zhat_raw = policy_rows["zhat_raw"][global_row].astype(np.float32, copy=True)
    mprev = int(bool(policy_rows["mprev"][global_row]))

    is_video = (index in VIDEO_EPISODE_INDICES if capture_video is None
                else bool(capture_video))
    video_frames: list[np.ndarray] = []
    command_chunk = None
    event_times = {"grasp": None, "transport": None, "success": None}
    contact_count_max = 0
    maximum_normal_force_n = 0.0
    slip_ref = None
    slip_start_time = None
    closed_slip_max_m = 0.0
    close_diagnostic = None
    min_surface_distance_m = _surface_distance(model, data, base_geoms, parcel_geoms)
    decisions = 0
    ik_failures = 0
    target_movements_mm: list[float] = []
    grip_toggle_count = 0
    success_open_cycles = 0
    cycle_count = 0
    physics_steps = 0
    start_sim_time = float(data.time)
    started = time.perf_counter()
    interrupted = False
    simulation_failure = None
    operator_stopped = False

    for cycle in range(MAX_CYCLES):
        cycle_started = time.monotonic()
        if monitor is not None and monitor.stop_episode.is_set():
            interrupted = True
            break
        if viewer is not None and not viewer.is_running():
            operator_stopped = True
            break
        elapsed_s = float(data.time - start_sim_time)
        video_head = video_wrist = None
        if is_video or cycle % GC_INTERVAL_CYCLES == 0:
            video_head = _render_rgb(renderer, data, CAMERA_NAMES[0])
            video_wrist = _render_rgb(renderer, data, CAMERA_NAMES[1])

        if cycle % GC_INTERVAL_CYCLES == 0:
            pooled = _encode_theia_pair(theia_model, video_head, video_wrist)
            proprio = _proprio_from_sim(model, data, control["hand_config"], control["sim_config"])
            observation = {**pooled, "proprio": proprio}
            state_normalized = _state_from_pooled(observation, norm, "mean_shift")
            q_now29 = _q29_from_sim(model, data)
            prediction = _gc_prediction(
                state_normalized, zhat_raw, mprev, gc_model, device, norm, kinematics, q_now29,
            )
            solution = prediction["solution"]
            target_transform = prediction["target_transform"]
            current_transform = prediction["current_transform"]
            target_movements_mm.append(float(np.linalg.norm(
                target_transform[:3, 3] - current_transform[:3, 3],
            ) * 1000.0))
            decisions += 1
            ik_failures += int(bool(solution.failed))
            fractions = prediction["fractions"]
            current_arm_q = q_now29[kinematics.arm_positions]
            arm_commands = current_arm_q[None, :] + fractions[:, None] * (
                solution.q_arm7[None, :] - current_arm_q[None, :]
            )
            command_chunk = np.column_stack((arm_commands, np.full(GC_INTERVAL_CYCLES, float(prediction["z"][6]))))
            zhat_raw = prediction["z"].astype(np.float32, copy=True)
            mprev = 1
            if log_decisions:
                print(
                    f"[GC] t={elapsed_s:.2f}s decision={decisions} "
                    f"grip={_command_endpoint(float(prediction['z'][6]), control['hand_config'])} "
                    f"IK_failed={bool(solution.failed)} "
                    f"target_step_mm={target_movements_mm[-1]:.1f}",
                    flush=True,
                )

        if command_chunk is None:
            raise RuntimeError("GC did not produce an initial five-cycle command chunk")
        command = np.asarray(command_chunk[cycle % GC_INTERVAL_CYCLES], dtype=np.float64)
        grip_endpoint = _command_endpoint(float(command[7]), control["hand_config"])
        grip_closed = grip_endpoint == "closed"
        if (grip_endpoint is not None and last_grip_endpoint is not None
                and grip_endpoint != last_grip_endpoint):
            grip_toggle_count += 1
        if grip_endpoint is not None:
            last_grip_endpoint = grip_endpoint
        if grip_closed and close_diagnostic is None:
            finger_center, parcel_center = _finger_center_and_parcel_center(model, data)
            close_surface_distance_m = _surface_distance(model, data, base_geoms, parcel_geoms)
            min_surface_distance_m = min(min_surface_distance_m, close_surface_distance_m)
            close_diagnostic = {
                "time_s": elapsed_s,
                "dex1_base_to_parcel_surface_mm": close_surface_distance_m * 1000.0,
                "finger_center_to_parcel_center_mm": float(np.linalg.norm(finger_center - parcel_center) * 1000.0),
            }
            slip_ref = _closed_relative_position(model, data, hand_body_id, parcel_body_id)
            slip_start_time = float(data.time)

        for _ in range(PHYSICS_STEPS_PER_CYCLE):
            if monitor is not None and monitor.stop_episode.is_set():
                interrupted = True
                break
            _apply_control(model, data, command, control)
            mj.mj_step(model, data)
            physics_steps += 1
            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                simulation_failure = "nan"
                break
            if grip_closed:
                count, normal_force = _contact_statistics(
                    model, data, finger_body_ids, parcel_body_id,
                )
                contact_count_max = max(contact_count_max, count)
                maximum_normal_force_n = max(maximum_normal_force_n, normal_force)
                if slip_ref is not None and slip_start_time is not None:
                    if float(data.time - slip_start_time) <= 1.0:
                        relative = _closed_relative_position(model, data, hand_body_id, parcel_body_id)
                        closed_slip_max_m = max(closed_slip_max_m, float(np.linalg.norm(relative - slip_ref)))
        if interrupted or simulation_failure:
            break

        if viewer is not None:
            if not viewer.is_running():
                operator_stopped = True
                break
            viewer.sync()

        cycle_surface = _surface_distance(model, data, base_geoms, parcel_geoms)
        min_surface_distance_m = min(min_surface_distance_m, cycle_surface)

        cycle_count = cycle + 1
        elapsed_s = float(data.time - start_sim_time)
        parcel_position = data.xpos[parcel_body_id].copy()
        lifted = grip_closed and float(parcel_position[2] - parcel_initial[2]) >= LIFT_THRESHOLD_M
        if lifted and event_times["grasp"] is None:
            event_times["grasp"] = elapsed_s
        from boost.sim.mujoco.sim_eval_v2_s1 import _box_classification
        above_box, inside_box, _ = _box_classification(model, data, parcel_position)
        if above_box and event_times["transport"] is None:
            event_times["transport"] = elapsed_s
        grip_open = grip_endpoint == "open"
        if inside_box and grip_open:
            success_open_cycles += 1
            if success_open_cycles >= round(SUCCESS_OPEN_SECONDS / CONTROL_DT):
                event_times["success"] = elapsed_s
        else:
            success_open_cycles = 0

        if realtime:
            remaining = CONTROL_DT - (time.monotonic() - cycle_started)
            if remaining > 0.0:
                time.sleep(remaining)

        if is_video:
            # Frames are the two requested policy cameras, composed side by side.
            video_frames.append(np.concatenate((video_head, video_wrist), axis=1))
        if event_times["success"] is not None:
            break

    if interrupted:
        return {
            "status": "discarded", "episode_index": index,
            "trial": state.trial, "split": state.split,
            "discard_reason": monitor.stop_reason if monitor is not None else None,
            "simulated_seconds": float(data.time - start_sim_time),
            "physics_steps": physics_steps,
            "wall_time_s": float(time.perf_counter() - started),
        }

    if operator_stopped:
        return {
            "status": "operator_stopped", "episode_index": index,
            "trial": state.trial, "split": state.split,
            "simulated_seconds": float(data.time - start_sim_time),
            "physics_steps": physics_steps,
            "wall_time_s": float(time.perf_counter() - started),
        }

    success = event_times["success"] is not None
    failure_cause = None
    if simulation_failure:
        failure_cause = simulation_failure
    elif not success:
        if event_times["grasp"] is None:
            failure_cause = "no_grasp"
        elif event_times["transport"] is None:
            failure_cause = "no_transport"
        elif float(data.xpos[parcel_body_id, 2]) < 0.0:
            failure_cause = "fell_below_floor"
        elif success_open_cycles > 0:
            failure_cause = "release_not_stable_for_1s"
        else:
            failure_cause = "timeout"

    if is_video:
        video_record = _write_video_ffmpeg(_video_path(index), video_frames)
    else:
        video_record = None
    result = {
        "stage": "S2_GC_v2", "status": "complete", "episode_index": int(index),
        "contact_profile": PROFILE,
        "initial_state": payload,
        "policy": {"name": "GC v2", "checkpoint": str(checkpoint_path or GC_CHECKPOINT),
                   "checkpoint_step": int(checkpoint_step), "calib_mode": "mean_shift", "epsilon": 0,
                   "decision_interval_cycles": GC_INTERVAL_CYCLES},
        "max_cycles": MAX_CYCLES, "control_hz": CONTROL_HZ,
        "simulated_seconds": float(data.time - start_sim_time),
        "cycles": cycle_count, "physics_steps": physics_steps,
        "event_times_s": event_times,
        "grasp_reached": event_times["grasp"] is not None,
        "transport_reached": event_times["transport"] is not None,
        "success": bool(success), "failure_cause": failure_cause,
        "first_close": close_diagnostic,
        "closed_contact_count_max": int(contact_count_max),
        "closed_max_normal_force_n": float(maximum_normal_force_n),
        "closed_1s_slip_mm": float(closed_slip_max_m * 1000.0),
        "episode_min_hand_parcel_surface_distance_mm": float(min_surface_distance_m * 1000.0),
        "gc_ik_failure_count": int(ik_failures), "gc_decision_count": int(decisions),
        "gc_ik_failure_rate": float(ik_failures / decisions) if decisions else None,
        "gc_target_movement_mm_p50": _percentiles(target_movements_mm, (50,))["p50"],
        "gripper_open_close_transition_count": int(grip_toggle_count),
        "wall_time_s": float(time.perf_counter() - started),
        "video": video_record,
        "parcel_final_position_world_m": data.xpos[parcel_body_id].astype(float).tolist(),
        "episode_worker_count": 1, "gpu_process_count": 1,
    }
    if monitor is not None and monitor.stop_episode.is_set():
        return {
            "status": "discarded", "episode_index": index,
            "trial": state.trial, "split": state.split,
            "discard_reason": monitor.stop_reason,
            "simulated_seconds": float(data.time - start_sim_time),
            "physics_steps": physics_steps,
            "wall_time_s": result["wall_time_s"],
        }
    write_json_atomic(result_path or _episode_path(index), result)
    return result


def _cooldown_after_episode(monitor: GpuHealthMonitor) -> None:
    time.sleep(2.0)
    if monitor.stop_episode.is_set():
        return
    try:
        temperature = int(gpu_sample(timeout_s=10.0)["gpu_temperature_c"])
    except (subprocess.TimeoutExpired, OSError, RuntimeError) as exc:
        monitor.request_stop(f"nvidia_smi_timeout_or_failure_during_cooldown: {type(exc).__name__}")
        return
    if temperature < 80:
        return
    deadline = time.monotonic() + 60.0
    while temperature >= 70 and time.monotonic() < deadline and not monitor.stop_episode.is_set():
        time.sleep(5.0)
        try:
            temperature = int(gpu_sample(timeout_s=10.0)["gpu_temperature_c"])
        except (subprocess.TimeoutExpired, OSError, RuntimeError) as exc:
            monitor.request_stop(f"nvidia_smi_timeout_or_failure_during_cooldown: {type(exc).__name__}")
            return


def _load_policy_rows() -> dict[str, np.ndarray]:
    required = (
        "row_trial", "row_ids", "trial_names", "states", "state_raw", "q29",
        "row_times_ns", "zhat_raw", "mprev",
    )
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        missing = [name for name in required if name not in saved]
        if missing:
            raise RuntimeError(f"policy v2 rows are missing required arrays: {missing}")
        rows = {name: saved[name].copy() for name in required}
    count = len(rows["row_ids"])
    if (rows["row_trial"].shape != (count,) or rows["states"].shape != (count, 156)
            or rows["state_raw"].shape != (count, 156) or rows["q29"].shape != (count, 29)
            or rows["row_times_ns"].shape != (count,)
            or rows["zhat_raw"].shape != (count, 7) or rows["mprev"].shape != (count,)):
        raise RuntimeError("policy v2 rows have incompatible shapes")
    return rows


def _health_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"sample_count": 0, "max_gpu_temperature_c": None,
                "max_gpu_memory_used_mib": None, "max_rss_bytes": None,
                "auto_stopped": False, "stop_reasons": []}
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    temperatures = [int(row["gpu_temperature_c"]) for row in rows
                    if row.get("gpu_temperature_c", "").strip().isdigit()]
    gpu_memory = [int(row["gpu_memory_used_mib"]) for row in rows
                  if row.get("gpu_memory_used_mib", "").strip().isdigit()]
    rss = [int(row["rss_bytes"]) for row in rows if row.get("rss_bytes", "").strip().isdigit()]
    reasons = sorted({row.get("stop_reason", "") for row in rows if row.get("stop_reason", "")})
    return {
        "sample_count": len(rows),
        "max_gpu_temperature_c": max(temperatures) if temperatures else None,
        "max_gpu_memory_used_mib": max(gpu_memory) if gpu_memory else None,
        "max_rss_bytes": max(rss) if rss else None,
        "auto_stopped": any(row.get("auto_stop") == "1" for row in rows),
        "stop_reasons": reasons,
    }


def _episode_collection() -> list[dict[str, Any]]:
    results = []
    for index in range(16):
        path = _episode_path(index)
        if not path.is_file():
            continue
        item = json.loads(path.read_text(encoding="utf-8"))
        item.setdefault("episode_index", _episode_index(item))
        if item.get("status") != "complete" or _episode_index(item) != index:
            raise RuntimeError(f"episode result is not complete or has an invalid index: {path}")
        results.append(item)
    return results


def _split_counts(episodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for split in ("train", "held_out"):
        selected = [item for item in episodes if item["initial_state"]["split"] == split]
        causes = Counter(str(item["failure_cause"]) for item in selected if item["failure_cause"])
        result[split] = {
            "episode_count": len(selected),
            "success_count": sum(bool(item["success"]) for item in selected),
            "grasp_count": sum(bool(item["grasp_reached"]) for item in selected),
            "transport_count": sum(bool(item["transport_reached"]) for item in selected),
            "failure_causes": dict(sorted(causes.items())),
        }
    return result


def _episode_metric_summary(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    fields = {
        "first_close_time_s": lambda item: item["first_close"]["time_s"] if item["first_close"] else None,
        "first_close_base_surface_distance_mm": lambda item: item["first_close"]["dex1_base_to_parcel_surface_mm"] if item["first_close"] else None,
        "first_close_finger_center_distance_mm": lambda item: item["first_close"]["finger_center_to_parcel_center_mm"] if item["first_close"] else None,
        "closed_contact_count_max": lambda item: item["closed_contact_count_max"],
        "closed_max_normal_force_n": lambda item: item["closed_max_normal_force_n"],
        "closed_1s_slip_mm": lambda item: item["closed_1s_slip_mm"],
        "episode_min_hand_parcel_surface_distance_mm": lambda item: item["episode_min_hand_parcel_surface_distance_mm"],
        "gc_ik_failure_rate": lambda item: item["gc_ik_failure_rate"],
        "gc_target_movement_mm_p50": lambda item: item["gc_target_movement_mm_p50"],
        "gripper_open_close_transition_count": lambda item: item["gripper_open_close_transition_count"],
        "wall_time_s": lambda item: item["wall_time_s"],
    }
    result = {}
    for name, getter in fields.items():
        values = [float(value) for item in episodes if (value := getter(item)) is not None]
        result[name] = _percentiles(values)
    return result


def _build_run_summary(preflight: dict[str, Any], episodes: list[dict[str, Any]],
                       health: dict[str, Any], stop_reason: str | None) -> dict[str, Any]:
    episodes = sorted(episodes, key=_episode_index)
    complete = len(episodes) == 16
    close_diagnostics = [item["first_close"] for item in episodes if item["first_close"]]
    return {
        "stage": "sim_eval_v3_gc_soft", "status": "complete" if complete else "auto_stopped_or_incomplete",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "policy": {"name": "GC v2", "checkpoint": str(GC_CHECKPOINT),
                   "checkpoint_step": 100000, "calib_mode": "mean_shift", "epsilon": 0},
        "contact_profile": PROFILE, "episode_count": len(episodes),
        "requested_episode_count": 16, "episode_indices_complete": [_episode_index(item) for item in episodes],
        "split_counts": _split_counts(episodes),
        "episode_metric_summary": _episode_metric_summary(episodes),
        "reference_counts": {
            "first_close_finger_center_le_20mm_and_grasp_failed": sum(
                value["finger_center_to_parcel_center_mm"] <= 20.0
                and not item["grasp_reached"]
                for item in episodes if (value := item["first_close"]) is not None
            ),
            "first_close_finger_center_gt_50mm": sum(
                value["finger_center_to_parcel_center_mm"] > 50.0
                for item in episodes if (value := item["first_close"]) is not None
            ),
            "first_close_missing_count": sum(item["first_close"] is None for item in episodes),
        },
        "preflight": preflight, "health": health,
        "automatic_stop_reason": stop_reason,
        "worker_count": 1, "gpu_process_count": 1,
        "memory_max_bytes": int(os.environ["BOOST_SIM_EVAL_MEMORY_MAX_BYTES"]),
        "cpu_quota_percent": 400,
        "video_paths": [str(_video_path(index)) for index in sorted(VIDEO_EPISODE_INDICES)
                        if _video_path(index).is_file()],
    }


def _format(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "—"
        return f"{float(value):.{digits}g}"
    return str(value)


def _markdown_summary(summary: dict[str, Any], episodes: list[dict[str, Any]], *, intermediate: bool) -> str:
    contact = summary["preflight"].get("contact_configuration", {})
    lines = [
        "# BOOST sim 평가 v3 — GC v2 / soft 접촉",
        "",
        f"상태: `{summary['status']}` · 완료 episode: {summary['episode_count']}/16",
        "",
        "| 항목 | 값 |",
        "|---|---:|",
        f"| 평가 정책 | GC v2 EMA 100k |",
        f"| 접촉 | soft |",
        f"| 보정 | mean_shift, ε=0 |",
        f"| 초기 상태 | pairs.json first-open 16개 |",
        f"| 제어 주기 / 최대 주기 | {CONTROL_HZ} Hz / {MAX_CYCLES} |",
        f"| 카메라 해상도 | 640×480, head + right_wrist |",
        f"| 그립 closed/open 판정 경계 | (q_closed + q_open) / 2 |",
        f"| 완료 episode | {summary['episode_count']} / 16 |",
        f"| 단일 episode worker | {summary['worker_count']} |",
        f"| GPU 정책 프로세스 | {summary['gpu_process_count']} |",
        "",
        "## Split 결과",
        "",
        "| 초기 상태 split | 완료 | 성공 / 완료 | grasp / 완료 | transport / 완료 | 실패 원인 분포 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for split in ("train", "held_out"):
        counts = summary["split_counts"][split]
        lines.append(
            f"| {split} | {counts['episode_count']} | {counts['success_count']} / {counts['episode_count']} "
            f"| {counts['grasp_count']} / {counts['episode_count']} | {counts['transport_count']} / {counts['episode_count']} "
            f"| `{json.dumps(counts['failure_causes'], ensure_ascii=False, sort_keys=True)}` |"
        )
    lines += [
        "",
        "## Episode 진단",
        "",
        "| # | trial | split | grasp s | transport s | success s | failure | first close s | base surface mm | finger center mm | contact max | force max N | slip mm | min surface mm | IK fail rate | target move p50 mm | grip transitions | wall s |",
        "|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in episodes:
        event = item["event_times_s"]
        first = item["first_close"] or {}
        lines.append(
            f"| {_episode_index(item)} | {item['initial_state']['trial']} | {item['initial_state']['split']} "
            f"| {_format(event['grasp'])} | {_format(event['transport'])} | {_format(event['success'])} "
            f"| {item['failure_cause'] or '—'} | {_format(first.get('time_s'))} "
            f"| {_format(first.get('dex1_base_to_parcel_surface_mm'))} "
            f"| {_format(first.get('finger_center_to_parcel_center_mm'))} "
            f"| {item['closed_contact_count_max']} | {_format(item['closed_max_normal_force_n'])} "
            f"| {_format(item['closed_1s_slip_mm'])} | {_format(item['episode_min_hand_parcel_surface_distance_mm'])} "
            f"| {_format(item['gc_ik_failure_rate'])} | {_format(item['gc_target_movement_mm_p50'])} "
            f"| {item['gripper_open_close_transition_count']} | {_format(item['wall_time_s'])} |"
        )
    lines += ["", "## 요약 (episode 값의 p50 / p90)", "",
              "| 지표 | p50 | p90 | count |", "|---|---:|---:|---:|"]
    for name, value in summary["episode_metric_summary"].items():
        lines.append(f"| {name} | {_format(value['p50'])} | {_format(value['p90'])} | {value['count']} |")
    lines += [
        "",
        "## 거리 기준 수",
        "",
        "| 조건 | episode 수 |",
        "|---|---:|",
        f"| 닫힘 시 finger center–parcel center ≤20 mm, grasp 실패 | {summary['reference_counts']['first_close_finger_center_le_20mm_and_grasp_failed']} |",
        f"| 닫힘 시 finger center–parcel center >50 mm | {summary['reference_counts']['first_close_finger_center_gt_50mm']} |",
        f"| 닫힘 명령 미발생 | {summary['reference_counts']['first_close_missing_count']} |",
        "",
        "## 사전 검사",
        "",
        "| 검사 | 결과 | 값 | 기준 |",
        "|---|---|---:|---:|",
    ]
    preflight = summary["preflight"]
    gpu = preflight.get("gpu_preflight", {})
    equality = preflight.get("input_equality", {})
    mapping = preflight.get("qpos_mapping", {})
    rest = preflight.get("soft_rest_check", {}) or {}
    lines += [
        f"| nvidia-smi | {gpu.get('nvidia_smi', '—')} | {gpu.get('gpu_temperature_c', '—')} °C | — |",
        f"| recent GPU kernel errors | {gpu.get('recent_kernel_error_count', '—')} | — | 0 |",
        f"| input max abs Δs̄′ | {'pass' if equality.get('pass') else 'fail'} | {_format(equality.get('max_abs_state_difference'))} | ≤0.01 |",
        f"| input GC T_goal position Δ max | {'pass' if equality.get('pass') else 'fail'} | {_format(equality.get('max_gc_T_goal_position_difference_mm'))} mm | ≤1 mm |",
        f"| qpos FK position error max | {'pass' if mapping.get('pass') else 'fail'} | {_format(mapping.get('position_error_mm_max'))} mm | ≤1 mm |",
        f"| qpos FK rotation error max | {'pass' if mapping.get('pass') else 'fail'} | {_format(mapping.get('rotation_error_deg_max'))}° | ≤0.5° |",
        f"| soft 2 s rest NaN | {'pass' if rest.get('no_nan') else 'fail'} | {rest.get('no_nan', '—')} | false 없음 |",
        f"| soft rest parcel sink | — | {_format(rest.get('parcel_sinking_depth_mm'))} mm | 기록 |",
        f"| soft rest parcel wobble p90 | — | {_format(rest.get('parcel_wobble_displacement_mm_p90'))} mm | 기록 |",
        "",
        "## Soft 접촉 설정",
        "",
        f"cone: {contact.get('cone', '—')}; noslip_iterations: {contact.get('noslip_iterations', '—')}",
        "",
        f"parcel 질량: {_format(preflight.get('contact_configuration', {}).get('parcel_mass_kg'))} kg; "
        f"right Dex1 actuator kp: {_format(preflight.get('contact_configuration', {}).get('dex1_actuator', {}).get('kp'))}; "
        f"forcerange: `{preflight.get('contact_configuration', {}).get('dex1_actuator', {}).get('forcerange_nm', '—')}`",
        "",
        "| geom | 변경 전 | 변경 후 |",
        "|---|---|---|",
    ]
    for entry in contact.get("changed_geoms", []):
        lines.append(f"| {entry['name']} | `{json.dumps(entry['before'], sort_keys=True)}` | `{json.dumps(entry['after'], sort_keys=True)}` |")
    health = summary["health"]
    lines += [
        "",
        "## Health",
        "",
        "| 샘플 수 | GPU 온도 최대 | GPU 메모리 최대 | process RSS 최대 | 자동 중단 | 원인 |",
        "|---:|---:|---:|---:|---|---|",
        f"| {health['sample_count']} | {_format(health['max_gpu_temperature_c'])} °C | {_format(health['max_gpu_memory_used_mib'])} MiB "
        f"| {_format(health['max_rss_bytes'])} bytes | {'yes' if health['auto_stopped'] else 'no'} "
        f"| `{', '.join(health['stop_reasons']) or summary.get('automatic_stop_reason') or '—'}` |",
        "",
        "## 실행 및 영상",
        "",
        f"episode wall time p50: {_format(summary['episode_metric_summary']['wall_time_s']['p50'])} s; "
        f"episode 최소 표면 거리 표본: {CONTROL_HZ} Hz; 실행 중 GUI에서 이미지·영상을 열지 않음: yes",
        "",
        "| episode | video |",
        "|---:|---|",
    ]
    for index in sorted(VIDEO_EPISODE_INDICES):
        path = _video_path(index)
        if path.is_file():
            lines.append(f"| {index} | `{path}` |")
    lines += ["", "## Commit 목록", ""]
    commit_rows = subprocess.run(
        ("git", "log", "--format=%h %s", "1133457..HEAD"),
        cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True, check=False,
    )
    baseline = subprocess.run(
        ("git", "show", "-s", "--format=%h %s", "1133457"),
        cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True, check=False,
    )
    commits = [baseline.stdout.strip(), *[line for line in commit_rows.stdout.splitlines() if line.strip()]]
    lines.extend(f"- `{value}`" for value in commits if value)
    if intermediate:
        lines += ["", "중간 보고서: episode index 0–7 완료 시점 수치."]
    return "\n".join(lines) + "\n"


def _write_intermediate_report(episodes: list[dict[str, Any]], preflight: dict[str, Any],
                               health: dict[str, Any]) -> None:
    if INTERMEDIATE_REPORT_PATH.exists():
        return
    summary = _build_run_summary(preflight, episodes, health, None)
    _atomic_replace_text(INTERMEDIATE_REPORT_PATH, _markdown_summary(summary, episodes, intermediate=True))


def _check_ffmpeg() -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg with libx264 is not available in PATH")
    result = subprocess.run((ffmpeg, "-hide_banner", "-encoders"), capture_output=True,
                            text=True, timeout=15.0, check=False)
    if result.returncode != 0 or "libx264" not in result.stdout:
        raise RuntimeError("ffmpeg libx264 encoder is unavailable")
    return {"path": ffmpeg, "libx264": True, "cpu_threads": 1}


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    EPISODES_ROOT.mkdir(parents=True, exist_ok=True)
    VIDEOS_ROOT.mkdir(parents=True, exist_ok=True)
    memory_max_bytes = int(os.environ.get("BOOST_SIM_EVAL_MEMORY_MAX_BYTES", "0"))
    if memory_max_bytes <= 0:
        raise RuntimeError("BOOST_SIM_EVAL_MEMORY_MAX_BYTES must be set by the run wrapper")
    if not GC_CHECKPOINT.is_file():
        raise RuntimeError(f"GC v2 EMA 100k checkpoint is missing: {GC_CHECKPOINT}")
    ffmpeg_check = _check_ffmpeg()
    try:
        gpu_preflight = preflight_gpu_and_kernel()
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        failed_preflight = {
            "stage": "v3_preflight", "profile": PROFILE,
            "gpu_preflight": {"pass": False, "error": f"{type(exc).__name__}: {exc}"},
            "input_equality": {}, "qpos_mapping": {}, "soft_rest_check": None,
            "contact_configuration": {}, "hard_pass": False,
            "worker_count": 1, "gpu_process_count_max": 1,
        }
        if not HARD_CHECKS_PATH.exists():
            write_json_atomic(HARD_CHECKS_PATH, failed_preflight)
        summary = _build_run_summary(
            failed_preflight, _episode_collection(), _health_summary(OUTPUT_ROOT / "health.csv"),
            "gpu_preflight_failed",
        )
        _atomic_replace_json(RUN_SUMMARY_PATH, summary)
        _atomic_replace_text(REPORT_PATH, _markdown_summary(summary, _episode_collection(), intermediate=False))
        print(f"[v3] GPU preflight failed: {failed_preflight['gpu_preflight']['error']}")
        return 1
    gpu_preflight["pass"] = True
    states = load_initial_states()
    if len(states) != 16:
        raise RuntimeError(f"expected 16 first-open states, received {len(states)}")
    if [state.trial_number for state in states] != sorted(state.trial_number for state in states):
        raise RuntimeError("initial states are not ordered by trajectory number")
    gpu_preflight["ffmpeg"] = ffmpeg_check
    monitor = GpuHealthMonitor(
        OUTPUT_ROOT / "health.csv", memory_max_bytes,
        gpu_preflight["baseline_kernel_lines"], interval_s=30.0,
    )
    monitor.start()
    theia_model = None
    gc_model = None
    renderer = None
    preflight = None
    input_check = None
    hard_failure = None
    stop_reason = None
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable after nvidia-smi preflight")
        torch.cuda.set_per_process_memory_fraction(0.5, device=torch.cuda.current_device())
        norm = _load_norm()
        policy_rows = _load_policy_rows()
        kinematics = G1Dex1Model()

        if HARD_CHECKS_PATH.is_file():
            preflight = json.loads(HARD_CHECKS_PATH.read_text(encoding="utf-8"))
            if preflight.get("hard_pass") is not True:
                raise HardCheckFailure("saved_preflight", preflight)
            input_check = preflight["input_equality"]
            gc_model, device = _load_policy("gc")
        else:
            theia_model = load_theia_model()
            gc_model, device = _load_policy("gc")
            input_check = _input_equality_check(theia_model, gc_model, device, norm, kinematics)
            if monitor.stop_episode.is_set():
                raise RuntimeError(f"health monitor stopped during input check: {monitor.stop_reason}")
            preflight, model, contact, locked_joints = _hard_checks(
                states, input_check, gpu_preflight, monitor,
            )

        if preflight is not None and "model" not in locals():
            _, model, contact, locked_joints = _hard_checks(
                states, input_check, gpu_preflight, monitor,
            )
        if theia_model is None:
            theia_model = load_theia_model()
        if gc_model is None:
            gc_model, device = _load_policy("gc")
        if device.type != "cuda":
            raise RuntimeError(f"GC v2 policy loaded on {device}, expected CUDA")

        control = _make_proprio_control_config()
        base_geoms, parcel_geoms = _surface_geom_ids(model)
        renderer = mj.Renderer(model, width=640, height=480)
        completed: list[dict[str, Any]] = []
        for index, state in enumerate(states):
            if monitor.stop_episode.is_set():
                stop_reason = monitor.stop_reason
                break
            saved = _resume_episode(index, state)
            if saved is not None:
                completed.append(saved)
                continue
            result = _run_episode(
                index, state, model=model, locked_joints=locked_joints, renderer=renderer,
                theia_model=theia_model, gc_model=gc_model, device=device, norm=norm,
                kinematics=kinematics, policy_rows=policy_rows, control=control,
                monitor=monitor, base_geoms=base_geoms, parcel_geoms=parcel_geoms,
            )
            if result.get("status") != "complete":
                stop_reason = result.get("discard_reason") or monitor.stop_reason or "episode_discarded"
                break
            completed.append(result)
            torch.cuda.empty_cache()
            first_eight = [item for item in completed if _episode_index(item) < 8]
            if (index >= 7 and len(first_eight) == 8
                    and not any(item["grasp_reached"] for item in first_eight)):
                _write_intermediate_report(first_eight, preflight, _health_summary(OUTPUT_ROOT / "health.csv"))
                print("[v3] first 8 episodes: grasp_count=0; intermediate numeric report written; continuing")
            _cooldown_after_episode(monitor)
            if monitor.stop_episode.is_set():
                stop_reason = monitor.stop_reason
                break

        if monitor.stop_episode.is_set() and stop_reason is None:
            stop_reason = monitor.stop_reason
    except HardCheckFailure as exc:
        preflight = exc.result
        hard_failure = exc.name
        stop_reason = f"hard_check_failed:{exc.name}"
    finally:
        if renderer is not None:
            renderer.close()
        monitor.close()

    all_completed = _episode_collection()
    health = _health_summary(OUTPUT_ROOT / "health.csv")
    if preflight is None:
        preflight = json.loads(HARD_CHECKS_PATH.read_text(encoding="utf-8"))
    summary = _build_run_summary(preflight, all_completed, health, stop_reason)
    _atomic_replace_json(RUN_SUMMARY_PATH, summary)
    report = _markdown_summary(summary, all_completed, intermediate=False)
    _atomic_replace_text(REPORT_PATH, report)
    if stop_reason:
        print(f"[v3] stopped: {stop_reason}; completed={len(all_completed)}/16; current episode discarded")
    else:
        print(f"[v3] finished: completed={len(all_completed)}/16; report={REPORT_PATH}")
    return 1 if hard_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())


