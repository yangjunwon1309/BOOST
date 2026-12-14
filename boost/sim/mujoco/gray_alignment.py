"""Real-data alignment reference and offline checks for the gray walk scene."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np
import yaml

from boost.perception.policy_learning.v2_absolute import rotation6_to_matrix
from boost.perception.dataset_config import get_dataset_settings, report_path as campaign_report_path
from boost.sim.mujoco.episode_objects import EpisodeObjects
from boost.sim.mujoco.sim_eval_v2_common import (
    JOINT_NAMES_29,
    REPO,
    SIM_CONFIG_PATH,
    compile_walk_model,
    _compile_walk_model_from_hello,
    load_yaml,
    model_signature,
)


GRAY_DERIVED_ROOT = get_dataset_settings("gray").derived_root
ROWS_PATH = GRAY_DERIVED_ROOT / "policy_v2/data/rows.npz"
ALIGN_REF_PATH = GRAY_DERIVED_ROOT / "policy_v3/align_ref.json"
ALIGN_REF_V2_PATH = GRAY_DERIVED_ROOT / "policy_v3/align_ref_v2.json"
REPORT_PATH = campaign_report_path("boost_sim_gray_align.md")
TABLE_HEIGHT_REPORT_PATH = campaign_report_path("boost_sim_gray_table_height.md")
AXES = ("x", "y", "z")


def _finite_vector(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}, got {result.shape}")
    return result


def _initial_gray_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    pelvis_xyz: np.ndarray | None = None,
    pelvis_yaw: float = 0.0,
) -> None:
    sim_config = load_yaml(SIM_CONFIG_PATH)
    body_config_path = REPO / sim_config["body_config"]
    body_config = load_yaml(body_config_path)
    q29 = np.asarray(body_config["default_angles"], dtype=np.float64).reshape(29).copy()
    q29[15:29] = 0.0

    pelvis_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))
    if pelvis_id < 0:
        raise RuntimeError("gray model is missing pelvis")
    root_joint = int(model.body_jntadr[pelvis_id])
    if root_joint < 0 or int(model.jnt_type[root_joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise RuntimeError("gray pelvis must have a free joint")
    root_qpos = int(model.jnt_qposadr[root_joint])
    xyz = np.asarray(
        pelvis_xyz if pelvis_xyz is not None else [0.0, 0.0, float(sim_config.get("initial_height", 0.793))],
        dtype=np.float64,
    )
    if xyz.shape != (3,) or not np.all(np.isfinite(xyz)) or not np.isfinite(pelvis_yaw):
        raise ValueError("pelvis test pose must be finite")
    half_yaw = float(pelvis_yaw) / 2.0
    data.qpos[root_qpos:root_qpos + 7] = [
        *xyz, np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw),
    ]

    joint_ids = np.asarray([
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
        for name in JOINT_NAMES_29
    ], dtype=np.int64)
    if np.any(joint_ids < 0):
        raise RuntimeError("gray model is missing one or more G1 body joints")
    data.qpos[model.jnt_qposadr[joint_ids]] = q29

    open_m = float(sim_config["dex1_stroke"]["open_m"])
    finger_ids = np.asarray([
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
        for name in (
            "left_dex1_finger_joint_1", "left_dex1_finger_joint_2",
            "right_dex1_finger_joint_1", "right_dex1_finger_joint_2",
        )
    ], dtype=np.int64)
    if np.any(finger_ids < 0):
        raise RuntimeError("gray model is missing Dex1 finger joints")
    data.qpos[model.jnt_qposadr[finger_ids]] = open_m
    mujoco.mj_forward(model, data)


def _finger_center_offset(
    model: mujoco.MjModel, data: mujoco.MjData, jaw_position_m: float,
) -> np.ndarray:
    finger_joint_ids = np.asarray([
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
        for name in ("right_dex1_finger_joint_1", "right_dex1_finger_joint_2")
    ], dtype=np.int64)
    hand_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
    finger_ids = np.asarray([
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
        for name in ("right_dex1_finger_link_1", "right_dex1_finger_link_2")
    ], dtype=np.int64)
    if np.any(finger_joint_ids < 0) or hand_id < 0 or np.any(finger_ids < 0):
        raise RuntimeError("gray model is missing Dex1 hand/finger bodies or joints")
    data.qpos[model.jnt_qposadr[finger_joint_ids]] = float(jaw_position_m)
    mujoco.mj_forward(model, data)
    hand_rotation = np.asarray(data.xmat[hand_id], dtype=np.float64).reshape(3, 3)
    hand_position = np.asarray(data.xpos[hand_id], dtype=np.float64)
    finger_mid = np.asarray(data.xpos[finger_ids], dtype=np.float64).mean(axis=0)
    return hand_rotation.T @ (finger_mid - hand_position)


def _finger_pad_center_world(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Return the midpoint of the two compiled Dex1 finger-pad geom centers."""
    pad_ids = np.asarray([
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
        for name in ("right_dex1_finger_pad_1", "right_dex1_finger_pad_2")
    ], dtype=np.int64)
    if np.any(pad_ids < 0):
        raise RuntimeError("gray model is missing right Dex1 finger-pad geoms")
    return np.asarray(data.geom_xpos[pad_ids], dtype=np.float64).mean(axis=0)


def _finger_pad_center_offset(
    model: mujoco.MjModel, data: mujoco.MjData, jaw_position_m: float,
) -> np.ndarray:
    finger_joint_ids = np.asarray([
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
        for name in ("right_dex1_finger_joint_1", "right_dex1_finger_joint_2")
    ], dtype=np.int64)
    hand_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
    if np.any(finger_joint_ids < 0) or hand_id < 0:
        raise RuntimeError("gray model is missing Dex1 hand/finger joints or pad geoms")
    data.qpos[model.jnt_qposadr[finger_joint_ids]] = float(jaw_position_m)
    mujoco.mj_forward(model, data)
    hand_rotation = np.asarray(data.xmat[hand_id], dtype=np.float64).reshape(3, 3)
    hand_position = np.asarray(data.xpos[hand_id], dtype=np.float64)
    pad_mid = _finger_pad_center_world(model, data)
    return hand_rotation.T @ (pad_mid - hand_position)


def _axis_statistics(values: np.ndarray) -> dict[str, dict[str, float]]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or not np.all(np.isfinite(array)):
        raise ValueError("alignment statistics require a finite N×3 array")
    percentiles = np.percentile(array, [10, 50, 90], axis=0)
    return {
        axis: {
            "median": float(percentiles[1, index]),
            "p10": float(percentiles[0, index]),
            "p90": float(percentiles[2, index]),
        }
        for index, axis in enumerate(AXES)
    }


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def build_align_ref() -> dict[str, Any]:
    if not ROWS_PATH.is_file():
        raise FileNotFoundError(f"gray policy_v2 rows are missing: {ROWS_PATH}")
    model, _ = compile_walk_model("gray")
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    _initial_gray_state(model, data)

    sim_config = load_yaml(SIM_CONFIG_PATH)
    stroke = sim_config["dex1_stroke"]
    closed_m = float(stroke["closed_m"])
    open_m = float(stroke["open_m"])
    jaw_states = {
        "closed": closed_m,
        "middle": (closed_m + open_m) / 2.0,
        "open": open_m,
    }
    jaw_offsets = {
        name: _finger_center_offset(model, data, position)
        for name, position in jaw_states.items()
    }
    offset = jaw_offsets["open"]
    jaw_differences = {
        name: float(np.linalg.norm(value - offset))
        for name, value in jaw_offsets.items()
    }
    jaw_max_difference = max(jaw_differences.values())
    if jaw_max_difference > 0.001:
        raise ValueError(
            "finger-center offset changes with jaw position by more than 1 mm: "
            f"{jaw_differences}"
        )

    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        required = ("hand_p", "hand_r6", "phase", "row_trial", "row_ids", "trial_names")
        missing = [name for name in required if name not in saved.files]
        if missing:
            raise ValueError(f"policy_v2 rows missing required fields: {missing}")
        rows = {name: saved[name].copy() for name in required}
    hand_p = np.asarray(rows["hand_p"], dtype=np.float64)
    hand_r6 = np.asarray(rows["hand_r6"], dtype=np.float64)
    phase = np.asarray(rows["phase"], dtype=np.int64)
    row_trial = np.asarray(rows["row_trial"], dtype=np.int64)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    trial_names = np.asarray(rows["trial_names"]).astype(str)
    count = len(row_trial)
    if (hand_p.shape != (count, 3) or hand_r6.shape != (count, 6)
            or phase.shape != (count,) or row_ids.shape != (count,)
            or np.any(row_trial < 0) or np.any(row_trial >= len(trial_names))):
        raise ValueError("policy_v2 row arrays have inconsistent shapes or trial indices")
    if (not np.all(np.isfinite(hand_p)) or not np.all(np.isfinite(hand_r6))
            or not np.isin(phase, (0, 1, 2)).all()):
        raise ValueError("policy_v2 hand pose/phase rows contain invalid values")

    trials = []
    for trial_index, trial_name in enumerate(trial_names):
        indices = np.flatnonzero(row_trial == trial_index)
        if not len(indices):
            continue
        indices = indices[np.argsort(row_ids[indices], kind="stable")]
        grasp_candidates = indices[phase[indices] == 1]
        release_candidates = indices[phase[indices] == 2]
        if not len(grasp_candidates) or not len(release_candidates):
            continue
        start_index = int(indices[0])
        grasp_index = int(grasp_candidates[0])
        release_index = int(release_candidates[0])
        grasp_rotation = rotation6_to_matrix(hand_r6[grasp_index])
        release_rotation = rotation6_to_matrix(hand_r6[release_index])
        grasp_point = hand_p[grasp_index] + grasp_rotation @ offset
        release_point = hand_p[release_index] + release_rotation @ offset
        grasp_yaw = float(np.degrees(np.arctan2(grasp_rotation[1, 0], grasp_rotation[0, 0])))
        trials.append({
            "trial": str(trial_name),
            "k_c": int(row_ids[grasp_index]),
            "k_r": int(row_ids[release_index]),
            "g": grasp_point.tolist(),
            "b": release_point.tolist(),
            "start_hand_p": hand_p[start_index].tolist(),
            "grasp_hand_yaw_deg": grasp_yaw,
        })
    if not trials:
        raise ValueError("no trial has both phase 1 and phase 2 rows")

    result = {
        "o_f": offset.tolist(),
        "jaw_offset_check": {
            "jaw_positions_m": jaw_states,
            "offset_difference_from_open_m": jaw_differences,
            "max_difference_m": float(jaw_max_difference),
            "passed_1mm": bool(jaw_max_difference <= 0.001),
        },
        "trials": trials,
        "statistics": {
            "g": _axis_statistics(np.asarray([item["g"] for item in trials])),
            "b": _axis_statistics(np.asarray([item["b"] for item in trials])),
            "start_hand_p": _axis_statistics(
                np.asarray([item["start_hand_p"] for item in trials]),
            ),
        },
        "trial_count": len(trials),
        "source": {
            "rows_path": str(ROWS_PATH),
            "rows_sha256": _sha256_file(ROWS_PATH),
            "model_signature": model_signature(model),
        },
    }
    if ALIGN_REF_PATH.exists():
        existing = json.loads(ALIGN_REF_PATH.read_text(encoding="utf-8"))
        if existing.get("source") == result["source"]:
            return existing
        raise FileExistsError(
            f"align_ref already exists with different inputs; refusing overwrite: {ALIGN_REF_PATH}"
        )
    _atomic_json(ALIGN_REF_PATH, result)
    return result


def build_align_ref_v2() -> dict[str, Any]:
    """Build the gray alignment reference from Dex1 finger-pad geom centers."""
    if not ROWS_PATH.is_file():
        raise FileNotFoundError(f"gray policy_v2 rows are missing: {ROWS_PATH}")
    model, _ = compile_walk_model("gray")
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    _initial_gray_state(model, data)

    sim_config = load_yaml(SIM_CONFIG_PATH)
    stroke = sim_config["dex1_stroke"]
    closed_m = float(stroke["closed_m"])
    open_m = float(stroke["open_m"])
    jaw_states = {
        "closed": closed_m,
        "middle": (closed_m + open_m) / 2.0,
        "open": open_m,
    }
    jaw_offsets = {
        name: _finger_pad_center_offset(model, data, position)
        for name, position in jaw_states.items()
    }
    offset = jaw_offsets["open"]
    jaw_differences = {
        name: float(np.linalg.norm(value - offset))
        for name, value in jaw_offsets.items()
    }
    jaw_max_difference = max(jaw_differences.values())
    offset_norm = float(np.linalg.norm(offset))
    if jaw_max_difference > 0.001 or offset_norm <= 0.02:
        raise ValueError(
            "Dex1 pad-center reference failed: "
            f"jaw_delta={jaw_differences}, offset_norm_m={offset_norm:.9g}"
        )

    _initial_gray_state(model, data)
    flex_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "parcel_gray"))
    if flex_id < 0:
        raise RuntimeError("gray model has no parcel_gray flex")
    EpisodeObjects(model, data, None, gray_flex_id=flex_id, gray_rng=np.random.default_rng(0))
    mujoco.mj_forward(model, data)
    flex_start = int(model.flex_vertadr[flex_id])
    flex_stop = flex_start + int(model.flex_vertnum[flex_id])
    parcel_center = np.asarray(data.flexvert_xpos[flex_start:flex_stop], dtype=np.float64).mean(axis=0)
    tabletop, _ = _table_top(model, data)
    c_parcel = float(parcel_center[2] - tabletop[2])
    if not np.isfinite(c_parcel):
        raise ValueError("gray parcel spawn center/tabletop offset is non-finite")

    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        required = ("hand_p", "hand_r6", "phase", "row_trial", "row_ids", "trial_names")
        missing = [name for name in required if name not in saved.files]
        if missing:
            raise ValueError(f"policy_v2 rows missing required fields: {missing}")
        rows = {name: saved[name].copy() for name in required}
    hand_p = np.asarray(rows["hand_p"], dtype=np.float64)
    hand_r6 = np.asarray(rows["hand_r6"], dtype=np.float64)
    phase = np.asarray(rows["phase"], dtype=np.int64)
    row_trial = np.asarray(rows["row_trial"], dtype=np.int64)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    trial_names = np.asarray(rows["trial_names"]).astype(str)
    count = len(row_trial)
    if (hand_p.shape != (count, 3) or hand_r6.shape != (count, 6)
            or phase.shape != (count,) or row_ids.shape != (count,)
            or np.any(row_trial < 0) or np.any(row_trial >= len(trial_names))):
        raise ValueError("policy_v2 row arrays have inconsistent shapes or trial indices")
    if (not np.all(np.isfinite(hand_p)) or not np.all(np.isfinite(hand_r6))
            or not np.isin(phase, (0, 1, 2)).all()):
        raise ValueError("policy_v2 hand pose/phase rows contain invalid values")

    trials = []
    for trial_index, trial_name in enumerate(trial_names):
        indices = np.flatnonzero(row_trial == trial_index)
        if not len(indices):
            continue
        indices = indices[np.argsort(row_ids[indices], kind="stable")]
        grasp_candidates = indices[phase[indices] == 1]
        release_candidates = indices[phase[indices] == 2]
        if not len(grasp_candidates) or not len(release_candidates):
            continue
        start_index = int(indices[0])
        grasp_index = int(grasp_candidates[0])
        release_index = int(release_candidates[0])
        grasp_rotation = rotation6_to_matrix(hand_r6[grasp_index])
        release_rotation = rotation6_to_matrix(hand_r6[release_index])
        grasp_point = hand_p[grasp_index] + grasp_rotation @ offset
        release_point = hand_p[release_index] + release_rotation @ offset
        grasp_yaw = float(np.degrees(np.arctan2(grasp_rotation[1, 0], grasp_rotation[0, 0])))
        trials.append({
            "trial": str(trial_name),
            "k_c": int(row_ids[grasp_index]),
            "k_r": int(row_ids[release_index]),
            "g_tip": grasp_point.tolist(),
            "b_tip": release_point.tolist(),
            "start_hand_p": hand_p[start_index].tolist(),
            "grasp_hand_yaw_deg": grasp_yaw,
        })
    if not trials:
        raise ValueError("no trial has both phase 1 and phase 2 rows")

    result = {
        "o_f_tip": offset.tolist(),
        "o_f_tip_norm_m": offset_norm,
        "finger_center_def": "pad_geom_mid",
        "jaw_offset_check": {
            "jaw_positions_m": jaw_states,
            "offset_difference_from_open_m": jaw_differences,
            "max_difference_m": float(jaw_max_difference),
            "passed_1mm": bool(jaw_max_difference <= 0.001),
        },
        "c_parcel_m": c_parcel,
        "h_table_real_m": float(np.median([item["g_tip"][2] for item in trials]) - c_parcel),
        "trials": trials,
        "statistics": {
            "g_tip": _axis_statistics(np.asarray([item["g_tip"] for item in trials])),
            "b_tip": _axis_statistics(np.asarray([item["b_tip"] for item in trials])),
            "start_hand_p": _axis_statistics(
                np.asarray([item["start_hand_p"] for item in trials]),
            ),
            "grasp_hand_yaw_deg": {
                "median": float(np.median([item["grasp_hand_yaw_deg"] for item in trials])),
                "p10": float(np.percentile([item["grasp_hand_yaw_deg"] for item in trials], 10)),
                "p90": float(np.percentile([item["grasp_hand_yaw_deg"] for item in trials], 90)),
            },
        },
        "trial_count": len(trials),
        "source": {
            "rows_path": str(ROWS_PATH),
            "rows_sha256": _sha256_file(ROWS_PATH),
            "model_signature": model_signature(model),
        },
    }
    if ALIGN_REF_V2_PATH.exists():
        existing = json.loads(ALIGN_REF_V2_PATH.read_text(encoding="utf-8"))
        if existing.get("source") == result["source"]:
            return existing
        raise FileExistsError(
            "align_ref_v2 already exists with different inputs; refusing overwrite: "
            f"{ALIGN_REF_V2_PATH}"
        )
    _atomic_json(ALIGN_REF_V2_PATH, result)
    return result


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_align_ref() -> dict[str, Any]:
    if not ALIGN_REF_PATH.is_file():
        raise FileNotFoundError(
            f"run `bash scripts/run_gc_walk_eval.sh align-ref` first; missing {ALIGN_REF_PATH}"
        )
    value = json.loads(ALIGN_REF_PATH.read_text(encoding="utf-8"))
    if ("o_f" not in value or "trials" not in value or "statistics" not in value
            or int(value.get("trial_count", 0)) != len(value.get("trials", []))):
        raise ValueError(f"align_ref has an invalid schema: {ALIGN_REF_PATH}")
    _finite_vector(value["o_f"], (3,), "align_ref.o_f")
    return value


def load_walk_align_ref() -> dict[str, Any]:
    """Prefer the pad-center reference; retain the old hand-base reference as fallback."""
    path = ALIGN_REF_V2_PATH if ALIGN_REF_V2_PATH.is_file() else ALIGN_REF_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"run `bash scripts/run_gc_walk_eval.sh align-ref-v2` first; missing {path}"
        )
    value = json.loads(path.read_text(encoding="utf-8"))
    is_v2 = path == ALIGN_REF_V2_PATH
    offset_key = "o_f_tip" if is_v2 else "o_f"
    if (offset_key not in value or "trials" not in value or "statistics" not in value
            or int(value.get("trial_count", 0)) != len(value.get("trials", []))):
        raise ValueError(f"alignment reference has an invalid schema: {path}")
    _finite_vector(value[offset_key], (3,), f"{path.name}.{offset_key}")
    if is_v2 and ("g_tip" not in value["statistics"] or "b_tip" not in value["statistics"]):
        raise ValueError(f"align_ref_v2 is missing finger-pad coordinates: {path}")
    return value


def select_reference(align_ref: dict[str, Any], parcel_ref: str) -> dict[str, Any]:
    g_key = "g_tip" if "g_tip" in align_ref.get("statistics", {}) else "g"
    b_key = "b_tip" if "b_tip" in align_ref.get("statistics", {}) else "b"
    version_label = "v2 (finger-pad center)" if g_key == "g_tip" else "v1 (hand base)"
    if parcel_ref == "median":
        return {
            "name": "median",
            "g": [align_ref["statistics"][g_key][axis]["median"] for axis in AXES],
            "b": [align_ref["statistics"][b_key][axis]["median"] for axis in AXES],
            "version": version_label,
        }
    for trial in align_ref["trials"]:
        if trial["trial"] == parcel_ref:
            return {
                "name": parcel_ref, "g": trial[g_key], "b": trial[b_key],
                "version": version_label,
            }
    raise ValueError(
        f"unknown --parcel-ref {parcel_ref!r}; choose median or one of the "
        "trial names listed in align_ref.json"
    )


def _table_top(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, int]:
    geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop"))
    if geom_id < 0:
        raise RuntimeError("gray scene is missing tabletop")
    center = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    return center + rotation[:, 2] * float(model.geom_size[geom_id, 2]), geom_id


def _box_inner_bounds(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    box_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fixed_open_cardboard_box"))
    if box_id < 0:
        raise RuntimeError("gray scene is missing fixed_open_cardboard_box")
    box_position = np.asarray(data.xpos[box_id], dtype=np.float64)
    box_rotation = np.asarray(data.xmat[box_id], dtype=np.float64).reshape(3, 3)
    local_centers: dict[str, np.ndarray] = {}
    local_halves: dict[str, np.ndarray] = {}
    for name in ("box_wall_left", "box_wall_right", "box_wall_front", "box_wall_rear"):
        geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
        if geom_id < 0:
            raise RuntimeError(f"gray scene is missing {name}")
        geom_rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
        local_centers[name] = box_rotation.T @ (
            np.asarray(data.geom_xpos[geom_id], dtype=np.float64) - box_position
        )
        local_halves[name] = np.abs(box_rotation.T @ geom_rotation) @ model.geom_size[geom_id]
    lower = np.asarray([
        local_centers["box_wall_left"][0] + local_halves["box_wall_left"][0],
        local_centers["box_wall_front"][1] + local_halves["box_wall_front"][1],
    ])
    upper = np.asarray([
        local_centers["box_wall_right"][0] - local_halves["box_wall_right"][0],
        local_centers["box_wall_rear"][1] - local_halves["box_wall_rear"][1],
    ])
    if not np.all(np.isfinite(np.r_[box_position, box_rotation.ravel(), lower, upper])) or np.any(lower >= upper):
        raise RuntimeError("gray box inside bounds are invalid")
    return box_position, box_rotation, lower, upper


class GrayAlignmentOverlay:
    """Read-only provider of alignment text and viewer-only sphere markers."""

    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData, flex_id: int,
        align_ref: dict[str, Any], parcel_ref: str = "median", table_dz: float = 0.0,
    ):
        self.model = model
        self.data = data
        self.flex_id = int(flex_id)
        self.align_ref = align_ref
        self.reference = select_reference(align_ref, parcel_ref)
        self.table_dz = float(table_dz)
        self.point_key = "g_tip" if "g_tip" in align_ref.get("statistics", {}) else "g"
        self._pelvis_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))
        self._vertex_start = int(model.flex_vertadr[self.flex_id])
        self._vertex_stop = self._vertex_start + int(model.flex_vertnum[self.flex_id])
        self._tabletop, _ = _table_top(model, data)
        self._box_position, self._box_rotation, self._box_lower, self._box_upper = _box_inner_bounds(model, data)
        self._all_grasp_points = np.asarray(
            [item[self.point_key] for item in align_ref["trials"]], dtype=np.float64,
        )

    @staticmethod
    def _cm(value: float) -> str:
        if not np.isfinite(value):
            raise ValueError("alignment overlay received a non-finite value")
        return f"{value * 100.0:.1f}"

    def __call__(self) -> tuple[str, str, list[dict[str, Any]]]:
        pelvis_position = np.asarray(self.data.xpos[self._pelvis_id], dtype=np.float64)
        pelvis_rotation = np.asarray(self.data.xmat[self._pelvis_id], dtype=np.float64).reshape(3, 3)
        world_vertices = np.asarray(
            self.data.flexvert_xpos[self._vertex_start:self._vertex_stop], dtype=np.float64,
        )
        if not len(world_vertices) or not np.all(np.isfinite(world_vertices)):
            raise RuntimeError("gray parcel flex vertices are unavailable for the viewer overlay")
        parcel_world = world_vertices.mean(axis=0)
        parcel_pelvis = pelvis_rotation.T @ (parcel_world - pelvis_position)
        g = _finite_vector(self.reference["g"], (3,), "reference g")
        b = _finite_vector(self.reference["b"], (3,), "reference b")
        delta = parcel_pelvis - g
        g_statistics = self.align_ref["statistics"][self.point_key]
        in_range = [
            float(g_statistics[axis]["p10"]) <= parcel_pelvis[index]
            <= float(g_statistics[axis]["p90"])
            for index, axis in enumerate(AXES)
        ]

        pelvis_yaw = np.arctan2(pelvis_rotation[1, 0], pelvis_rotation[0, 0])
        g_world = pelvis_position + pelvis_rotation @ g
        b_world = pelvis_position + pelvis_rotation @ b
        table_z = float(self._tabletop[2])
        b_local = self._box_rotation.T @ (b_world - self._box_position)
        inside_box = bool(np.all(b_local[:2] >= self._box_lower) and np.all(b_local[:2] <= self._box_upper))
        box_center = (self._box_lower + self._box_upper) / 2.0
        box_center_distance = float(np.linalg.norm(b_local[:2] - box_center))

        sim_table_pelvis_z = table_z - float(pelvis_position[2])
        robot_move = parcel_pelvis[:2] - g[:2]
        if "h_table_real_m" in self.align_ref:
            real_table_z = float(self.align_ref["h_table_real_m"])
            delta_table = sim_table_pelvis_z - real_table_z
            recommended_dz = self.table_dz - delta_table
            table_text = (
                f"table height (pelvis z): sim top={self._cm(sim_table_pelvis_z)} cm / "
                f"real estimate={self._cm(real_table_z)} cm -> delta={self._cm(delta_table)} cm; "
                f"current --table-dz={self._cm(self.table_dz)} cm; "
                f"recommended --table-dz={self._cm(recommended_dz)} cm ({recommended_dz:.5f} m)"
            )
        else:
            real_table_z = float(g_statistics["z"]["median"])
            table_text = (
                f"table height (pelvis z): sim={self._cm(sim_table_pelvis_z)} cm / "
                f"real g median={self._cm(real_table_z)} cm; reference {self.reference['version']}"
            )
        left = "\n".join([
            f"[real alignment] ref={self.reference['name']} ({self.reference['version']}; trial {self.align_ref['trial_count']})",
            "parcel center (pelvis): " + " ".join(f"{axis}={self._cm(parcel_pelvis[i])}" for i, axis in enumerate(AXES)) + " cm",
            f"parcel - real grasp: dx={self._cm(delta[0])} dy={self._cm(delta[1])} |dxy|={self._cm(np.linalg.norm(delta[:2]))} cm; g p10-p90 x/y/z={','.join('yes' if x else 'no' for x in in_range)}",
            f"real drop (blue) inside box: {'yes' if inside_box else 'no'}; to inner center={self._cm(box_center_distance)} cm",
            table_text,
            f"robot move suggestion: forward={self._cm(robot_move[0])} cm, left={self._cm(robot_move[1])} cm",
            "F5: place parcel at real grasp point | J/L: parcel Y +/- 1 cm",
        ])
        markers: list[dict[str, Any]] = [{
            "pos": g_world, "radius": 0.02, "rgba": (0.1, 0.9, 0.1, 0.6),
        }, {
            "pos": b_world, "radius": 0.02, "rgba": (0.1, 0.4, 1.0, 0.6),
        }]
        for point in self._all_grasp_points:
            world = pelvis_position + pelvis_rotation @ point
            markers.append({"pos": world, "radius": 0.008, "rgba": (1.0, 0.85, 0.0, 0.35)})
        if not np.all(np.isfinite(np.r_[pelvis_yaw, delta, parcel_pelvis, b_local, box_center_distance])):
            raise RuntimeError("gray alignment overlay produced non-finite values")
        return left, "", markers


def _format_cm_stats(stats: dict[str, dict[str, float]]) -> list[str]:
    rows = []
    for axis in AXES:
        values = stats[axis]
        rows.append(
            f"{axis}: median={values['median'] * 100:.3f}, "
            f"p10={values['p10'] * 100:.3f}, p90={values['p90'] * 100:.3f} cm"
        )
    return rows


def _run_alignment_checks(align_ref: dict[str, Any]) -> dict[str, Any]:
    model, _ = compile_walk_model("gray")
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    _initial_gray_state(model, data)
    flex_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "parcel_gray"))
    if flex_id < 0:
        raise RuntimeError("gray model has no parcel_gray flex")
    EpisodeObjects(model, data, None, gray_flex_id=flex_id, gray_rng=np.random.default_rng(0))
    mujoco.mj_forward(model, data)
    scene_objects = EpisodeObjects.from_current(model, data)
    pelvis_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))
    root_joint = int(model.body_jntadr[pelvis_id])
    root_qpos = int(model.jnt_qposadr[root_joint])
    flex_start = int(model.flex_vertadr[flex_id])
    flex_stop = flex_start + int(model.flex_vertnum[flex_id])
    table_top, _ = _table_top(model, data)
    radius = float(model.flex_radius[flex_id])
    g = np.asarray(select_reference(align_ref, "median")["g"], dtype=np.float64)

    box_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fixed_open_cardboard_box"))
    box_center_world = np.asarray(data.xpos[box_id], dtype=np.float64).copy()
    b = np.asarray(select_reference(align_ref, "median")["b"], dtype=np.float64)
    pose_cases = (
        ("default_release_aligned", 0.0, 0.0),
        ("yaw_plus_15_deg", np.deg2rad(15.0), 0.0),
        ("x_minus_5_cm", 0.0, -0.05),
    )
    placements = []
    for name, yaw, x_shift in pose_cases:
        half_yaw = yaw / 2.0
        yaw_rotation = np.asarray([
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ])
        pelvis_xy = box_center_world[:2] - (yaw_rotation @ b)[:2] + [x_shift, 0.0]
        pelvis_xyz = np.asarray([pelvis_xy[0], pelvis_xy[1], 0.793])
        data.qpos[root_qpos:root_qpos + 7] = [
            *pelvis_xyz, np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw),
        ]
        mujoco.mj_forward(model, data)
        pelvis_position = np.asarray(data.xpos[pelvis_id], dtype=np.float64).copy()
        pelvis_rotation = np.asarray(data.xmat[pelvis_id], dtype=np.float64).reshape(3, 3).copy()
        target_world = pelvis_position + pelvis_rotation @ g
        place_result = scene_objects.place_gray_aligned(
            model, data, flex_id, target_world[:2], float(yaw),
        )
        vertices = np.asarray(data.flexvert_xpos[flex_start:flex_stop], dtype=np.float64)
        center_pelvis = pelvis_rotation.T @ (vertices.mean(axis=0) - pelvis_position)
        target_pelvis = pelvis_rotation.T @ (target_world - pelvis_position)
        center_error_mm = float(np.linalg.norm(center_pelvis[:2] - target_pelvis[:2]) * 1000.0)
        min_z_error_mm = float((vertices[:, 2].min() - table_top[2] - radius - 0.0005) * 1000.0)
        passed = bool(
            place_result["placed"] and center_error_mm <= 5.0
            and abs(min_z_error_mm) <= 1.0
            and place_result["contact_check"] == "passed"
        )
        placements.append({
            "case": name, "placed": place_result["placed"],
            "center_xy_error_mm": center_error_mm,
            "minimum_vertex_height_error_mm": min_z_error_mm,
            "contact_check": place_result["contact_check"],
            "reason": place_result["reason"], "passed": passed,
        })
        if not passed:
            raise AssertionError(f"aligned placement check failed for {name}: {placements[-1]}")

    # At the simulator's initial origin the real grasp proxy is just outside
    # the tabletop. This is expected before the operator walks the blue marker
    # into the box; F5 must leave the spawn parcel untouched in that state.
    data.qpos[root_qpos:root_qpos + 7] = [0.0, 0.0, 0.793, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    initial_pelvis_position = np.asarray(data.xpos[pelvis_id], dtype=np.float64).copy()
    initial_pelvis_rotation = np.asarray(data.xmat[pelvis_id], dtype=np.float64).reshape(3, 3).copy()
    initial_target = initial_pelvis_position + initial_pelvis_rotation @ g
    initial_rejection = scene_objects.place_gray_aligned(
        model, data, flex_id, initial_target[:2], 0.0,
    )
    initial_rejection_passed = bool(
        not initial_rejection["placed"]
        and initial_rejection["reason"] == "target_xy_outside_tabletop"
    )
    if not initial_rejection_passed:
        raise AssertionError(f"sim initial-pose rejection check failed: {initial_rejection}")

    # Deliberately put the parcel center through the box's right wall and check
    # that collision rejection restores the saved spawn state.
    data.qpos[root_qpos:root_qpos + 7] = [-1.0, 0.0, 0.793, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    scene_objects.reset(model, data)
    before_vertices = np.asarray(data.flexvert_xpos[flex_start:flex_stop], dtype=np.float64).copy()
    box_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fixed_open_cardboard_box"))
    wall_target = np.asarray(data.xpos[box_id], dtype=np.float64)[:2] + np.asarray([0.098, 0.0])
    overlap = scene_objects.place_gray_aligned(model, data, flex_id, wall_target, 0.0)
    after_vertices = np.asarray(data.flexvert_xpos[flex_start:flex_stop], dtype=np.float64)
    rollback_mm = float(np.max(np.linalg.norm(after_vertices - before_vertices, axis=1)) * 1000.0)
    collision_rejection_passed = bool(
        not overlap["placed"] and overlap["reason"] == "parcel_penetrates_non_table_geom"
        and rollback_mm <= 1e-6
    )
    if not collision_rejection_passed:
        raise AssertionError(f"box-overlap rollback check failed: {overlap}, rollback={rollback_mm} mm")

    table_center = np.asarray(data.geom_xpos[int(mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop",
    ))], dtype=np.float64)
    table_size = model.geom_size[int(mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop",
    ))]
    outside_target = np.asarray([table_center[0] + float(table_size[0]) + 0.2, table_center[1]])
    outside_result = scene_objects.place_gray_aligned(model, data, flex_id, outside_target, 0.0)
    outside_rejection_passed = bool(
        not outside_result["placed"] and outside_result["reason"] == "target_xy_outside_tabletop"
    )
    if not outside_rejection_passed:
        raise AssertionError(f"outside-tabletop rejection check failed: {outside_result}")

    # The provider is read-only and is only passed to the interactive viewer.
    _initial_gray_state(model, data)
    scene_objects.reset(model, data)
    mujoco.mj_forward(model, data)
    provider = GrayAlignmentOverlay(model, data, flex_id, align_ref, "median")
    qpos_before = data.qpos.copy()
    left_text, right_text, markers = provider()
    marker_values = np.asarray([
        np.r_[marker["pos"], marker["radius"], marker["rgba"]] for marker in markers
    ], dtype=np.float64)
    provider_finite = bool(
        marker_values.size and np.all(np.isfinite(marker_values))
        and np.all(np.isfinite(data.qpos)) and "nan" not in (left_text + right_text).lower()
        and "inf" not in (left_text + right_text).lower()
        and np.array_equal(qpos_before, data.qpos)
    )
    if not provider_finite:
        raise AssertionError("alignment overlay provider produced invalid values or modified sim state")

    from boost.sim.mujoco.teleop_viewer import TeleopViewer

    scene = mujoco.MjvScene(model, maxgeom=10000)
    camera = mujoco.MjvCamera()
    option = mujoco.MjvOption()
    mujoco.mjv_defaultFreeCamera(model, camera)
    mujoco.mjv_updateScene(
        model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene,
    )
    scene_before = int(scene.ngeom)
    viewer_probe = object.__new__(TeleopViewer)
    viewer_probe._scene = scene
    viewer_probe._overlay_data = (left_text, right_text, markers)
    viewer_probe._append_overlay_markers()
    viewer_marker_count = int(scene.ngeom) - scene_before
    if viewer_marker_count != len(markers):
        raise AssertionError(
            f"viewer added {viewer_marker_count} of {len(markers)} alignment markers"
        )

    from boost.sim.mujoco.sim_eval_v3_gc_soft import _render_rgb

    renderer = mujoco.Renderer(model, height=480, width=640)
    try:
        before = {
            camera: _render_rgb(renderer, data, camera)
            for camera in ("head_camera_left", "right_wrist_camera")
        }
        provider()
        after = {
            camera: _render_rgb(renderer, data, camera)
            for camera in ("head_camera_left", "right_wrist_camera")
        }
    finally:
        renderer.close()
    image_equal = {
        camera: bool(np.array_equal(before[camera], after[camera])) for camera in before
    }
    if not all(image_equal.values()):
        raise AssertionError(f"viewer alignment provider changed camera render bytes: {image_equal}")
    return {
        "placement_cases": placements,
        "box_overlap_rejected_and_restored": collision_rejection_passed,
        "box_overlap_reason": overlap["reason"],
        "box_overlap_collision_count": len(overlap["collisions"]),
        "rollback_max_vertex_delta_mm": rollback_mm,
        "initial_sim_pose_outside_tabletop_rejected": initial_rejection_passed,
        "initial_sim_pose_target_xy_world_m": initial_target[:2].tolist(),
        "outside_tabletop_rejected": outside_rejection_passed,
        "provider_finite_and_read_only": provider_finite,
        "provider_marker_count": len(markers),
        "viewer_marker_count": viewer_marker_count,
        "camera_bytes_equal_with_provider_call": image_equal,
    }


def _geom_vertical_bounds(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> tuple[float, float]:
    center = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    half_z = float(np.abs(rotation[2, :]) @ np.asarray(model.geom_size[geom_id], dtype=np.float64))
    return float(center[2] - half_z), float(center[2] + half_z)


def _table_dz_geometry(model: mujoco.MjModel, data: mujoco.MjData, flex_id: int) -> dict[str, Any]:
    tabletop, tabletop_id = _table_top(model, data)
    tabletop_top_z = float(tabletop[2])
    leg_ids = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index): index
        for index in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index) or "").startswith("table_leg_")
    }
    box_floor_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "box_floor"))
    if len(leg_ids) != 4 or box_floor_id < 0:
        raise RuntimeError("gray scene is missing tabletop, four table legs, or box floor")
    leg_bottoms = {
        name: _geom_vertical_bounds(model, data, geom_id)[0]
        for name, geom_id in sorted(leg_ids.items())
    }
    box_floor_top = _geom_vertical_bounds(model, data, box_floor_id)[1]
    floor_geoms = {}
    for name in ("room_floor_collision", "floor_photo_visual"):
        geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
        if geom_id < 0:
            raise RuntimeError(f"gray scene is missing {name}")
        floor_geoms[name] = {
            "pos": np.asarray(data.geom_xpos[geom_id], dtype=np.float64).tolist(),
            "rotation": np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3).tolist(),
        }
    flex_start = int(model.flex_vertadr[flex_id])
    flex_stop = flex_start + int(model.flex_vertnum[flex_id])
    parcel_min_z = float(np.min(data.flexvert_xpos[flex_start:flex_stop, 2]))
    return {
        "tabletop_top_world_z_m": tabletop_top_z,
        "tabletop_geom_id": tabletop_id,
        "table_leg_bottom_world_z_m": leg_bottoms,
        "box_floor_top_world_z_m": box_floor_top,
        "floor_geoms": floor_geoms,
        "parcel_min_vertex_world_z_m": parcel_min_z,
        "parcel_min_vertex_above_tabletop_m": parcel_min_z - tabletop_top_z,
    }


def _run_table_dz_checks(align_ref: dict[str, Any]) -> dict[str, Any]:
    values = (0.0, 0.05, -0.03)
    records = []
    models: dict[float, mujoco.MjModel] = {}
    reference = select_reference(align_ref, "median")
    for table_dz in values:
        model, _contact = compile_walk_model("gray", table_dz=table_dz)
        model.opt.timestep = 0.002
        data = mujoco.MjData(model)
        _initial_gray_state(model, data)
        flex_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "parcel_gray"))
        if flex_id < 0:
            raise RuntimeError("gray model has no parcel_gray flex")
        EpisodeObjects(model, data, None, gray_flex_id=flex_id,
                       gray_rng=np.random.default_rng(0))
        mujoco.mj_forward(model, data)
        geometry = _table_dz_geometry(model, data, flex_id)
        client_finger_center = _finger_pad_center_world(model, data)
        pad_ids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)) for name in (
            "right_dex1_finger_pad_1", "right_dex1_finger_pad_2",
        )]
        expected_finger_center = np.asarray(data.geom_xpos[pad_ids], dtype=np.float64).mean(axis=0)
        client_finger_center_error_mm = float(
            np.linalg.norm(client_finger_center - expected_finger_center) * 1000.0
        )
        if client_finger_center_error_mm > 1e-6:
            raise AssertionError(
                f"gray client finger center differs from pad geometry by "
                f"{client_finger_center_error_mm:.9g} mm"
            )

        pelvis_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))
        pelvis_joint = int(model.body_jntadr[pelvis_id])
        pelvis_qpos = int(model.jnt_qposadr[pelvis_joint])
        box_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fixed_open_cardboard_box"))
        box_position = np.asarray(data.xpos[box_id], dtype=np.float64).copy()
        pelvis_xy = box_position[:2] - np.asarray(reference["b"], dtype=np.float64)[:2]
        data.qpos[pelvis_qpos:pelvis_qpos + 2] = pelvis_xy
        mujoco.mj_forward(model, data)
        pelvis_position = np.asarray(data.xpos[pelvis_id], dtype=np.float64).copy()
        pelvis_rotation = np.asarray(data.xmat[pelvis_id], dtype=np.float64).reshape(3, 3).copy()
        grasp_target_world = pelvis_position + pelvis_rotation @ np.asarray(reference["g"], dtype=np.float64)
        box_position, box_rotation, box_lower, box_upper = _box_inner_bounds(model, data)
        release_world = pelvis_position + pelvis_rotation @ np.asarray(reference["b"], dtype=np.float64)
        release_local = box_rotation.T @ (release_world - box_position)
        release_in_box = bool(
            np.all(release_local[:2] >= box_lower) and np.all(release_local[:2] <= box_upper)
        )
        objects = EpisodeObjects.from_current(model, data)
        placement = objects.place_gray_aligned(
            model, data, flex_id, grasp_target_world[:2], 0.0,
        )
        placement_passed = bool(
            placement["placed"] and release_in_box
            and float(placement["center_error_xy_mm"]) <= 5.0
        )
        if not placement_passed:
            raise AssertionError(
                f"F5 finger-pad reference placement failed at table_dz={table_dz}: "
                f"release_in_box={release_in_box}, placement={placement}"
            )
        overlay = GrayAlignmentOverlay(
            model, data, flex_id, align_ref, "median", table_dz=table_dz,
        )
        overlay_text, _right_text, markers = overlay()
        expected_markers = [
            pelvis_position + pelvis_rotation @ np.asarray(reference["g"], dtype=np.float64),
            pelvis_position + pelvis_rotation @ np.asarray(reference["b"], dtype=np.float64),
            *[
                pelvis_position + pelvis_rotation @ np.asarray(item["g_tip"], dtype=np.float64)
                for item in align_ref["trials"]
            ],
        ]
        marker_position_error_mm = float(np.max(np.abs(
            np.asarray([marker["pos"] for marker in markers], dtype=np.float64)
            - np.asarray(expected_markers, dtype=np.float64)
        )) * 1000.0)
        marker_points_passed = bool(
            marker_position_error_mm <= 1e-6 and "recommended --table-dz" in overlay_text
        )
        if not marker_points_passed:
            raise AssertionError(
                f"overlay markers do not match finger-pad reference: "
                f"max error={marker_position_error_mm} mm"
            )
        records.append({
            "table_dz_m": table_dz,
            "model_signature": model_signature(model),
            **geometry,
            "release_marker_inside_box": release_in_box,
            "f5_placed": placement["placed"],
            "f5_center_error_xy_mm": float(placement["center_error_xy_mm"]),
            "f5_minimum_vertex_height_error_mm": float(
                (geometry["parcel_min_vertex_world_z_m"]
                 - geometry["tabletop_top_world_z_m"]
                 - float(model.flex_radius[flex_id]) - 0.0005) * 1000.0
            ),
            "client_pad_center_error_mm": client_finger_center_error_mm,
            "overlay_marker_position_error_mm": marker_position_error_mm,
            "overlay_markers_match_reference": marker_points_passed,
        })
        models[table_dz] = model

    baseline = records[0]
    for record in records:
        dz = float(record["table_dz_m"])
        record["tabletop_delta_error_mm"] = (
            record["tabletop_top_world_z_m"] - baseline["tabletop_top_world_z_m"] - dz
        ) * 1000.0
        record["box_floor_delta_error_mm"] = (
            record["box_floor_top_world_z_m"] - baseline["box_floor_top_world_z_m"] - dz
        ) * 1000.0
        record["table_leg_bottom_max_delta_mm"] = max(
            abs(record["table_leg_bottom_world_z_m"][name]
                - baseline["table_leg_bottom_world_z_m"][name]) * 1000.0
            for name in baseline["table_leg_bottom_world_z_m"]
        )
        record["floor_geom_position_max_delta_mm"] = max(
            float(np.linalg.norm(
                np.asarray(record["floor_geoms"][name]["pos"])
                - np.asarray(baseline["floor_geoms"][name]["pos"])
            ) * 1000.0)
            for name in baseline["floor_geoms"]
        )
        record["floor_geom_rotation_max_delta"] = max(
            float(np.max(np.abs(
                np.asarray(record["floor_geoms"][name]["rotation"])
                - np.asarray(baseline["floor_geoms"][name]["rotation"])
            )))
            for name in baseline["floor_geoms"]
        )
        record["parcel_spawn_offset_error_mm"] = (
            record["parcel_min_vertex_above_tabletop_m"]
            - (float(models[dz].flex_radius[int(mujoco.mj_name2id(
                models[dz], mujoco.mjtObj.mjOBJ_FLEX, "parcel_gray",
            ))]) + 0.0005)
        ) * 1000.0
        record["geometry_passed_1mm"] = bool(
            abs(record["tabletop_delta_error_mm"]) <= 1.0
            and abs(record["box_floor_delta_error_mm"]) <= 1.0
            and record["table_leg_bottom_max_delta_mm"] <= 1.0
            and record["floor_geom_position_max_delta_mm"] <= 1e-6
            and record["floor_geom_rotation_max_delta"] <= 1e-12
            and abs(record["parcel_spawn_offset_error_mm"]) <= 1.0
        )
        if not record["geometry_passed_1mm"]:
            raise AssertionError(f"table dz geometry check failed: {record}")
    signatures = [record["model_signature"] for record in records]
    if len(set(signatures)) != len(values):
        raise AssertionError(f"model_signature did not distinguish table dz values: {signatures}")

    hello = {
        "ok": True, "scene": "gray", "table_dz_m": 0.05,
        "model_signature": records[1]["model_signature"],
    }
    client_model, _client_contact, client_dz = _compile_walk_model_from_hello(hello)
    client_model.opt.timestep = 0.002
    if client_dz != 0.05 or model_signature(client_model) != hello["model_signature"]:
        raise AssertionError("hello table_dz_m did not reproduce the server compile signature")
    return {
        "deltas": records,
        "model_signatures_distinct": True,
        "mock_hello_client_compile_matches": True,
        "mock_hello_table_dz_m": client_dz,
        "mock_hello_model_signature": model_signature(client_model),
    }


def _report_table_height(align_ref: dict[str, Any], checks: dict[str, Any]) -> Path:
    old = json.loads(ALIGN_REF_PATH.read_text(encoding="utf-8")) if ALIGN_REF_PATH.is_file() else None
    headless_lines = ["- not run yet"]
    if TABLE_HEIGHT_REPORT_PATH.is_file():
        previous_lines = TABLE_HEIGHT_REPORT_PATH.read_text(encoding="utf-8").splitlines()
        try:
            section_start = previous_lines.index("### Headless stand recommendation") + 1
            section_end = next(
                index for index in range(section_start, len(previous_lines))
                if previous_lines[index].startswith("## ")
            )
            preserved = previous_lines[section_start:section_end]
            while preserved and not preserved[0].strip():
                preserved.pop(0)
            while preserved and not preserved[-1].strip():
                preserved.pop()
            if any(line.strip() for line in preserved):
                headless_lines = preserved
        except (ValueError, StopIteration):
            pass
    lines = [
        "# BOOST gray sim — finger-pad reference and table height correction", "",
        "## Alignment reference", "",
        f"- align_ref_v1: `{ALIGN_REF_PATH}` (unchanged)",
        f"- align_ref_v2: `{ALIGN_REF_V2_PATH}`",
        f"- trial count: {align_ref['trial_count']}",
        f"- finger center definition: `{align_ref['finger_center_def']}`",
        f"- o_f_tip (m): `{align_ref['o_f_tip']}`; norm={align_ref['o_f_tip_norm_m']:.9f}",
        f"- jaw max offset difference: {align_ref['jaw_offset_check']['max_difference_m'] * 1000:.6f} mm; ≤1 mm={align_ref['jaw_offset_check']['passed_1mm']}",
        f"- c_parcel: {align_ref['c_parcel_m'] * 1000:.6f} mm",
        f"- h_table_real: {align_ref['h_table_real_m'] * 100:.6f} cm",
        "", "### Reference points (m; pelvis frame)", "",
        "| point | axis | median | p10 | p90 |",
        "|---|---|---:|---:|---:|",
    ]
    for name in ("g_tip", "b_tip", "start_hand_p"):
        for axis in AXES:
            value = align_ref["statistics"][name][axis]
            lines.append(
                f"| {name} | {axis} | {value['median']:.6f} | {value['p10']:.6f} | {value['p90']:.6f} |"
            )
    yaw = align_ref["statistics"]["grasp_hand_yaw_deg"]
    lines += [
        "", "### Reference points v1 / v2", "",
        "| point | axis | v1 hand-base median (m) | v2 pad-center median (m) | delta (mm) |",
        "|---|---|---:|---:|---:|",
    ]
    if old is not None:
        for name_old, name_new, label in (
            ("g", "g_tip", "grasp ref"),
            ("b", "b_tip", "release ref"),
            ("start_hand_p", "start_hand_p", "start hand base"),
        ):
            for axis in AXES:
                old_value = float(old["statistics"][name_old][axis]["median"])
                new_value = float(align_ref["statistics"][name_new][axis]["median"])
                lines.append(
                    f"| {label} | {axis} | {old_value:.6f} | {new_value:.6f} | {(new_value-old_value)*1000:.3f} |"
                )
    lines += [
        "", f"- grasp yaw (deg): median={yaw['median']:.6f}, p10={yaw['p10']:.6f}, p90={yaw['p90']:.6f}",
        "", "## Table dz offline checks", "",
        "| dz (m) | tabletop Δ err (mm) | box floor Δ err (mm) | leg bottom max Δ (mm) | floor geom pos Δ (mm) | pad center err (mm) | marker error (mm) | parcel spawn err (mm) | F5 | signature | pass |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for item in checks["deltas"]:
        lines.append(
            f"| {item['table_dz_m']:.3f} | {item['tabletop_delta_error_mm']:.6f} | "
            f"{item['box_floor_delta_error_mm']:.6f} | {item['table_leg_bottom_max_delta_mm']:.6f} | "
            f"{item['floor_geom_position_max_delta_mm']:.9f} | {item['client_pad_center_error_mm']:.9f} | "
            f"{item['overlay_marker_position_error_mm']:.9f} | "
            f"{item['parcel_spawn_offset_error_mm']:.6f} | {item['f5_placed']} "
            f"({item['f5_center_error_xy_mm']:.4f} mm; release in box={item['release_marker_inside_box']}) | "
            f"{item['model_signature'][:12]} | {item['geometry_passed_1mm']} |"
        )
    lines += [
        "", "### Client compile path", "",
        f"- mocked hello `table_dz_m`: {checks['mock_hello_table_dz_m']:.3f} m",
        f"- server/client model signature match: {checks['mock_hello_client_compile_matches']}",
        "", "### Headless stand recommendation", "",
        *headless_lines,
        "", "## Appendix: implementation corrections", "",
        "- The previous finger reference averaged finger-link body origins, which coincide with the hand-base origin. The v2 reference uses the two finger-pad geom centers.",
        "- The old align_ref.json was read for comparison only and was not modified.",
        "",
    ]
    TABLE_HEIGHT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TABLE_HEIGHT_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return TABLE_HEIGHT_REPORT_PATH


def run_align_ref_v2() -> dict[str, Any]:
    value = build_align_ref_v2()
    print(json.dumps({
        "output": str(ALIGN_REF_V2_PATH), "trial_count": value["trial_count"],
        "o_f_tip": value["o_f_tip"], "o_f_tip_norm_m": value["o_f_tip_norm_m"],
        "jaw_offset_check": value["jaw_offset_check"],
        "c_parcel_m": value["c_parcel_m"], "h_table_real_m": value["h_table_real_m"],
        "g_tip_statistics": value["statistics"]["g_tip"],
        "b_tip_statistics": value["statistics"]["b_tip"],
        "start_hand_p_statistics": value["statistics"]["start_hand_p"],
    }, ensure_ascii=False, indent=2))
    return value


def run_table_dz_check() -> dict[str, Any]:
    if not ALIGN_REF_V2_PATH.is_file():
        raise FileNotFoundError(f"run `align-ref-v2` first; missing {ALIGN_REF_V2_PATH}")
    align_ref = load_walk_align_ref()
    if "h_table_real_m" not in align_ref:
        raise ValueError("align_ref_v2 has no h_table_real_m")
    checks = _run_table_dz_checks(align_ref)
    report = _report_table_height(align_ref, checks)
    result = {"report": str(report), **checks}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _report(align_ref: dict[str, Any], checks: dict[str, Any]) -> Path:
    lines = [
        "# BOOST gray sim — real-data alignment display and parcel placement", "",
        f"- reference input: `{ROWS_PATH}`",
        f"- eligible trials: {align_ref['trial_count']}",
        "", "## Finger center offset", "",
        "| o_f x (cm) | o_f y (cm) | o_f z (cm) | max jaw-state delta (mm) | ≤1 mm |",
        "| ---: | ---: | ---: | ---: | --- |",
        "| " + " | ".join([
            *(f"{float(value) * 100:.4f}" for value in align_ref["o_f"]),
            f"{float(align_ref['jaw_offset_check']['max_difference_m']) * 1000:.6f}",
            str(align_ref["jaw_offset_check"]["passed_1mm"]),
        ]) + " |",
        "", "## Real pelvis-frame reference coordinates", "",
        "Values are centimeters; each row is one pelvis-frame axis.", "",
    ]
    for name, label in (("g", "grasp point g"), ("b", "release point b"), ("start_hand_p", "starting hand position")):
        lines += [f"### {label}", "", "| axis | median | p10 | p90 |", "| --- | ---: | ---: | ---: |"]
        for axis in AXES:
            values = align_ref["statistics"][name][axis]
            lines.append(
                f"| {axis} | {values['median'] * 100:.4f} | {values['p10'] * 100:.4f} | {values['p90'] * 100:.4f} |"
            )
        lines.append("")
    lines += [
        "## Offline checks", "",
        "### Aligned placement", "",
        "| pose | placed | center error XY (mm) | min height error (mm) | contact check | pass |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for item in checks["placement_cases"]:
        lines.append(
            f"| {item['case']} | {item['placed']} | {item['center_xy_error_mm']:.6f} | "
            f"{item['minimum_vertex_height_error_mm']:.6f} | {item['contact_check']} | {item['passed']} |"
        )
    lines += [
        "", "### Rejection and display", "",
        f"- box-overlap placement rejected and restored: {checks['box_overlap_rejected_and_restored']}",
        f"- box-overlap reason / contacts: {checks['box_overlap_reason']} / {checks['box_overlap_collision_count']}",
        f"- rollback max vertex delta: {checks['rollback_max_vertex_delta_mm']:.9f} mm",
        f"- sim initial-pose target XY (world): {checks['initial_sim_pose_target_xy_world_m']} m; outside-tabletop request rejected: {checks['initial_sim_pose_outside_tabletop_rejected']}",
        f"- outside-tabletop target rejected: {checks['outside_tabletop_rejected']}",
        f"- overlay provider finite and read-only: {checks['provider_finite_and_read_only']}",
        f"- viewer-only markers provided/added: {checks['provider_marker_count']} / {checks['viewer_marker_count']}",
        f"- head and right-wrist camera bytes equal before/after provider call: `{checks['camera_bytes_equal_with_provider_call']}`",
        "", "## Appendix: implementation corrections", "",
        "- No code corrections were required by the offline checks.",
        "- At the simulator's initial pelvis origin, the real grasp target is outside tabletop bounds and F5 is expected to reject it. The valid-pose placement checks put the real release point at the box center, then apply yaw +15° and world X −5 cm; this matches the viewer instruction to walk the blue marker into the box first.",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return REPORT_PATH


def run_align_ref() -> dict[str, Any]:
    value = build_align_ref()
    print(json.dumps({
        "output": str(ALIGN_REF_PATH), "trial_count": value["trial_count"],
        "o_f": value["o_f"], "jaw_offset_check": value["jaw_offset_check"],
    }, ensure_ascii=False, indent=2))
    return value


def run_align_check() -> dict[str, Any]:
    align_ref = load_align_ref()
    checks = _run_alignment_checks(align_ref)
    report = _report(align_ref, checks)
    result = {"report": str(report), **checks}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("align-ref", "align-ref-v2", "align-check", "table-dz-check"))
    args = parser.parse_args()
    if args.stage == "align-ref":
        run_align_ref()
    elif args.stage == "align-ref-v2":
        run_align_ref_v2()
    elif args.stage == "align-check":
        run_align_check()
    else:
        run_table_dz_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
