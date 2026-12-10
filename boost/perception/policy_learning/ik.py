from __future__ import annotations

import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from boost.perception.object_pose_graph.common import configure_worker_threads
from boost.perception.image_graph_theia_t.common import CAMERAS as GRAPH_CAMERAS
from boost.perception.image_graph_theia_t.embedding import _read_image_index

from .common import (
    DATA_ROOT, EXPECTED_TRIAL_COUNT, GRAPH_ROOT, OUTPUT_ROOT, ROOT, PolicyLearningError, finish_stage,
    load_manifest, read_json, sha256_file, sha256_json, validate_done,
    write_json_once,
)


JOINT_NAMES_29 = tuple((
    "left_hip_pitch_joint left_hip_roll_joint left_hip_yaw_joint left_knee_joint left_ankle_pitch_joint left_ankle_roll_joint "
    "right_hip_pitch_joint right_hip_roll_joint right_hip_yaw_joint right_knee_joint right_ankle_pitch_joint right_ankle_roll_joint "
    "waist_yaw_joint waist_roll_joint waist_pitch_joint left_shoulder_pitch_joint left_shoulder_roll_joint left_shoulder_yaw_joint "
    "left_elbow_joint left_wrist_roll_joint left_wrist_pitch_joint left_wrist_yaw_joint right_shoulder_pitch_joint right_shoulder_roll_joint "
    "right_shoulder_yaw_joint right_elbow_joint right_wrist_roll_joint right_wrist_pitch_joint right_wrist_yaw_joint"
).split())
RIGHT_ARM_JOINT_NAMES = tuple((
    "right_shoulder_pitch_joint right_shoulder_roll_joint right_shoulder_yaw_joint right_elbow_joint "
    "right_wrist_roll_joint right_wrist_pitch_joint right_wrist_yaw_joint"
).split())
EE_FRAME = "right_dex1_base_link"
DAMPING = 1e-3
MAX_ITERATIONS = 100
POSITION_TOLERANCE_M = 1e-3
ROTATION_TOLERANCE_RAD = math.radians(0.5)
STEP_NORM_LIMIT_RAD = 0.2
TRAIN_CHECK_COUNT = 2000
LOCAL_CHECK_COUNT = 1000
LOCAL_JITTER_RAD = 0.3
JOINT_LIMIT_MARGIN_FRACTION = 0.05
FRAME_MAX_AGE_NS = 100_000_000
WORKERS = 4
_DEFAULT_MODEL = None


@dataclass(frozen=True)
class IKSolution:
    q_arm7: np.ndarray
    failed: bool
    iterations: int
    position_error_m: float
    rotation_error_rad: float


class G1Dex1Model:
    def __init__(self, urdf_path: Path | None = None):
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(urdf_path or ROOT / "assets/robot/g1_29dof_with_dex1.urdf"))
        self.data = self.model.createData()
        self.joint_ids = {name: int(self.model.getJointId(name)) for name in JOINT_NAMES_29}
        if any(joint_id == 0 for joint_id in self.joint_ids.values()):
            missing = [name for name, joint_id in self.joint_ids.items() if joint_id == 0]
            raise PolicyLearningError(f"URDF is missing expected joints: {missing}")
        if set(self.joint_ids) != set(JOINT_NAMES_29):
            raise PolicyLearningError("URDF joint set differs from the 29-DoF G1 model")
        self.frame_id = int(self.model.getFrameId(EE_FRAME))
        if self.frame_id >= len(self.model.frames):
            raise PolicyLearningError(f"URDF is missing required frame {EE_FRAME}")
        self.q_indices = np.asarray([self.model.joints[self.joint_ids[name]].idx_q
                                     for name in JOINT_NAMES_29], dtype=np.int64)
        self.arm_positions = np.asarray([JOINT_NAMES_29.index(name) for name in RIGHT_ARM_JOINT_NAMES], dtype=np.int64)
        self.arm_v_indices = np.asarray([self.model.joints[self.joint_ids[name]].idx_v
                                         for name in RIGHT_ARM_JOINT_NAMES], dtype=np.int64)
        self.arm_lower = np.asarray([self.model.lowerPositionLimit[self.model.joints[self.joint_ids[name]].idx_q]
                                     for name in RIGHT_ARM_JOINT_NAMES], dtype=np.float64)
        self.arm_upper = np.asarray([self.model.upperPositionLimit[self.model.joints[self.joint_ids[name]].idx_q]
                                     for name in RIGHT_ARM_JOINT_NAMES], dtype=np.float64)

    def configuration(self, q29: np.ndarray) -> np.ndarray:
        q29 = np.asarray(q29, dtype=np.float64)
        if q29.shape != (29,) or not np.all(np.isfinite(q29)):
            raise ValueError(f"q_now29 must be 29 finite values, got {q29.shape}")
        q = self.pin.neutral(self.model)
        q[self.q_indices] = q29
        return q

    def forward(self, q29: np.ndarray) -> np.ndarray:
        q = self.configuration(q29)
        self.pin.forwardKinematics(self.model, self.data, q)
        self.pin.updateFramePlacements(self.model, self.data)
        return np.asarray(self.data.oMf[self.frame_id].homogeneous, dtype=np.float64).copy()

    def ik_right_arm(self, q_now29: np.ndarray, T_goal: np.ndarray) -> IKSolution:
        target = np.asarray(T_goal, dtype=np.float64)
        if target.shape != (4, 4) or not np.all(np.isfinite(target)):
            raise ValueError(f"T_goal must be a finite 4x4 transform, got {target.shape}")
        current_q29 = np.asarray(q_now29, dtype=np.float64).copy()
        if current_q29.shape != (29,) or not np.all(np.isfinite(current_q29)):
            raise ValueError(f"q_now29 must be 29 finite values, got {current_q29.shape}")
        current_q29[self.arm_positions] = np.clip(
            current_q29[self.arm_positions], self.arm_lower, self.arm_upper)
        oM_goal = self.pin.SE3(target[:3, :3], target[:3, 3])
        for iteration in range(MAX_ITERATIONS + 1):
            q = self.configuration(current_q29)
            self.pin.forwardKinematics(self.model, self.data, q)
            self.pin.updateFramePlacements(self.model, self.data)
            oMf = self.data.oMf[self.frame_id]
            error = np.asarray(self.pin.log6(oMf.actInv(oM_goal)).vector, dtype=np.float64)
            relative = oMf.actInv(oM_goal)
            position_error = float(np.linalg.norm(relative.translation))
            rotation_error = float(np.linalg.norm(error[3:6]))
            if position_error <= POSITION_TOLERANCE_M and rotation_error <= ROTATION_TOLERANCE_RAD:
                return IKSolution(current_q29[self.arm_positions].copy(), False, iteration,
                                  position_error, rotation_error)
            if iteration == MAX_ITERATIONS:
                break
            jacobian = self.pin.computeFrameJacobian(
                self.model, self.data, q, self.frame_id, self.pin.LOCAL)
            jacobian_arm = np.asarray(jacobian[:, self.arm_v_indices], dtype=np.float64)
            system = jacobian_arm @ jacobian_arm.T + DAMPING * np.eye(6)
            delta = jacobian_arm.T @ np.linalg.solve(system, error)
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm > STEP_NORM_LIMIT_RAD:
                delta *= STEP_NORM_LIMIT_RAD / delta_norm
            positions = current_q29[self.arm_positions] + delta
            current_q29[self.arm_positions] = np.clip(positions, self.arm_lower, self.arm_upper)
        return IKSolution(current_q29[self.arm_positions].copy(), True, MAX_ITERATIONS,
                          position_error, rotation_error)


def ik_right_arm(q_now29: np.ndarray, T_goal: np.ndarray) -> IKSolution:
    """Solve right Dex1-base pose with the measured 29-DoF state fixed elsewhere."""
    global _DEFAULT_MODEL
    if _DEFAULT_MODEL is None:
        _DEFAULT_MODEL = G1Dex1Model()
    return _DEFAULT_MODEL.ik_right_arm(q_now29, T_goal)


def _fk_trial(trial: str) -> dict:
    configure_worker_threads()
    model = G1Dex1Model()
    table = pd.read_csv(DATA_ROOT / trial / "data.csv")
    state_path = OUTPUT_ROOT.parent / "img_graph_theia_t" / "hand_pose" / f"{trial}.npz"
    with np.load(state_path, allow_pickle=False) as state:
        row_valid = state["row_valid"].astype(bool, copy=True)
        expected_p = state["right_p"].astype(np.float64, copy=True)
        expected_r = state["right_R"].astype(np.float64, copy=True)
    if len(table) != len(row_valid) or len(expected_p) != len(table) or len(expected_r) != len(table):
        raise PolicyLearningError(f"data.csv and hand_pose row counts differ: {trial}")
    q_columns = [f"q_{name}" for name in JOINT_NAMES_29]
    q_values = table[q_columns].to_numpy(dtype=np.float64)
    rows = np.flatnonzero(row_valid)
    if not np.all(np.isfinite(q_values[rows])):
        raise PolicyLearningError(f"valid measured joint row contains non-finite values: {trial}")
    position_errors, rotation_errors = [], []
    for row in rows:
        actual = model.forward(q_values[row])
        position_errors.append(float(np.linalg.norm(actual[:3, 3] - expected_p[row])))
        rotation_errors.append(float(np.degrees(Rotation.from_matrix(
            expected_r[row].T @ actual[:3, :3]).magnitude())))
    return {"trial": trial, "row_count": len(rows),
            "position_error_m": position_errors, "rotation_error_deg": rotation_errors}


def _camera_linked_rows(trial: str, row_times: np.ndarray, row_valid: np.ndarray,
                        time_align: dict) -> np.ndarray:
    frames = _read_image_index(DATA_ROOT / trial / "images_index.csv")
    camera_valid = []
    for camera in GRAPH_CAMERAS:
        offset = int(time_align["per_trial"][trial][camera]["offset_ns"])
        sequence = np.asarray([item["frame_sequence"] for item in frames[camera]], dtype=np.int64)
        capture = np.asarray([item["capture_monotonic_time_ns"] for item in frames[camera]], dtype=np.int64)
        host = capture + offset
        order = np.lexsort((sequence, host))
        sorted_host = host[order]
        selected = np.searchsorted(sorted_host, row_times, side="right") - 1
        valid = selected >= 0
        safe = np.maximum(selected, 0)
        age = row_times - sorted_host[safe]
        valid &= (age >= 0) & (age <= FRAME_MAX_AGE_NS)
        camera_valid.append(valid)
    return np.flatnonzero(row_valid & np.logical_and.reduce(camera_valid))


def _train_transition_pairs(train_trials: list[str], time_align: dict) -> tuple[np.ndarray, int]:
    pairs, linked_rows = [], 0
    q_columns = [f"q_{name}" for name in JOINT_NAMES_29]
    for trial in train_trials:
        table = pd.read_csv(DATA_ROOT / trial / "data.csv")
        with np.load(GRAPH_ROOT / "hand_pose" / f"{trial}.npz", allow_pickle=False) as state:
            row_times = state["recorded_monotonic_ns"].astype(np.int64, copy=True)
            row_valid = state["row_valid"].astype(bool, copy=True)
        eligible = _camera_linked_rows(trial, row_times, row_valid, time_align)
        linked_rows += len(eligible)
        q_values = table[q_columns].to_numpy(dtype=np.float64)
        eligible = eligible[(eligible + 5 < len(q_values))]
        eligible = eligible[np.all(np.isfinite(q_values[eligible]), axis=1)
                             & np.all(np.isfinite(q_values[eligible + 5]), axis=1)]
        if len(eligible):
            pairs.append(np.stack((q_values[eligible], q_values[eligible + 5]), axis=1))
    if not pairs:
        raise PolicyLearningError("no train transitions available for the IK hard check")
    return np.concatenate(pairs, axis=0), linked_rows


def _evaluate_pair_chunk(pairs: np.ndarray) -> dict:
    configure_worker_threads()
    model = G1Dex1Model()
    position_errors, rotation_errors, failed_count = [], [], 0
    for q_now, q_target in pairs:
        target = model.forward(q_target)
        result = model.ik_right_arm(q_now, target)
        failed_count += int(result.failed)
        q_result = q_now.copy()
        q_result[model.arm_positions] = result.q_arm7
        actual = model.forward(q_result)
        position_errors.append(float(np.linalg.norm(actual[:3, 3] - target[:3, 3])))
        rotation_errors.append(float(np.degrees(Rotation.from_matrix(
            target[:3, :3].T @ actual[:3, :3]).magnitude())))
    return {"position_error_m": position_errors, "rotation_error_deg": rotation_errors,
            "failed_count": failed_count}


def _evaluate_pairs(pairs: np.ndarray) -> dict:
    chunks = [part for part in np.array_split(pairs, min(WORKERS, len(pairs))) if len(part)]
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=min(WORKERS, len(chunks)), mp_context=context) as pool:
        parts = list(pool.map(_evaluate_pair_chunk, chunks, chunksize=1))
    position = np.concatenate([np.asarray(part["position_error_m"], dtype=np.float64) for part in parts])
    rotation = np.concatenate([np.asarray(part["rotation_error_deg"], dtype=np.float64) for part in parts])
    failed_count = sum(int(part["failed_count"]) for part in parts)
    return {"count": len(pairs), "failed_count": failed_count,
            "success_rate": 1.0 - failed_count / len(pairs),
            "position_error_mm_p50_p99": [float(x) for x in np.percentile(position * 1000.0, [50, 99])],
            "rotation_error_deg_p50_p99": [float(x) for x in np.percentile(rotation, [50, 99])],
            "_position_error_m": position, "_rotation_error_deg": rotation}


def _local_random_pairs() -> np.ndarray:
    model = G1Dex1Model()
    rng = np.random.default_rng(0)
    lower = np.asarray([model.model.lowerPositionLimit[model.model.joints[model.joint_ids[name]].idx_q]
                        for name in JOINT_NAMES_29], dtype=np.float64)
    upper = np.asarray([model.model.upperPositionLimit[model.model.joints[model.joint_ids[name]].idx_q]
                        for name in JOINT_NAMES_29], dtype=np.float64)
    span = upper - lower
    q_target = rng.uniform(lower + JOINT_LIMIT_MARGIN_FRACTION * span,
                           upper - JOINT_LIMIT_MARGIN_FRACTION * span,
                           size=(LOCAL_CHECK_COUNT, len(JOINT_NAMES_29)))
    q_now = q_target.copy()
    q_now[:, model.arm_positions] += rng.uniform(
        -LOCAL_JITTER_RAD, LOCAL_JITTER_RAD, size=(LOCAL_CHECK_COUNT, len(model.arm_positions)))
    q_now[:, model.arm_positions] = np.clip(q_now[:, model.arm_positions], model.arm_lower, model.arm_upper)
    return np.stack((q_now, q_target), axis=1)


def run_ik_validation() -> dict:
    started = time.perf_counter()
    manifest, manifest_sha256 = load_manifest()
    trial_names = sorted(manifest["trials"])
    split_path = OUTPUT_ROOT / "split.json"
    split = read_json(split_path)
    train_trials = [str(name) for name in split["train_trials"]]
    if (len(train_trials) + len(split["held_out_trials"]) != EXPECTED_TRIAL_COUNT
            or set(train_trials) & set(split["held_out_trials"])):
        raise PolicyLearningError("saved split must contain disjoint trials matching EXPECTED_TRIAL_COUNT")
    urdf = ROOT / "assets/robot/g1_29dof_with_dex1.urdf"
    p2_path = OUTPUT_ROOT.parent / "P2_summary.json"
    hand_paths = [GRAPH_ROOT / "hand_pose" / f"{trial}.npz"
                  for trial in trial_names]
    inputs = {"inputs_manifest_sha256": manifest_sha256, "urdf_sha256": sha256_file(urdf),
              "split_sha256": sha256_file(split_path),
              "time_align_sha256": sha256_file(GRAPH_ROOT / "graph" / "time_align.json"),
              "P2_summary_sha256": sha256_file(p2_path) if p2_path.is_file() else None,
              "hand_pose_sha256": {path.name: sha256_file(path) for path in hand_paths}}
    input_sha256 = sha256_json(inputs)
    config = {"joint_names_29": JOINT_NAMES_29, "arm_joint_names_7": RIGHT_ARM_JOINT_NAMES,
              "frame": EE_FRAME, "error": "pin.log6(oMf.actInv(oM_goal)).vector_LOCAL_v_omega",
              "jacobian": "computeFrameJacobian_LOCAL", "damping": DAMPING,
              "step_norm_limit_rad": STEP_NORM_LIMIT_RAD, "max_iterations": MAX_ITERATIONS,
              "position_tolerance_m": POSITION_TOLERANCE_M,
              "rotation_tolerance_rad": ROTATION_TOLERANCE_RAD,
              "train_check_count": TRAIN_CHECK_COUNT, "local_check_count": LOCAL_CHECK_COUNT,
              "joint_limit_margin_fraction": JOINT_LIMIT_MARGIN_FRACTION,
              "local_jitter_rad": LOCAL_JITTER_RAD, "seed": 0}
    config_sha256 = sha256_json(config)
    output = OUTPUT_ROOT / "eval" / "ik_hard_checks.json"
    if validate_done("ik", input_sha256, config_sha256, [output]):
        return {"stage": "ik", "skipped": True}

    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=context) as pool:
        trials = list(pool.map(_fk_trial, trial_names, chunksize=1))
    position = np.concatenate([np.asarray(item["position_error_m"]) for item in trials])
    rotation = np.concatenate([np.asarray(item["rotation_error_deg"]) for item in trials])
    time_align = read_json(GRAPH_ROOT / "graph" / "time_align.json")
    available_pairs, linked_train_rows = _train_transition_pairs(train_trials, time_align)
    if len(available_pairs) < TRAIN_CHECK_COUNT:
        raise PolicyLearningError(f"not enough train t→t+5 rows: {len(available_pairs)}")
    sampled_indices = np.random.default_rng(0).choice(
        len(available_pairs), size=TRAIN_CHECK_COUNT, replace=False)
    train_pairs = available_pairs[sampled_indices]
    train_check = _evaluate_pairs(train_pairs)
    local_check = _evaluate_pairs(_local_random_pairs())
    fk_metrics = {
        "valid_rows": int(len(position)),
        "position_error_mm_p50_p99_max": [float(x) for x in np.percentile(position * 1000.0, [50, 99, 100])],
        "rotation_error_deg_p50_p99_max": [float(x) for x in np.percentile(rotation, [50, 99, 100])],
        "passed": bool(np.percentile(position * 1000.0, 99) <= 1.0 and np.percentile(rotation, 99) <= 0.5),
    }
    result = {"stage": "ik", "skipped": False, "workers": WORKERS,
              "fk_consistency": fk_metrics,
              "train_transition_check": {key: value for key, value in train_check.items()
                                          if not key.startswith("_")},
              "train_transition_population": int(len(available_pairs)),
              "train_linked_rows": int(linked_train_rows),
              "train_transition_sample_seed": 0,
              "local_random_check": {key: value for key, value in local_check.items()
                                     if not key.startswith("_")},
              "local_random_seed": 0,
              "trial_rows": {item["trial"]: item["row_count"] for item in trials},
              "seconds": time.perf_counter() - started}
    train_position = train_check["_position_error_m"] * 1000.0
    train_rotation = train_check["_rotation_error_deg"]
    result["train_transition_check"]["passed"] = bool(
        np.percentile(train_position, 99) <= 1.0 and np.percentile(train_rotation, 99) <= 0.5)
    if not fk_metrics["passed"] or not result["train_transition_check"]["passed"]:
        raise PolicyLearningError(f"IK hard check failed: {json.dumps(result, sort_keys=True)}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json_once(output, result)
    return finish_stage("ik", input_sha256, config_sha256, [output], result)
