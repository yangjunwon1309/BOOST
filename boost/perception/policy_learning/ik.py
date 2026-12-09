from __future__ import annotations

import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from boost.perception.object_pose_graph.common import configure_worker_threads

from .common import (
    DATA_ROOT, OUTPUT_ROOT, ROOT, PolicyLearningError, finish_stage, load_manifest,
    sha256_file, sha256_json, validate_done, write_json_once,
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
MAX_ITERATIONS = 50
POSITION_TOLERANCE_M = 1e-3
ROTATION_TOLERANCE_RAD = math.radians(0.5)
ROUNDTRIP_COUNT = 1000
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

    @staticmethod
    def _errors(current: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, float]:
        goal_rotation = target[:3, :3]
        position_error = goal_rotation.T @ (current[:3, 3] - target[:3, 3])
        rotation_error = Rotation.from_matrix(goal_rotation.T @ current[:3, :3]).as_rotvec()
        return np.r_[position_error, rotation_error], float(np.linalg.norm(position_error)), float(np.linalg.norm(rotation_error))

    def ik_right_arm(self, q_now29: np.ndarray, T_goal: np.ndarray) -> IKSolution:
        target = np.asarray(T_goal, dtype=np.float64)
        if target.shape != (4, 4) or not np.all(np.isfinite(target)):
            raise ValueError(f"T_goal must be a finite 4x4 transform, got {target.shape}")
        current_q29 = np.asarray(q_now29, dtype=np.float64).copy()
        if current_q29.shape != (29,) or not np.all(np.isfinite(current_q29)):
            raise ValueError(f"q_now29 must be 29 finite values, got {current_q29.shape}")
        current_q29[self.arm_positions] = np.clip(
            current_q29[self.arm_positions], self.arm_lower, self.arm_upper)
        for iteration in range(MAX_ITERATIONS + 1):
            q = self.configuration(current_q29)
            self.pin.computeJointJacobians(self.model, self.data, q)
            self.pin.updateFramePlacements(self.model, self.data)
            current = np.asarray(self.data.oMf[self.frame_id].homogeneous, dtype=np.float64)
            error, position_error, rotation_error = self._errors(current, target)
            if position_error <= POSITION_TOLERANCE_M and rotation_error <= ROTATION_TOLERANCE_RAD:
                return IKSolution(current_q29[self.arm_positions].copy(), False, iteration,
                                  position_error, rotation_error)
            if iteration == MAX_ITERATIONS:
                break
            jacobian = self.pin.getFrameJacobian(
                self.model, self.data, self.frame_id, self.pin.LOCAL_WORLD_ALIGNED)
            goal_rotation_t = target[:3, :3].T
            jacobian_position = goal_rotation_t @ jacobian[3:6, self.arm_v_indices]
            jacobian_rotation = goal_rotation_t @ jacobian[0:3, self.arm_v_indices]
            jacobian_goal = np.vstack((jacobian_position, jacobian_rotation))
            system = jacobian_goal @ jacobian_goal.T + DAMPING * np.eye(6)
            delta = -jacobian_goal.T @ np.linalg.solve(system, error)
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


def _roundtrip_validation() -> dict:
    model = G1Dex1Model()
    rng = np.random.default_rng(0)
    q_lower = np.asarray([model.model.lowerPositionLimit[model.model.joints[model.joint_ids[name]].idx_q]
                          for name in JOINT_NAMES_29], dtype=np.float64)
    q_upper = np.asarray([model.model.upperPositionLimit[model.model.joints[model.joint_ids[name]].idx_q]
                          for name in JOINT_NAMES_29], dtype=np.float64)
    q_targets = rng.uniform(q_lower, q_upper, size=(ROUNDTRIP_COUNT, len(JOINT_NAMES_29)))
    jitter = rng.uniform(-0.02, 0.02, size=(ROUNDTRIP_COUNT, len(RIGHT_ARM_JOINT_NAMES)))
    position_errors, rotation_errors, failed_count = [], [], 0
    for q_target, q_jitter in zip(q_targets, jitter):
        target = model.forward(q_target)
        q_now = q_target.copy()
        q_now[model.arm_positions] = np.clip(q_now[model.arm_positions] + q_jitter,
                                             model.arm_lower, model.arm_upper)
        result = model.ik_right_arm(q_now, target)
        if result.failed:
            failed_count += 1
        q_result = q_target.copy()
        q_result[model.arm_positions] = result.q_arm7
        actual = model.forward(q_result)
        position_errors.append(float(np.linalg.norm(actual[:3, 3] - target[:3, 3])))
        rotation_errors.append(float(np.degrees(Rotation.from_matrix(
            target[:3, :3].T @ actual[:3, :3]).magnitude())))
    position = np.asarray(position_errors, dtype=np.float64)
    rotation = np.asarray(rotation_errors, dtype=np.float64)
    return {
        "count": ROUNDTRIP_COUNT, "failed_count": int(failed_count),
        "position_error_mm_p50_p99_max": [float(x) for x in np.percentile(position * 1000.0, [50, 99, 100])],
        "rotation_error_deg_p50_p99_max": [float(x) for x in np.percentile(rotation, [50, 99, 100])],
        "passed": bool(np.percentile(position * 1000.0, 99) <= 1.0
                       and np.percentile(rotation, 99) <= 0.5),
    }


def run_ik_validation() -> dict:
    started = time.perf_counter()
    manifest, manifest_sha256 = load_manifest()
    trial_names = sorted(manifest["trials"])
    urdf = ROOT / "assets/robot/g1_29dof_with_dex1.urdf"
    p2_path = OUTPUT_ROOT.parent / "P2_summary.json"
    hand_paths = [OUTPUT_ROOT.parent / "img_graph_theia_t" / "hand_pose" / f"{trial}.npz"
                  for trial in trial_names]
    inputs = {"inputs_manifest_sha256": manifest_sha256, "urdf_sha256": sha256_file(urdf),
              "P2_summary_sha256": sha256_file(p2_path) if p2_path.is_file() else None,
              "hand_pose_sha256": {path.name: sha256_file(path) for path in hand_paths}}
    input_sha256 = sha256_json(inputs)
    config = {"joint_names_29": JOINT_NAMES_29, "arm_joint_names_7": RIGHT_ARM_JOINT_NAMES,
              "frame": EE_FRAME, "damping": DAMPING, "max_iterations": MAX_ITERATIONS,
              "position_tolerance_m": POSITION_TOLERANCE_M,
              "rotation_tolerance_rad": ROTATION_TOLERANCE_RAD,
              "roundtrip_count": ROUNDTRIP_COUNT, "seed": 0}
    config_sha256 = sha256_json(config)
    output = OUTPUT_ROOT / "eval" / "ik_hard_checks.json"
    if validate_done("ik", input_sha256, config_sha256, [output]):
        return {"stage": "ik", "skipped": True}

    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=context) as pool:
        trials = list(pool.map(_fk_trial, trial_names, chunksize=1))
    position = np.concatenate([np.asarray(item["position_error_m"]) for item in trials])
    rotation = np.concatenate([np.asarray(item["rotation_error_deg"]) for item in trials])
    roundtrip = _roundtrip_validation()
    fk_metrics = {
        "valid_rows": int(len(position)),
        "position_error_mm_p50_p99_max": [float(x) for x in np.percentile(position * 1000.0, [50, 99, 100])],
        "rotation_error_deg_p50_p99_max": [float(x) for x in np.percentile(rotation, [50, 99, 100])],
        "passed": bool(np.percentile(position * 1000.0, 99) <= 1.0 and np.percentile(rotation, 99) <= 0.5),
    }
    result = {"stage": "ik", "skipped": False, "workers": WORKERS,
              "fk_consistency": fk_metrics, "roundtrip": roundtrip,
              "trial_rows": {item["trial"]: item["row_count"] for item in trials},
              "seconds": time.perf_counter() - started}
    if not fk_metrics["passed"] or not roundtrip["passed"]:
        raise PolicyLearningError(f"IK hard check failed: {json.dumps(result, sort_keys=True)}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json_once(output, result)
    return finish_stage("ik", input_sha256, config_sha256, [output], result)
