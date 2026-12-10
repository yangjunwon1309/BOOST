"""URDF-based gravity feed-forward for the sim-eval v4 arm path."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .sim_eval_v2_common import JOINT_NAMES_29, ROBOT_URDF_PATH


class ArmGravityFF:
    def __init__(self, *, urdf_path: Path = ROBOT_URDF_PATH, tau_scale: float = 1.0,
                 tau_clamp: np.ndarray | float = 25.0):
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(urdf_path))
        self.data = self.model.createData()
        joint_ids = {name: int(self.model.getJointId(name)) for name in JOINT_NAMES_29}
        if any(value == 0 for value in joint_ids.values()):
            raise RuntimeError("URDF is missing one or more expected G1 joints")
        self.q_indices = np.asarray(
            [int(self.model.joints[joint_ids[name]].idx_q) for name in JOINT_NAMES_29],
            dtype=np.int64,
        )
        self.v_indices = np.asarray(
            [int(self.model.joints[joint_ids[name]].idx_v) for name in JOINT_NAMES_29],
            dtype=np.int64,
        )
        self.arm_rows = np.arange(15, 29, dtype=np.int64)
        clamp = np.asarray(tau_clamp, dtype=np.float64)
        if clamp.ndim == 0:
            clamp = np.full(14, float(clamp), dtype=np.float64)
        if clamp.shape != (14,) or not np.all(np.isfinite(clamp)) or np.any(clamp <= 0):
            raise ValueError("arm torque clamp must be positive scalar or length 14")
        self.tau_scale = float(tau_scale)
        self.tau_clamp = clamp
        if not np.isfinite(self.tau_scale) or self.tau_scale < 0:
            raise ValueError("arm torque scale must be finite and non-negative")

    def torque(self, q29_measured: np.ndarray, arm_target14: np.ndarray,
               pelvis_quat_wxyz: np.ndarray) -> np.ndarray:
        q29 = np.asarray(q29_measured, dtype=np.float64).reshape(29).copy()
        target = np.asarray(arm_target14, dtype=np.float64).reshape(14)
        quat = np.asarray(pelvis_quat_wxyz, dtype=np.float64).reshape(4)
        if not all(np.all(np.isfinite(value)) for value in (q29, target, quat)):
            raise ValueError("gravity feed-forward inputs must be finite")
        q29[15:29] = target
        q29[12:15] = 0.0
        q = self.pin.neutral(self.model)
        q[self.q_indices] = q29
        w, x, y, z = quat / np.linalg.norm(quat)
        R_world_pelvis = np.asarray([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
        self.model.gravity.linear = R_world_pelvis.T @ np.asarray([0.0, 0.0, -9.81])
        tau = self.pin.rnea(
            self.model, self.data, q, np.zeros(self.model.nv), np.zeros(self.model.nv),
        )
        arm_tau = tau[self.v_indices[self.arm_rows]] * self.tau_scale
        return np.clip(arm_tau, -self.tau_clamp, self.tau_clamp)
