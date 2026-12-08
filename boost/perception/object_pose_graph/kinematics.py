from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pinocchio as pin

from .geometry import hermite


@dataclass
class StateSeries:
    table: object
    joint_names: tuple[str, ...]
    row_time_ns: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    grip_q: dict[str, np.ndarray]
    grip_dq: dict[str, np.ndarray]

    @classmethod
    def from_table(cls, table):
        names = tuple(name[2:] for name in table.columns if name.startswith("q_") and name[2:] in set(
            col[3:] for col in table.columns if col.startswith("dq_")
        ))
        q = table[[f"q_{n}" for n in names]].to_numpy(dtype=np.float64)
        dq = table[[f"dq_{n}" for n in names]].to_numpy(dtype=np.float64)
        age = table["robot_state_age_ms"].to_numpy(dtype=np.float64) * 1e6
        row_time = table["recorded_monotonic_ns"].to_numpy(dtype=np.int64) - age.astype(np.int64)
        grip_q = {s: table[f"dex1_{s}_q"].to_numpy(dtype=np.float64) for s in ("left", "right")}
        grip_dq = {s: table[f"dex1_{s}_dq"].to_numpy(dtype=np.float64) for s in ("left", "right")}
        return cls(table, names, row_time, q, dq, grip_q, grip_dq)

    def interpolate(self, time_ns: int, max_gap_s: float = 0.1):
        t = int(time_ns)
        if len(self.row_time_ns) < 2 or t < self.row_time_ns[0] or t > self.row_time_ns[-1]:
            return None
        i = int(np.searchsorted(self.row_time_ns, t, side="right") - 1)
        i = min(max(i, 0), len(self.row_time_ns) - 2)
        dt_ns = int(self.row_time_ns[i + 1] - self.row_time_ns[i])
        if dt_ns <= 0 or dt_ns > max_gap_s * 1e9:
            return None
        dt = dt_ns * 1e-9
        u = (t - int(self.row_time_ns[i])) / dt_ns
        q = hermite(self.q[i], self.dq[i], self.q[i + 1], self.dq[i + 1], dt, u)
        grip = {
            side: float(hermite(
                np.asarray([self.grip_q[side][i]]), np.asarray([self.grip_dq[side][i]]),
                np.asarray([self.grip_q[side][i + 1]]), np.asarray([self.grip_dq[side][i + 1]]), dt, u,
            )[0])
            for side in ("left", "right")
        }
        return q, grip


class G1Dex1Kinematics:
    def __init__(self, root: Path, sim_config: dict):
        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(root / "assets/robot/g1_29dof_with_dex1.urdf"))
        self.data = self.model.createData()
        self.joint_names = tuple(
            "left_hip_pitch_joint left_hip_roll_joint left_hip_yaw_joint left_knee_joint left_ankle_pitch_joint left_ankle_roll_joint "
            "right_hip_pitch_joint right_hip_roll_joint right_hip_yaw_joint right_knee_joint right_ankle_pitch_joint right_ankle_roll_joint "
            "waist_yaw_joint waist_roll_joint waist_pitch_joint left_shoulder_pitch_joint left_shoulder_roll_joint left_shoulder_yaw_joint "
            "left_elbow_joint left_wrist_roll_joint left_wrist_pitch_joint left_wrist_yaw_joint right_shoulder_pitch_joint right_shoulder_roll_joint "
            "right_shoulder_yaw_joint right_elbow_joint right_wrist_roll_joint right_wrist_pitch_joint right_wrist_yaw_joint".split()
        )
        self.joint_ids = {name: int(self.model.getJointId(name)) for name in self.joint_names}
        self.finger_joint_ids = {
            side: [int(self.model.getJointId(f"{side}_dex1_finger_joint_{n}")) for n in (1, 2)]
            for side in ("left", "right")
        }
        self.frames = {
            name: int(self.model.getFrameId(name))
            for name in (
                "pelvis", "torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
                "left_dex1_base_link", "right_dex1_base_link",
                "left_dex1_finger_link_1", "left_dex1_finger_link_2",
                "right_dex1_finger_link_1", "right_dex1_finger_link_2",
            )
        }
        self.stroke = sim_config["dex1_stroke"]

    def configuration(self, q29: np.ndarray, grip: dict[str, float]) -> np.ndarray:
        q = pin.neutral(self.model)
        for i, name in enumerate(self.joint_names):
            jid = self.joint_ids[name]
            q[self.model.joints[jid].idx_q] = float(q29[i])
        for side in ("left", "right"):
            motor = float(grip[side])
            s = float(self.stroke["closed_m"]) + (
                float(self.stroke["open_m"]) - float(self.stroke["closed_m"])
            ) * motor / 5.4
            for jid in self.finger_joint_ids[side]:
                q[self.model.joints[jid].idx_q] = s
        return q

    def placements(self, q29: np.ndarray, grip: dict[str, float]) -> dict[str, np.ndarray]:
        q = self.configuration(q29, grip)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return {name: np.asarray(self.data.oMf[fid].homogeneous, dtype=np.float64).copy() for name, fid in self.frames.items()}

    def at(self, series: StateSeries, time_ns: int):
        values = series.interpolate(time_ns)
        if values is None:
            return None
        q29, grip = values
        return self.placements(q29, grip)

    def sample_row(self, row: dict) -> dict[str, np.ndarray]:
        q29 = np.asarray([float(row[f"q_{n}"]) for n in self.joint_names], dtype=np.float64)
        grip = {s: float(row[f"dex1_{s}_q"]) for s in ("left", "right")}
        return self.placements(q29, grip)
