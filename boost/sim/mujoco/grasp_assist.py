"""Gray-scene parcel grasp assistance and deferred F5 placement state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np


class GrayGraspAssist:
    """Temporarily attach gray flex nodes to the right Dex1 hand during grasping."""

    def __init__(self, model: mujoco.MjModel, flex_id: int, *, theta_rad: float,
                 radius_m: float = 0.02, window_s: float = 0.5, enabled: bool = True):
        self.model = model
        self.flex_id = int(flex_id)
        self.theta_rad = float(theta_rad)
        self.radius_m = float(radius_m)
        self.window_s = float(window_s)
        self.enabled = bool(enabled)
        if self.flex_id < 0 or self.flex_id >= model.nflex:
            raise ValueError("grasp assist requires a valid gray parcel flex id")
        if not np.isfinite(self.theta_rad):
            raise ValueError("grasp assist theta must be finite")
        if not np.isfinite(self.radius_m) or self.radius_m < 0:
            raise ValueError("grasp assist radius must be finite and non-negative")
        if not np.isfinite(self.window_s) or self.window_s < 0:
            raise ValueError("grasp assist window must be finite and non-negative")

        self.hand_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                             "right_dex1_base_link"))
        self.pad_ids = np.asarray([
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
            for name in ("right_dex1_finger_pad_1", "right_dex1_finger_pad_2")
        ], dtype=np.int64)
        if self.hand_id < 0 or np.any(self.pad_ids < 0):
            raise RuntimeError("grasp assist requires the right Dex1 hand and both pad geoms")

        start = int(model.flex_vertadr[self.flex_id])
        stop = start + int(model.flex_vertnum[self.flex_id])
        self.vertex_slice = slice(start, stop)
        self.node_bodies = np.asarray(model.flex_vertbodyid[start:stop], dtype=np.int64)
        if not len(self.node_bodies) or np.any(model.body_jntnum[self.node_bodies] < 3):
            raise RuntimeError("gray parcel nodes must each have three slide joints")
        self.node_joints = model.body_jntadr[self.node_bodies, None] + np.arange(3)
        if np.any(model.jnt_type[self.node_joints] != int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise RuntimeError("gray parcel nodes must use three slide joints")
        self.node_qpos = model.jnt_qposadr[self.node_joints]
        self.node_dofs = model.jnt_dofadr[self.node_joints]
        self.flex_radius_m = float(model.flex_radius[self.flex_id])

        self.attached = False
        self.close_start_time: float | None = None
        self.last_closed = False
        self.rel_nodes: np.ndarray | None = None
        self.attach_seq = 0
        self.last_attach_d_m: float | None = None
        self.attached_duration_s = 0.0
        self.max_nonpad_contact_force_n = 0.0
        self.max_tracking_error_m = 0.0

    def pad_midpoint(self, data: mujoco.MjData) -> np.ndarray:
        return np.asarray(data.geom_xpos[self.pad_ids], dtype=np.float64).mean(axis=0)

    def nearest_distance(self, data: mujoco.MjData) -> tuple[float, int]:
        pad_mid = self.pad_midpoint(data)
        vertices = np.asarray(data.flexvert_xpos[self.vertex_slice], dtype=np.float64)
        distances = np.linalg.norm(vertices - pad_mid, axis=1)
        local = int(np.argmin(distances))
        return float(distances[local] - self.flex_radius_m), local

    def detach(self) -> bool:
        if not self.attached:
            return False
        self.attached = False
        self.rel_nodes = None
        print("[GC walk sim] grasp assist release", flush=True)
        return True

    def before_substep(self, data: mujoco.MjData, *, mode: str, grip_q: float) -> None:
        """Update attachment or flex-node targets immediately before mj_step."""
        if not self.enabled:
            return
        if mode in ("RELEASE", "NORMAL"):
            self.detach()

        closed = float(grip_q) < self.theta_rad
        if not closed:
            self.last_closed = False
            self.close_start_time = None
            self.detach()
            return

        if mode != "EPISODE":
            self.last_closed = True
            return

        if not self.last_closed:
            self.close_start_time = float(data.time)
        self.last_closed = True

        if self.attached:
            self._follow_hand(data)
            return
        if self.close_start_time is None:
            return
        if float(data.time) - self.close_start_time > self.window_s:
            return

        distance, local_index = self.nearest_distance(data)
        self.last_attach_d_m = distance
        if distance <= self.radius_m:
            self._attach(data, local_index)

    def after_substep(self, data: mujoco.MjData) -> None:
        if not self.enabled or not self.attached:
            return
        self.attached_duration_s += float(self.model.opt.timestep)
        target = self._target_nodes(data)
        current = np.asarray(data.xpos[self.node_bodies], dtype=np.float64)
        error = np.linalg.norm(current - target, axis=1)
        if len(error):
            self.max_tracking_error_m = max(self.max_tracking_error_m, float(error.max()))
        self.max_nonpad_contact_force_n = max(
            self.max_nonpad_contact_force_n, self._nonpad_contact_force(data),
        )

    def _hand_pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        return (np.asarray(data.xpos[self.hand_id], dtype=np.float64).copy(),
                np.asarray(data.xmat[self.hand_id], dtype=np.float64).reshape(3, 3).copy())

    def _attach(self, data: mujoco.MjData, nearest_local_index: int) -> None:
        pad_mid = self.pad_midpoint(data)
        vertex = np.asarray(data.flexvert_xpos[self.vertex_slice], dtype=np.float64)[nearest_local_index]
        delta = pad_mid - vertex
        data.qpos[self.node_qpos] += delta
        data.qvel[self.node_dofs] = 0.0
        data.qacc_warmstart[self.node_dofs] = 0.0
        mujoco.mj_forward(self.model, data)
        hand_position, hand_rotation = self._hand_pose(data)
        nodes = np.asarray(data.xpos[self.node_bodies], dtype=np.float64)
        self.rel_nodes = (hand_rotation.T @ (nodes - hand_position).T).T
        self.attached = True
        self.attach_seq += 1
        distance = self.last_attach_d_m
        print(
            f"[GC walk sim] grasp assist attach seq={self.attach_seq} "
            f"d={0.0 if distance is None else distance * 1000.0:.2f} mm",
            flush=True,
        )

    def _target_nodes(self, data: mujoco.MjData) -> np.ndarray:
        if self.rel_nodes is None:
            raise RuntimeError("grasp assist is attached without saved relative node positions")
        hand_position, hand_rotation = self._hand_pose(data)
        return hand_position + self.rel_nodes @ hand_rotation.T

    def _follow_hand(self, data: mujoco.MjData) -> None:
        hand_position, _ = self._hand_pose(data)
        target = self._target_nodes(data)
        current = np.asarray(data.xpos[self.node_bodies], dtype=np.float64)
        data.qpos[self.node_qpos] += target - current
        velocity = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.hand_id, velocity, 0,
        )
        omega, hand_linear_velocity = velocity[:3], velocity[3:]
        data.qvel[self.node_dofs] = (
            hand_linear_velocity[None, :]
            + np.cross(np.broadcast_to(omega, target.shape), target - hand_position)
        )
        mujoco.mj_forward(self.model, data)

    def _nonpad_contact_force(self, data: mujoco.MjData) -> float:
        root_id = int(self.model.body_rootid[self.hand_id])
        force = np.zeros(6, dtype=np.float64)
        maximum = 0.0
        for index in range(data.ncon):
            contact = data.contact[index]
            flex_ids = {int(value) for value in getattr(contact, "flex", ()) if int(value) >= 0}
            if self.flex_id not in flex_ids:
                continue
            robot_geoms = []
            for geom_id in (int(contact.geom1), int(contact.geom2)):
                if geom_id < 0:
                    continue
                body_id = int(self.model.geom_bodyid[geom_id])
                if int(self.model.body_rootid[body_id]) == root_id:
                    robot_geoms.append(geom_id)
            if not robot_geoms or all(geom_id in self.pad_ids for geom_id in robot_geoms):
                continue
            mujoco.mj_contactForce(self.model, data, index, force)
            maximum = max(maximum, abs(float(force[0])))
        return maximum

    def config(self) -> dict:
        return {
            "enabled": self.enabled,
            "radius_m": self.radius_m,
            "window_s": self.window_s,
            "theta_rad": self.theta_rad,
        }

    def snapshot(self) -> dict:
        return {
            "assist_attached": bool(self.attached),
            "assist_attach_seq": int(self.attach_seq),
            "assist_d_mm": (None if self.last_attach_d_m is None
                             else float(self.last_attach_d_m * 1000.0)),
        }


@dataclass
class GrayParcelPlacementRequests:
    """Queue a GUI F5 request and apply it at a safe main-loop boundary."""

    sequence: int = 0
    time_s: float = 0.0
    pending: bool = False

    def request(self, mode: str) -> bool:
        if mode not in ("NORMAL", "HOLD", "EPISODE"):
            return False
        self.pending = True
        return True

    def process(self, mode: str, data: mujoco.MjData, place: Callable[[], dict],
                assist: GrayGraspAssist | None = None,
                rollback: Callable[[], None] | None = None) -> dict | None:
        if not self.pending or mode not in ("NORMAL", "HOLD", "EPISODE"):
            return None
        self.pending = False
        if assist is not None:
            assist.detach()
        try:
            result = place()
        except Exception as exc:
            if rollback is not None:
                rollback()
            result = {"placed": False, "reason": f"{type(exc).__name__}: {exc}"}
        if result.get("placed"):
            self.sequence += 1
            self.time_s = float(data.time)
        elif rollback is not None:
            rollback()
        return result


@dataclass
class GrayEpisodeTelemetry:
    """Summarize placement and assist state from simulator replies."""

    place_seq: int = 0
    attach_seq: int = 0
    previous_time_s: float | None = None
    previous_attached: bool = False
    place_count: int = 0
    attach_count: int = 0
    attached_duration_s: float = 0.0
    first_attach_time_s: float | None = None

    @classmethod
    def from_reply(cls, reply: dict) -> "GrayEpisodeTelemetry":
        return cls(
            place_seq=int(reply.get("parcel_place_seq", 0)),
            attach_seq=int(reply.get("assist_attach_seq", 0)),
            previous_time_s=float(reply.get("sim_time", 0.0)),
            previous_attached=bool(reply.get("assist_attached", False)),
        )

    def update(self, reply: dict, episode_start_s: float) -> bool:
        time_s = float(reply.get("sim_time", self.previous_time_s or 0.0))
        attached = bool(reply.get("assist_attached", False))
        if self.previous_time_s is not None and self.previous_attached:
            self.attached_duration_s += max(0.0, time_s - self.previous_time_s)

        place_seq = int(reply.get("parcel_place_seq", self.place_seq))
        replaced = place_seq != self.place_seq
        if replaced:
            self.place_count += max(0, place_seq - self.place_seq)
            self.place_seq = place_seq

        attach_seq = int(reply.get("assist_attach_seq", self.attach_seq))
        if attach_seq > self.attach_seq:
            self.attach_count += attach_seq - self.attach_seq
            if self.first_attach_time_s is None:
                self.first_attach_time_s = max(0.0, time_s - episode_start_s)
            self.attach_seq = attach_seq
        elif attached and self.first_attach_time_s is None:
            self.first_attach_time_s = max(0.0, time_s - episode_start_s)

        self.previous_time_s = time_s
        self.previous_attached = attached
        return replaced
