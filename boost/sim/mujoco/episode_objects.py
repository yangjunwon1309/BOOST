"""Initialize and restore the movable objects in the box/parcel scene."""

import mujoco
import numpy as np


class EpisodeObjects:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, spawn: dict):
        mujoco.mj_kinematics(model, data)
        box = data.body("fixed_open_cardboard_box")
        table = data.geom("tabletop")
        table_normal = table.xmat.reshape(3, 3)[:, 2]
        table_top = table.xpos + table_normal * model.geom("tabletop").size[2]

        # In the box frame +X points to G1's right when facing the tabletop.
        rng = np.random.default_rng()
        angle, yaw = rng.uniform(-np.pi, np.pi, size=2)
        radius = float(spawn["radius_m"]) * np.sqrt(rng.random())
        offset = np.asarray(spawn["box_frame_center_offset_m"]) + radius * np.array(
            [np.cos(angle), np.sin(angle)]
        )
        position = box.xpos + box.xmat.reshape(3, 3) @ [*offset, 0.0]
        lift = np.dot(table_top - position, table_normal) + float(spawn["tabletop_clearance_m"])
        position += table_normal * lift
        orientation = np.empty(4)
        mujoco.mju_mulQuat(orientation, box.xquat, [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        data.joint("parcel_orange_free").qpos[:] = [*position, *orientation]

        self._capture_current(model, data)
        print(
            f"[MuJoCo objects] parcel start xyz={position.round(4).tolist()} m "
            f"yaw={np.degrees(yaw):+.1f} deg in box frame; F5 restores the scene objects.",
            flush=True,
        )

    @classmethod
    def from_current(cls, model: mujoco.MjModel, data: mujoco.MjData) -> "EpisodeObjects":
        """Remember current scene object state without moving or randomizing it."""
        instance = cls.__new__(cls)
        instance._capture_current(model, data)
        return instance

    def _capture_current(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        # Reset all scene joints, including the pad and flaps, independently of G1.
        robot_root = model.body("pelvis").id
        object_joints = model.body_rootid[model.jnt_bodyid] != robot_root
        self._positions = np.repeat(object_joints, np.diff(np.r_[model.jnt_qposadr, model.nq]))
        self._velocities = np.repeat(object_joints, np.diff(np.r_[model.jnt_dofadr, model.nv]))
        self._initial_qpos = data.qpos[self._positions].copy()
        self._initial_qvel = data.qvel[self._velocities].copy()

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData):
        data.qpos[self._positions] = self._initial_qpos
        data.qvel[self._velocities] = self._initial_qvel
        data.qacc_warmstart[self._velocities] = 0
        mujoco.mj_forward(model, data)
