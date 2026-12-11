"""Initialize and restore the movable objects in the box/parcel scene."""

import mujoco
import numpy as np


class EpisodeObjects:
    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData, spawn: dict | None,
        *, gray_flex_id: int = -1, gray_rng: np.random.Generator | None = None,
    ):
        mujoco.mj_kinematics(model, data)
        if gray_flex_id >= 0:
            self._spawn_gray(model, data, gray_flex_id, gray_rng)
        elif spawn is not None:
            self._spawn_orange(model, data, spawn)

        self._capture_current(model, data)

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

    @staticmethod
    def _spawn_orange(model: mujoco.MjModel, data: mujoco.MjData, spawn: dict) -> None:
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

        print(
            f"[MuJoCo objects] parcel start xyz={position.round(4).tolist()} m "
            f"yaw={np.degrees(yaw):+.1f} deg in box frame; F5 restores the scene objects.",
            flush=True,
        )

    @staticmethod
    def _spawn_gray(
        model: mujoco.MjModel, data: mujoco.MjData, flex_id: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        start = int(model.flex_vertadr[flex_id])
        stop = start + int(model.flex_vertnum[flex_id])
        node_bodies = model.flex_vertbodyid[start:stop]
        # The gray asset uses three world-aligned slides per node. Translate the
        # whole flex in its rest shape, with its tag end pointing along world +X.
        joints = model.body_jntadr[node_bodies, None] + np.arange(3)
        qpos = model.jnt_qposadr[joints]
        vertices = data.xpos[node_bodies]
        origin = data.body("parcel_gray_origin").xpos
        box = data.body("fixed_open_cardboard_box").xpos
        wall = data.geom("box_wall_right")
        wall_half_width = np.abs(wall.xmat.reshape(3, 3)[1]) @ model.geom("box_wall_right").size
        wall_right = wall.xpos[1] - wall_half_width
        table = data.geom("tabletop")
        table_top = table.xpos[2] + table.xmat.reshape(3, 3)[2, 2] * model.geom("tabletop").size[2]
        rng = rng or np.random.default_rng()
        gap = rng.uniform(0.10, 0.25)
        shift = np.array([
            box[0] - origin[0],
            wall_right - gap - vertices[:, 1].max(),
            table_top + model.flex_radius[flex_id] + 0.0005 - vertices[:, 2].min(),
        ])
        data.qpos[qpos] += shift
        print(
            f"[MuJoCo objects] gray parcel start xyz={(origin + shift).round(4).tolist()} m "
            f"right-wall clearance={gap * 100:.1f} cm; tag end=+X. F5 restores the scene objects.",
            flush=True,
        )

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData):
        data.qpos[self._positions] = self._initial_qpos
        data.qvel[self._velocities] = self._initial_qvel
        data.qacc_warmstart[self._velocities] = 0
        mujoco.mj_forward(model, data)

    @staticmethod
    def translate_gray_y(
        model: mujoco.MjModel, data: mujoco.MjData, flex_id: int, delta_y_m: float,
    ) -> float:
        """Translate every gray parcel flex node along world Y and return its center Y."""
        if not np.isfinite(delta_y_m):
            raise ValueError("gray parcel Y translation must be finite")
        if flex_id < 0 or flex_id >= model.nflex:
            raise ValueError(f"invalid gray parcel flex id: {flex_id}")
        start = int(model.flex_vertadr[flex_id])
        stop = start + int(model.flex_vertnum[flex_id])
        node_bodies = model.flex_vertbodyid[start:stop]
        if not len(node_bodies) or np.any(model.body_jntnum[node_bodies] < 3):
            raise RuntimeError("gray parcel flex nodes must each have three slide joints")
        joints = model.body_jntadr[node_bodies, None] + np.arange(3)
        qpos = model.jnt_qposadr[joints]
        dofs = model.jnt_dofadr[joints]
        data.qpos[qpos[:, 1]] += float(delta_y_m)
        data.qvel[dofs[:, 1]] = 0.0
        data.qacc_warmstart[dofs[:, 1]] = 0.0
        mujoco.mj_forward(model, data)
        return float(np.mean(data.flexvert_xpos[start:stop, 1]))
