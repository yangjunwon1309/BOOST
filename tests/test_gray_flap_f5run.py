"""Offline checks for the gray flap, F5 placement, and grasp assist change."""

from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from boost.perception.policy_learning.ik import G1Dex1Model, JOINT_NAMES_29
from boost.sim.mujoco.episode_objects import EpisodeObjects
from boost.sim.mujoco.gc_walk_gray_client import _apply_gray_episode_reply
from boost.sim.mujoco.grasp_assist import (
    GrayEpisodeTelemetry,
    GrayGraspAssist,
    GrayParcelPlacementRequests,
)
from boost.sim.mujoco.sim_eval_v2_common import (
    GRAY_SCENE_PATH,
    ROBOT_XML_PATH,
    SCENE_PATH,
    compile_model,
    compile_walk_model,
    model_signature,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS: dict[str, object] = {}
ORANGE_SIGNATURE_BEFORE = "99fcf25f131df0eee8266afb0275ea0b6791a5ee9ac85b36fa16f5593e63b950"


def _name_id(model, kind, name: str) -> int:
    return int(mujoco.mj_name2id(model, kind, name))


def _gray_center(model, data, flex_id: int) -> np.ndarray:
    start = int(model.flex_vertadr[flex_id])
    stop = start + int(model.flex_vertnum[flex_id])
    return np.asarray(data.flexvert_xpos[start:stop], dtype=np.float64).mean(axis=0)


def _translate_parcel_near_pad(model, data, assist: GrayGraspAssist, distance_m: float) -> None:
    for _ in range(8):
        pad = assist.pad_midpoint(data)
        vertices = np.asarray(data.flexvert_xpos[assist.vertex_slice], dtype=np.float64)
        delta_from_pad = vertices - pad
        local = int(np.argmin(np.linalg.norm(delta_from_pad, axis=1)))
        closest = vertices[local]
        unit = closest - pad
        unit /= max(float(np.linalg.norm(unit)), 1e-12)
        target = pad + unit * (assist.flex_radius_m + distance_m)
        data.qpos[assist.node_qpos] += target - closest
        data.qvel[assist.node_dofs] = 0.0
        data.qacc_warmstart[assist.node_dofs] = 0.0
        mujoco.mj_forward(model, data)
        actual, _ = assist.nearest_distance(data)
        if abs(actual - distance_m) <= 1e-7:
            break


def _init_frozen_gray():
    model, _contact, _locked = compile_model(
        "gray_native", freeze_body=True, scene_path=GRAY_SCENE_PATH,
        fix_gray_right_flap=True,
    )
    model.opt.timestep = 0.002
    pelvis_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    pelvis_joint = int(model.body_jntadr[pelvis_id])
    pelvis_qpos = int(model.jnt_qposadr[pelvis_joint])
    weld_id = _name_id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "sim_eval_pelvis_weld")
    if weld_id >= 0:
        # The test weld must preserve the model's initial pelvis pose (z=.793 m).
        model.eq_data[weld_id, 3:6] = model.qpos0[pelvis_qpos:pelvis_qpos + 3]
        model.eq_data[weld_id, 6:10] = model.qpos0[pelvis_qpos + 3:pelvis_qpos + 7]
    data = mujoco.MjData(model)
    sim_config = yaml.safe_load((ROOT / "configs/sim/mujoco_dex1.yaml").read_text())
    body_config = yaml.safe_load((ROOT / "configs/sim/dreamwaq_g1_mujoco.yaml").read_text())
    q29 = np.asarray(body_config["default_angles"], dtype=np.float64).reshape(29)
    q29[15:29] = 0.0
    joint_ids = np.asarray([
        _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_NAMES_29
    ], dtype=np.int64)
    data.qpos[model.jnt_qposadr[joint_ids]] = q29
    open_m = float(sim_config["dex1_stroke"]["open_m"])
    finger_joint_ids = np.asarray([
        _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in (
            "left_dex1_finger_joint_1", "left_dex1_finger_joint_2",
            "right_dex1_finger_joint_1", "right_dex1_finger_joint_2",
        )
    ], dtype=np.int64)
    data.qpos[model.jnt_qposadr[finger_joint_ids]] = open_m
    mujoco.mj_forward(model, data)
    flex_id = _name_id(model, mujoco.mjtObj.mjOBJ_FLEX, "parcel_gray")
    EpisodeObjects(model, data, None, gray_flex_id=flex_id, gray_rng=np.random.default_rng(0))
    mujoco.mj_forward(model, data)
    return model, data, flex_id, q29, joint_ids


class GrayFlapF5AssistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gray_model, cls.gray_contact = compile_walk_model("gray", table_dz=0.0)
        cls.gray_model.opt.timestep = 0.002

    def test_T1_gray_temp_world_flap_geometry(self):
        world_path = ROOT / "boost/sim/mujoco/assets/box_parcel_room/world.xml"
        source_before = world_path.read_bytes()
        results = []
        for table_dz in (0.0, 0.05):
            model, _ = compile_walk_model("gray", table_dz=table_dz)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            box = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "fixed_open_cardboard_box")
            flap_body = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "box_flap_right_body")
            self.assertGreaterEqual(box, 0)
            self.assertGreaterEqual(flap_body, 0)
            self.assertEqual(_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, "box_flap_right_hinge"), -1)
            flap_geom = _name_id(model, mujoco.mjtObj.mjOBJ_GEOM, "box_flap_right")
            self.assertGreaterEqual(flap_geom, 0)
            self.assertGreaterEqual(_name_id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                              "box_flap_right_visual"), 0)
            box_rotation = data.xmat[box].reshape(3, 3)
            flap_pos = box_rotation.T @ (data.geom_xpos[flap_geom] - data.xpos[box])
            flap_rotation = box_rotation.T @ data.geom_xmat[flap_geom].reshape(3, 3)
            flap_half = np.abs(flap_rotation) @ model.geom_size[flap_geom]
            wall_geom = _name_id(model, mujoco.mjtObj.mjOBJ_GEOM, "box_wall_right")
            wall_pos = box_rotation.T @ (data.geom_xpos[wall_geom] - data.xpos[box])
            wall_rotation = box_rotation.T @ data.geom_xmat[wall_geom].reshape(3, 3)
            wall_half = np.abs(wall_rotation) @ model.geom_size[wall_geom]
            gap_x = float((flap_pos[0] - flap_half[0]) - (wall_pos[0] + wall_half[0]))
            tabletop = _name_id(model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop")
            table_top = data.geom_xpos[tabletop] + data.geom_xmat[tabletop].reshape(3, 3)[:, 2] * model.geom_size[tabletop, 2]
            table_top_local_z = float((box_rotation.T @ (table_top - data.xpos[box]))[2])
            wing_bottom_local_z = float(flap_pos[2] - flap_half[2])
            gap_z = wing_bottom_local_z - table_top_local_z
            self.assertGreaterEqual(gap_x, 0.0003)
            self.assertLessEqual(gap_x, 0.001)
            self.assertGreaterEqual(gap_z, 0.0005)
            self.assertLessEqual(gap_z, 0.003)
            no_wing_task_contact = True
            for index in range(data.ncon):
                contact = data.contact[index]
                geoms = {int(contact.geom1), int(contact.geom2)}
                bodies = {int(model.geom_bodyid[g]) for g in geoms if g >= 0}
                names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in bodies}
                if flap_body in bodies and (tabletop in geoms or "fixed_open_cardboard_box" in names):
                    no_wing_task_contact = False
            self.assertTrue(no_wing_task_contact)
            results.append({"table_dz_m": table_dz, "gap_x_mm": gap_x * 1000.0,
                            "gap_z_mm": gap_z * 1000.0, "wing_task_contacts": 0})
        self.assertEqual(source_before, world_path.read_bytes())
        RESULTS["T1"] = results

    def test_T2_headless_gray_two_seconds(self):
        model = self.gray_model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        body = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "box_flap_right_body")
        initial_pos = data.xpos[body].copy()
        initial_quat = data.xquat[body].copy()
        for _ in range(round(2.0 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        position_change = float(np.max(np.abs(data.xpos[body] - initial_pos)))
        quat_change = float(np.max(np.abs(data.xquat[body] - initial_quat)))
        self.assertLessEqual(position_change, 1e-6)
        self.assertLessEqual(quat_change, 1e-6)
        self.assertTrue(np.all(np.isfinite(data.qpos)))
        self.assertTrue(np.all(np.isfinite(data.qvel)))
        RESULTS["T2"] = {"simulated_s": float(data.time), "wing_pos_change_m": position_change,
                         "wing_quat_change": quat_change, "finite": True}

    def test_T3_orange_model_signature_unchanged(self):
        model, _ = compile_walk_model("orange", table_dz=0.0)
        signature = model_signature(model)
        self.assertEqual(signature, ORANGE_SIGNATURE_BEFORE)
        RESULTS["T3"] = {"signature_before_and_after": signature, "pass": True}

    def test_T4_deferred_f5_modes_rollback_and_detach(self):
        class FakeData:
            time = 1.25
            qvel = np.zeros(3)
            state = np.asarray([1.0, 2.0, 3.0])

        class FakeAssist:
            attached = True

            def detach(self):
                self.attached = False

        successes = []
        for mode in ("EPISODE", "HOLD", "NORMAL"):
            state = GrayParcelPlacementRequests()
            data = FakeData()
            data.qvel[:] = 1.0
            self.assertTrue(state.request(mode))
            result = state.process(mode, data, lambda: {"placed": True}, rollback=lambda: None)
            self.assertTrue(result["placed"])
            self.assertEqual(state.sequence, 1)
            self.assertEqual(state.time_s, data.time)
            successes.append(mode)
        state = GrayParcelPlacementRequests()
        data = FakeData()
        old = data.state.copy()

        def rejected_collision():
            data.state[:] = 0.0
            return {"placed": False, "reason": "parcel_penetrates_non_table_geom"}

        state.request("EPISODE")
        result = state.process("EPISODE", data, rejected_collision,
                               rollback=lambda: data.state.__setitem__(slice(None), old))
        np.testing.assert_array_equal(data.state, old)
        self.assertEqual(state.sequence, 0)
        release_ignored = not state.request("RELEASE")
        assist = FakeAssist()
        state.request("EPISODE")
        state.process("EPISODE", data, lambda: {"placed": True}, assist=assist)
        self.assertFalse(assist.attached)
        model = self.gray_model
        sim_data = mujoco.MjData(model)
        mujoco.mj_forward(model, sim_data)
        flex_id = _name_id(model, mujoco.mjtObj.mjOBJ_FLEX, "parcel_gray")
        objects = EpisodeObjects.from_current(model, sim_data)
        vertices = np.asarray(
            sim_data.flexvert_xpos[
                model.flex_vertadr[flex_id]:model.flex_vertadr[flex_id] + model.flex_vertnum[flex_id]
            ], dtype=np.float64,
        )
        center_xy = vertices.mean(axis=0)[:2]
        sim_data.qvel[objects._velocities] = 0.25
        actual_placement = objects.place_gray_aligned(
            model, sim_data, flex_id, center_xy, yaw_world=0.0,
        )
        self.assertTrue(actual_placement["placed"], actual_placement)
        object_speed_max = float(np.max(np.abs(sim_data.qvel[objects._velocities])))
        self.assertEqual(object_speed_max, 0.0)
        RESULTS["T4"] = {"allowed_modes": successes, "release_ignored": release_ignored,
                         "collision_rejected_and_rolled_back": not result["placed"],
                         "attached_f5_detached": not assist.attached,
                         "placed_object_dof_speed_max": object_speed_max, "pass": True}

    def test_T5_assist_attach_lift_release_and_settle(self):
        model, data, flex_id, q29, joint_ids = _init_frozen_gray()
        pelvis_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        hand_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "right_dex1_base_link")
        pelvis_rotation = data.xmat[pelvis_id].reshape(3, 3).copy()
        hand_rotation = data.xmat[hand_id].reshape(3, 3).copy()
        pad_ids = np.asarray([
            _name_id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("right_dex1_finger_pad_1", "right_dex1_finger_pad_2")
        ])
        pad_local = hand_rotation.T @ (data.geom_xpos[pad_ids].mean(axis=0) - data.xpos[hand_id])
        assist = GrayGraspAssist(model, flex_id, theta_rad=4.602489590644836)
        start_center = _gray_center(model, data, flex_id)
        pad_initial = assist.pad_midpoint(data)
        data.qpos[assist.node_qpos] += np.asarray([
            pad_initial[0] - start_center[0], pad_initial[1] - start_center[1], 0.0,
        ])
        data.qvel[assist.node_dofs] = 0.0
        data.qacc_warmstart[assist.node_dofs] = 0.0
        mujoco.mj_forward(model, data)
        start_center = _gray_center(model, data, flex_id)
        flex_start = int(model.flex_vertadr[flex_id])
        flex_stop = flex_start + int(model.flex_vertnum[flex_id])
        parcel_top = float(np.max(data.flexvert_xpos[flex_start:flex_stop, 2]))
        desired_pad = np.asarray([start_center[0], start_center[1], parcel_top + 0.015])
        target_world_hand = np.eye(4)
        approach_rotation = hand_rotation @ Rotation.from_euler("x", 45.0, degrees=True).as_matrix()
        target_world_hand[:3, :3] = approach_rotation
        target_world_hand[:3, 3] = desired_pad - approach_rotation @ pad_local
        T_pelvis_world = np.eye(4)
        T_pelvis_world[:3, :3] = pelvis_rotation
        T_pelvis_world[:3, 3] = data.xpos[pelvis_id]
        target_hand = np.linalg.inv(T_pelvis_world) @ target_world_hand
        pin_model = G1Dex1Model()
        joint_qpos = model.jnt_qposadr[joint_ids]
        q29 = data.qpos[joint_qpos].copy()
        solution = pin_model.ik_right_arm(q29, target_hand)
        self.assertFalse(solution.failed, f"pad-above-parcel IK failed: {solution}")
        arm_qpos = model.jnt_qposadr[joint_ids[22:29]]
        arm_dofs = model.jnt_dofadr[joint_ids[22:29]]
        data.qpos[arm_qpos] = solution.q_arm7
        mujoco.mj_forward(model, data)
        achieved_pad = np.asarray(data.geom_xpos[pad_ids]).mean(axis=0)
        self.assertLess(float(np.linalg.norm(achieved_pad - desired_pad)), 0.001)

        before_close_center = _gray_center(model, data, flex_id)
        assist.before_substep(data, mode="EPISODE", grip_q=0.0)
        self.assertTrue(assist.attached)
        self.assertEqual(assist.attach_seq, 1)
        initial_arm = data.qpos[arm_qpos].copy()
        lift_goal = target_hand.copy()
        lift_goal[2, 3] += 0.10
        q29[22:] = initial_arm
        lift_solution = pin_model.ik_right_arm(q29, lift_goal)
        self.assertFalse(lift_solution.failed, f"10 cm lift IK failed: {lift_solution}")
        trace_t, trace_z = [0.0], [float(_gray_center(model, data, flex_id)[2])]
        dt = float(model.opt.timestep)
        arm_previous = initial_arm.copy()
        for step in range(500):
            fraction = (step + 1) / 500.0
            arm_next = initial_arm + fraction * (lift_solution.q_arm7 - initial_arm)
            data.qpos[arm_qpos] = arm_next
            data.qvel[arm_dofs] = (arm_next - arm_previous) / dt
            arm_previous = arm_next
            mujoco.mj_forward(model, data)
            assist.before_substep(data, mode="EPISODE", grip_q=0.0)
            mujoco.mj_step(model, data)
            assist.after_substep(data)
            if step % 10 == 9:
                trace_t.append(float(data.time))
                trace_z.append(float(_gray_center(model, data, flex_id)[2]))
        attached_center = _gray_center(model, data, flex_id)
        rise_m = float(attached_center[2] - before_close_center[2])
        self.assertGreaterEqual(rise_m, 0.08)
        self.assertLessEqual(assist.max_tracking_error_m, 0.002)
        self.assertTrue(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
        assist.before_substep(data, mode="EPISODE", grip_q=5.4)
        self.assertFalse(assist.attached)
        for step in range(500):
            data.qvel[arm_dofs] = 0.0
            mujoco.mj_forward(model, data)
            assist.before_substep(data, mode="EPISODE", grip_q=5.4)
            mujoco.mj_step(model, data)
            if step % 10 == 9:
                trace_t.append(float(data.time))
                trace_z.append(float(_gray_center(model, data, flex_id)[2]))
        center_velocity = np.asarray(data.qvel[assist.node_dofs], dtype=np.float64).reshape(-1, 3).mean(axis=0)
        speed = float(np.linalg.norm(center_velocity))
        self.assertLess(speed, 0.05)
        self.assertTrue(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
        RESULTS["T5"] = {
            "attach_count": assist.attach_seq, "rise_m": rise_m,
            "tracking_error_max_mm": assist.max_tracking_error_m * 1000.0,
            "detached_center_speed_m_s": speed,
            "attached_duration_s": assist.attached_duration_s,
            "nonpad_contact_force_max_n": assist.max_nonpad_contact_force_n,
            "trace_time_s": trace_t, "trace_center_z_m": trace_z,
        }

    def test_T6_no_attach_at_three_centimeters(self):
        model = self.gray_model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        flex_id = _name_id(model, mujoco.mjtObj.mjOBJ_FLEX, "parcel_gray")
        assist = GrayGraspAssist(model, flex_id, theta_rad=4.60249)
        _translate_parcel_near_pad(model, data, assist, 0.03)
        distance, _ = assist.nearest_distance(data)
        self.assertAlmostEqual(distance, 0.03, delta=1e-6)
        assist.before_substep(data, mode="EPISODE", grip_q=0.0)
        self.assertFalse(assist.attached)
        RESULTS["T6"] = {"d_mm": distance * 1000.0, "attached": assist.attached}

    def test_T7_close_window_and_reclose(self):
        model = self.gray_model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        flex_id = _name_id(model, mujoco.mjtObj.mjOBJ_FLEX, "parcel_gray")
        assist = GrayGraspAssist(model, flex_id, theta_rad=4.60249)
        _translate_parcel_near_pad(model, data, assist, 0.03)
        assist.before_substep(data, mode="EPISODE", grip_q=0.0)
        data.time += 0.6
        _translate_parcel_near_pad(model, data, assist, 0.01)
        assist.before_substep(data, mode="EPISODE", grip_q=0.0)
        self.assertFalse(assist.attached)
        assist.before_substep(data, mode="EPISODE", grip_q=5.4)
        assist.before_substep(data, mode="EPISODE", grip_q=0.0)
        self.assertTrue(assist.attached)
        RESULTS["T7"] = {"late_attach_rejected": True, "reclose_attached": assist.attached,
                         "attach_seq": assist.attach_seq}

    def test_T8_mock_client_replacement_and_assist_tracking(self):
        telemetry = GrayEpisodeTelemetry.from_reply({
            "sim_time": 10.0, "parcel_place_seq": 0,
            "assist_attached": False, "assist_attach_seq": 0,
        })
        center0 = np.asarray([0.0, 0.0, 0.7])
        events = {"grasp": 1.0, "transport": 2.0, "success": None}
        decisions = [{"time_s": 3.0, "parcel_replaced": False}]
        center0, replaced = _apply_gray_episode_reply(
            {"sim_time": 10.04, "parcel_place_seq": 1, "parcel_place_time": 10.02,
             "assist_attached": True, "assist_attach_seq": 1}, telemetry,
            started=10.0, center0=center0, parcel_center=np.asarray([0.2, -0.1, 0.8]),
            decisions=decisions, events=events,
        )
        self.assertTrue(replaced)
        np.testing.assert_allclose(center0, [0.2, -0.1, 0.8])
        self.assertIsNone(events["grasp"])
        self.assertTrue(decisions[-1]["parcel_replaced"])
        telemetry.update({"sim_time": 10.24, "parcel_place_seq": 1,
                          "assist_attached": False, "assist_attach_seq": 1}, 10.0)
        self.assertEqual(telemetry.place_count, 1)
        self.assertEqual(telemetry.attach_count, 1)
        self.assertAlmostEqual(telemetry.attached_duration_s, 0.20)
        self.assertAlmostEqual(telemetry.first_attach_time_s, 0.04)
        RESULTS["T8"] = {"parcel_replaced": decisions[-1]["parcel_replaced"],
                         "place_count": telemetry.place_count, "attach_count": telemetry.attach_count,
                         "attached_duration_s": telemetry.attached_duration_s,
                         "first_attach_time_s": telemetry.first_attach_time_s}


if __name__ == "__main__":
    test_program = unittest.main(verbosity=2, exit=False)
    result_path = Path(os.environ.get(
        "BOOST_GRAY_FLAP_TEST_RESULTS", "/tmp/boost_gray_flap_f5run_results.json",
    ))
    result_path.write_text(json.dumps(RESULTS, indent=2), encoding="utf-8")
    if not test_program.result.wasSuccessful():
        raise SystemExit(1)
