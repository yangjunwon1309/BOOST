from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from boost.perception.object_pose_graph.geometry import (
    axial_normalize, inverse, perturb_right, rotation_distance, transform,
)
from boost.perception.object_pose_graph.graph import _bridges, _compute_radii, _feature_vector, _pair_components
from boost.perception.object_pose_graph.common import process_map_ordered, signature_matches_inputs
from boost.perception.object_pose_graph.preprocess import _tag_counts
from boost.perception.object_pose_graph.stages import _aggregate_p2, _fk_candidate_pass, _pose_error_rows, camera_parameters, project_tag
from boost.perception.object_pose_graph.stages import _delta_trial_costs
from boost.perception.object_pose_graph.trajectory import _fit_pose


def _square(value):
    return value * value


class ObjectPoseGraphTests(unittest.TestCase):
    def test_ippe_corner_fit_recovers_pose(self):
        import cv2

        camera = {"cameras": {"head_camera": {"fx": 510.0, "fy": 505.0, "cx": 320.0, "cy": 240.0, "dist": [0, 0, 0, 0, 0]}}}
        k, dist = camera_parameters(camera)
        truth = transform(np.asarray([0.03, -0.02, 0.72]), Rotation.from_euler("xyz", [0.08, -0.12, 0.04]).as_matrix())
        corners = project_tag(truth, 0.05, k, dist)
        initial = perturb_right(truth, np.asarray([0.0002, -0.0001, 0.0003, 0.002, -0.002, 0.001]))
        observation = {"t_f_cam": np.eye(4), "corners_px": corners, "tag_size_m": 0.05}
        estimate, _, info = _fit_pose(initial, [observation], np.eye(4), k, dist)
        self.assertLess(np.linalg.norm(estimate[:3, 3] - truth[:3, 3]), 0.001)
        self.assertLess(math.degrees(rotation_distance(estimate[:3, :3], truth[:3, :3])), 0.5)
        self.assertEqual(info["inliers"], 1)
        self.assertTrue(cv2.SOLVEPNP_IPPE_SQUARE >= 0)

    def test_fk_validation_limits(self):
        self.assertTrue(_fk_candidate_pass(0.001, 0.5))
        self.assertFalse(_fk_candidate_pass(0.00101, 0.5))
        self.assertFalse(_fk_candidate_pass(0.001, 0.5001))
        self.assertFalse(_fk_candidate_pass(None, 0.0))

    def test_p2_reports_link_error_distribution_and_constant_local_offset(self):
        class FakeKin:
            joint_names = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")

            def placements(self, q29, grip):
                left = np.eye(4)
                left[:3, 3] = [0.010 + q29[0], 0.0, 0.0]
                left[:3, :3] = Rotation.from_euler("z", 2.0 + np.degrees(q29[0]), degrees=True).as_matrix()
                base = left @ t_wd["left"]
                right = left.copy()
                right[:3, 3] *= -1
                right_base = right @ t_wd["right"]
                return {
                    "left_wrist_yaw_link": left, "left_dex1_base_link": base,
                    "right_wrist_yaw_link": right, "right_dex1_base_link": right_base,
                }

        t_wd = {side: transform(np.asarray([0.0415, 0.0, 0.0]), np.eye(3)) for side in ("left", "right")}
        table = pd.DataFrame({
            "robot_state_valid": [1, 1, 1], "left_wrist_valid": [1, 1, 1],
            "right_wrist_valid": [1, 1, 1],
            "q_waist_yaw_joint": [0.0, 0.1, 0.2],
            "q_waist_roll_joint": [0.0, 0.0, 0.0],
            "q_waist_pitch_joint": [0.0, 0.0, 0.0],
            "dex1_left_q": [0.0, 0.0, 0.0], "dex1_right_q": [0.0, 0.0, 0.0],
            **{f"{side}_wrist_pos_{axis}": [0.0] * 3 for side in ("left", "right") for axis in "xyz"},
            **{f"{side}_wrist_rot_{r}{c}": [float(r == c)] * 3 for side in ("left", "right") for r in range(3) for c in range(3)},
        })
        result, raw = _pose_error_rows(table, FakeKin(), t_wd)
        wrist = result["left"]["same_model_wrist_yaw"]
        self.assertEqual(wrist["position_error_mm_p50_p90_max"], [10.0, 10.0, 10.0])
        self.assertAlmostEqual(wrist["rotation_error_deg_p50_p90_max"][0], 2.0)
        self.assertLess(wrist["position_offset_local_scatter_mm"], 1e-12)
        gate = _aggregate_p2({"a": raw}, t_wd, None)
        self.assertFalse(gate["stop_required"])
        self.assertEqual(gate["T_wd"]["left"]["translation_mm"], [41.5, 0.0, 0.0])

    def test_process_map_preserves_task_order(self):
        self.assertEqual(process_map_ordered(_square, [5, 1, 3], max_workers=3), [25, 1, 9])

    def test_axial_normalization_is_invariant_to_axis_rotation(self):
        axis = np.asarray([0.0, 0.0, 1.0])
        point = np.asarray([0.12, -0.08, 0.03])
        rotation = Rotation.from_euler("xyz", [0.2, -0.1, 0.3]).as_matrix()
        turn = Rotation.from_rotvec(1.17 * axis).as_matrix()
        p0, r0, _ = axial_normalize(point, rotation, axis)
        p1, r1, _ = axial_normalize(turn @ point, turn @ rotation, axis)
        np.testing.assert_allclose(p0, p1, atol=1e-10)
        np.testing.assert_allclose(r0, r1, atol=1e-10)

    def test_axial_component_distance_ignores_reference_and_target_symmetry(self):
        nodes = {
            "hand": np.tile(np.eye(4), (2, 2, 1, 1)),
            "object": np.tile(np.eye(4), (2, 2, 1, 1)),
            "grip": np.zeros((2, 2)), "phase": np.zeros((2, 2), dtype=np.uint8),
            "held": np.asarray(["", ""]), "trial_id": np.asarray([0, 1]), "row": np.asarray([0, 0]),
            "trial_names": np.asarray(["a", "b"]), "object_names": ("box", "parcel_orange"),
            "symmetry": {"box": {"type": "axial", "axis": [0, 0, 1]}, "parcel_orange": {"type": "none"}},
        }
        angle = 0.7
        relative_p = np.asarray([0.08, -0.03, 0.02])
        relative_r = Rotation.from_euler("xyz", [0.1, 0.2, -0.1]).as_matrix()
        turn = Rotation.from_rotvec(angle * np.asarray([0.0, 0.0, 1.0])).as_matrix()
        nodes["object"][0, 1][:3, :3] = relative_r
        nodes["object"][0, 1][:3, 3] = relative_p
        nodes["object"][1, 1][:3, :3] = turn @ relative_r
        nodes["object"][1, 1][:3, 3] = turn @ relative_p
        d = _pair_components(nodes, 0, np.asarray([1]), nodes["object_names"], nodes["symmetry"], False)[0]
        self.assertLess(d[10], 1e-10)
        self.assertLess(d[11], 1e-10)

        nodes["symmetry"]["box"] = {"type": "none"}
        nodes["symmetry"]["parcel_orange"] = {"type": "axial", "axis": [0, 0, 1]}
        nodes["object"][0, 1][:3, :3] = np.eye(3)
        nodes["object"][1, 1][:3, :3] = Rotation.from_euler("z", angle).as_matrix()
        nodes["object"][1, 1][:3, 3] = nodes["object"][0, 1][:3, 3]
        d = _pair_components(nodes, 0, np.asarray([1]), nodes["object_names"], nodes["symmetry"], False)[0]
        self.assertLess(d[11], 1e-10)

    def test_graph_block_edges_match_pairwise_reference(self):
        count = 32
        hands = np.tile(np.eye(4), (count, 2, 1, 1))
        objects = np.tile(np.eye(4), (count, 2, 1, 1))
        grips = np.zeros((count, 2), dtype=np.float64)
        phases = np.zeros((count, 2), dtype=np.uint8)
        held = np.full(count, "", dtype="U32")
        trial = np.repeat(np.arange(2, dtype=np.int32), count // 2)
        rows = np.tile(np.arange(count // 2, dtype=np.int64) * 5, 2)
        for i in range(count):
            hands[i, 0, 0, 3] = i * 0.0004
            hands[i, 1, 1, 3] = i * 0.0002
            objects[i, 0, 2, 3] = i * 0.0001
            objects[i, 1, 0, 3] = 0.15 + i * 0.0001
            grips[i] = [i * 0.002, i * 0.001]
            phases[i] = [i % 2, (i // 2) % 2]
            held[i] = "box" if i % 2 else ""
        nodes = {
            "hand": hands, "object": objects, "grip": grips, "phase": phases,
            "held": held, "trial_id": trial, "row": rows,
            "trial_names": np.asarray(["trial-a", "trial-b"], dtype="U16"),
            "object_names": ("box", "parcel_orange"),
            "symmetry": {"box": {"type": "none"}, "parcel_orange": {"type": "none"}},
        }
        feature = np.asarray([
            _feature_vector(hands[i], objects[i], grips[i], nodes["object_names"], nodes["symmetry"], False)
            for i in range(count)
        ])
        mean, std = feature.mean(0), feature.std(0)
        std[std < 1e-6] = 1.0
        radius, _ = _compute_radii(nodes, (feature - mean) / std, False)
        _, stats = _bridges(nodes, radius, False, sample_check=True)
        self.assertTrue(stats["sample_validation"]["sample_exact_match"])
        self.assertLessEqual(stats["max_bridge_rho"], 1.0 + 1e-12)

    def test_graph_512_node_blocks_match_sequential(self):
        count = 513
        hands = np.tile(np.eye(4), (count, 2, 1, 1))
        objects = np.tile(np.eye(4), (count, 2, 1, 1))
        grips = np.zeros((count, 2), dtype=np.float64)
        phases = np.zeros((count, 2), dtype=np.uint8)
        held = np.full(count, "", dtype="U32")
        trial = np.repeat(np.arange(2, dtype=np.int32), [257, 256])
        rows = np.r_[np.arange(257), np.arange(256)].astype(np.int64)
        for i in range(count):
            hands[i, 0, 0, 3] = (i % 97) * 0.0003 + (i // 97) * 0.001
            hands[i, 1, 1, 3] = (i % 53) * 0.0002
            objects[i, 0, 2, 3] = (i % 71) * 0.0001
            objects[i, 1, 0, 3] = 0.15 + (i % 89) * 0.0001
            grips[i] = [(i % 31) * 0.002, (i % 29) * 0.001]
            phases[i] = [i % 2, (i // 2) % 2]
            held[i] = "box" if i % 3 == 0 else ""
        nodes = {
            "hand": hands, "object": objects, "grip": grips, "phase": phases,
            "held": held, "trial_id": trial, "row": rows,
            "trial_names": np.asarray(["trial-a", "trial-b"], dtype="U16"),
            "object_names": ("box", "parcel_orange"),
            "symmetry": {"box": {"type": "none"}, "parcel_orange": {"type": "none"}},
        }
        feature = np.asarray([
            _feature_vector(hands[i], objects[i], grips[i], nodes["object_names"], nodes["symmetry"], False)
            for i in range(count)
        ])
        mean, std = feature.mean(0), feature.std(0)
        std[std < 1e-6] = 1.0
        radius, _ = _compute_radii(nodes, (feature - mean) / std, False)
        sequential, serial_stats = _bridges(nodes, radius, False, sample_check=False, max_workers=1)
        parallel, parallel_stats = _bridges(nodes, radius, False, sample_check=False, max_workers=4)
        np.testing.assert_array_equal(parallel, sequential)
        serial_stats.pop("worker_count")
        parallel_stats.pop("worker_count")
        self.assertEqual(parallel_stats, serial_stats)

    def test_live_rows_without_tag_id_are_not_counted(self):
        offline = pd.DataFrame([{
            "camera": "head_camera",
            "capture_monotonic_time_ns": 1234,
            "frame_sequence": 7,
            "detections_json": '[{"tag_id":0,"object_id":"box","size_m":0.05,"p":[0,0,1],"q_wxyz":[1,0,0,0],"reproj_px":0.2,"corners_px":[[1,1],[2,1],[2,2],[1,2]],"detection_pass":"base"}]',
        }])
        live = pd.DataFrame([
            {"camera": "right_wrist_camera", "tag_id": np.nan, "capture_monotonic_time_ns": np.nan,
             "p_x": np.nan, "p_y": np.nan, "p_z": np.nan, "q_w": np.nan, "q_x": np.nan, "q_y": np.nan, "q_z": np.nan},
            {"camera": "head_camera", "tag_id": 0, "capture_monotonic_time_ns": 1234,
             "p_x": 0.0, "p_y": 0.0, "p_z": 1.0, "q_w": 1.0, "q_x": 0.0, "q_y": 0.0, "q_z": 0.0},
        ])
        objects = {"box": {"tag_id": 0, "tag_size_m": 0.05}}
        april_cfg = {"tags": {"0": {"size_m": 0.05}}}
        with tempfile.TemporaryDirectory() as temp_dir:
            offline_path = Path(temp_dir) / "apriltag_head_offline.csv"
            live_path = Path(temp_dir) / "apriltag.csv"
            with patch("boost.perception.object_pose_graph.preprocess._csv", side_effect=[offline, live]):
                result = _tag_counts(offline_path, objects, april_cfg, live_path)
        self.assertEqual(result["live_detection_counts"], {"head_camera:0": 1})
        self.assertEqual(result["offline_live_same_capture_match_count"], 1)

    def test_p1_uses_trial_row_times_for_speed_alignment(self):
        import boost.perception.object_pose_graph.stages as stages

        table = pd.DataFrame({
            "recorded_monotonic_ns": [1_000_000_000, 2_000_000_000, 3_000_000_000],
            "robot_state_age_ms": [0.0, 0.0, 0.0],
        })
        event = {"t_e_ns": 1_500_000_000, "t_r_ns": 2_500_000_000}
        observations = [
            {"object": "box", "t_img_ns": 2_000_000_000},
            {"object": "box", "t_img_ns": 2_100_000_000},
        ]
        kin = MagicMock()
        kin.at.return_value = None
        with (
            patch.object(stages, "check_data_root"),
            patch.object(stages, "_csv", return_value=table),
            patch.object(stages.StateSeries, "from_table", return_value=object()),
            patch.object(stages, "segment_grasps", return_value={
                "left": {"events": [event]}, "right": {"events": []},
            }),
            patch.object(stages, "offline_observations", return_value=observations),
            patch.object(stages, "_row_hand_speed", return_value={
                "left": np.full(3, 0.08), "right": np.full(3, 0.08),
            }),
            patch.object(stages, "G1Dex1Kinematics", return_value=kin),
            patch.object(stages, "camera_parameters", return_value=(np.eye(3), np.zeros(5))),
            patch.object(stages, "_speed_at", wraps=stages._speed_at) as speed_at,
        ):
            result = _delta_trial_costs(
                {"rel": "tiny_trial", "path": Path("/unused"), "missing": []},
                {"objects": {"box": {"tag_size_m": 0.05}}},
                {"head_camera": {"T_parent_cam": {"xyz_m": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}},
                {}, {},
            )
        expected_row_times = np.asarray([1_000_000_000, 2_000_000_000, 3_000_000_000], dtype=np.int64)
        self.assertEqual(result["held_event_count"], 1)
        self.assertEqual(len(result["costs"]), 33)
        self.assertGreater(speed_at.call_count, 0)
        for call in speed_at.call_args_list:
            np.testing.assert_array_equal(call.args[0], expected_row_times)

    def test_resume_signature_ignores_code_commit_only(self):
        expected = {
            "trial": "trial-a", "input_hashes": {"data.csv": "a"},
            "configuration_sha256": "cfg", "code_commit": "new",
        }
        saved = {**expected, "code_commit": "old"}
        self.assertTrue(signature_matches_inputs(saved, expected))
        saved["input_hashes"] = {"data.csv": "changed"}
        self.assertFalse(signature_matches_inputs(saved, expected))


if __name__ == "__main__":
    unittest.main()
