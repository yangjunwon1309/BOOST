from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from boost.perception.policy_learning.common import PolicyLearningError
from boost.perception.policy_learning.v3_gsr import (
    _compute_node_weights,
    _compute_qtilde,
    _nearest_neighbors,
)
from boost.perception.policy_learning.v3_stages import (
    _flow_loss,
    _v3_training_stage_metadata,
)
from scripts.boost_bc_gc_v2 import COMBINED_GC_OBJ_REJECTED_STAGES, STAGE_CHOICES


class GsrTests(unittest.TestCase):
    def test_t1_synthetic_node_weights_match_manual_softmax(self):
        trial_ids = np.asarray([0, 0, 0, 1, 1, 1])
        node_rows = np.asarray([0, 5, 10, 0, 5, 10])
        node_cost = np.asarray([0., 10., 2., 0., 9., 1.])
        expected_qtilde = np.asarray([-3., -1.4, -1., -2.8, -1.2, -1.])
        qtilde, infinite_count = _compute_qtilde(trial_ids, node_rows, node_cost)
        np.testing.assert_allclose(qtilde, expected_qtilde, rtol=0.0, atol=1e-12)
        self.assertEqual(infinite_count, 0)

        # All six nodes are in every neighborhood and all feature distances are zero.
        # Thus p(u|v)=softmax(0.25*Qtilde[u]) and each node receives six half-allocations.
        features = np.zeros((6, 2), dtype=np.float64)
        tolerance = np.ones(6, dtype=np.float64)
        neighbors = _nearest_neighbors(features, k=5)
        expected_weights = np.asarray([
            0.3567669555477074, 0.5322337555883551, 0.5882092682944322,
            0.3750587885093746, 0.5595219637656987, 0.5882092682944322,
        ])
        weights, self_probability = _compute_node_weights(
            features, tolerance, qtilde, neighbors, beta1=1.0, beta2=0.25)
        np.testing.assert_allclose(weights, expected_weights, rtol=0.0, atol=1e-12)
        probabilities = np.exp(0.25 * expected_qtilde - np.max(0.25 * expected_qtilde))
        probabilities /= probabilities.sum()
        np.testing.assert_allclose(self_probability, probabilities, rtol=0.0, atol=1e-12)

    def test_t2_large_similarity_weight_recovers_uniform_half_node_weights(self):
        features = np.arange(6, dtype=np.float64)[:, None]
        tolerance = np.ones(6, dtype=np.float64)
        qtilde = np.full(6, -1.0, dtype=np.float64)
        neighbors = _nearest_neighbors(features, k=5)
        weights, _ = _compute_node_weights(
            features, tolerance, qtilde, neighbors, beta1=1e6, beta2=0.0)
        np.testing.assert_array_equal(weights, np.full(6, 0.5, dtype=np.float64))

    def test_t3_node_weight_mass_is_half_the_node_count(self):
        features = np.zeros((6, 2), dtype=np.float64)
        tolerance = np.ones(6, dtype=np.float64)
        qtilde = np.asarray([-3., -1.4, -1., -2.8, -1.2, -1.])
        neighbors = _nearest_neighbors(features, k=5)
        weights, _ = _compute_node_weights(features, tolerance, qtilde, neighbors)
        self.assertAlmostEqual(float(weights.sum()), 0.5 * len(weights), places=14)

    def test_t4_unweighted_bc_stage_config_and_inputs_match_previous_contract(self):
        from boost.perception.policy_learning import v3_stages

        root = Path("/derived/policy_v3")
        sentinels = {
            "V3_ROOT": root,
            "ROWS": Path("/input/rows.npz"),
            "V2_NORM": Path("/input/norm.npz"),
            "CMD_FILE": Path("/input/cmd_targets.npz"),
            "CMD_MEAN_STD": Path("/input/norm_cmd.npz"),
            "HEAD_ROW_FRAME": Path("/input/row_frame.npy"),
            "HEAD_SUMMARY": Path("/input/head_cache_summary.json"),
            "HEAD_TOKENS_SUMMARY": Path("/input/head_tokens_summary.json"),
            "FLOW_CHECKPOINTS": (25_000, 50_000, 75_000, 100_000),
        }
        with patch.multiple(v3_stages, **sentinels):
            stage, inputs, config, outputs = _v3_training_stage_metadata(
                "bc", label_dir=root / "labels_cmd", output_dir=root / "bc",
                stage_name=None, marker_root=None, token_path=Path("/input/tokens.npy"),
                custom_stage=False, row_weights_dir=None)

        self.assertEqual(stage, "bc_v3")
        self.assertEqual(inputs, [
            Path("/input/rows.npz"), Path("/input/norm.npz"), Path("/input/cmd_targets.npz"),
            Path("/input/norm_cmd.npz"), Path("/input/row_frame.npy"),
            Path("/input/head_cache_summary.json"), Path("/input/tokens.npy"),
            Path("/input/head_tokens_summary.json"), root / "head_tokens.done.json",
            root / "head_cache.done.json", root / "cmd_targets.done.json",
            root / "labels_cmd/row_index.npy", root / "labels_cmd/zhat.npy",
            root / "labels_cmd/mprev.npy", root / "labels_cmd/goals.npy",
            root / "labels_cmd/weights.npy", root / "labels_cmd/summary.json",
        ])
        self.assertEqual(config, {
            "policy": "bc", "head_pool": "v3_head.HeadTokenPool", "flow_condition": 220,
            "action_dim": 50, "batch": 256, "steps": 100000, "seed": 0,
            "checkpoints": [25_000, 50_000, 75_000, 100_000],
            "head_input": "cached Theia-base tokens (full view)",
            "augmentation": "token-grid affine crop s~U(0.85,1), uniform offset, bilinear, border",
            "flow": "same as v2; EMA applies to pool and flow",
        })
        self.assertEqual(outputs, [root / f"bc/ema_{step}.pt" for step in
                                   (25_000, 50_000, 75_000, 100_000)] + [root / "bc/summary.json"])

        with self.assertRaisesRegex(PolicyLearningError, "only for BC"):
            _v3_training_stage_metadata(
                "gc", label_dir=root / "labels_cmd", output_dir=root / "gc",
                stage_name=None, marker_root=None, token_path=Path("/input/tokens.npy"),
                custom_stage=False, row_weights_dir=root / "labels_gsr")

    def test_t5_flow_loss_matches_previous_mse_and_applies_row_weights(self):
        prediction = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        target = torch.zeros_like(prediction)
        noise = torch.zeros_like(prediction)
        previous = torch.mean((prediction - (target - noise)) ** 2)
        plain_loss, plain_mse = _flow_loss(prediction, target, noise, weights=None)
        ones_loss, ones_mse = _flow_loss(prediction, target, noise, weights=torch.ones(2))
        self.assertEqual(plain_loss.item(), previous.item())
        self.assertEqual(plain_mse.item(), previous.item())
        self.assertEqual(ones_loss.item(), plain_loss.item())
        self.assertEqual(ones_mse.item(), plain_mse.item())
        weighted_loss, weighted_mse = _flow_loss(
            prediction, target, noise, weights=torch.tensor([0.25, 0.75]))
        self.assertEqual(weighted_loss.item(), 5.0)
        self.assertEqual(weighted_mse.item(), 7.5)

    def test_t6_combined_stage_registry_allows_gsr_and_keeps_gc_v3_rejections(self):
        self.assertIn("labels_gsr", STAGE_CHOICES)
        self.assertIn("gsr_v3", STAGE_CHOICES)
        self.assertNotIn("labels_gsr", COMBINED_GC_OBJ_REJECTED_STAGES)
        self.assertNotIn("gsr_v3", COMBINED_GC_OBJ_REJECTED_STAGES)
        for stage in ("gc_v3", "check_v3", "bundle_v3"):
            self.assertIn(stage, STAGE_CHOICES)
            self.assertIn(stage, COMBINED_GC_OBJ_REJECTED_STAGES)
        self.assertNotIn("diag_ref", STAGE_CHOICES)


if __name__ == "__main__":
    unittest.main()
