from __future__ import annotations

import unittest

import numpy as np
import torch

from boost.perception.policy_learning.dataset import ACTION_COLUMNS, STATE_COLUMNS
from boost.perception.policy_learning.graph_train import _knn
from boost.perception.policy_learning.labels import _solve_pd


class PolicyGraphLabelTests(unittest.TestCase):
    def test_policy_dimensions(self):
        self.assertEqual(192 + len(STATE_COLUMNS), 220)
        self.assertEqual(len(ACTION_COLUMNS), 8)

    def test_knn_excludes_self_and_sorts_distances(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(20, 4)).astype(np.float32)
        ids, distances = _knn(features)
        self.assertEqual(ids.shape, (20, 16))
        self.assertEqual(distances.shape, (20, 16))
        self.assertTrue(np.all(ids != np.arange(20)[:, None]))
        self.assertTrue(np.all(np.diff(distances, axis=1) >= 0.0))

    def test_single_candidate_map_is_exact_vertex(self):
        ga = np.zeros((1, 16, 16), dtype=np.float64)
        gz = np.zeros_like(ga)
        lin = np.zeros((1, 16), dtype=np.float64)
        mask = np.zeros((1, 16), dtype=bool)
        mask[0, 7] = True
        value, _ = _solve_pd(ga, gz, lin, np.zeros(1), mask, 1.0, 1.0, torch.device("cpu"))
        self.assertEqual(float(value[0, 7]), 1.0)
        self.assertAlmostEqual(float(value.sum()), 1.0)

    def test_map_solver_returns_simplex_for_two_candidates(self):
        ga = np.zeros((1, 16, 16), dtype=np.float64)
        gz = np.zeros_like(ga)
        ga[0, 0, 0] = ga[0, 1, 1] = 1.0
        ga[0, 0, 1] = ga[0, 1, 0] = -1.0
        lin = np.zeros((1, 16), dtype=np.float64)
        lin[0, :2] = 1.0
        mask = np.zeros((1, 16), dtype=bool)
        mask[0, :2] = True
        value, stats = _solve_pd(ga, gz, lin, np.ones(1), mask, 1.0, 1.0, torch.device("cpu"))
        self.assertTrue(np.all(np.isfinite(value)))
        self.assertAlmostEqual(float(value.sum()), 1.0, places=10)
        self.assertTrue(np.all(value[0, 2:] == 0.0))
        self.assertGreaterEqual(float(value[0, :2].min()), 0.0)
        self.assertEqual(stats["fallback_count"], 0)


if __name__ == "__main__":
    unittest.main()
