from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from boost.perception.policy_learning.v2_runtime import (
    _raw_mode_equivalence_check,
    _state_from_pooled,
)


class V2RuntimeTests(unittest.TestCase):
    def test_raw_mode_uses_cached_training_path(self):
        result = _raw_mode_equivalence_check()
        self.assertLessEqual(result["max_abs_diff"], result["tolerance"])
        self.assertEqual(len(result["rows_checked"]), 3)

    def test_raw_mode_builds_the_156_value_state(self):
        stats = {
            camera: {
                "mean": np.zeros(768, dtype=np.float64),
                "std": np.ones(768, dtype=np.float64),
                "components": np.pad(np.eye(64, dtype=np.float32), ((0, 0), (0, 704))),
            }
            for camera in ("head", "right_wrist")
        }
        centers = {camera: np.full(64, 0.25, dtype=np.float32)
                   for camera in ("head", "right_wrist")}
        mean = np.zeros(156, dtype=np.float32)
        std = np.ones(156, dtype=np.float32)
        obs = {
            "head_pooled": np.arange(768, dtype=np.float32),
            "right_wrist_pooled": np.arange(768, dtype=np.float32) * 2.0,
            "proprio": np.arange(28, dtype=np.float32),
        }
        with patch("boost.perception.policy_learning.v2_runtime._pca_stats", return_value=stats), \
                patch("boost.perception.policy_learning.v2_runtime._projection_centers", return_value=centers), \
                patch("boost.perception.policy_learning.v2_runtime._calibration_params",
                      side_effect=AssertionError("raw mode must not load calibration")):
            actual = _state_from_pooled(obs, {"state_mean": mean, "state_std": std}, "raw")
        expected = np.concatenate((
            obs["head_pooled"][:64] - 0.25,
            obs["right_wrist_pooled"][:64] - 0.25,
            obs["proprio"],
        )).astype(np.float32)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.shape, (156,))


if __name__ == "__main__":
    unittest.main()
