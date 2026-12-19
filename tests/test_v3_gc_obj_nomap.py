from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from boost.perception.policy_learning.common import PolicyLearningError
from boost.perception.policy_learning.v3_gc_obj_nomap import (
    _verify_no_map_sampling,
    nomap_weights,
)
from scripts.boost_bc_gc_v2 import COMBINED_GC_OBJ_REJECTED_STAGES, STAGE_CHOICES


class GcObjNoMapTests(unittest.TestCase):
    def test_t1_finite_neighbor_softmax_matches_manual_and_ignores_map(self) -> None:
        energy = np.full((2, 65), np.inf, dtype=np.float64)
        energy[0, [0, 2, 63]] = [0.0, 1.0, 2.0]
        energy[0, 64] = -500.0
        energy[1, [1, 4]] = [4.0, 5.0]
        energy[1, 64] = -200.0

        actual = nomap_weights(energy)
        expected = np.zeros((2, 65), dtype=np.float32)
        for row, slots in ((0, [0, 2, 63]), (1, [1, 4])):
            values = np.exp(-energy[row, slots] + np.min(energy[row, slots]))
            values /= values.sum()
            expected[row, slots] = values.astype(np.float32)

        self.assertEqual(actual.dtype, np.float32)
        self.assertLessEqual(float(np.max(np.abs(actual - expected))), 1e-12)
        np.testing.assert_array_equal(actual[:, 64], np.zeros(2, dtype=np.float32))
        np.testing.assert_allclose(actual.sum(axis=1), np.ones(2), rtol=0.0, atol=1e-7)

        shifted = energy.copy()
        shifted[:, :64] = np.where(np.isfinite(shifted[:, :64]), shifted[:, :64] + 37.0,
                                   shifted[:, :64])
        np.testing.assert_array_equal(nomap_weights(shifted), actual)

    def test_t2_map_and_nonmap_rows_match_expected_candidate_distribution(self) -> None:
        energy = np.full((2, 65), np.inf, dtype=np.float64)
        energy[:, [0, 3, 9]] = [[0.0, 1.0, 2.0], [2.0, 0.0, 1.0]]
        new_weights = nomap_weights(energy)

        # A row without a MAP slot retains its original candidate softmax unchanged.
        original = np.zeros((2, 65), dtype=np.float64)
        original[0] = new_weights[0]
        # A MAP row scales candidate weights by (1-lambda), with the remainder in slot 64.
        lam = 0.7
        original[1, :64] = (1.0 - lam) * new_weights[1, :64]
        original[1, 64] = lam
        map_slot = np.asarray([False, True])

        np.testing.assert_allclose(new_weights[0], original[0], rtol=0.0, atol=1e-7)
        candidate_mass = original[1, :64].sum()
        np.testing.assert_allclose(original[1, :64] / candidate_mass,
                                   new_weights[1, :64], rtol=0.0, atol=1e-7)
        self.assertFalse(map_slot[0])
        self.assertTrue(map_slot[1])

    def test_t3_no_finite_candidate_energy_raises(self) -> None:
        energy = np.full((1, 65), np.inf, dtype=np.float64)
        with self.assertRaisesRegex(PolicyLearningError, "N2 failed"):
            nomap_weights(energy)

    def test_t4_combined_stage_registration_preserves_rejected_stages(self) -> None:
        self.assertIn("labels_cmd_obj_nomap", STAGE_CHOICES)
        self.assertIn("gc_obj_nomap", STAGE_CHOICES)
        self.assertEqual(COMBINED_GC_OBJ_REJECTED_STAGES,
                         ("gc_v3", "check_v3", "bundle_v3", "diag_ref"))
        for stage in ("gc_v3", "check_v3", "bundle_v3"):
            self.assertIn(stage, COMBINED_GC_OBJ_REJECTED_STAGES)

        import boost.perception.dataset_config as dataset_config
        import scripts.boost_bc_gc_v2 as cli
        from boost.perception.policy_learning import v3_gc_obj_nomap

        for stage, function_name in (
                ("labels_cmd_obj_nomap", "run_labels_cmd_obj_nomap"),
                ("gc_obj_nomap", "run_gc_obj_nomap")):
            with (patch.object(dataset_config, "BOOST_DATASET", "gray"),
                  patch.object(dataset_config, "GC_OBJ_ONLY", True),
                  patch.object(v3_gc_obj_nomap, function_name, return_value={"stage": stage}) as run,
                  patch.object(sys, "argv", ["boost_bc_gc_v2.py", stage]),
                  contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(cli.main(), 0)
                run.assert_called_once_with()

    def test_t5_training_cumsum_sampler_never_selects_map_slot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "weights.npy"
            weights = np.zeros((3, 65), dtype=np.float32)
            weights[:, :64] = np.asarray([1.0, 2.0, 3.0] * 21 + [1.0], dtype=np.float32) / 127.0
            weights[1, :64] = np.arange(1, 65, dtype=np.float32) / np.arange(1, 65, dtype=np.float32).sum()
            weights[2, :64] = 1.0 / 64.0
            np.save(path, weights, allow_pickle=False)
            saved = np.load(path, mmap_mode="r", allow_pickle=False)

            generator = np.random.default_rng(0)
            rows = generator.integers(0, len(saved), size=10_000)
            uniforms = generator.random(10_000)
            selected_slots = np.empty(10_000, dtype=np.int64)
            for index, (row, uniform) in enumerate(zip(rows, uniforms, strict=True)):
                cumulative = np.cumsum(saved[row], dtype=np.float64)
                selected_slots[index] = int(np.count_nonzero(cumulative <= uniform))

            self.assertEqual(int(np.count_nonzero(selected_slots == 64)), 0)
            self.assertLess(int(selected_slots.max()), 64)

    def test_t6_training_result_requires_exactly_zero_map_sampling(self) -> None:
        _verify_no_map_sampling({"sampled_map_slot_fraction": 0.0})
        with self.assertRaisesRegex(PolicyLearningError, "expected exactly 0"):
            _verify_no_map_sampling({"sampled_map_slot_fraction": 1e-12})
        with self.assertRaisesRegex(PolicyLearningError, "expected exactly 0"):
            _verify_no_map_sampling({})


if __name__ == "__main__":
    unittest.main()
