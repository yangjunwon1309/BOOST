import numpy as np
import unittest

from boost.perception.policy_learning.common import PolicyLearningError
from boost.perception.policy_learning.diag_chunk_tempo import (
    _assert_shared_label_structure,
    _jump_values,
    _metrics_from_pads,
    _model_policy_key,
    _reversal_flags,
    _temperature_weights,
    _validate_initial,
    _policy_chunks,
)


class DiagChunkTempoTests(unittest.TestCase):
    def test_length_lead_and_speed_ratio_match_hand_calculation(self):
        pads = np.asarray([[[3., 4., 0.], [6., 4., 0.], [6., 8., 0.],
                            [6., 8., 0.], [6., 8., 0.]],
                           [[0., 0., 0.], [0., 0., 0.], [0., 0., 0.],
                            [0., 0., 0.], [0., 0., 0.]]])
        measured = np.zeros((2, 3))
        result = _metrics_from_pads(pads, measured, np.asarray([14., 9.]))
        np.testing.assert_allclose(result["length_mm"], [7., 0.])
        np.testing.assert_allclose(result["lead_mm"], [5., 0.])
        self.assertAlmostEqual(result["speed_ratio"][0], 0.5)
        self.assertTrue(np.isnan(result["speed_ratio"][1]))
        self.assertEqual(result["demo_below_10mm_count"], 1)


    def test_delta_aligned_jump_matches_hand_interpolation(self):
        pad_a = np.asarray([[[0., 0., 0.], [5., 0., 0.], [10., 0., 0.],
                             [15., 0., 0.], [20., 0., 0.]]])
        pad_b = np.asarray([[[1., 0., 0.], [7., 0., 0.], [13., 0., 0.],
                             [19., 0., 0.], [25., 0., 0.]]])
        # At Δ=1, the overlapping absolute offsets are 1, 6, 11, and 16 rows.
        # Interpolated prior positions are 1, 6, 11, 16 mm: errors are 0, 1, 2, 3.
        self.assertAlmostEqual(_jump_values(pad_a, pad_b, delta=1, start_offset=0)[0], 1.5)


    def test_reversal_uses_next_waypoint_and_excludes_short_vectors(self):
        measured = np.zeros((1, 3))
        a = np.asarray([[[2., 0., 0.], [10., 0., 0.], [12., 0., 0.],
                         [14., 0., 0.], [16., 0., 0.]]])
        b = np.asarray([[[2., 0., 0.], [-10., 0., 0.], [-12., 0., 0.],
                         [-14., 0., 0.], [-16., 0., 0.]]])
        flags, excluded = _reversal_flags(a, b, measured, measured)
        self.assertEqual(flags.tolist(), [True])
        self.assertEqual(excluded.tolist(), [False])

        short = a.copy()
        short[0, 1, 0] = 4.0
        flags, excluded = _reversal_flags(short, b, measured, measured)
        self.assertEqual(flags.tolist(), [False])
        self.assertEqual(excluded.tolist(), [True])


    def test_temperature_one_reconstructs_saved_softmax_and_infinity_is_uniform(self):
        energy = np.asarray([[1.0, 2.0, np.inf], [4.0, 4.0, np.inf]])
        weights = _temperature_weights(energy, 1.0)
        expected = np.asarray([[1.0, np.exp(-1.0), 0.0], [0.5, 0.5, 0.0]])
        expected /= expected.sum(axis=1, keepdims=True)
        self.assertLessEqual(np.max(np.abs(weights - expected)), 1e-12)
        uniform = _temperature_weights(energy, float("inf"))
        np.testing.assert_allclose(uniform, [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]])


    def test_policy_chunks_initial_argument_shape_is_checked_before_model_loading(self):
        _validate_initial(np.zeros((2, 3, 50), dtype=np.float32), 2, 3)
        with self.assertRaisesRegex(ValueError, "initial must have shape"):
            _policy_chunks("bc", "/missing/checkpoint.pt", {}, np.asarray([0, 1]),
                           np.zeros((2, 1, 49), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            _validate_initial(np.full((1, 1, 50), np.nan), 1, 1)

    def test_gc_obj_may_translate_goals_but_preserves_shared_label_weights(self):
        common = {
            "row_index": np.asarray([3]), "weights": np.asarray([[1., 0.]]),
            "energy": np.asarray([[0., np.inf]]), "candidate_ids": np.asarray([[5]]),
            "map_weights": np.asarray([[1.]]), "map_slot": np.asarray([False]),
        }
        labels = common | {"goals": np.zeros((1, 2, 50), dtype=np.float32)}
        labels_obj = common | {"goals": np.ones((1, 2, 50), dtype=np.float32)}
        _assert_shared_label_structure(labels, labels_obj)
        bad_obj = labels_obj | {"weights": np.asarray([[0., 1.]])}
        with self.assertRaisesRegex(PolicyLearningError, "shared weights"):
            _assert_shared_label_structure(labels, bad_obj)

    def test_policy_display_names_select_expected_flow_condition_dimensions(self):
        self.assertEqual(_model_policy_key("BC"), "bc")
        self.assertEqual(_model_policy_key("GC_obj"), "gc")
        with self.assertRaisesRegex(ValueError, "unknown diagnostic policy"):
            _model_policy_key("BC v3")


if __name__ == "__main__":
    unittest.main()
