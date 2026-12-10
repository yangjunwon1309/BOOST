from __future__ import annotations

import unittest

from boost.perception.policy_learning.common import PolicyLearningError
from boost.perception.policy_learning.split import make_split


class PolicySplitTests(unittest.TestCase):
    def test_seed_zero_split_is_reproducible_and_disjoint(self):
        names = [f"trial_{index:03d}" for index in range(101)]
        first = make_split(names)
        second = make_split(names)
        self.assertEqual(first, second)
        self.assertEqual(len(first["held_out_trials"]), 10)
        self.assertEqual(len(first["train_trials"]), 91)
        self.assertFalse(set(first["held_out_trials"]) & set(first["train_trials"]))
        self.assertEqual(set(first["held_out_trials"]) | set(first["train_trials"]), set(names))

    def test_requires_sorted_unique_101_trial_order(self):
        with self.assertRaises(PolicyLearningError):
            make_split([f"trial_{index:03d}" for index in range(100)])
        names = [f"trial_{index:03d}" for index in range(101)]
        names[0], names[1] = names[1], names[0]
        with self.assertRaises(PolicyLearningError):
            make_split(names)

    def test_gray_stratified_split_uses_largest_remainder_and_grade_order(self):
        names = [f"path_wrist_experiment_{index:03d}" for index in range(1, 111)]
        grades = {
            name: ("Best" if index < 46 else "Okay" if index < 86 else "Worse")
            for index, name in enumerate(names)
        }
        first = make_split(names, trial_grades=grades, rule="stratified10_seed0",
                           expected_trial_count=110)
        second = make_split(names, trial_grades=grades, rule="stratified10_seed0",
                            expected_trial_count=110)
        self.assertEqual(first, second)
        self.assertEqual(first["grade_counts"]["Best"]["held_out_count"], 4)
        self.assertEqual(first["grade_counts"]["Okay"]["held_out_count"], 4)
        self.assertEqual(first["grade_counts"]["Worse"]["held_out_count"], 2)
        self.assertEqual(len(first["held_out_trials"]), 10)
        self.assertEqual(len(first["train_trials"]), 100)
        self.assertEqual(set(first["held_out_trials"]) | set(first["train_trials"]), set(names))
        self.assertFalse(set(first["held_out_trials"]) & set(first["train_trials"]))


if __name__ == "__main__":
    unittest.main()
