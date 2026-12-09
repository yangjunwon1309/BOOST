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


if __name__ == "__main__":
    unittest.main()
