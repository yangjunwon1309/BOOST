import unittest

from boost.perception.policy_learning.phase_rules import PhaseEstimator


class PhaseEstimatorTests(unittest.TestCase):
    def test_transition_requires_two_identical_decisions(self):
        estimator = PhaseEstimator()
        self.assertEqual(estimator.update("R", False, False), 0)
        self.assertEqual(estimator.update("N", True, True), 0)
        self.assertEqual(estimator.update("N", True, True), 1)

    def test_forbidden_transition_is_ignored(self):
        estimator = PhaseEstimator()
        self.assertEqual(estimator.update("R", False, False), 0)
        self.assertEqual(estimator.update("L", False, False), 0)
        self.assertEqual(estimator.update("L", False, False), 0)

    def test_missing_requires_five_decisions(self):
        estimator = PhaseEstimator()
        self.assertEqual(estimator.update("R", False, False), 0)
        for _ in range(4):
            self.assertEqual(estimator.update("N", False, False), 0)
        self.assertEqual(estimator.update("N", False, False), -1)

    def test_drop_and_release_transitions(self):
        estimator = PhaseEstimator()
        self.assertEqual(estimator.update("R", False, False), 0)
        self.assertEqual(estimator.update("N", True, True), 0)
        self.assertEqual(estimator.update("N", True, True), 1)
        self.assertEqual(estimator.update("R", False, False), 1)
        self.assertEqual(estimator.update("R", False, False), 0)
        self.assertEqual(estimator.update("N", True, True), 0)
        self.assertEqual(estimator.update("N", True, True), 1)
        self.assertEqual(estimator.update("L", True, False), 1)
        self.assertEqual(estimator.update("L", True, False), 2)
        self.assertEqual(estimator.update("L", False, False), 2)
        self.assertEqual(estimator.update("L", False, False), 3)
        self.assertEqual(estimator.update("R", False, False), 3)
        self.assertEqual(estimator.update("R", False, False), 0)

    def test_recovers_from_missing_to_last_stable_phase(self):
        estimator = PhaseEstimator()
        self.assertEqual(estimator.update("R", False, False), 0)
        for _ in range(5):
            value = estimator.update("N", False, False)
        self.assertEqual(value, -1)
        self.assertEqual(estimator.update("R", False, False), -1)
        self.assertEqual(estimator.update("R", False, False), 0)


if __name__ == "__main__":
    unittest.main()
