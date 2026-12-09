from __future__ import annotations

import unittest

import numpy as np

from boost.perception.policy_learning.ik import G1Dex1Model, RIGHT_ARM_JOINT_NAMES


class PolicyIKTests(unittest.TestCase):
    def test_ik_recovers_a_local_fk_goal(self):
        model = G1Dex1Model()
        rng = np.random.default_rng(0)
        q_target = np.zeros(29, dtype=np.float64)
        q_target[model.arm_positions] = np.asarray([0.2, -0.2, 0.15, 0.6, -0.1, 0.2, 0.1])
        target = model.forward(q_target)
        q_now = q_target.copy()
        q_now[model.arm_positions] += rng.uniform(-0.1, 0.1, size=len(model.arm_positions))
        result = model.ik_right_arm(q_now, target)
        self.assertFalse(result.failed)
        self.assertEqual(result.q_arm7.shape, (len(RIGHT_ARM_JOINT_NAMES),))
        self.assertLessEqual(result.position_error_m, 1e-3)
        self.assertLessEqual(result.rotation_error_rad, np.deg2rad(0.5))

    def test_ik_rejects_malformed_state(self):
        model = G1Dex1Model()
        with self.assertRaises(ValueError):
            model.ik_right_arm(np.zeros(28), np.eye(4))


if __name__ == "__main__":
    unittest.main()
