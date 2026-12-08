from __future__ import annotations

import unittest

import numpy as np

from boost.perception.image_graph_theia_t.graph import _components_distance


class GraphComponentTests(unittest.TestCase):
    def test_hand_position_and_rotation_component_indices(self):
        dims = (1, 1, 64, 64, 64, 3, 6, 3, 6)
        a = [np.zeros((1, d), dtype=np.float32) for d in dims]
        b = [np.zeros((1, d), dtype=np.float32) for d in dims]
        a[6][0] = np.asarray([1, 0, 0, 0, 1, 0], dtype=np.float32)
        b[5][0, 0] = 1.0
        b[6][0] = np.asarray([0, 1, 0, -1, 0, 0], dtype=np.float32)
        distances = _components_distance(a, b)
        self.assertAlmostEqual(float(distances[5][0, 0]), 1.0)
        self.assertAlmostEqual(float(distances[6][0, 0]), np.pi / 2, places=6)


if __name__ == "__main__":
    unittest.main()
