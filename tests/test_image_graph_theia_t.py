from __future__ import annotations

import unittest

import numpy as np
import torch

from boost.perception.image_graph_theia_t.embedding import (
    _forward_batch,
    load_theia_model,
    pool_spatial_tokens,
)


class SpatialPoolingTests(unittest.TestCase):
    def test_2x2_pooling_order_and_indices(self):
        tokens = np.arange(196, dtype=np.float32).reshape(1, 196, 1)
        pooled = pool_spatial_tokens(tokens)
        grid = tokens.reshape(1, 14, 14, 1)[0, :, :, 0]
        expected = np.asarray([
            grid[:7, :7].mean(), grid[:7, 7:].mean(),
            grid[7:, :7].mean(), grid[7:, 7:].mean(),
        ], dtype=np.float32)
        np.testing.assert_allclose(pooled[0], expected, rtol=0, atol=1e-6)

    def test_invalid_token_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            pool_spatial_tokens(np.zeros((1, 195, 3), dtype=np.float32))


@unittest.skipUnless(torch.cuda.is_available(), "Theia deterministic test requires CUDA")
class TheiaCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        capability = torch.cuda.get_device_capability(0)
        if capability != (12, 0):
            raise unittest.SkipTest(f"expected sm_120, got {capability}")
        cls.model = load_theia_model()
        cls.image = np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)

    def test_repeat_is_deterministic_and_batch64_matches(self):
        repeated = _forward_batch(self.model, [self.image, self.image])
        batch_one = _forward_batch(self.model, [self.image])
        batch_64 = _forward_batch(self.model, [self.image] * 64)
        self.assertLessEqual(float(np.max(np.abs(repeated[0].astype(np.float32) - repeated[1].astype(np.float32)))), 1e-3)
        self.assertLessEqual(float(np.max(np.abs(batch_one[0].astype(np.float32) - batch_64[0].astype(np.float32)))), 1e-3)


if __name__ == "__main__":
    unittest.main()
