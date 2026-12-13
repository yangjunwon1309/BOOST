from __future__ import annotations

import unittest
from pathlib import Path

from boost.sim.mujoco.gc_walk_gray_client import _is_finetuned_gc_alignment_checkpoint


class GrayGcStartupCheckTests(unittest.TestCase):
    def test_v1_and_versioned_gc_alignment_checkpoints_are_record_only(self):
        for directory in ("gc_align", "gc_align_v2", "gc_align_v3_experiment"):
            with self.subTest(directory=directory):
                checkpoint = Path("/policy_v3") / directory / "ema_10000.pt"
                self.assertTrue(_is_finetuned_gc_alignment_checkpoint("gc_v3", checkpoint))

    def test_original_and_other_policies_keep_hard_identity_check(self):
        self.assertFalse(_is_finetuned_gc_alignment_checkpoint(
            "gc_v3", Path("/policy_v3/gc/ema_100000.pt"),
        ))
        self.assertFalse(_is_finetuned_gc_alignment_checkpoint(
            "bc_v3", Path("/policy_v3/gc_align_v2/ema_10000.pt"),
        ))


if __name__ == "__main__":
    unittest.main()
