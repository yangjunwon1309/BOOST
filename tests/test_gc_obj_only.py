from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from boost.perception.policy_learning.gray_real_bundle_v3 import verify_bundle, write_manifest
from boost.perception.policy_learning.common import PolicyLearningError
from boost.perception.policy_learning.training import (
    _checkpoint_write_preflight,
    _write_checkpoint_once,
)


ROOT = Path(__file__).resolve().parents[1]


def _run(code: str, *, variant: str = "") -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["BOOST_DATASET"] = "gray"
    env["BOOST_GRAY_VARIANT"] = variant
    env.pop("BOOST_GRAY_ANALYSIS_ROOT", None)
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                          text=True, capture_output=True, check=False)


def _make_gc_bundle(root: Path, *, policies: list[str] | None) -> None:
    required = ["policy_v3/norm_cmd.npz", "policy_v2/norm.npz", "pca/pca_right_wrist.npz",
                "pca/features_mu_sigma.npz", "identity.json"]
    for relative in required:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(relative.encode())
    config = {"dataset": "gray", "grip_close_threshold_rad": 2.7}
    if policies is not None:
        config["policies"] = policies
    (root / "real_config.json").write_text(__import__("json").dumps(config), encoding="utf-8")
    (root / "models/theia-base").mkdir(parents=True)
    for step in (25_000, 50_000, 75_000, 100_000):
        path = root / f"policy_v3/gc/ema_{step}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"gc")
    if policies is None:
        for step in (25_000, 50_000, 75_000, 100_000):
            path = root / f"policy_v3/bc/ema_{step}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"bc")
    write_manifest(root)


class GcObjOnlyTests(unittest.TestCase):
    def test_checkpoint_writer_flushes_and_reads_back_without_hardlinks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ema_100000.pt"
            state = {"step": torch.tensor([100_000])}
            with patch("boost.perception.policy_learning.training.os.link",
                       side_effect=AssertionError("hard links must not be used")):
                digest = _write_checkpoint_once(path, state)

            self.assertTrue(path.is_file())
            self.assertFalse(path.with_suffix(".pt.tmp").exists())
            self.assertEqual(len(digest), 64)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.assertTrue(torch.equal(saved["step"], state["step"]))

    def test_checkpoint_fallback_refuses_to_replace_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ema_100000.pt"
            path.write_bytes(b"existing checkpoint")
            with self.assertRaises(PolicyLearningError):
                _write_checkpoint_once(path, {"step": torch.tensor([100_000])})

            self.assertEqual(path.read_bytes(), b"existing checkpoint")
            self.assertFalse(path.with_suffix(".pt.tmp").exists())

    def test_checkpoint_write_preflight_writes_reads_and_cleans_probe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            result = _checkpoint_write_preflight(directory)

            self.assertTrue(result["passed"])
            self.assertGreater(result["bytes"], 0)
            self.assertEqual(len(result["sha256"]), 64)
            self.assertEqual(list(directory.iterdir()), [])

    def test_checkpoint_write_preflight_failure_stops_training_stage(self) -> None:
        from boost.perception.policy_learning import v3_stages

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "gc_obj"
            marker_root = Path(temporary) / "markers"
            with patch.object(v3_stages, "stage_start", return_value=(0.0, "input", "config", None)), \
                    patch.object(v3_stages, "_head_tokens_path", return_value=Path(temporary) / "tokens.npy"), \
                    patch.object(v3_stages, "_checkpoint_write_preflight",
                                 side_effect=PolicyLearningError("probe write failed")), \
                    patch("torch.cuda.is_available") as cuda_available:
                with self.assertRaisesRegex(PolicyLearningError, "probe write failed"):
                    v3_stages._train_v3("gc", label_dir=Path(temporary) / "labels",
                                        output_dir=output, stage_name="gc_obj",
                                        marker_root=marker_root)
                cuda_available.assert_not_called()

    def test_fake_short_training_saves_each_checkpoint_at_its_step(self) -> None:
        from boost.perception.policy_learning import v3_stages

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "gc_obj"
            output.mkdir()
            with patch.object(v3_stages, "FLOW_CHECKPOINTS", (2, 4)):
                for completed in range(1, 5):
                    state = {"pool": {"step": torch.tensor([completed])}}
                    digest = v3_stages._save_checkpoint_at_step("gc_obj", output, completed, state)
                    checkpoint = output / f"ema_{completed}.pt"
                    if completed in (2, 4):
                        self.assertTrue(checkpoint.is_file())
                        self.assertEqual(len(digest), 64)
                        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                        self.assertTrue(torch.equal(saved["pool"]["step"], state["pool"]["step"]))
                    else:
                        self.assertIsNone(digest)
                        self.assertFalse(checkpoint.exists())

    def test_gc_only_bundle_is_accepted_without_bc_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bundle"
            root.mkdir()
            _make_gc_bundle(root, policies=["gc"])
            self.assertEqual(verify_bundle(root), 2.7)
            self.assertFalse((root / "policy_v3/bc").exists())

    def test_legacy_bundle_still_requires_bc_and_gc(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bundle"
            root.mkdir()
            _make_gc_bundle(root, policies=None)
            self.assertEqual(verify_bundle(root), 2.7)
            (root / "policy_v3/bc/ema_100000.pt").unlink()
            write_manifest(root)
            with self.assertRaises(FileNotFoundError):
                verify_bundle(root)

    def test_legacy_check_and_readout_inputs_and_configs_are_unchanged(self) -> None:
        code = r'''
from pathlib import Path
from boost.perception.dataset_config import ANALYSIS_ROOT, GC_OBJ_ONLY
from boost.perception.policy_learning.v3_gc_obj import (
    CHECK_DIR, CMD_FILE, CMD_NORM, DIAG_REAL_REF, GC_OBJ_DIR, LABEL_DIR,
    LABEL_OBJ_DIR, NODES, OUTPUT_ROOT, REPORT_PATH, ROWS, SPLIT, THETA_SUMMARY,
    V1_ROOT, V2_ROOT, V3_ROOT, _LABEL_NAMES, _check_config, _check_inputs,
)
from boost.perception.policy_learning import v3_stages as stages
from boost.perception.policy_learning.training import FLOW_CHECKPOINTS
from boost.perception.policy_learning.readout_pack import (
    ALIGN_CHECKPOINT, ALIGN_NORM, ALIGN_REF, CHECKPOINTS, CHECK_V3, CMD_TARGETS, GC_OBJ_H,
    READOUT_DIR, V1_ALIGN, V1_ROWS, V2_ROWS, V3_REAL_REF, _readout_stage_spec,
)
assert not GC_OBJ_ONLY
token = Path("/fixed/head/tokens.npy")
checkpoint_paths = [GC_OBJ_DIR / f"ema_{step}.pt" for step in FLOW_CHECKPOINTS]
ref_paths = [GC_OBJ_DIR / f"real_ref_h_gc_{step}.npz" for step in FLOW_CHECKPOINTS]
expected_check_inputs = [ROWS, CMD_FILE, CMD_NORM, NODES, SPLIT, V3_ROOT / "align_ref_v2.json",
    V3_ROOT / "bc/ema_100000.pt", V3_ROOT / "gc/ema_100000.pt", *checkpoint_paths,
    V3_ROOT / "bc/summary.json", V3_ROOT / "gc/summary.json", GC_OBJ_DIR / "summary.json",
    V3_ROOT / "labels_cmd.done.json", OUTPUT_ROOT / "labels_cmd_obj.done.json",
    V3_ROOT / "gc_v3.done.json", OUTPUT_ROOT / "gc_obj.done.json", V3_ROOT / "bc_v3.done.json",
    V3_ROOT / "check_v3/summary.json", V3_ROOT / "check_v3.done.json", DIAG_REAL_REF,
    V1_ROOT / "data/rows.npz", V2_ROOT / "norm.npz", stages.HEAD_ROW_FRAME,
    stages.HEAD_TOKENS_SUMMARY, token,
    *[LABEL_DIR / name for name in _LABEL_NAMES],
    *[LABEL_OBJ_DIR / name for name in (*_LABEL_NAMES, "delta.npy", "event_points.json")],
    Path.cwd() / "assets/robot/g1_29dof_with_dex1.urdf"]
expected_check_outputs = [CHECK_DIR / "summary.json", *ref_paths,
    ANALYSIS_ROOT / "parcel_follow_obj/scatter_grasp.png",
    ANALYSIS_ROOT / "parcel_follow_obj/scatter_release.png", REPORT_PATH]
actual_inputs, actual_outputs = _check_inputs(token)
assert actual_inputs == expected_check_inputs
assert actual_outputs == expected_check_outputs
assert _check_config() == {
    "stage": "check_gc_obj", "checkpoint_steps": list(FLOW_CHECKPOINTS),
    "C1": "heldout decisions; legacy r+5 and corrected current r; _decision_metrics",
    "C2": "parcel_follow windows; train/held-out; axes xyz; event measured pad and demo references",
    "C3": "gc_obj checkpoint HeadTokenPool output; exact diag/real_ref key order",
    "analysis_root": str(ANALYSIS_ROOT), "output_root": str(OUTPUT_ROOT), "flow_sample_steps": 10,
}
from unittest.mock import patch
with patch("boost.perception.policy_learning.readout_pack.sha256_file", return_value="a" * 64):
    inputs, config, h_relative, outputs = _readout_stage_spec()
assert inputs == [V1_ROWS, V2_ROWS, V1_ALIGN, ALIGN_NORM, ALIGN_CHECKPOINT,
    CMD_TARGETS, ALIGN_REF, CHECK_V3, V3_REAL_REF, GC_OBJ_H, *CHECKPOINTS.values()]
assert config == {
    "stage": "readout_pack", "row_order": "policy_v2/data/rows.npz",
    "join_key": "(trial_name,row_id)", "neighbors": "20; one row per trial",
    "policies": {name: str(path) for name, path in CHECKPOINTS.items()},
    "align_model": str(ALIGN_CHECKPOINT), "output_dir": str(READOUT_DIR),
}
assert list(h_relative.values()) == [Path("h_ref") / ("a" * 12 + ".npz") for _ in CHECKPOINTS]
assert len(outputs) == 4 + len(CHECKPOINTS)
'''
        result = _run(code)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_combined_check_and_readout_drop_v3_comparison_dependencies(self) -> None:
        code = r'''
from pathlib import Path
from boost.perception.dataset_config import GC_OBJ_ONLY
from boost.perception.policy_learning.v3_gc_obj import (
    CHECK_DIR, CMD_FILE, CMD_NORM, GC_OBJ_DIR, IMAGE_ROOT, LABEL_DIR, LABEL_OBJ_DIR,
    NODES, OUTPUT_ROOT, ROWS, SPLIT, THETA_SUMMARY, V1_ROOT, V2_ROOT, V3_ROOT,
    _LABEL_NAMES, _check_config, _check_inputs,
)
from boost.perception.policy_learning import v3_stages as stages
from boost.perception.policy_learning.training import FLOW_CHECKPOINTS
from boost.perception.policy_learning.readout_pack import (
    CHECKPOINTS, CHECK_GC_OBJ, GC_OBJ_H, V3_REAL_REF, CHECK_V3, _readout_stage_spec,
)
assert GC_OBJ_ONLY
assert GC_OBJ_DIR == V3_ROOT / "gc_obj"
assert IMAGE_ROOT == stages.IMAGE_ROOT
token = Path("/fixed/head/tokens.npy")
inputs, outputs = _check_inputs(token, gc_obj_only=True)
assert THETA_SUMMARY in inputs
for excluded in (V3_ROOT / "bc/ema_100000.pt", V3_ROOT / "gc/ema_100000.pt",
                 V3_ROOT / "bc/summary.json", V3_ROOT / "gc/summary.json",
                 V3_ROOT / "check_v3/summary.json", V3_ROOT / "check_v3.done.json",
                 V3_REAL_REF, V3_ROOT / "bc_v3.done.json", V3_ROOT / "gc_v3.done.json"):
    assert excluded not in inputs, excluded
assert CHECK_DIR / "identity.json" in outputs
config = _check_config(gc_obj_only=True)
assert config["mode"] == "gc_obj_only"
assert config["C3"] == "gc_obj checkpoint HeadTokenPool output; all V2 rows in V2 row order"
assert config["C4"]["policy_name"] == "gc_v3"
from unittest.mock import patch
with patch("boost.perception.policy_learning.readout_pack.sha256_file", return_value="b" * 64):
    readout_inputs, readout_config, _, _ = _readout_stage_spec()
assert readout_inputs == [
    V1_ROOT / "data/rows.npz", V2_ROOT / "data/rows.npz",
    V1_ROOT / "dual_nolw/align/features_rows.npy",
    V1_ROOT / "dual_nolw/align/normalization.npz",
    V1_ROOT / "dual_nolw/align/checkpoints/step_20000.pt",
    V3_ROOT / "cmd_targets.npz", V3_ROOT / "align_ref_v2.json",
    CHECK_GC_OBJ, GC_OBJ_H, *CHECKPOINTS.values(),
]
assert CHECK_V3 not in readout_inputs and V3_REAL_REF not in readout_inputs
assert len(CHECKPOINTS) == 1 and set(CHECKPOINTS) == {"gc_obj"}
assert readout_config["mode"] == "gc_obj_only"
'''
        result = _run(code, variant="combined")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
