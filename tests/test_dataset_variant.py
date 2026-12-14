from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _run(code: str, *, variant: str = "") -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["BOOST_DATASET"] = "gray"
    env["BOOST_GRAY_VARIANT"] = variant
    env.pop("BOOST_GRAY_ANALYSIS_ROOT", None)
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                          text=True, capture_output=True, check=False)


class DatasetVariantTests(unittest.TestCase):
    def test_default_gray_paths_and_v3_constants_are_unchanged(self) -> None:
        code = r'''
from pathlib import Path
from boost.perception.dataset_config import (
    ANALYSIS_ROOT, DATA_ROOT, DERIVED_ROOT, GC_OBJ_ONLY, GRAY_VARIANT,
    get_dataset_settings, gray_bundle_root, report_path,
)
from boost.perception.policy_learning.v3_common import BUNDLE_ROOT, REPORT_PATH
from boost.perception.policy_learning.v3_stages import HEAD_TOKENS_FALLBACK
from boost.perception.policy_learning.v3_gc_obj import REPORT_PATH as CHECK_REPORT
from boost.perception.policy_learning.readout_pack import GC_OBJ_ROOT
assert GRAY_VARIANT == "" and not GC_OBJ_ONLY
assert DATA_ROOT == Path("/media/yjw/Extreme SSD/box_parcel_gray")
assert DERIVED_ROOT == Path("/home/yjw/data/boost/derived/prep_gray_v1")
assert ANALYSIS_ROOT == Path("/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1")
assert get_dataset_settings("gray").expected_trial_count == 110
assert gray_bundle_root() == Path("/media/yjw/Extreme SSD/boost_eval_in_gray_v3")
assert BUNDLE_ROOT == Path("/media/yjw/Extreme SSD/boost_eval_in_gray_v3")
assert report_path("boost_gray_v3.md") == Path("/home/yjw/BOOST/docs/reports/boost_gray_v3.md")
assert REPORT_PATH == Path("/home/yjw/BOOST/docs/reports/boost_gray_v3.md")
assert CHECK_REPORT == Path("/home/yjw/BOOST/docs/reports/boost_gray_v3_gc_obj.md")
assert HEAD_TOKENS_FALLBACK == Path("/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/v3_head_tokens/tokens.npy")
assert GC_OBJ_ROOT == Path("/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_v3_gc_obj/gc_obj")
'''
        result = _run(code)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_combined_paths_and_settings(self) -> None:
        code = r'''
from pathlib import Path
from boost.perception.dataset_config import (
    ANALYSIS_ROOT, DATA_ROOT, DERIVED_ROOT, GC_OBJ_ONLY, GRAY_VARIANT,
    get_dataset_settings, gray_bundle_root, report_path,
)
from boost.perception.policy_learning.v3_common import BUNDLE_ROOT, REPORT_PATH
from boost.perception.policy_learning.v3_stages import HEAD_TOKENS_FALLBACK
from boost.perception.policy_learning.readout_pack import GC_OBJ_ROOT
settings = get_dataset_settings("gray")
assert GRAY_VARIANT == "combined" and GC_OBJ_ONLY
assert DATA_ROOT == Path("/media/yjw/Extreme SSD/box_parcel_gray_combined")
assert DERIVED_ROOT == Path("/home/yjw/data/boost/derived/prep_gray_combined_v1")
assert ANALYSIS_ROOT == Path("/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_combined_v1")
assert settings.name == "gray" and settings.expected_trial_count == 169
assert settings.held_out_rule == "stratified10_seed0"
assert settings.required_files == ("data.csv", "summary.json", "images_index.csv", "images")
assert settings.grasp_rule == "trial_relative_mid" and settings.parcel_name == "parcel_gray"
assert gray_bundle_root() == Path("/media/yjw/Extreme SSD/boost_eval_in_gray_combined_v3")
assert BUNDLE_ROOT == gray_bundle_root()
assert report_path("boost_gray_v3.md") == Path("/home/yjw/BOOST/docs/reports/gray_combined/boost_gray_v3.md")
assert REPORT_PATH == report_path("boost_gray_v3.md")
assert HEAD_TOKENS_FALLBACK == ANALYSIS_ROOT / "v3_head_tokens/tokens.npy"
assert GC_OBJ_ROOT == ANALYSIS_ROOT / "policy_v3_gc_obj/gc_obj"
'''
        result = _run(code, variant="combined")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_invalid_variant_is_rejected(self) -> None:
        result = _run("import boost.perception.dataset_config", variant="combined-v2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unsupported BOOST_GRAY_VARIANT", result.stderr)


if __name__ == "__main__":
    unittest.main()
