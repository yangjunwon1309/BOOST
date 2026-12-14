"""Dataset-specific paths and invariants for BOOST perception experiments.

Set ``BOOST_DATASET=gray`` to select the gray parcel campaign.  The default
is the original orange dataset so existing commands keep their prior inputs.
"""

from __future__ import annotations

import os
import json
import shlex
from dataclasses import dataclass, replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GRAY_VARIANT = os.environ.get("BOOST_GRAY_VARIANT", "").strip()
if GRAY_VARIANT not in ("", "combined"):
    raise ValueError(f"unsupported BOOST_GRAY_VARIANT={GRAY_VARIANT!r}; expected empty or 'combined'")
GC_OBJ_ONLY = GRAY_VARIANT == "combined"

_GRAY_COMBINED_DATA_ROOT = Path("/media/yjw/Extreme SSD/box_parcel_gray_combined")
_GRAY_COMBINED_DERIVED_ROOT = Path("/home/yjw/data/boost/derived/prep_gray_combined_v1")
_GRAY_COMBINED_ANALYSIS_ROOT = Path("/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_combined_v1")
_GRAY_COMBINED_BUNDLE_ROOT = Path("/media/yjw/Extreme SSD/boost_eval_in_gray_combined_v3")
_GRAY_COMBINED_TRIAL_COUNT = 169


@dataclass(frozen=True)
class DatasetSettings:
    name: str
    data_root: Path
    derived_root: Path
    sim_root: Path
    objects_config: Path
    parcel_name: str
    expected_trial_count: int
    held_out_rule: str
    required_files: tuple[str, ...]
    grasp_rule: str


_DATASETS = {
    "orange": DatasetSettings(
        name="orange",
        data_root=Path("/media/yjw/Extreme SSD/box_parcel_orange"),
        derived_root=Path("/home/yjw/data/boost/derived/prep_v1"),
        sim_root=Path("/home/yjw/data/boost/sim_real_check/adaptation"),
        objects_config=ROOT / "configs/perception/objects.yaml",
        parcel_name="parcel_orange",
        expected_trial_count=101,
        held_out_rule="random10_seed0",
        required_files=("data.csv", "summary.json", "apriltag_head_offline.csv",
                       "apriltag_head_offline_upright.csv", "apriltag.csv",
                       "images_index.csv", "images"),
        grasp_rule="fixed_2p7",
    ),
    "gray": DatasetSettings(
        name="gray",
        data_root=Path("/media/yjw/Extreme SSD/box_parcel_gray"),
        derived_root=Path("/home/yjw/data/boost/derived/prep_gray_v1"),
        sim_root=Path("/media/yjw/Extreme SSD/theia_sim_real_check/parcel_gray_adaptation"),
        objects_config=ROOT / "configs/perception/objects.yaml",
        parcel_name="parcel_gray",
        expected_trial_count=110,
        held_out_rule="stratified10_seed0",
        required_files=("data.csv", "summary.json", "images_index.csv", "images"),
        grasp_rule="trial_relative_mid",
    ),
}


def get_dataset_settings(name: str | None = None) -> DatasetSettings:
    selected = (name if name is not None else os.environ.get("BOOST_DATASET", "orange"))
    selected = selected.strip().lower() or "orange"
    try:
        settings = _DATASETS[selected]
        if selected == "gray" and GRAY_VARIANT == "combined":
            return replace(settings, data_root=_GRAY_COMBINED_DATA_ROOT,
                           derived_root=_GRAY_COMBINED_DERIVED_ROOT,
                           expected_trial_count=_GRAY_COMBINED_TRIAL_COUNT)
        return settings
    except KeyError as exc:
        raise ValueError(
            f"unsupported BOOST_DATASET={selected!r}; expected one of {', '.join(_DATASETS)}"
        ) from exc


SETTINGS = get_dataset_settings()
BOOST_DATASET = SETTINGS.name
DATA_ROOT = SETTINGS.data_root
DERIVED_ROOT = SETTINGS.derived_root
SIM_ROOT = SETTINGS.sim_root
OBJECTS_CONFIG = SETTINGS.objects_config
PARCEL_NAME = SETTINGS.parcel_name
BASE_EXPECTED_TRIAL_COUNT = SETTINGS.expected_trial_count
HELD_OUT_RULE = SETTINGS.held_out_rule
REQUIRED_FILES = SETTINGS.required_files
GRASP_RULE = SETTINGS.grasp_rule
TRIAL_GRADES_PATH = DERIVED_ROOT / "trial_grades.json"
GRAY_ELIGIBILITY_PATH = DERIVED_ROOT / "report/gray_trial_eligibility.json"
ANALYSIS_ROOT = (
    Path(os.environ.get(
        "BOOST_GRAY_ANALYSIS_ROOT",
        str(_GRAY_COMBINED_ANALYSIS_ROOT if GRAY_VARIANT == "combined"
            else "/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1"),
    ))
    if BOOST_DATASET == "gray" else DERIVED_ROOT / "analysis"
)


def _load_gray_eligibility() -> dict | None:
    if BOOST_DATASET != "gray" or not GRAY_ELIGIBILITY_PATH.is_file():
        return None
    with GRAY_ELIGIBILITY_PATH.open(encoding="utf-8") as stream:
        value = json.load(stream)
    eligible = value.get("eligible_trials")
    excluded = value.get("excluded_trials")
    if (not isinstance(eligible, list) or not isinstance(excluded, list)
            or len(eligible) != len(set(eligible)) or eligible != sorted(eligible)):
        raise ValueError(f"invalid gray trial eligibility manifest: {GRAY_ELIGIBILITY_PATH}")
    if int(value.get("base_trial_count", -1)) != BASE_EXPECTED_TRIAL_COUNT:
        raise ValueError("gray eligibility base_trial_count differs from dataset configuration")
    if int(value.get("eligible_trial_count", -1)) != len(eligible):
        raise ValueError("gray eligibility count differs from its eligible_trials list")
    return value


GRAY_ELIGIBILITY = _load_gray_eligibility()
GRAY_ELIGIBLE_TRIALS = (
    tuple(GRAY_ELIGIBILITY["eligible_trials"]) if GRAY_ELIGIBILITY is not None else None
)
GRAY_EXCLUDED_TRIALS = (
    tuple(sorted(str(item["trial"]) for item in GRAY_ELIGIBILITY["excluded_trials"]))
    if GRAY_ELIGIBILITY is not None else ()
)
EXPECTED_TRIAL_COUNT = (
    len(GRAY_ELIGIBLE_TRIALS) if GRAY_ELIGIBLE_TRIALS is not None else BASE_EXPECTED_TRIAL_COUNT
)


def gray_bundle_root() -> Path:
    return (_GRAY_COMBINED_BUNDLE_ROOT if GRAY_VARIANT == "combined"
            else Path("/media/yjw/Extreme SSD/boost_eval_in_gray_v3"))


def report_path(name: str | Path) -> Path:
    relative = Path(name)
    if relative.is_absolute():
        raise ValueError("report_path expects a relative report filename")
    report_root = ROOT / "docs/reports"
    if GRAY_VARIANT == "combined":
        report_root = report_root / "gray_combined"
    return report_root / relative


def shell_exports() -> str:
    values = {
        "BOOST_DATASET": BOOST_DATASET,
        "BOOST_GRAY_VARIANT": GRAY_VARIANT,
        "DATA_ROOT": str(DATA_ROOT),
        "DERIVED_ROOT": str(DERIVED_ROOT),
        "SIM_ROOT": str(SIM_ROOT),
        "OBJECTS_CONFIG": str(OBJECTS_CONFIG),
        "PARCEL_NAME": PARCEL_NAME,
        "EXPECTED_TRIAL_COUNT": str(EXPECTED_TRIAL_COUNT),
        "BASE_EXPECTED_TRIAL_COUNT": str(BASE_EXPECTED_TRIAL_COUNT),
        "ANALYSIS_ROOT": str(ANALYSIS_ROOT),
        "HELD_OUT_RULE": HELD_OUT_RULE,
        "REQUIRED_FILES": ",".join(REQUIRED_FILES),
        "GRASP_RULE": GRASP_RULE,
        "GRAY_ELIGIBILITY_PATH": str(GRAY_ELIGIBILITY_PATH),
    }
    return "\n".join(f"export {key}={shlex.quote(value)}" for key, value in values.items())


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--shell"]:
        print(shell_exports())
    else:
        print(
            "\n".join(
                f"{key}={value}"
                for key, value in (
                    ("BOOST_DATASET", BOOST_DATASET),
                    ("BOOST_GRAY_VARIANT", GRAY_VARIANT),
                    ("DATA_ROOT", DATA_ROOT),
                    ("DERIVED_ROOT", DERIVED_ROOT),
                    ("SIM_ROOT", SIM_ROOT),
                    ("OBJECTS_CONFIG", OBJECTS_CONFIG),
                    ("PARCEL_NAME", PARCEL_NAME),
                    ("EXPECTED_TRIAL_COUNT", EXPECTED_TRIAL_COUNT),
                    ("BASE_EXPECTED_TRIAL_COUNT", BASE_EXPECTED_TRIAL_COUNT),
                    ("ANALYSIS_ROOT", ANALYSIS_ROOT),
                    ("HELD_OUT_RULE", HELD_OUT_RULE),
                    ("REQUIRED_FILES", ",".join(REQUIRED_FILES)),
                    ("GRASP_RULE", GRASP_RULE),
                    ("GRAY_ELIGIBILITY_PATH", GRAY_ELIGIBILITY_PATH),
                )
            )
        )
