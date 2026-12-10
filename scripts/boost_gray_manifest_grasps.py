#!/usr/bin/env python3
"""Create the tag-free gray inputs manifest and gripper-only grasp segments."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boost.perception.dataset_config import (
    ANALYSIS_ROOT, BOOST_DATASET, DATA_ROOT, DERIVED_ROOT, EXPECTED_TRIAL_COUNT,
)
from boost.perception.object_pose_graph.common import (
    OUTPUT_ROOT, REQUIRED_FILES, check_data_root, hash_file, load_or_create_manifest,
    read_json, write_json_once,
)
from boost.perception.object_pose_graph.grasp import segment_grasps


ORANGE_DATA_ROOT = Path("/media/yjw/Extreme SSD/box_parcel_orange")
ORANGE_DERIVED_ROOT = Path("/home/yjw/data/boost/derived/prep_v1")
MANIFEST_SUMMARY = ANALYSIS_ROOT / "report/gray_manifest_summary.json"
GRASP_SUMMARY = ANALYSIS_ROOT / "report/gray_grasp_segments_summary.json"
ORANGE_CHECK_SUMMARY = ANALYSIS_ROOT / "report/orange_grasp_segments_validation.json"


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _manifest() -> tuple[dict, str]:
    manifest = load_or_create_manifest()
    if manifest.get("data_root") != str(DATA_ROOT):
        raise RuntimeError("gray inputs manifest data_root differs from dataset_config")
    if int(manifest.get("expected_trial_count", -1)) != EXPECTED_TRIAL_COUNT:
        raise RuntimeError("gray inputs manifest expected_trial_count differs from dataset_config")
    if int(manifest.get("trial_count", -1)) != EXPECTED_TRIAL_COUNT:
        raise RuntimeError("gray inputs manifest trial_count differs from expected count")
    if manifest.get("incomplete_trials"):
        raise RuntimeError(f"gray inputs manifest has incomplete trials: {manifest['incomplete_trials']}")
    if len(manifest.get("trials", {})) != EXPECTED_TRIAL_COUNT:
        raise RuntimeError("gray inputs manifest trial map is incomplete")
    return manifest, hash_file(OUTPUT_ROOT / "inputs_manifest.json")


def run_manifest() -> dict:
    if BOOST_DATASET != "gray":
        raise RuntimeError("manifest stage is only valid with BOOST_DATASET=gray")
    started = time.perf_counter()
    check_data_root()
    manifest, manifest_sha = _manifest()
    missing_keys = sorted({item for entry in manifest["trials"].values() for item in entry["missing"]})
    if missing_keys:
        raise RuntimeError(f"gray manifest requires only {REQUIRED_FILES}; incomplete files: {missing_keys}")
    result = {
        "stage": "manifest", "trial_count": len(manifest["trials"]),
        "required_files": list(REQUIRED_FILES), "incomplete_trial_count": 0,
        "manifest_sha256": manifest_sha,
        "configuration_files_sha256": manifest["configuration_files_sha256"],
        "tag_processing": "omitted; no tag files or tag configuration are read",
        "p0_done_markers_created": False,
        "seconds": time.perf_counter() - started,
    }
    if MANIFEST_SUMMARY.is_file():
        saved = read_json(MANIFEST_SUMMARY)
        for key in ("stage", "trial_count", "required_files", "incomplete_trial_count", "manifest_sha256",
                    "configuration_files_sha256", "tag_processing", "p0_done_markers_created"):
            if saved.get(key) != result[key]:
                raise RuntimeError(f"existing gray manifest summary differs at {key}")
        return {**saved, "skipped": True}
    write_json_once(MANIFEST_SUMMARY, result)
    return result


def _segment_records(table) -> dict:
    per_arm = segment_grasps(table)
    events = []
    for arm in ("left", "right"):
        for event in per_arm[arm]["events"]:
            events.append(dict(event, arm=arm))
    events.sort(key=lambda item: (int(item["t_c_ns"]), item["arm"], int(item["t_r_ns"])))
    return {
        "grasp_segments": events,
        "contact_agreement_fraction": {
            arm: per_arm[arm]["contact_agreement_fraction"] for arm in ("left", "right")
        },
    }


def _triplets(records: list[dict]) -> list[tuple[str, int, int]]:
    return sorted((str(item["arm"]), int(item["t_c_ns"]), int(item["t_r_ns"])) for item in records)


def run_orange_validation() -> dict:
    if BOOST_DATASET != "gray":
        raise RuntimeError("orange read-only comparison must be invoked from the gray campaign")
    outputs = sorted(ORANGE_DERIVED_ROOT.glob("path_wrist_experiment_*/grasp_segments.json"))
    if len(outputs) < 5:
        raise RuntimeError(f"expected at least five completed orange grasp outputs, found {len(outputs)}")
    indexes = [round(i * (len(outputs) - 1) / 4) for i in range(5)]
    selected = [outputs[index] for index in indexes]
    comparisons = []
    for path in selected:
        trial = path.parent.name
        csv_path = ORANGE_DATA_ROOT / trial / "data.csv"
        if not csv_path.is_file():
            raise RuntimeError(f"orange comparison data is missing: {csv_path}")
        table = pd.read_csv(csv_path)
        computed = _segment_records(table)["grasp_segments"]
        existing = read_json(path).get("grasp_segments", [])
        computed_triplets = _triplets(computed)
        existing_triplets = _triplets(existing)
        if computed_triplets != existing_triplets:
            raise RuntimeError(
                f"orange segment_grasps mismatch for {trial}: computed={computed_triplets}, existing={existing_triplets}"
            )
        comparisons.append({
            "trial": trial, "existing_path": str(path),
            "data_csv_sha256": hash_file(csv_path),
            "computed_segment_count": len(computed_triplets),
            "existing_segment_count": len(existing_triplets),
            "triplets_match": True,
        })
    result = {
        "stage": "orange_grasp_segments_validation", "orange_outputs_read_only": True,
        "selected_trials": [item["trial"] for item in comparisons],
        "comparison_count": len(comparisons), "all_triplets_match": True,
        "compared_fields": ["arm", "t_c_ns", "t_r_ns"], "comparisons": comparisons,
    }
    if ORANGE_CHECK_SUMMARY.is_file():
        saved = read_json(ORANGE_CHECK_SUMMARY)
        if _json_text(saved) != _json_text(result):
            raise RuntimeError("existing orange segment validation summary differs")
        return {**saved, "skipped": True}
    write_json_once(ORANGE_CHECK_SUMMARY, result)
    return result


def run_gray_grasp_segments() -> dict:
    if BOOST_DATASET != "gray":
        raise RuntimeError("grasp-segment stage is only valid with BOOST_DATASET=gray")
    started = time.perf_counter()
    check_data_root()
    manifest, manifest_sha = _manifest()
    if not ORANGE_CHECK_SUMMARY.is_file():
        raise RuntimeError("required read-only five-trial orange segment comparison is missing")
    orange_result = read_json(ORANGE_CHECK_SUMMARY)
    if not orange_result.get("all_triplets_match") or orange_result.get("comparison_count") != 5:
        raise RuntimeError("orange grasp-segment comparison did not pass")

    input_hashes = {}
    output_hashes = {}
    segment_count = 0
    for trial in sorted(manifest["trials"]):
        check_data_root()
        csv_path = DATA_ROOT / trial / "data.csv"
        input_hashes[trial] = hash_file(csv_path)
        table = pd.read_csv(csv_path)
        result = {"trial": trial, **_segment_records(table)}
        output_path = OUTPUT_ROOT / trial / "grasp_segments.json"
        if output_path.is_file():
            saved = read_json(output_path)
            if _json_text(saved) != _json_text(result):
                raise RuntimeError(f"existing gray grasp-segment output differs: {output_path}")
        else:
            write_json_once(output_path, result)
        output_hashes[trial] = hash_file(output_path)
        segment_count += len(result["grasp_segments"])

    summary = {
        "stage": "grasp_segments", "trial_count": len(input_hashes),
        "segment_count": segment_count,
        "algorithm": "segment_grasps(data.csv), gripper command stable-close windows only",
        "object_association": False, "orange_validation_summary_sha256": hash_file(ORANGE_CHECK_SUMMARY),
        "manifest_sha256": manifest_sha, "input_data_csv_sha256": input_hashes,
        "output_sha256": output_hashes, "seconds": time.perf_counter() - started,
    }
    if GRASP_SUMMARY.is_file():
        saved = read_json(GRASP_SUMMARY)
        for key in ("stage", "trial_count", "segment_count", "algorithm", "object_association",
                    "orange_validation_summary_sha256", "manifest_sha256", "input_data_csv_sha256", "output_sha256"):
            if saved.get(key) != summary[key]:
                raise RuntimeError(f"existing gray grasp summary differs at {key}")
        return {**saved, "skipped": True}
    write_json_once(GRASP_SUMMARY, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("manifest", "orange_validate", "grasp_segments"))
    args = parser.parse_args()
    function = {
        "manifest": run_manifest,
        "orange_validate": run_orange_validation,
        "grasp_segments": run_gray_grasp_segments,
    }[args.stage]
    print(json.dumps(function(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
