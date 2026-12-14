#!/usr/bin/env python3
"""Create the tag-free gray inputs manifest and gripper-only grasp segments."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boost.perception.dataset_config import (
    ANALYSIS_ROOT, BOOST_DATASET, DATA_ROOT, DERIVED_ROOT, EXPECTED_TRIAL_COUNT, GC_OBJ_ONLY,
    GRASP_RULE, SIM_ROOT,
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


def _segment_records(table, threshold_rule: str = "fixed_2p7") -> dict:
    per_arm = segment_grasps(table, threshold_rule=threshold_rule)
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
        "arm_thresholds": {
            arm: {key: per_arm[arm][key] for key in ("rule", "o", "m", "s", "theta", "status")}
            for arm in ("left", "right")
        },
    }


def _save_command_histogram(values: np.ndarray, path: Path) -> None:
    canvas = np.full((720, 1280, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "Gray grasp commands: dex1 left/right", (55, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    x0, y0, width, height = 90, 610, 1110, 500
    hist, edges = np.histogram(values, bins=60, range=(0.0, 6.0))
    peak = max(1, int(hist.max()))
    cv2.line(canvas, (x0, y0), (x0 + width, y0), (40, 40, 40), 2)
    cv2.line(canvas, (x0, y0), (x0, y0 - height), (40, 40, 40), 2)
    for index, count in enumerate(hist):
        left = x0 + int(index * width / len(hist))
        right = x0 + int((index + 1) * width / len(hist)) - 1
        top = y0 - int(float(count) / peak * height)
        cv2.rectangle(canvas, (left, top), (max(left, right), y0 - 1), (155, 94, 48), -1)
    for tick in range(7):
        x = x0 + int(tick * width / 6)
        cv2.line(canvas, (x, y0), (x, y0 + 8), (40, 40, 40), 1)
        cv2.putText(canvas, str(tick), (x - 5, y0 + 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(canvas, "command q (rad)", (x0 + 470, y0 + 75), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (30, 30, 30), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError(f"failed to save grasp command histogram: {path}")


def _save_theta_plot(trials: list[str], diagnostics: dict[str, dict], path: Path) -> None:
    canvas = np.full((760, 1600, 3), 255, dtype=np.uint8)
    x0, y0, width, height = 105, 650, 1430, 535
    cv2.putText(canvas, "Trial-relative midpoint theta by trial", (70, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.line(canvas, (x0, y0), (x0 + width, y0), (40, 40, 40), 2)
    cv2.line(canvas, (x0, y0), (x0, y0 - height), (40, 40, 40), 2)
    for tick in range(7):
        y = y0 - int(tick * height / 6)
        cv2.line(canvas, (x0 - 7, y), (x0 + width, y), (225, 225, 225), 1)
        cv2.putText(canvas, str(tick), (62, y + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (40, 40, 40), 1, cv2.LINE_AA)
    reference_y = y0 - int(2.7 * height / 6)
    cv2.line(canvas, (x0, reference_y), (x0 + width, reference_y), (120, 120, 120), 1)
    n = max(1, len(trials) - 1)
    for index, trial in enumerate(trials):
        x = x0 + int(index * width / n)
        item = diagnostics[trial]
        for arm, color in (("left", (190, 110, 35)), ("right", (45, 80, 190))):
            theta = item[arm]["theta"]
            if theta is not None:
                y = y0 - int(np.clip(float(theta), 0, 6) * height / 6)
                cv2.circle(canvas, (x, y), 3, color, -1, cv2.LINE_AA)
    for index in range(0, len(trials), 10):
        x = x0 + int(index * width / n)
        cv2.putText(canvas, trials[index].rsplit("_", 1)[-1], (x - 12, y0 + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(canvas, "blue: right  |  orange: left  |  gray: fixed 2.7", (x0 + 430, y0 + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError(f"failed to save grasp theta plot: {path}")


def run_grasp_rule_diagnostic() -> dict:
    if BOOST_DATASET != "gray" or GRASP_RULE != "trial_relative_mid":
        raise RuntimeError("trial-relative grasp diagnostic requires gray / trial_relative_mid")
    started = time.perf_counter()
    check_data_root()
    manifest, manifest_sha = _manifest()
    if GC_OBJ_ONLY:
        old_outputs = {}
    else:
        old_summary = read_json(GRASP_SUMMARY)
        old_outputs = old_summary.get("output_sha256", {})
        if set(old_outputs) != set(manifest["trials"]):
            raise RuntimeError("previous fixed-2.7 grasp summary does not cover all manifest trials")
    try:
        pairs = json.loads((SIM_ROOT / "pairs.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read gray paired-frame labels: {exc}") from exc
    if not isinstance(pairs, list) or len(pairs) != 73:
        raise RuntimeError(f"gray pairs.json must contain 73 pair records, got {len(pairs) if isinstance(pairs, list) else 'non-list'}")

    ordered_trials = sorted(manifest["trials"])
    trial_diagnostics: dict[str, dict] = {}
    command_values = []
    thor_match_by_arm = {arm: {"matches": 0, "rows": 0} for arm in ("left", "right")}
    right_count_distribution = Counter()
    new_total, old_total = 0, 0
    old_distribution = Counter()
    new_distribution = Counter()
    old_right_distribution = Counter()
    new_right_distribution = Counter()
    for trial in ordered_trials:
        data_path = DATA_ROOT / trial / "data.csv"
        segment_path = OUTPUT_ROOT / trial / "grasp_segments.json"
        table = pd.read_csv(data_path)
        relative = segment_grasps(table, threshold_rule=GRASP_RULE)
        fixed_events = _segment_records(table, "fixed_2p7")["grasp_segments"]
        if GC_OBJ_ONLY:
            old_events = fixed_events
        else:
            expected_hash = old_outputs[trial]
            if not segment_path.is_file() or hash_file(segment_path) != expected_hash:
                raise RuntimeError(f"previous fixed-2.7 grasp output hash differs for {trial}")
            old_record = read_json(segment_path)
            old_events = old_record.get("grasp_segments", [])
            if _triplets(old_events) != _triplets(fixed_events):
                raise RuntimeError(f"previous fixed-2.7 segments do not reproduce for {trial}")
        old_count = len(old_events)
        new_events = [event for arm in ("left", "right") for event in relative[arm]["events"]]
        new_count = len(new_events)
        old_right_count = sum(item.get("arm") == "right" for item in old_events)
        new_right_count = len(relative["right"]["events"])
        old_total += old_count
        new_total += new_count
        old_distribution[str(old_count)] += 1
        new_distribution[str(new_count)] += 1
        old_right_distribution[str(old_right_count)] += 1
        new_right_distribution[str(new_right_count)] += 1
        right_count_distribution["0" if new_right_count == 0 else "1" if new_right_count == 1 else "2+"] += 1
        per_arm = {}
        for arm in ("left", "right"):
            cmd = table[f"dex1_{arm}_cmd_q"].to_numpy(dtype=np.float64)
            command_values.append(cmd)
            thor_close = cmd < 4.7
            relative_phase = relative[arm]["phase"].astype(bool)
            thor_match_by_arm[arm]["matches"] += int(np.count_nonzero(thor_close == relative_phase))
            thor_match_by_arm[arm]["rows"] += len(cmd)
            events = relative[arm]["events"]
            per_arm[arm] = {
                "rule": relative[arm]["rule"], "o": relative[arm]["o"],
                "m": relative[arm]["m"], "s": relative[arm]["s"],
                "theta": relative[arm]["theta"], "status": relative[arm]["status"],
                "segment_count": len(events),
                "first_t_c_row": int(events[0]["t_c_row"]) if events else None,
                "last_t_r_row": int(events[-1]["t_r_row"]) if events else None,
            }
        trial_diagnostics[trial] = {
            "fixed_2p7_segment_count": old_count,
            "fixed_2p7_right_segment_count": old_right_count,
            "trial_relative_segment_count": new_count,
            "trial_relative_right_segment_count": new_right_count,
            "arms": per_arm,
        }

    pair_matches = {"fixed_2p7": 0, "trial_relative_mid": 0}
    pair_mismatches = {"fixed_2p7": [], "trial_relative_mid": []}
    tables_by_trial = {trial: pd.read_csv(DATA_ROOT / trial / "data.csv") for trial in ordered_trials}
    for pair in pairs:
        trial = str(pair["trial"])
        row = int(pair["row"])
        if trial not in tables_by_trial:
            raise RuntimeError(f"gray pair references a trial outside the manifest: {trial}")
        table = tables_by_trial[trial]
        if row < 0 or row >= len(table):
            raise RuntimeError(f"gray pair row is outside {trial}/data.csv: {row}")
        expected_gripped = str(pair["phase"]) == "gripped"
        fixed_phase = segment_grasps(table, threshold_rule="fixed_2p7")["right"]["phase"][row].astype(bool)
        relative_phase = segment_grasps(table, threshold_rule=GRASP_RULE)["right"]["phase"][row].astype(bool)
        for name, observed in (("fixed_2p7", fixed_phase), ("trial_relative_mid", relative_phase)):
            if bool(observed) == expected_gripped:
                pair_matches[name] += 1
            else:
                pair_mismatches[name].append(int(pair["id"]))

    overall_thor_matches = sum(item["matches"] for item in thor_match_by_arm.values())
    overall_thor_rows = sum(item["rows"] for item in thor_match_by_arm.values())
    diagnostic_dir = ANALYSIS_ROOT / "grasp_rule"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    command_histogram = diagnostic_dir / "command_histogram.png"
    theta_plot = diagnostic_dir / "theta_by_trial.png"
    _save_command_histogram(np.concatenate(command_values), command_histogram)
    _save_theta_plot(ordered_trials, {
        trial: trial_diagnostics[trial]["arms"] for trial in ordered_trials
    }, theta_plot)
    exactly_one_right = int(right_count_distribution["1"])
    summary = {
        "stage": "grasp_rule_diagnostic", "rule": GRASP_RULE,
        "median_filter": "5 rows with shortened edge windows",
        "separation_minimum_rad": 1.0,
        "trial_count": len(ordered_trials), "manifest_sha256": manifest_sha,
        "previous_fixed_2p7": {
            "total_segment_count": old_total,
            "per_trial_segment_count_distribution": dict(sorted(old_distribution.items(), key=lambda kv: int(kv[0]))),
            "right_hand_segment_count_distribution": dict(sorted(old_right_distribution.items(), key=lambda kv: int(kv[0]))),
            "pairs_phase_matches": pair_matches["fixed_2p7"], "pairs_phase_total": len(pairs),
        },
        "trial_relative_mid": {
            "total_segment_count": new_total,
            "per_trial_segment_count_distribution": dict(sorted(new_distribution.items(), key=lambda kv: int(kv[0]))),
            "right_hand_segment_count_distribution": dict(sorted(new_right_distribution.items(), key=lambda kv: int(kv[0]))),
            "right_hand_trial_count_exactly_one_segment": exactly_one_right,
            "pairs_phase_matches": pair_matches["trial_relative_mid"], "pairs_phase_total": len(pairs),
            "pairs_phase_mismatched_ids": pair_mismatches["trial_relative_mid"],
        },
        "thor_c_lt_4p7_rowwise_close_match": {
            "arms": {
                arm: {"matches": value["matches"], "rows": value["rows"],
                      "fraction": value["matches"] / value["rows"] if value["rows"] else None}
                for arm, value in thor_match_by_arm.items()
            },
            "overall": {"matches": overall_thor_matches, "rows": overall_thor_rows,
                        "fraction": overall_thor_matches / overall_thor_rows if overall_thor_rows else None},
        },
        "per_trial": trial_diagnostics,
        "figures": {"command_histogram": str(command_histogram), "theta_by_trial": str(theta_plot)},
        "gate": {"minimum_exactly_one_right_segment_trials": 52,
                 "observed_exactly_one_right_segment_trials": exactly_one_right,
                 "passed": exactly_one_right >= 52},
        "seconds": time.perf_counter() - started,
    }
    if GC_OBJ_ONLY:
        summary["previous_fixed_2p7_source"] = "recomputed from combined data.csv; orange_validate was not run"
    summary_path = diagnostic_dir / "summary.json"
    if summary_path.exists():
        raise RuntimeError(f"grasp-rule diagnostic output already exists: {summary_path}")
    write_json_once(summary_path, summary)
    csv_path = diagnostic_dir / "per_trial.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["trial", "left_o", "left_m", "left_s", "left_theta", "left_segments",
                         "right_o", "right_m", "right_s", "right_theta", "right_segments",
                         "first_right_t_c_row", "last_right_t_r_row"])
        for trial in ordered_trials:
            arms = trial_diagnostics[trial]["arms"]
            writer.writerow([trial, arms["left"]["o"], arms["left"]["m"], arms["left"]["s"],
                             arms["left"]["theta"], arms["left"]["segment_count"],
                             arms["right"]["o"], arms["right"]["m"], arms["right"]["s"],
                             arms["right"]["theta"], arms["right"]["segment_count"],
                             arms["right"]["first_t_c_row"], arms["right"]["last_t_r_row"]])
    if not summary["gate"]["passed"]:
        raise RuntimeError(
            "trial-relative grasp gate failed: fewer than 52 trials have exactly one right-hand segment; "
            f"see {summary_path}"
        )
    return summary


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
    diagnostic_path = ANALYSIS_ROOT / "grasp_rule" / "summary.json"
    diagnostic = read_json(diagnostic_path)
    if (diagnostic.get("rule") != GRASP_RULE or not diagnostic.get("gate", {}).get("passed")
            or int(diagnostic.get("trial_count", -1)) != EXPECTED_TRIAL_COUNT):
        raise RuntimeError("trial-relative grasp diagnostic/gate is missing or failed")
    if not GC_OBJ_ONLY and not ORANGE_CHECK_SUMMARY.is_file():
        raise RuntimeError("required read-only five-trial orange segment comparison is missing")
    orange_result = read_json(ORANGE_CHECK_SUMMARY) if not GC_OBJ_ONLY else None
    if (not GC_OBJ_ONLY and (not orange_result.get("all_triplets_match")
                             or orange_result.get("comparison_count") != 5)):
        raise RuntimeError("orange grasp-segment comparison did not pass")

    input_hashes = {}
    output_hashes = {}
    segment_count = 0
    for trial in sorted(manifest["trials"]):
        check_data_root()
        csv_path = DATA_ROOT / trial / "data.csv"
        input_hashes[trial] = hash_file(csv_path)
        table = pd.read_csv(csv_path)
        result = {"trial": trial, **_segment_records(table, threshold_rule=GRASP_RULE)}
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
        "algorithm": f"segment_grasps(data.csv), gripper command stable-close windows, rule={GRASP_RULE}",
        "diagnostic_summary_sha256": hash_file(diagnostic_path),
        "object_association": False,
        "orange_validation_summary_sha256": (None if GC_OBJ_ONLY else hash_file(ORANGE_CHECK_SUMMARY)),
        "manifest_sha256": manifest_sha, "input_data_csv_sha256": input_hashes,
        "output_sha256": output_hashes, "seconds": time.perf_counter() - started,
    }
    if GC_OBJ_ONLY:
        summary["orange_validation_skipped"] = True
    if GRASP_SUMMARY.is_file():
        saved = read_json(GRASP_SUMMARY)
        for key in ("stage", "trial_count", "segment_count", "algorithm", "object_association",
                    "diagnostic_summary_sha256", "orange_validation_summary_sha256", "manifest_sha256",
                    "input_data_csv_sha256", "output_sha256"):
            if saved.get(key) != summary[key]:
                raise RuntimeError(f"existing gray grasp summary differs at {key}")
        return {**saved, "skipped": True}
    write_json_once(GRASP_SUMMARY, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("manifest", "orange_validate", "grasp_rule_diag", "grasp_segments"))
    args = parser.parse_args()
    function = {
        "manifest": run_manifest,
        "orange_validate": run_orange_validation,
        "grasp_rule_diag": run_grasp_rule_diagnostic,
        "grasp_segments": run_gray_grasp_segments,
    }[args.stage]
    print(json.dumps(function(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
