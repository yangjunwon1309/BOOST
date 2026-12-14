#!/usr/bin/env python3
"""Derive gray eligible trials from the already completed U0 head-JPEG inventory."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from io import StringIO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boost.perception.dataset_config import (
    ANALYSIS_ROOT, BOOST_DATASET, BASE_EXPECTED_TRIAL_COUNT, DATA_ROOT, DERIVED_ROOT, GC_OBJ_ONLY,
    GRAY_ELIGIBILITY_PATH, TRIAL_GRADES_PATH,
)


U0_PATH = DERIVED_ROOT / "report/U0_preflight.json"
FRAME_RATE_HZ = 30
MINIMUM_DURATION_SECONDS = 4
MINIMUM_TOTAL_FRAMES = FRAME_RATE_HZ * MINIMUM_DURATION_SECONDS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _data_frame_count(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        try:
            next(reader)
        except StopIteration as exc:
            raise RuntimeError(f"data.csv is empty: {path}") from exc
        return sum(1 for _ in reader)


def _copy_or_verify(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if _sha256(source) != _sha256(destination):
            raise RuntimeError(f"analysis copy differs from source: {destination}")
        return
    shutil.copy2(source, destination)


def _copy_or_update_filtered_grades(source: Path, destination: Path,
                                    grade_doc: dict, missing_trials: list[str]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        source_doc = json.loads(source.read_text(encoding="utf-8"))
        saved_doc = json.loads(destination.read_text(encoding="utf-8"))
        if saved_doc != source_doc:
            old_grades, new_grades = saved_doc.get("grades", {}), grade_doc["grades"]
            if (saved_doc.get("csv_sha256") != grade_doc.get("csv_sha256")
                    or set(old_grades) != set(new_grades) | set(missing_trials)
                    or any(old_grades.get(name) != new_grades.get(name) for name in new_grades)
                    or sorted(set(old_grades) - set(new_grades)) != missing_trials):
                raise RuntimeError(f"existing filtered-grade analysis copy differs: {destination}")
            shutil.copy2(source, destination)
        return
    shutil.copy2(source, destination)


def _write_or_verify(path: Path, content: str, *, allow_excluded_grade_update: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        saved = path.read_text(encoding="utf-8")
        if saved == content:
            return
        if allow_excluded_grade_update:
            old_rows = list(csv.DictReader(StringIO(saved)))
            new_rows = list(csv.DictReader(StringIO(content)))
            if (len(old_rows) == len(new_rows)
                    and all(old.keys() == new.keys() for old, new in zip(old_rows, new_rows))
                    and all(
                        all(old[key] == new[key] for key in old if key != "grade")
                        and (old["grade"] == new["grade"]
                             or (new["status"] == "excluded" and new["grade"] == ""))
                        for old, new in zip(old_rows, new_rows)
                    )):
                path.write_text(content, encoding="utf-8")
                return
        raise RuntimeError(f"existing analysis table differs: {path}")
    path.write_text(content, encoding="utf-8")


def _filter_grade_manifest(eligible: list[str], missing_trials: list[str]) -> dict:
    csv_path = DATA_ROOT / "trial_quality_metadata.csv"
    csv_sha256 = _sha256(csv_path)
    if GC_OBJ_ONLY:
        labels = {"best": "Best", "okay": "Okay", "worse": "Worse"}
        source_grades = {}
        present = set(eligible) | set(missing_trials)
        csv_only = set()
        with csv_path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not {"trial_folder", "quality_label"}.issubset(reader.fieldnames):
                raise RuntimeError("combined trial_quality_metadata.csv lacks trial_folder/quality_label")
            for row in reader:
                trial = str(row.get("trial_folder", "")).strip()
                normalized = "".join(str(row.get("quality_label", "")).split()).casefold()
                grade = labels.get(normalized)
                if not trial:
                    raise RuntimeError("combined trial_quality_metadata.csv contains an empty trial_folder")
                if trial not in present:
                    csv_only.add(trial)
                    continue
                if trial in source_grades:
                    raise RuntimeError(f"combined trial grade appears more than once: {trial}")
                if grade is None:
                    raise RuntimeError(f"combined trial has an unknown quality_label: {trial}")
                source_grades[trial] = grade
        absent = sorted(present - set(source_grades))
        if absent:
            raise RuntimeError(f"combined trial metadata is missing folder grades: {absent}")
        csv_only = sorted(csv_only)
        result = {
            "csv_sha256": csv_sha256,
            "grades": {trial: source_grades[trial] for trial in eligible},
            "ignored_missing_trials": sorted(missing_trials),
            "source_grade_trial_count": len(source_grades) + len(csv_only),
            "csv_only_trials": csv_only,
        }
        if TRIAL_GRADES_PATH.is_file():
            saved = json.loads(TRIAL_GRADES_PATH.read_text(encoding="utf-8"))
            if saved != result:
                raise RuntimeError(f"existing combined grade manifest differs: {TRIAL_GRADES_PATH}")
            return saved
        temporary = TRIAL_GRADES_PATH.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                             encoding="utf-8")
        os.replace(temporary, TRIAL_GRADES_PATH)
        return result
    grade_doc = json.loads(TRIAL_GRADES_PATH.read_text(encoding="utf-8"))
    if grade_doc.get("csv_sha256") != csv_sha256:
        raise RuntimeError("trial_grades.json CSV hash differs from trial_quality_metadata.csv")
    grades = grade_doc.get("grades")
    if not isinstance(grades, dict):
        raise RuntimeError("trial_grades.json has no grades mapping")
    expected = set(eligible)
    if set(grades) == expected and grade_doc.get("ignored_missing_trials") == missing_trials:
        return grade_doc
    if set(grades) != expected | set(missing_trials) or "ignored_missing_trials" in grade_doc:
        raise RuntimeError("trial grade keys do not match the 104 present plus six missing folders")
    updated = {
        "csv_sha256": csv_sha256,
        "grades": {trial: grades[trial] for trial in eligible},
        "ignored_missing_trials": missing_trials,
        "source_grade_trial_count": len(grades),
    }
    temporary = TRIAL_GRADES_PATH.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(updated, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, TRIAL_GRADES_PATH)
    return updated


def main() -> int:
    if BOOST_DATASET != "gray":
        raise RuntimeError("gray trial eligibility requires BOOST_DATASET=gray")
    if not U0_PATH.is_file():
        raise RuntimeError(f"completed U0 inventory is missing: {U0_PATH}")
    u0 = json.loads(U0_PATH.read_text(encoding="utf-8"))
    if int(u0.get("trial_count", -1)) != BASE_EXPECTED_TRIAL_COUNT:
        raise RuntimeError("saved U0 trial count differs from the original gray campaign")
    if any(int(u0.get(key, -1)) != 0 for key in (
        "dimension_mismatch_count", "read_error_count", "index_mismatch_count",
        "unindexed_head_file_count",
    )):
        raise RuntimeError("saved U0 contains a failed JPEG or index check")

    eligible: list[str] = []
    frame_counts: dict[str, int] = {}
    data_csv_hashes: dict[str, str] = {}
    excluded: list[dict] = []
    for item in sorted(u0["trials"], key=lambda record: record["trial"]):
        trial = str(item["trial"])
        trial_path = DATA_ROOT / trial
        directory_exists = trial_path.is_dir()
        data_csv = trial_path / "data.csv"
        frame_count = _data_frame_count(data_csv) if data_csv.is_file() else None
        reasons = []
        if not directory_exists:
            reasons.append("trial_directory_missing")
        elif frame_count is None:
            reasons.append("data_csv_missing")
        elif frame_count < MINIMUM_TOTAL_FRAMES:
            reasons.append("total_frame_count_under_four_seconds")
        if reasons:
            excluded.append({
                "trial": trial,
                "data_frame_count": frame_count,
                "duration_at_30_fps_seconds": (
                    frame_count / FRAME_RATE_HZ if frame_count is not None else None
                ),
                "u0_head_jpeg_count": int(item["head_jpeg_count"]),
                "trial_directory_exists": directory_exists,
                "data_csv_sha256": _sha256(data_csv) if data_csv.is_file() else None,
                "reasons": reasons,
            })
        else:
            eligible.append(trial)
            frame_counts[trial] = int(frame_count)
            data_csv_hashes[trial] = _sha256(data_csv)

    if len(eligible) + len(excluded) != BASE_EXPECTED_TRIAL_COUNT:
        raise RuntimeError("eligible and excluded trial lists do not account for the saved U0 inventory")
    if not eligible:
        raise RuntimeError("gray eligibility rule excluded every trial")
    current_trial_dirs = sorted(path.name for path in DATA_ROOT.glob("path_wrist_experiment_*") if path.is_dir())
    expected_present_dirs = sorted(item["trial"] for item in u0["trials"]
                                   if (DATA_ROOT / item["trial"]).is_dir())
    if (current_trial_dirs != expected_present_dirs if GC_OBJ_ONLY else current_trial_dirs != eligible):
        raise RuntimeError("current gray trial directories differ from the eligible U0 inventory")
    result = {
        "record_revision": 2,
        "dataset": "gray", "source": "previously passed U0 inventory plus data.csv row counts; U0 was not rerun",
        "source_u0_sha256": _sha256(U0_PATH),
        "base_trial_count": BASE_EXPECTED_TRIAL_COUNT,
        "frame_rate_hz": FRAME_RATE_HZ,
        "minimum_duration_seconds": MINIMUM_DURATION_SECONDS,
        "minimum_total_frame_count_inclusive": MINIMUM_TOTAL_FRAMES,
        "frame_count_method": "data.csv data rows, excluding the header",
        "eligible_trials": eligible, "eligible_trial_count": len(eligible),
        "eligible_trial_frame_counts": frame_counts,
        "eligible_trial_data_csv_sha256": data_csv_hashes,
        "under_threshold_trials": sorted(
            item["trial"] for item in excluded
            if "total_frame_count_under_four_seconds" in item["reasons"]
        ),
        "missing_trial_directories": sorted(
            item["trial"] for item in excluded
            if "trial_directory_missing" in item["reasons"]
        ),
        "excluded_trials": excluded, "excluded_trial_count": len(excluded),
        "trial_directories_present": sum((DATA_ROOT / item["trial"]).is_dir() for item in u0["trials"]),
    }
    if GC_OBJ_ONLY:
        result["variant"] = "combined"
    if GRAY_ELIGIBILITY_PATH.is_file():
        saved = json.loads(GRAY_ELIGIBILITY_PATH.read_text(encoding="utf-8"))
        if saved != result:
            if not set(saved).issubset(result) or any(saved[key] != result[key] for key in saved):
                raise RuntimeError(f"existing gray eligibility record differs: {GRAY_ELIGIBILITY_PATH}")
            GRAY_ELIGIBILITY_PATH.write_text(
                json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            result["audit_record_updated"] = True
        else:
            result["skipped"] = True
    else:
        GRAY_ELIGIBILITY_PATH.parent.mkdir(parents=True, exist_ok=True)
        GRAY_ELIGIBILITY_PATH.write_text(
            json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    _copy_or_verify(U0_PATH, ANALYSIS_ROOT / "U0_preflight.json")
    _copy_or_verify(GRAY_ELIGIBILITY_PATH, ANALYSIS_ROOT / "trial_eligibility.json")
    failure_record = DERIVED_ROOT / "report/apriltag_failure_files.json"
    if failure_record.is_file():
        _copy_or_verify(failure_record, ANALYSIS_ROOT / "report/apriltag_failure_files.json")
    grades_doc = _filter_grade_manifest(eligible, sorted(item["trial"] for item in excluded))
    _copy_or_update_filtered_grades(
        TRIAL_GRADES_PATH, ANALYSIS_ROOT / "trial_grades.json", grades_doc,
        sorted(item["trial"] for item in excluded),
    )
    grades = grades_doc["grades"]
    u0_by_trial = {item["trial"]: item for item in u0["trials"]}
    excluded_by_trial = {item["trial"]: item for item in excluded}
    table = StringIO(newline="")
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(("trial", "grade", "data_frame_count", "u0_head_jpeg_count", "status", "reason"))
    for trial in sorted(u0_by_trial):
        excluded_item = excluded_by_trial.get(trial)
        writer.writerow((
            trial, grades.get(trial, ""),
            excluded_item["data_frame_count"] if excluded_item else frame_counts[trial],
            int(u0_by_trial[trial]["head_jpeg_count"]),
            "excluded" if excluded_item else "eligible",
            ";".join(excluded_item["reasons"]) if excluded_item else "",
        ))
    _write_or_verify(
        ANALYSIS_ROOT / "trial_eligibility.csv", table.getvalue(),
        allow_excluded_grade_update=True,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
