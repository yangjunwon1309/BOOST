#!/usr/bin/env python3
"""Derive gray eligible trials from the already completed U0 head-JPEG inventory."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boost.perception.dataset_config import (
    BOOST_DATASET, BASE_EXPECTED_TRIAL_COUNT, DATA_ROOT, DERIVED_ROOT, GRAY_ELIGIBILITY_PATH,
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
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
