#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boost.perception.dataset_config import DATA_ROOT, DERIVED_ROOT, EXPECTED_TRIAL_COUNT


def main() -> int:
    trials = sorted(DATA_ROOT.glob("path_wrist_experiment_*"), key=lambda path: int(path.name.rsplit("_", 1)[1]))
    if len(trials) != EXPECTED_TRIAL_COUNT:
        raise RuntimeError(f"expected {EXPECTED_TRIAL_COUNT} trial directories, found {len(trials)}")
    all_records = []
    dimension_counts: Counter[str] = Counter()
    total_head = 0
    total_bytes = 0
    mismatches = 0
    read_errors = 0
    unindexed_total = 0
    index_mismatch_total = 0
    cv2.setNumThreads(1)
    for trial in trials:
        with (trial / "images_index.csv").open(newline="", encoding="utf-8") as stream:
            indexed = [trial / row["file"] for row in csv.DictReader(stream)
                       if row.get("camera") == "head"]
        actual = sorted(path for path in (trial / "images/head").rglob("*")
                        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg"))
        indexed_set = set(indexed)
        actual_set = set(actual)
        index_mismatches = sorted(str(path.relative_to(trial)) for path in indexed_set ^ actual_set)
        index_mismatch_total += len(index_mismatches)
        unindexed = sorted(str(path.relative_to(trial)) for path in actual_set - indexed_set)
        trial_dims: Counter[str] = Counter()
        bad_dimensions = []
        errors = []
        trial_bytes = 0
        for path in actual:
            try:
                trial_bytes += path.stat().st_size
                image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise OSError("OpenCV could not decode JPEG")
                height, width = image.shape[:2]
                label = f"{width}x{height}"
                trial_dims[label] += 1
                dimension_counts[label] += 1
                if (width, height) != (1280, 480):
                    bad_dimensions.append(str(path.relative_to(trial)))
            except (OSError, cv2.error) as error:
                errors.append({"file": str(path.relative_to(trial)), "error": str(error)})
        record = {
            "trial": trial.name, "head_jpeg_count": len(actual),
            "indexed_head_count": len(indexed), "total_bytes": trial_bytes,
            "dimensions": dict(sorted(trial_dims.items())),
            "dimension_mismatch_files": bad_dimensions,
            "index_mismatches": index_mismatches,
            "read_errors": errors, "unindexed_head_files": unindexed,
        }
        all_records.append(record)
        total_head += len(actual)
        total_bytes += trial_bytes
        mismatches += len(bad_dimensions)
        read_errors += len(errors)
        unindexed_total += len(unindexed)
        print(f"{trial.name}: head={len(actual)} bytes={trial_bytes} dimensions={dict(trial_dims)}", flush=True)
    result = {
        "data_root": str(DATA_ROOT), "trial_count": len(trials),
        "total_head_jpegs": total_head, "total_bytes": total_bytes,
        "dimension_counts": dict(sorted(dimension_counts.items())),
        "dimension_mismatch_count": mismatches, "read_error_count": read_errors,
        "index_mismatch_count": index_mismatch_total,
        "unindexed_head_file_count": unindexed_total,
        "jpegtran_found_by_command_v": shutil.which("jpegtran") is not None,
        "trials": all_records,
    }
    path = DERIVED_ROOT / "report/U0_preflight.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != result:
            raise RuntimeError(f"existing U0 preflight differs from the current dataset: {path}")
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "trials"}, sort_keys=True))
    return int(bool(mismatches or read_errors or index_mismatch_total or unindexed_total))


if __name__ == "__main__":
    raise SystemExit(main())
