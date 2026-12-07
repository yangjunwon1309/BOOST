#!/usr/bin/env python3
"""Save one row per recorded head frame, with a JSON array of AprilTag poses."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from boost.perception.apriltag.tracker import (
    DEFAULT_CONFIG,
    create_detector,
    detect_frame,
    load_tracker_config,
)


CAMERA = "head_camera"
OUTPUT_NAME = "apriltag_head_offline.csv"
MAX_REPROJECTION_PX = 2.0
FIELDS = (
    "camera", "frame_sequence", "capture_wall_time_us", "capture_monotonic_time_ns",
    "image_file", "detection_count", "detections_json",
)


class UpscaledDetector:
    """Detect on a 2x image, then return corners in the original crop coordinates."""

    def __init__(self, detector, *, clahe=None) -> None:
        self.detector = detector
        self.clahe = clahe

    def detectMarkers(self, gray):
        if self.clahe is not None:
            gray = self.clahe.apply(gray)
        upscaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        corners, ids, rejected = self.detector.detectMarkers(upscaled)
        # Undo resize's pixel center offset before solving pose with the original intrinsics.
        return tuple((corner + 0.5) / 2 - 0.5 for corner in corners), ids, rejected


def detection_passes(family: str) -> tuple:
    dictionary, standard = create_detector(family)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    return (
        ("standard", standard),
        ("apriltag", cv2.aruco.ArucoDetector(dictionary, params)),
        ("upscaled", UpscaledDetector(standard)),
        ("clahe_upscaled", UpscaledDetector(
            standard, clahe=cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        )),
    )


def extract_frame(image, camera: dict, tags: dict, family: str, passes: tuple) -> list[dict]:
    accepted = {}
    for method, detector in passes:
        missing = {tag_id: tag for tag_id, tag in tags.items() if tag_id not in accepted}
        candidates = detect_frame(image, CAMERA, camera, missing, family, detector)
        for pose in sorted(candidates, key=lambda item: item["reproj_px"]):
            tag_id = pose["tag_id"]
            if (
                tag_id not in accepted
                and pose["reproj_px"] <= MAX_REPROJECTION_PX
                and pose["p"][2] > 0
                and np.isfinite(pose["p"]).all()
                and np.isfinite(pose["q_wxyz"]).all()
            ):
                accepted[tag_id] = dict(pose, detection_pass=method)
        if len(accepted) == len(tags):
            break
    return [accepted[tag_id] for tag_id in sorted(accepted)]


def extract_trial(trial: Path, camera: dict, tags: dict, family: str) -> Counter:
    passes = detection_passes(family)
    counts = Counter()
    output = trial / OUTPUT_NAME
    temporary = None
    try:
        with (trial / "images_index.csv").open(newline="", encoding="utf-8") as index:
            with NamedTemporaryFile(
                mode="w", newline="", encoding="utf-8", dir=trial,
                prefix=f".{OUTPUT_NAME}.", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                for frame in csv.DictReader(index):
                    if frame["camera"] != "head":
                        continue
                    image_path = trial / frame["file"]
                    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Could not read {image_path}")
                    poses = extract_frame(image, camera, tags, family, passes)
                    writer.writerow((
                        CAMERA, frame["sequence"], frame["capture_wall_time_us"],
                        frame["capture_monotonic_time_ns"], frame["file"], len(poses),
                        json.dumps(poses, separators=(",", ":"), allow_nan=False),
                    ))
                    counts["frames"] += 1
                    counts["any"] += bool(poses)
                    counts["all"] += len(poses) == len(tags)
                    counts.update(pose["tag_id"] for pose in poses)
        if not counts["frames"]:
            raise ValueError("images_index.csv contains no head frames")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return counts


def named_tag(value: str) -> tuple[int, str]:
    tag_id, sep, name = value.partition("=")
    try:
        if not sep or not name.strip():
            raise ValueError
        return int(tag_id), name.strip()
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected ID=OBJECT, for example 1=parcel_orange") from error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="A trial or the parent of multiple trials")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Calibrated AprilTag YAML")
    parser.add_argument("--tag", action="append", type=named_tag, metavar="ID=OBJECT",
                        help="Select and name a tag. Repeat for each tag. Default: all configured tags.")
    parser.add_argument("--workers", type=int, default=2, help="Trials to process in parallel")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    try:
        config = load_tracker_config(args.config)
        camera = config["cameras"][CAMERA]
        tags = config["tags"]
        if args.tag:
            names = dict(args.tag)
            if len(names) != len(args.tag) or not names.keys() <= tags.keys():
                parser.error("--tag IDs must be unique and listed in the calibration YAML")
            tags = {tag_id: dict(tags[tag_id], object_id=name) for tag_id, name in names.items()}
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"Cannot load calibration: {error}")

    trials = (
        [args.dataset] if (args.dataset / "images_index.csv").is_file()
        else sorted(path for path in args.dataset.glob("path_wrist_experiment_*") if path.is_dir())
    )
    if not trials:
        parser.error(f"No trial directories found in {args.dataset}")

    def format_counts(counts: Counter) -> str:
        per_tag = " ".join(f"{tags[tag_id]['object_id']}={counts[tag_id]}" for tag_id in sorted(tags))
        return f"frames={counts['frames']} any={counts['any']} all={counts['all']} {per_tag}"

    cv2.setNumThreads(1)
    totals = Counter()
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(extract_trial, trial, camera, tags, config["family"]): trial for trial in trials}
        for job in as_completed(jobs):
            trial = jobs[job]
            try:
                counts = job.result()
            except (OSError, ValueError, KeyError, csv.Error, cv2.error) as error:
                print(f"{trial.name}: {error}", file=sys.stderr, flush=True)
                failures += 1
                continue
            totals.update(counts)
            print(f"{trial.name}: {format_counts(counts)} -> {OUTPUT_NAME}", flush=True)
    print(f"Total ({len(trials) - failures}/{len(trials)} trials): {format_counts(totals)}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
