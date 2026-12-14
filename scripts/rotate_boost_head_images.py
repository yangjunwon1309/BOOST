#!/usr/bin/env python3
"""Rotate all schema-v4 head JPEGs losslessly, with hash-based resume."""

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from boost.perception.dataset_config import (
    ANALYSIS_ROOT, BOOST_DATASET, BASE_EXPECTED_TRIAL_COUNT, DATA_ROOT, DERIVED_ROOT, GC_OBJ_ONLY,
    EXPECTED_TRIAL_COUNT, GRAY_ELIGIBILITY, GRAY_ELIGIBLE_TRIALS,
    GRAY_ELIGIBILITY_PATH,
)

OUTPUT_ROOT = DERIVED_ROOT
U0_PATH = OUTPUT_ROOT / "report/U0_preflight.json"
ANALYSIS_CHECK_DIR = ANALYSIS_ROOT / "head_rot_check"
SUMMARY_PATH = ANALYSIS_CHECK_DIR / "U1_rotation.json"
MAX_WORKERS = 4
JPEGTRAN = shutil.which("jpegtran")

_STOP_EVENT = None
_OLD_DATA_ROOT = Path("/media/yjw/Extreme SSD/box_parcel_gray")
_ORIENTATION_BASELINES: list[np.ndarray] = []
_ORIENTATION_BASELINE_TRIALS: list[str] = []
_NEW_TRIAL_NAMES: set[str] = set()
_OLD_TRIAL_NAMES: set[str] = set()


class RotationError(RuntimeError):
    pass


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_or_verify(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if _hash_file(source) != _hash_file(destination):
            raise RotationError(f"analysis copy differs from source: {destination}")
        return
    shutil.copy2(source, destination)


def _mount_check() -> None:
    result = subprocess.run(
        ["findmnt", "-T", str(DATA_ROOT), "-n", "-o", "TARGET"],
        check=True, capture_output=True, text=True,
    )
    if result.stdout.strip() != "/media/yjw/Extreme SSD" or not DATA_ROOT.is_dir():
        raise RotationError(f"DATA_ROOT mount unavailable: {DATA_ROOT}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, separators=(",", ":"), ensure_ascii=False)
        stream.write("\n")
        stream.flush()
    os.replace(temporary, path)


def _head_files(trial: Path) -> list[Path]:
    with (trial / "images_index.csv").open(newline="", encoding="utf-8") as stream:
        indexed = [trial / row["file"] for row in csv.DictReader(stream) if row.get("camera") == "head"]
    actual = sorted(
        path for path in (trial / "images/head").rglob("*")
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg")
    )
    if len(indexed) != len(set(indexed)) or set(indexed) != set(actual):
        raise RotationError(f"head image index/file mismatch: {trial.name}")
    return sorted(actual, key=lambda path: str(path.relative_to(trial)))


def _indexed_head_files(trial: Path) -> list[Path]:
    with (trial / "images_index.csv").open(newline="", encoding="utf-8") as stream:
        entries = [row for row in csv.DictReader(stream) if row.get("camera") == "head"]
    entries.sort(key=lambda row: int(row["sequence"]))
    return [trial / row["file"] for row in entries]


def _old_completed_manifest(trial_name: str, *, verify_images: bool = False) -> tuple[dict, Path, Path] | None:
    old_trial = _OLD_DATA_ROOT / trial_name
    manifest_path = old_trial / "head_orientation_manifest.json"
    orientation_path = old_trial / "head_orientation.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("trial") != trial_name or not manifest.get("completed"):
        return None
    if not orientation_path.is_file() or not isinstance(manifest.get("images"), list):
        raise RotationError(f"old completed orientation metadata is incomplete: {old_trial}")
    records = manifest["images"]
    if any(not item.get("sha256_after") for item in records):
        raise RotationError(f"old completed orientation has missing after hashes: {manifest_path}")
    if verify_images:
        old_files = _head_files(old_trial)
        names = [str(path.relative_to(old_trial)) for path in old_files]
        if [item.get("file") for item in records] != names:
            raise RotationError(f"old completed orientation image list differs: {manifest_path}")
        if any(_hash_file(path) != item["sha256_after"]
               for path, item in zip(old_files, records, strict=True)):
            raise RotationError(f"old completed orientation hashes differ: {manifest_path}")
    return manifest, manifest_path, orientation_path


def _copy_old_orientation(trial: Path, source_manifest: Path, source_orientation: Path) -> None:
    target_manifest = trial / "head_orientation_manifest.json"
    target_orientation = trial / "head_orientation.json"
    if target_manifest.exists() or target_orientation.exists():
        raise RotationError(f"refusing to overwrite orientation metadata in {trial}")
    shutil.copy2(source_manifest, target_manifest)
    shutil.copy2(source_orientation, target_orientation)


def _resize_gray(image: np.ndarray) -> np.ndarray:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (160, 60), interpolation=cv2.INTER_AREA).astype(np.float32)


def _normal_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    left -= left.mean()
    right -= right.mean()
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 0.0:
        raise RotationError("cannot classify head orientation from a constant image")
    return float(np.dot(left, right) / denominator)


def _initialize_orientation_baselines() -> None:
    global _ORIENTATION_BASELINES, _ORIENTATION_BASELINE_TRIALS, _NEW_TRIAL_NAMES, _OLD_TRIAL_NAMES
    if not GC_OBJ_ONLY:
        return
    if not _OLD_DATA_ROOT.is_dir():
        raise RotationError(f"old gray dataset is unavailable for G1 comparison: {_OLD_DATA_ROOT}")
    available = sorted(path.name for path in _OLD_DATA_ROOT.glob("path_wrist_experiment_*")
                       if path.is_dir() and _old_completed_manifest(path.name) is not None)
    if len(available) < 20:
        raise RotationError(f"G1 requires 20 completed old gray trials; found {len(available)}")
    selected = np.random.default_rng(0).choice(np.asarray(available), size=20, replace=False).tolist()
    sampled = [[], [], []]
    for name in selected:
        old = _old_completed_manifest(name)
        if old is None:
            raise RotationError(f"selected G1 baseline trial is not complete: {name}")
        manifest = old[0]
        trial = _OLD_DATA_ROOT / name
        images = _indexed_head_files(trial)
        if len(images) < 3:
            raise RotationError(f"old G1 baseline trial has fewer than three head images: {name}")
        recorded = {str(item["file"]): str(item["sha256_after"]) for item in manifest["images"]}
        indexes = (0, len(images) // 2, len(images) - 1)
        for slot, index in enumerate(indexes):
            if recorded.get(str(images[index].relative_to(trial))) != _hash_file(images[index]):
                raise RotationError(f"old G1 baseline image does not match its completed manifest: {images[index]}")
            image = cv2.imread(str(images[index]), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise RotationError(f"cannot decode old G1 baseline image: {images[index]}")
            sampled[slot].append(_resize_gray(image))
    _ORIENTATION_BASELINES = [np.median(np.stack(group, axis=0), axis=0).astype(np.float32)
                              for group in sampled]
    _ORIENTATION_BASELINE_TRIALS = sorted(str(item) for item in selected)
    _OLD_TRIAL_NAMES = {path.name for path in _OLD_DATA_ROOT.glob("path_wrist_experiment_*")
                        if path.is_dir()}
    current_names = {path.name for path in DATA_ROOT.glob("path_wrist_experiment_*") if path.is_dir()}
    _NEW_TRIAL_NAMES = current_names - _OLD_TRIAL_NAMES


def _classify_unmanifested_trial(trial: Path, files: list[Path]) -> dict:
    if len(_ORIENTATION_BASELINES) != 3:
        raise RotationError("G1 orientation baselines were not initialized")
    indexed = _indexed_head_files(trial)
    if len(indexed) != len(files):
        raise RotationError(f"head frame count differs while classifying {trial.name}")
    if len(indexed) < 3:
        raise RotationError(f"G1 needs first/middle/last head frames: {trial.name}")
    indexes = (0, len(indexed) // 2, len(indexed) - 1)
    comparisons = []
    for slot, index in enumerate(indexes):
        image = cv2.imread(str(indexed[index]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RotationError(f"cannot decode G1 image: {indexed[index]}")
        original = _resize_gray(image)
        rotated = _resize_gray(cv2.rotate(image, cv2.ROTATE_180))
        corr_same = _normal_correlation(original, _ORIENTATION_BASELINES[slot])
        corr_rotated = _normal_correlation(rotated, _ORIENTATION_BASELINES[slot])
        comparisons.append({"file": str(indexed[index].relative_to(trial)),
                            "corr_same": corr_same, "corr_rot180": corr_rotated})
    rotated_wins = all(item["corr_rot180"] > item["corr_same"] for item in comparisons)
    same_wins = all(item["corr_same"] > item["corr_rot180"] for item in comparisons)
    if same_wins:
        raise RotationError(f"G1 classifies head images as already upright; refusing a second rotation: {trial.name}; {comparisons}")
    if not rotated_wins:
        raise RotationError(f"G1 head orientation is mixed or ambiguous: {trial.name}; {comparisons}")
    return {"trial": trial.name, "classification": "rotate_180", "comparisons": comparisons}


def _save_new_trial_contact_sheet() -> str | None:
    names = sorted(_NEW_TRIAL_NAMES)
    if not names:
        return None
    tile_w, tile_h, cols = 620, 154, 2
    rows = (len(names) + cols - 1) // cols
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 248, dtype=np.uint8)
    for index, name in enumerate(names):
        trial = DATA_ROOT / name
        files = _indexed_head_files(trial)
        if not files:
            raise RotationError(f"new G1 contact sheet has no head images: {name}")
        image = cv2.imread(str(files[0]), cv2.IMREAD_COLOR)
        if image is None:
            raise RotationError(f"cannot decode new G1 contact sheet image: {files[0]}")
        rotated = cv2.rotate(image, cv2.ROTATE_180)
        before = cv2.resize(image, (280, 105), interpolation=cv2.INTER_AREA)
        after = cv2.resize(rotated, (280, 105), interpolation=cv2.INTER_AREA)
        x = (index % cols) * tile_w
        y = (index // cols) * tile_h
        cv2.putText(canvas, name, (x + 8, y + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(canvas, "before", (x + 8, y + 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(canvas, "after 180 deg", (x + 312, y + 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (20, 20, 20), 1, cv2.LINE_AA)
        canvas[y + 44:y + 149, x + 8:x + 288] = before
        canvas[y + 44:y + 149, x + 312:x + 592] = after
    path = ANALYSIS_CHECK_DIR / "new_trials.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded_ok, encoded = cv2.imencode(".png", canvas)
    if not encoded_ok:
        raise RotationError("failed to encode G1 new-trial contact sheet")
    payload = encoded.tobytes()
    if path.exists():
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape != canvas.shape:
            raise RotationError(f"saved G1 contact sheet is invalid; refusing overwrite: {path}")
    else:
        path.write_bytes(payload)
    return str(path)


def _save_manifest(manifest_path: Path, manifest: dict) -> None:
    _write_json_atomic(manifest_path, manifest)


def _prepare_trial(trial_name: str) -> dict:
    _mount_check()
    trial = DATA_ROOT / trial_name
    manifest_path = trial / "head_orientation_manifest.json"
    orientation_path = trial / "head_orientation.json"
    files = _head_files(trial)
    if not files:
        raise RotationError(f"no head JPEGs in {trial_name}")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded = manifest.get("images", [])
        names = [str(path.relative_to(trial)) for path in files]
        if manifest.get("trial") != trial_name or [entry.get("file") for entry in recorded] != names:
            raise RotationError(f"orientation manifest file list differs: {manifest_path}")
        for path, entry in zip(files, recorded):
            current = _hash_file(path)
            if current != entry.get("sha256_before") and current != entry.get("sha256_after"):
                raise RotationError(f"current SHA-256 matches neither manifest hash: {path}")
        classification = manifest.get("g1_orientation", {}).get("classification", "manifest_verified")
        comparisons = manifest.get("g1_orientation", {}).get("comparisons")
        return {"trial": trial_name, "image_count": len(files), "manifest_created": False,
                "classification": classification, "orientation_comparisons": comparisons}
    if orientation_path.exists():
        raise RotationError(f"orientation metadata exists without manifest: {orientation_path}")
    classification = "new_manifest"
    comparisons = None
    if GC_OBJ_ONLY:
        old = _old_completed_manifest(trial_name)
        if old is not None:
            old_manifest, old_manifest_path, old_orientation_path = old
            old_entries = old_manifest["images"]
            file_names = [str(path.relative_to(trial)) for path in files]
            if [item.get("file") for item in old_entries] == file_names:
                current_hashes = [_hash_file(path) for path in files]
                after_matches = all(current == entry.get("sha256_after")
                                    for current, entry in zip(current_hashes, old_entries, strict=True))
                before_matches = all(current == entry.get("sha256_before")
                                     for current, entry in zip(current_hashes, old_entries, strict=True))
                if after_matches:
                    _copy_old_orientation(trial, old_manifest_path, old_orientation_path)
                    return {"trial": trial_name, "image_count": len(files), "manifest_created": False,
                            "classification": "same_name_sha256_after_inherited"}
                if before_matches:
                    classification = "same_name_sha256_before"
            if classification == "new_manifest":
                orientation_result = _classify_unmanifested_trial(trial, files)
                comparisons = orientation_result["comparisons"]
                classification = "same_name_hash_mismatch_rotate_180"
        else:
            orientation_result = _classify_unmanifested_trial(trial, files)
            comparisons = orientation_result["comparisons"]
            classification = ("same_name_no_completed_manifest_rotate_180"
                              if trial_name in _OLD_TRIAL_NAMES else "new_trial_rotate_180")
    manifest = {
        "trial": trial_name,
        "images": [
            {
                "file": str(path.relative_to(trial)),
                "sha256_before": _hash_file(path),
                "sha256_after": None,
            }
            for path in files
        ],
        "pixel_check": None,
        "completed": False,
    }
    if GC_OBJ_ONLY:
        manifest["g1_orientation"] = {
            "classification": classification, "comparisons": comparisons,
            "baseline_trial_names": _ORIENTATION_BASELINE_TRIALS,
        }
    _save_manifest(manifest_path, manifest)
    return {"trial": trial_name, "image_count": len(files), "manifest_created": True,
            "classification": classification, "orientation_comparisons": comparisons}


def _configure_worker(stop_event) -> None:
    global _STOP_EVENT
    _STOP_EVENT = stop_event
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    cv2.setNumThreads(1)


def _stop_requested() -> bool:
    return _STOP_EVENT is not None and _STOP_EVENT.is_set()


def _jpegtran_to_file(source: Path, destination: Path) -> None:
    result = subprocess.run(
        [JPEGTRAN, "-rotate", "180", "-perfect", "-copy", "all", "-outfile", str(destination), str(source)],
        capture_output=True,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RotationError(f"jpegtran -perfect failed at {source}: {stderr}")


def _jpegtran_to_memory(source: Path) -> bytes:
    result = subprocess.run(
        [JPEGTRAN, "-rotate", "180", "-perfect", "-copy", "all", str(source)],
        capture_output=True,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RotationError(f"pixel validation jpegtran failed at {source}: {stderr}")
    return result.stdout


def _decode_jpeg(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RotationError("OpenCV failed to decode JPEG bytes")
    return image


def _pixel_check(trial: Path, files: list[Path]) -> dict:
    selected = sorted(random.SystemRandom().sample(files, 5), key=lambda path: str(path))
    rows = []
    max_difference = 0
    for path in selected:
        _mount_check()
        after_bytes = path.read_bytes()
        recovered_before_bytes = _jpegtran_to_memory(path)
        after = _decode_jpeg(after_bytes)
        recovered_before = _decode_jpeg(recovered_before_bytes)
        expected_after = cv2.rotate(recovered_before, cv2.ROTATE_180)
        if after.shape != expected_after.shape:
            raise RotationError(f"pixel dimensions differ after recovery: {path}")
        difference = int(np.max(np.abs(after.astype(np.int16) - expected_after.astype(np.int16))))
        max_difference = max(max_difference, difference)
        rows.append({"file": str(path.relative_to(trial)), "max_abs_pixel_difference": difference})
    return {
        "files": rows,
        "max_abs_pixel_difference": max_difference,
        "limit": 2,
        "passed_threshold": max_difference <= 2,
    }


def _write_orientation(trial: Path, applied_at: str) -> None:
    orientation = {
        "images": "upright (rot180 applied)",
        "applied_at": applied_at,
        "apriltag_head_offline.csv": "raw stream coords, crop [0,0,640,480]",
        "apriltag_head_offline_upright.csv": "upright coords, crop [640,0,1280,480]",
    }
    _write_json_atomic(trial / "head_orientation.json", orientation)


def _rotate_trial(trial_name: str) -> dict:
    if _stop_requested():
        raise RotationError("stopped after another trial failed")
    _mount_check()
    trial = DATA_ROOT / trial_name
    manifest_path = trial / "head_orientation_manifest.json"
    if not manifest_path.is_file():
        raise RotationError(f"refusing to rotate without manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = _head_files(trial)
    entries = manifest.get("images", [])
    if [entry.get("file") for entry in entries] != [str(path.relative_to(trial)) for path in files]:
        raise RotationError(f"orientation manifest file list differs: {manifest_path}")
    started = time.monotonic()
    if manifest.get("completed"):
        if any(not entry.get("sha256_after") or _hash_file(path) != entry["sha256_after"]
               for path, entry in zip(files, entries)):
            raise RotationError(f"completed orientation manifest hashes differ: {manifest_path}")
        pixel_check = manifest.get("pixel_check")
        if not isinstance(pixel_check, dict):
            raise RotationError(f"completed orientation manifest has no pixel check record: {manifest_path}")
        orientation_path = trial / "head_orientation.json"
        if not orientation_path.is_file():
            raise RotationError(f"completed orientation metadata is missing: {orientation_path}")
        applied_at = manifest.get("applied_at")
        expected = {
            "images": "upright (rot180 applied)",
            "applied_at": applied_at,
            "apriltag_head_offline.csv": "raw stream coords, crop [0,0,640,480]",
            "apriltag_head_offline_upright.csv": "upright coords, crop [640,0,1280,480]",
        }
        if json.loads(orientation_path.read_text(encoding="utf-8")) != expected:
            raise RotationError(f"completed orientation metadata differs: {orientation_path}")
        return {
            "trial": trial_name, "image_count": len(files), "rotated_count": 0,
            "skipped_after_count": len(files), "pixel_check": pixel_check,
            "wall_time_s": time.monotonic() - started, "already_complete": True,
        }
    rotated = 0
    skipped_after = 0
    for index, (path, entry) in enumerate(zip(files, entries), 1):
        if _stop_requested():
            raise RotationError(f"stopped after another trial failed: {path}")
        if index % 25 == 1:
            _mount_check()
        current_hash = _hash_file(path)
        before_hash = entry.get("sha256_before")
        after_hash = entry.get("sha256_after")
        if after_hash and current_hash == after_hash:
            skipped_after += 1
            continue
        if current_hash != before_hash:
            raise RotationError(f"current SHA-256 matches neither before nor after at {path}")
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".rot180.tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
        try:
            _jpegtran_to_file(path, temporary)
            output_hash = _hash_file(temporary)
            if after_hash and output_hash != after_hash:
                raise RotationError(f"rotated SHA-256 differs from saved after hash at {path}")
            if not after_hash:
                entry["sha256_after"] = output_hash
                _save_manifest(manifest_path, manifest)
            _mount_check()
            if _hash_file(path) != before_hash:
                raise RotationError(f"source SHA-256 changed before atomic replacement: {path}")
            os.replace(temporary, path)
            if _hash_file(path) != entry["sha256_after"]:
                raise RotationError(f"post-replacement SHA-256 mismatch: {path}")
            rotated += 1
        finally:
            if temporary.exists():
                temporary.unlink()
        if index % 100 == 0:
            print(f"{trial_name}: processed {index}/{len(files)}", flush=True)

    if any(not entry.get("sha256_after") for entry in entries):
        raise RotationError(f"after hashes remain unset in {manifest_path}")
    if not manifest.get("pixel_check"):
        manifest["pixel_check"] = _pixel_check(trial, files)
    applied_at = manifest.get("applied_at") or _utc_now()
    manifest["applied_at"] = applied_at
    manifest["completed"] = True
    manifest["completed_at"] = _utc_now()
    _save_manifest(manifest_path, manifest)
    orientation_path = trial / "head_orientation.json"
    if orientation_path.exists():
        saved = json.loads(orientation_path.read_text(encoding="utf-8"))
        expected = {
            "images": "upright (rot180 applied)",
            "applied_at": applied_at,
            "apriltag_head_offline.csv": "raw stream coords, crop [0,0,640,480]",
            "apriltag_head_offline_upright.csv": "upright coords, crop [640,0,1280,480]",
        }
        if saved != expected:
            raise RotationError(f"orientation metadata differs: {orientation_path}")
    else:
        _write_orientation(trial, applied_at)
    return {
        "trial": trial_name,
        "image_count": len(files),
        "rotated_count": rotated,
        "skipped_after_count": skipped_after,
        "pixel_check": manifest["pixel_check"],
        "wall_time_s": time.monotonic() - started,
    }


def _parallel(worker, trial_names: list[str], *, stop_on_error: bool) -> list[dict]:
    context = multiprocessing.get_context("fork")
    stop_event = context.Event()
    results = []
    with ProcessPoolExecutor(
        max_workers=min(MAX_WORKERS, len(trial_names)),
        mp_context=context,
        initializer=_configure_worker,
        initargs=(stop_event,),
    ) as pool:
        futures = {pool.submit(worker, name): name for name in trial_names}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception:
                if stop_on_error:
                    stop_event.set()
                    for pending in futures:
                        pending.cancel()
                    raise
                raise
    return sorted(results, key=lambda item: item["trial"])


def _save_after_samples(trial_names: list[str]) -> list[dict]:
    import csv

    ANALYSIS_CHECK_DIR.mkdir(parents=True, exist_ok=True)
    trials = sorted((DATA_ROOT / name for name in trial_names),
                    key=lambda path: int(path.name.rsplit("_", 1)[1]))
    selected = (trials[0], trials[len(trials) // 2], trials[-1])
    results = []
    for trial in selected:
        with (trial / "images_index.csv").open(newline="", encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream) if row.get("camera") == "head"]
        rows.sort(key=lambda row: int(row["sequence"]))
        source = trial / rows[0]["file"]
        target = ANALYSIS_CHECK_DIR / f"{trial.name}_after.png"
        if target.exists():
            image = cv2.imread(str(target), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (480, 1280):
                raise RotationError(f"invalid saved after sample: {target}")
        else:
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (480, 1280):
                raise RotationError(f"failed to decode rotated sample: {source}")
            if not cv2.imwrite(str(target), image):
                raise RotationError(f"failed to save after sample: {target}")
        results.append({"trial": trial.name, "file": str(source.relative_to(trial)), "path": str(target)})
    return results


def main() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    cv2.setNumThreads(1)
    if not JPEGTRAN:
        raise RotationError("jpegtran is required")
    _mount_check()
    preflight = json.loads(U0_PATH.read_text(encoding="utf-8"))
    if (preflight.get("trial_count") != BASE_EXPECTED_TRIAL_COUNT
            or preflight.get("dimension_mismatch_count") != 0
            or preflight.get("read_error_count") != 0):
        raise RotationError(f"U0 preflight did not pass: {U0_PATH}")
    if SUMMARY_PATH.exists():
        raise RotationError(f"refusing to overwrite completed U1 output: {SUMMARY_PATH}")
    u0_trial_names = [item["trial"] for item in preflight["trials"]]
    if BOOST_DATASET == "gray":
        if GRAY_ELIGIBILITY is None or GRAY_ELIGIBLE_TRIALS is None:
            raise RotationError("gray trial eligibility record must be created from the passed U0 inventory")
        trial_names = list(GRAY_ELIGIBLE_TRIALS)
    else:
        trial_names = u0_trial_names
    if (len(u0_trial_names) != BASE_EXPECTED_TRIAL_COUNT
            or len(trial_names) != EXPECTED_TRIAL_COUNT
            or not set(trial_names).issubset(u0_trial_names)):
        raise RotationError("eligible trial list differs from the saved U0 inventory")

    _initialize_orientation_baselines()
    _copy_or_verify(U0_PATH, ANALYSIS_ROOT / "U0_preflight.json")
    if BOOST_DATASET == "gray" and GRAY_ELIGIBILITY_PATH.is_file():
        _copy_or_verify(GRAY_ELIGIBILITY_PATH, ANALYSIS_ROOT / "trial_eligibility.json")

    prepared = _parallel(_prepare_trial, trial_names, stop_on_error=False)
    for name in trial_names:
        if not (DATA_ROOT / name / "head_orientation_manifest.json").is_file():
            raise RotationError(f"manifest preparation incomplete before rotation: {name}")
    new_trial_contact_sheet = _save_new_trial_contact_sheet() if GC_OBJ_ONLY else None
    rotation_started = time.monotonic()
    rotated_results = _parallel(_rotate_trial, trial_names, stop_on_error=True)
    after_samples = _save_after_samples(trial_names)
    summary = {
        "trial_count": len(trial_names),
        "preflight_trial_count": len(u0_trial_names),
        "excluded_trial_names": [item["trial"] for item in GRAY_ELIGIBILITY["excluded_trials"]]
        if BOOST_DATASET == "gray" and GRAY_ELIGIBILITY is not None else [],
        "minimum_total_frame_count": GRAY_ELIGIBILITY.get("minimum_total_frame_count_inclusive")
        if BOOST_DATASET == "gray" and GRAY_ELIGIBILITY is not None else None,
        "worker_count": min(MAX_WORKERS, len(trial_names)),
        "image_count": sum(item["image_count"] for item in rotated_results),
        "rotated_count": sum(item["rotated_count"] for item in rotated_results),
        "skipped_after_count": sum(item["skipped_after_count"] for item in rotated_results),
        "rotation_wall_time_s": time.monotonic() - rotation_started,
        "pixel_check_sample_count": sum(len(item["pixel_check"]["files"]) for item in rotated_results),
        "pixel_check_max_abs_difference": max(item["pixel_check"]["max_abs_pixel_difference"] for item in rotated_results),
        "pixel_check_trial_fail_count": sum(not item["pixel_check"]["passed_threshold"] for item in rotated_results),
        "before_after_samples": after_samples,
        "trials": rotated_results,
    }
    if GC_OBJ_ONLY:
        classification_counts = {}
        for item in prepared:
            key = item["classification"]
            classification_counts[key] = classification_counts.get(key, 0) + 1
        summary["g1_orientation"] = {
            "classification_counts": dict(sorted(classification_counts.items())),
            "baseline_trial_names": _ORIENTATION_BASELINE_TRIALS,
            "new_trial_count": len(_NEW_TRIAL_NAMES),
            "new_trial_contact_sheet": new_trial_contact_sheet,
            "trial_classifications": prepared,
        }
    _write_json_atomic(SUMMARY_PATH, summary)
    print(json.dumps(summary, separators=(",", ":")))


if __name__ == "__main__":
    main()
