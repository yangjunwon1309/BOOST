from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from boost.perception.dataset_config import (
    BOOST_DATASET, DATA_ROOT, DERIVED_ROOT, EXPECTED_TRIAL_COUNT,
    GRAY_ELIGIBILITY, GRAY_ELIGIBILITY_PATH, GRAY_ELIGIBLE_TRIALS,
    OBJECTS_CONFIG, PARCEL_NAME, REQUIRED_FILES as DATASET_REQUIRED_FILES,
)

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = DERIVED_ROOT
RAW_OFFLINE_TAG_FILE = "apriltag_head_offline.csv"
OFFLINE_TAG_FILE = "apriltag_head_offline_upright.csv"
LIVE_TAG_FILE = "apriltag.csv"
REQUIRED_FILES = DATASET_REQUIRED_FILES
MAX_WORKERS = 4


class InputError(RuntimeError):
    pass


def configure_worker_threads() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass


def process_map_ordered(worker, tasks, max_workers: int = MAX_WORKERS):
    items = list(tasks)
    if not items:
        return []
    workers = min(int(max_workers), len(items))
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=configure_worker_threads,
    ) as pool:
        return list(pool.map(worker, items, chunksize=1))


def check_data_root() -> None:
    try:
        result = subprocess.run(
            ["findmnt", "-T", str(DATA_ROOT), "-n", "-o", "TARGET"],
            check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise InputError(f"DATA_ROOT mount unavailable: {exc}") from exc
    if result.stdout.strip() != "/media/yjw/Extreme SSD" or not DATA_ROOT.is_dir() or not os.access(DATA_ROOT, os.R_OK):
        raise InputError(f"DATA_ROOT is not mounted/readable: {DATA_ROOT}")
    try:
        with os.scandir(DATA_ROOT) as entries:
            next(entries, None)
    except OSError as exc:
        raise InputError(f"DATA_ROOT read failed: {exc}") from exc


def hash_file(path: Path) -> str:
    check_data_root() if path.is_relative_to(DATA_ROOT) else None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise InputError(f"file read failed: {path}: {exc}") from exc
    return digest.hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def write_json_once(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(json_bytes(value))
    except FileExistsError as exc:
        raise InputError(f"refusing to overwrite existing output: {path}") from exc
    except OSError as exc:
        raise InputError(f"local output write failed: {path}: {exc}") from exc


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise InputError(f"expected mapping in {path}")
    return value


def discover_trials() -> list[dict]:
    check_data_root()
    eligible = None
    if BOOST_DATASET == "gray":
        if GRAY_ELIGIBLE_TRIALS is None:
            raise InputError(f"gray trial eligibility record is missing: {GRAY_ELIGIBILITY_PATH}")
        eligible = set(GRAY_ELIGIBLE_TRIALS)
    trials = []
    try:
        for summary_path in DATA_ROOT.rglob("summary.json"):
            check_data_root()
            summary = read_json(summary_path)
            if summary.get("schema_version") != 4:
                continue
            rel = summary_path.parent.relative_to(DATA_ROOT).as_posix()
            if eligible is not None and rel not in eligible:
                continue
            missing = [name for name in REQUIRED_FILES if not (summary_path.parent / name).exists()]
            trials.append({"rel": rel, "path": summary_path.parent, "summary": summary, "missing": missing})
    except OSError as exc:
        raise InputError(f"trial discovery failed while reading SSD: {exc}") from exc
    trials = sorted(trials, key=lambda item: item["rel"])
    if eligible is not None:
        observed = {item["rel"] for item in trials}
        missing_eligible = sorted(eligible - observed)
        if missing_eligible:
            raise InputError(f"eligible gray trials are missing summary.json: {missing_eligible}")
        if len(trials) != EXPECTED_TRIAL_COUNT:
            raise InputError(f"expected {EXPECTED_TRIAL_COUNT} eligible gray trials, found {len(trials)}")
    return trials


def config_paths(objects: dict | None = None) -> list[Path]:
    if BOOST_DATASET == "gray":
        return [
            OBJECTS_CONFIG,
            ROOT / "configs/hands/dex1_1.yaml",
            ROOT / "configs/sim/mujoco_dex1.yaml",
            ROOT / "assets/robot/g1_29dof_with_dex1.urdf",
        ]
    base = [
        OBJECTS_CONFIG,
        ROOT / "configs/perception/camera_extrinsics.yaml",
        ROOT / "configs/perception/apriltag.yaml",
        ROOT / "configs/perception/head_camera_upright.yaml",
        ROOT / "configs/hands/dex1_1.yaml",
        ROOT / "configs/sim/mujoco_dex1.yaml",
        ROOT / "assets/robot/g1_29dof_with_dex1.urdf",
    ]
    if objects:
        for spec in objects.get("objects", {}).values():
            path = Path(spec["cad_path"])
            base.append(path if path.is_absolute() else ROOT / path)
    return base


def configuration_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(config_paths(), key=lambda value: str(value)):
        digest.update(str(path).encode())
        digest.update(bytes.fromhex(hash_file(path)))
    return digest.hexdigest()


def code_commit() -> str:
    result = subprocess.run(
        [
            "git", "-C", str(ROOT), "log", "-1", "--format=%H", "--",
            "boost/perception/object_pose_graph", "scripts/boost_prep_monitor.py",
            "scripts/boost_object_pose_graph.py", "scripts/run_boost_object_pose_graph.sh",
            "tests/test_object_pose_graph.py",
        ],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


def trial_output(rel: str) -> Path:
    return OUTPUT_ROOT / Path(rel)


def input_entry(manifest: dict, rel: str) -> dict:
    try:
        return manifest["trials"][rel]
    except KeyError as exc:
        raise InputError(f"trial is absent from inputs_manifest.json: {rel}") from exc


def stage_signature(manifest: dict, rel: str) -> dict:
    entry = input_entry(manifest, rel)
    return {
        "trial": rel,
        "input_hashes": entry["sha256"],
        "configuration_sha256": manifest["configuration_sha256"],
        "code_commit": code_commit(),
    }


def signature_matches_inputs(saved: dict, expected: dict) -> bool:
    """Compare resume identity; code_commit remains provenance only."""
    keys = ("trial", "input_hashes", "configuration_sha256", "trials")
    compared = [key for key in keys if key in expected]
    return bool(compared) and all(saved.get(key) == expected[key] for key in compared)


def manifests_match_inputs(saved: dict, current: dict) -> bool:
    if saved.get("data_root") != current.get("data_root"):
        return False
    if saved.get("configuration_sha256") != current.get("configuration_sha256"):
        return False
    if saved.get("eligibility_sha256") != current.get("eligibility_sha256"):
        return False
    if saved.get("excluded_trials", []) != current.get("excluded_trials", []):
        return False
    saved_trials, current_trials = saved.get("trials", {}), current.get("trials", {})
    if set(saved_trials) != set(current_trials):
        return False
    return all(
        saved_trials[rel].get("sha256") == current_trials[rel].get("sha256")
        for rel in saved_trials
    )


def _stage_artifacts_exist(stage: str, rel: str, result: dict) -> bool:
    if result.get("excluded"):
        return True
    outputs = {
        "P4": ("grasp_segments.json",),
        "P5": ("objects_pose.csv", "object_fit.json"),
    }.get(stage, ())
    return all((trial_output(rel) / name).is_file() for name in outputs)


def stage_done(stage: str, rel: str, manifest: dict) -> dict | None:
    path = trial_output(rel) / f"{stage}.done.json"
    if not path.exists():
        return None
    done = read_json(path)
    if done.get("stage") != stage or not isinstance(done.get("result"), dict):
        raise InputError(f"invalid or incomplete stage record: {path}")
    expected = stage_signature(manifest, rel)
    if not signature_matches_inputs(done.get("signature", {}), expected):
        raise InputError(f"input/configuration hash differs for {path}; use prep_v2 per §12")
    if not _stage_artifacts_exist(stage, rel, done["result"]):
        raise InputError(f"stage artifacts are missing beside {path}")
    return done


def write_stage_done(stage: str, rel: str, manifest: dict, result: dict) -> None:
    write_json_once(
        trial_output(rel) / f"{stage}.done.json",
        {"stage": stage, "signature": stage_signature(manifest, rel), "result": result},
    )


def fail_trial(stage: str, rel: str, exc: BaseException) -> None:
    path = trial_output(rel) / f"{stage}.failed.json"
    if not path.exists():
        write_json_once(path, {"stage": stage, "trial": rel, "error": type(exc).__name__, "message": str(exc)})


def percentiles(values, qs=(50, 90, 100)) -> list[float | None]:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return [None for _ in qs]
    return [float(x) for x in np.percentile(arr, qs)]


def current_manifest() -> dict:
    check_data_root()
    if BOOST_DATASET == "orange":
        objects = load_yaml(OBJECTS_CONFIG)
        apriltag = load_yaml(ROOT / "configs/perception/apriltag.yaml")
        tag_sizes = {str(key): float(value["size_m"]) for key, value in apriltag["tags"].items()}
        expected_objects = {int(spec["tag_id"]): name for name, spec in objects["objects"].items()}
    else:
        objects = None
        tag_sizes = {}
        expected_objects = {}
    trials = discover_trials()
    if not trials:
        raise InputError("no schema_version 4 trials were found")
    manifest_trials: dict[str, dict] = {}
    incomplete = []
    for trial in trials:
        check_data_root()
        rel, path = trial["rel"], trial["path"]
        if trial["missing"]:
            incomplete.append({"trial": rel, "missing": trial["missing"]})
        file_names = tuple(name for name in REQUIRED_FILES if name != "images")
        hashes = {name: hash_file(path / name) for name in file_names if (path / name).is_file()}
        images = path / "images"
        image_count, image_bytes = 0, 0
        if images.is_dir():
            try:
                for item in images.rglob("*"):
                    if item.is_file():
                        stat = item.stat()
                        image_count += 1
                        image_bytes += stat.st_size
            except OSError as exc:
                raise InputError(f"image metadata read failed for {rel}: {exc}") from exc
        manifest_trials[rel] = {
            "sha256": hashes,
            "image_count": image_count,
            "image_bytes": image_bytes,
            "missing": trial["missing"],
        }
    files_missing = [entry for entry in manifest_trials.items() if entry[1]["missing"]]
    cad_hashes = {}
    for path in config_paths(objects):
        if not path.is_file():
            raise InputError(f"configured input file is absent: {path}")
        cad_hashes[str(path)] = hash_file(path)
    config_digest = hashlib.sha256()
    for path, digest in sorted(cad_hashes.items()):
        config_digest.update(path.encode())
        config_digest.update(bytes.fromhex(digest))
    top_level = sorted(item.name for item in DATA_ROOT.iterdir())
    result = {
        "data_root": str(DATA_ROOT),
        "schema_version": 4,
        "expected_trial_count": EXPECTED_TRIAL_COUNT,
        "trial_count": len(trials),
        "top_level_items": top_level,
        "incomplete_trials": incomplete,
        "tag_source": OFFLINE_TAG_FILE if BOOST_DATASET == "orange" else None,
        "trials": manifest_trials,
        "configuration_files_sha256": cad_hashes,
        "configuration_sha256": config_digest.hexdigest(),
    }
    if BOOST_DATASET == "gray":
        if GRAY_ELIGIBILITY is None:
            raise InputError(f"gray trial eligibility record is missing: {GRAY_ELIGIBILITY_PATH}")
        result["eligibility_sha256"] = hash_file(GRAY_ELIGIBILITY_PATH)
        result["excluded_trials"] = GRAY_ELIGIBILITY["excluded_trials"]
        result["eligible_trial_count"] = EXPECTED_TRIAL_COUNT
    return result


def load_or_create_manifest() -> dict:
    path = OUTPUT_ROOT / "inputs_manifest.json"
    latest = current_manifest()
    if path.exists():
        saved = read_json(path)
        if not manifests_match_inputs(saved, latest):
            raise InputError("inputs_manifest.json input/configuration hashes differ; use prep_v2 per §12")
        return saved
    write_json_once(path, latest)
    return latest


def verify_manifest(manifest: dict) -> None:
    current = current_manifest()
    if not manifests_match_inputs(manifest, current):
        raise InputError("external SSD input/configuration hashes changed since inputs_manifest.json; use prep_v2 per §12")
