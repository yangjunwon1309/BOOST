#!/usr/bin/env python3
"""Transform stored head AprilTag observations to the restored image frame."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from boost.perception.dataset_config import EXPECTED_TRIAL_COUNT, OBJECTS_CONFIG
from boost.perception.object_pose_graph.common import DATA_ROOT, OUTPUT_ROOT, check_data_root, discover_trials
from boost.perception.object_pose_graph.geometry import matrix_to_quat_wxyz, quat_wxyz_to_matrix, rotation_distance
from boost.perception.object_pose_graph.stages import tag_corners
from reextract_head_apriltags import detection_passes, extract_frame


RAW_NAME = "apriltag_head_offline.csv"
UPRIGHT_NAME = "apriltag_head_offline_upright.csv"
U0_PATH = OUTPUT_ROOT / "report/U0_preflight.json"
U1_PATH = OUTPUT_ROOT / "report/U1_rotation.json"
SUMMARY_PATH = OUTPUT_ROOT / "report/U2_pose_transform.r1.json"
S = np.diag([-1.0, -1.0, 1.0])


class UprightError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _transformed_detection(item: dict) -> dict:
    result = dict(item)
    p = np.asarray(item["p"], dtype=np.float64).reshape(3)
    r = quat_wxyz_to_matrix(np.asarray(item["q_wxyz"], dtype=np.float64))
    corners = np.asarray(item["corners_px"], dtype=np.float64).reshape(4, 2)
    result["p"] = (S @ p).tolist()
    result["q_wxyz"] = matrix_to_quat_wxyz(S @ r).tolist()
    result["corners_px"] = np.column_stack((639.0 - corners[:, 0], 479.0 - corners[:, 1])).tolist()
    return result


def _transform_trial(trial: dict) -> dict:
    check_data_root()
    path = trial["path"]
    raw_path = path / RAW_NAME
    output_path = path / UPRIGHT_NAME
    orientation_path = path / "head_orientation.json"
    orientation = json.loads(orientation_path.read_text(encoding="utf-8"))
    if orientation.get("images") != "upright (rot180 applied)":
        raise UprightError(f"trial is not marked upright: {orientation_path}")

    with raw_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if fields != ["camera", "frame_sequence", "capture_wall_time_us", "capture_monotonic_time_ns", "image_file", "detection_count", "detections_json"]:
            raise UprightError(f"unexpected CSV schema: {raw_path}: {fields}")
        rows = list(reader)
    transformed_count = 0
    output_rows = []
    for row in rows:
        try:
            detections = json.loads(row["detections_json"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise UprightError(f"invalid detections_json in {raw_path}: {exc}") from exc
        if not isinstance(detections, list):
            raise UprightError(f"detections_json is not a list in {raw_path}")
        converted = [_transformed_detection(item) for item in detections]
        transformed_count += len(converted)
        output_rows.append({**row, "detections_json": json.dumps(converted, separators=(",", ":"), allow_nan=False)})

    if output_path.exists():
        with output_path.open(newline="", encoding="utf-8") as stream:
            saved_rows = list(csv.DictReader(stream))
        if saved_rows != output_rows:
            raise UprightError(f"existing upright observations differ; refusing to overwrite {output_path}")
        output_hash = sha256_file(output_path)
        created = False
    else:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=path,
            prefix=f".{UPRIGHT_NAME}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(output_rows)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            check_data_root()
            os.replace(temporary, output_path)
        finally:
            temporary.unlink(missing_ok=True)
        output_hash = sha256_file(output_path)
        created = True
    return {
        "trial": trial["rel"],
        "row_count": len(rows),
        "detection_count": transformed_count,
        "raw_sha256": sha256_file(raw_path),
        "upright_sha256": output_hash,
        "created": created,
    }


def _read_detections(path: Path) -> list[dict]:
    observations = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            for item in json.loads(row["detections_json"]):
                observations.append({
                    **item,
                    "capture_monotonic_time_ns": int(row["capture_monotonic_time_ns"]),
                    "frame_sequence": int(row["frame_sequence"]),
                    "image_file": row["image_file"],
                })
    return observations


def _pose_equivalence(trials: list[dict], upright: dict, objects: dict) -> dict:
    camera = upright["head_camera_upright"]
    k = np.array([[camera["fx"], 0.0, camera["cx"]], [0.0, camera["fy"], camera["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.asarray(camera["dist"], dtype=np.float64)
    object_specs = objects["objects"]
    position_errors_mm = []
    rotation_errors_deg = []
    solve_failures = 0
    count = 0
    for trial in trials:
        check_data_root()
        raw = _read_detections(trial["path"] / RAW_NAME)
        upright_rows = _read_detections(trial["path"] / UPRIGHT_NAME)
        if len(raw) != len(upright_rows):
            raise UprightError(f"detection count changed during conversion: {trial['rel']}")
        for old, new in zip(raw, upright_rows):
            count += 1
            name = str(new["object_id"])
            size = float(object_specs[name]["tag_size_m"])
            corners = np.asarray(new["corners_px"], dtype=np.float64).reshape(4, 2)
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                tag_corners(size), corners, k, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if not ok or not len(rvecs):
                solve_failures += 1
                continue
            target_p = np.asarray(new["p"], dtype=np.float64)
            target_r = quat_wxyz_to_matrix(np.asarray(new["q_wxyz"], dtype=np.float64))
            candidates = []
            for rvec, tvec in zip(rvecs, tvecs):
                candidate_r, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
                candidate_p = np.asarray(tvec, dtype=np.float64).reshape(3)
                p_error_mm = float(np.linalg.norm(candidate_p - target_p) * 1000.0)
                r_error_deg = math.degrees(rotation_distance(target_r, candidate_r))
                candidates.append((math.hypot(p_error_mm / 0.1, r_error_deg / 0.01), p_error_mm, r_error_deg))
            _, p_error, r_error = min(candidates)
            position_errors_mm.append(p_error)
            rotation_errors_deg.append(r_error)
    if not position_errors_mm:
        raise UprightError("no successful solvePnPGeneric comparisons")
    p50 = float(np.percentile(position_errors_mm, 50))
    r50 = float(np.percentile(rotation_errors_deg, 50))
    return {
        "observation_count": count,
        "solved_count": len(position_errors_mm),
        "solve_failure_count": solve_failures,
        "position_difference_mm_p50_p90_max": [float(v) for v in np.percentile(position_errors_mm, [50, 90, 100])],
        "rotation_difference_deg_p50_p90_max": [float(v) for v in np.percentile(rotation_errors_deg, [50, 90, 100])],
        "gate": {"position_p50_mm_max": 0.1, "rotation_p50_deg_max": 0.01, "passed": p50 <= 0.1 and r50 <= 0.01},
    }


def _image_reextract(trial: dict, camera: dict, tags: dict, family: str, expected: list[dict]) -> dict:
    from reextract_head_apriltags import extract_frame

    passes = detection_passes(family)
    expected_by_frame_tag = {
        (item["capture_monotonic_time_ns"], int(item["tag_id"])): np.asarray(item["corners_px"], dtype=np.float64).reshape(4, 2)
        for item in expected
    }
    matched = 0
    corner_errors = []
    index_path = trial["path"] / "images_index.csv"
    with index_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("camera") != "head":
                continue
            check_data_root()
            image_path = trial["path"] / row["file"]
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (480, 1280):
                raise UprightError(f"failed to decode expected restored 1280x480 image: {image_path}")
            crop = image[:, 640:1280]
            poses = extract_frame(crop, camera, tags, family, passes)
            t_ns = int(row["capture_monotonic_time_ns"])
            for pose in poses:
                key = (t_ns, int(pose["tag_id"]))
                expected_corners = expected_by_frame_tag.get(key)
                if expected_corners is None:
                    continue
                observed = np.asarray(pose["corners_px"], dtype=np.float64).reshape(4, 2)
                corner_errors.extend(np.linalg.norm(observed - expected_corners, axis=1).tolist())
                matched += 1
    expected_keys = set(expected_by_frame_tag)
    if not corner_errors:
        raise UprightError(f"no matched re-extracted corners in {trial['rel']}")
    return {
        "trial": trial["rel"],
        "expected_detection_count": len(expected),
        "matched_detection_count": matched,
        "unmatched_expected_detection_count": max(0, len(expected_keys) - matched),
        "corner_difference_px_p50_p90_max": [float(v) for v in np.percentile(corner_errors, [50, 90, 100])],
        "_corner_errors": corner_errors,
    }


def _sample_reextract(trials: list[dict], april: dict, upright: dict, objects: dict) -> dict:
    preflight = json.loads(U0_PATH.read_text(encoding="utf-8"))
    selected = [preflight["trials"][i]["trial"] for i in (0, len(preflight["trials"]) // 2, -1)]
    by_name = {trial["rel"]: trial for trial in trials}
    upright_camera = upright["head_camera_upright"]
    camera = {
        "width": 640, "height": 480,
        "fx": float(upright_camera["fx"]), "fy": float(upright_camera["fy"]),
        "cx": float(upright_camera["cx"]), "cy": float(upright_camera["cy"]),
        "dist": list(upright_camera["dist"]), "crop": None,
    }
    tags = {
        int(spec["tag_id"]): {"object_id": name, "size_m": float(spec["tag_size_m"])}
        for name, spec in objects["objects"].items()
    }
    results = []
    for name in selected:
        trial = by_name[name]
        expected = _read_detections(trial["path"] / UPRIGHT_NAME)
        results.append(_image_reextract(trial, camera, tags, april["family"], expected))
    all_errors = []
    for item in results:
        all_errors.extend(item.pop("_corner_errors"))
    aggregate = [float(v) for v in np.percentile(all_errors, [50, 90, 100])]
    passed = aggregate[0] <= 0.5
    return {
        "trial_names": selected,
        "trials": results,
        "corner_difference_px_p50_p90_max": aggregate,
        "gate": {"corner_difference_p50_px_max": 0.5, "passed": passed},
    }


def _live_comparison_note(trials: list[dict]) -> dict:
    """Compare exact-time live and offline head detections in the upright camera frame."""
    live_by_key: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    live_rows = 0
    for trial in trials:
        path = trial["path"] / "apriltag.csv"
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("camera") not in ("head_camera", "head") or not row.get("tag_id"):
                    continue
                tag_id = int(row["tag_id"])
                time_ns = int(row["capture_monotonic_time_ns"])
                p_live = S @ np.asarray([row["p_x"], row["p_y"], row["p_z"]], dtype=np.float64)
                r_live = S @ quat_wxyz_to_matrix(np.asarray([row["q_w"], row["q_x"], row["q_y"], row["q_z"]], dtype=np.float64))
                live_by_key.setdefault((time_ns, tag_id), []).append((p_live, r_live))
                live_rows += 1
    position_errors, rotation_errors = [], []
    match_count = 0
    for trial in trials:
        for item in _read_detections(trial["path"] / UPRIGHT_NAME):
            key = (int(item["capture_monotonic_time_ns"]), int(item["tag_id"]))
            for p_live, r_live in live_by_key.get(key, []):
                p_offline = np.asarray(item["p"], dtype=np.float64)
                r_offline = quat_wxyz_to_matrix(np.asarray(item["q_wxyz"], dtype=np.float64))
                position_errors.append(float(np.linalg.norm(p_live - p_offline) * 1000.0))
                rotation_errors.append(math.degrees(rotation_distance(r_live, r_offline)))
                match_count += 1
    return {
        "live_apriltag_rows_available": live_rows,
        "offline_live_same_capture_match_count": match_count,
        "offline_live_position_difference_mm_p50_p90_max": [float(v) for v in np.percentile(position_errors, [50, 90, 100])] if position_errors else [None, None, None],
        "offline_live_rotation_difference_deg_p50_p90_max": [float(v) for v in np.percentile(rotation_errors, [50, 90, 100])] if rotation_errors else [None, None, None],
        "comparison_frame": "S @ T_cam_tag applied in memory to live and offline values",
    }


def main() -> int:
    started = time.monotonic()
    check_data_root()
    trials = discover_trials()
    if len(trials) != EXPECTED_TRIAL_COUNT:
        raise UprightError(f"expected {EXPECTED_TRIAL_COUNT} trials, got {len(trials)}")
    preflight = json.loads(U0_PATH.read_text(encoding="utf-8"))
    rotation = json.loads(U1_PATH.read_text(encoding="utf-8"))
    if preflight.get("trial_count") != len(trials) or rotation.get("image_count") != preflight.get("total_head_jpegs"):
        raise UprightError("U0/U1 trial or image count mismatch")
    if SUMMARY_PATH.exists():
        raise UprightError(f"refusing to overwrite U2 result: {SUMMARY_PATH}")

    objects = yaml.safe_load(OBJECTS_CONFIG.read_text(encoding="utf-8"))
    april = yaml.safe_load((ROOT / "configs/perception/apriltag.yaml").read_text(encoding="utf-8"))
    upright = yaml.safe_load((ROOT / "configs/perception/head_camera_upright.yaml").read_text(encoding="utf-8"))
    per_trial = [_transform_trial(trial) for trial in trials]
    pose_check = _pose_equivalence(trials, upright, objects)
    image_check = _sample_reextract(trials, april, upright, objects)
    result = {
        "trial_count": len(trials),
        "worker_count": 1,
        "row_count": sum(item["row_count"] for item in per_trial),
        "detection_count": sum(item["detection_count"] for item in per_trial),
        "new_csv_count": sum(item["created"] for item in per_trial),
        "configuration_sha256": sha256_file(ROOT / "configs/perception/head_camera_upright.yaml"),
        "trials": per_trial,
        "pose_equivalence": pose_check,
        "image_reextract": image_check,
        "live_comparison": _live_comparison_note(trials),
        "wall_time_s": time.monotonic() - started,
    }
    OUTPUT_ROOT.joinpath("report").mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=SUMMARY_PATH.parent, prefix=".U2.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, SUMMARY_PATH)
    print(json.dumps({key: value for key, value in result.items() if key != "trials"}, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    if not pose_check["gate"]["passed"] or not image_check["gate"]["passed"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
