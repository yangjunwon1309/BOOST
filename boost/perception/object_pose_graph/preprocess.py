from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    DATA_ROOT,
    LIVE_TAG_FILE,
    OFFLINE_TAG_FILE,
    EXPECTED_TRIAL_COUNT,
    OBJECTS_CONFIG,
    OUTPUT_ROOT,
    InputError,
    check_data_root,
    discover_trials,
    input_entry,
    load_or_create_manifest,
    load_yaml,
    percentiles,
    read_json,
    stage_done,
    trial_output,
    verify_manifest,
    write_stage_done,
)
from .geometry import quat_wxyz_to_matrix, rotation_distance


S_HEAD_180 = np.diag([-1.0, -1.0, 1.0])


def _csv(path: Path) -> pd.DataFrame:
    check_data_root()
    try:
        return pd.read_csv(path)
    except OSError as exc:
        raise InputError(f"SSD I/O error reading {path}: {exc}") from exc


def _numeric(table: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(table[name], errors="coerce").to_numpy(dtype=np.float64)


def _tag_counts(path: Path, objects: dict, april_cfg: dict, live_path: Path) -> dict:
    expected = {int(spec["tag_id"]): (name, float(spec["tag_size_m"])) for name, spec in objects.items()}
    april_sizes = {int(k): float(v["size_m"]) for k, v in april_cfg["tags"].items()}
    offline = _csv(path / OFFLINE_TAG_FILE)
    detections: list[dict] = []
    object_counts = Counter()
    pass_counts: dict[str, Counter] = defaultdict(Counter)
    reproj: dict[str, list[float]] = defaultdict(list)
    for row in offline.itertuples(index=False):
        if str(row.camera) != "head_camera":
            continue
        try:
            items = json.loads(row.detections_json)
        except (TypeError, json.JSONDecodeError) as exc:
            raise InputError(f"invalid detections_json in {path / OFFLINE_TAG_FILE}: {exc}") from exc
        if not isinstance(items, list):
            raise InputError(f"detections_json is not a list in {path / OFFLINE_TAG_FILE}")
        for item in items:
            tag_id = int(item["tag_id"])
            if tag_id not in expected:
                raise InputError(f"unexpected tag_id={tag_id} in {path / OFFLINE_TAG_FILE}")
            name, size = expected[tag_id]
            if str(item.get("object_id")) != name:
                raise InputError(f"offline tag mapping mismatch in {path.name}: {tag_id}={item.get('object_id')} expected {name}")
            if abs(float(item.get("size_m", -1)) - size) > 1e-9 or abs(april_sizes.get(tag_id, -100) - size) > 1e-9:
                raise InputError(f"tag_size_m mismatch for tag {tag_id} in {path.name}")
            if len(item.get("corners_px", [])) != 4 or len(item.get("p", [])) != 3 or len(item.get("q_wxyz", [])) != 4:
                raise InputError(f"malformed offline observation for tag {tag_id} in {path.name}")
            item = dict(item)
            item["tag_id"] = tag_id
            item["t_img_ns"] = int(row.capture_monotonic_time_ns)
            item["frame_seq"] = int(row.frame_sequence)
            detections.append(item)
            object_counts[name] += 1
            pass_counts[name][str(item.get("detection_pass", ""))] += 1
            reproj[name].append(float(item["reproj_px"]))
    by_object = {}
    for tag_id, (name, _) in expected.items():
        total = sum(pass_counts[name].values())
        by_object[name] = {
            "tag_id": tag_id,
            "detections": int(object_counts[name]),
            "detection_pass_counts": dict(pass_counts[name]),
            "detection_pass_fraction": {
                key: (float(value / total) if total else None) for key, value in sorted(pass_counts[name].items())
            },
            "reproj_px_p50_p90_max": percentiles(reproj[name]),
            "reproj_px_values": reproj[name],
        }

    live = _csv(live_path)
    live_by_key = {}
    live_detection_counts = Counter()
    for row in live.itertuples(index=False):
        if pd.isna(row.tag_id):
            continue
        camera = str(row.camera)
        tag_id = int(row.tag_id)
        live_detection_counts[(camera, tag_id)] += 1
        if camera not in ("head_camera", "head"):
            continue
        key = (int(row.capture_monotonic_time_ns), tag_id)
        live_by_key.setdefault(key, []).append(row)
    position_errors, rotation_errors = [], []
    match_count = 0
    for item in detections:
        for live_row in live_by_key.get((item["t_img_ns"], item["tag_id"]), []):
            p_live = S_HEAD_180 @ np.array([live_row.p_x, live_row.p_y, live_row.p_z], dtype=np.float64)
            q_live = np.array([live_row.q_w, live_row.q_x, live_row.q_y, live_row.q_z], dtype=np.float64)
            p_offline = np.asarray(item["p"], dtype=np.float64)
            r_live = S_HEAD_180 @ quat_wxyz_to_matrix(q_live)
            r_offline = quat_wxyz_to_matrix(np.asarray(item["q_wxyz"], dtype=np.float64))
            position_errors.append(float(np.linalg.norm(p_live - p_offline) * 1000.0))
            rotation_errors.append(math.degrees(rotation_distance(r_live, r_offline)))
            match_count += 1
    return {
        "head_rows": int((offline["camera"].astype(str) == "head_camera").sum()),
        "offline_detection_count": int(len(detections)),
        "by_object": by_object,
        "live_detection_counts": {f"{camera}:{tag_id}": int(count) for (camera, tag_id), count in sorted(live_detection_counts.items())},
        "offline_live_same_capture_match_count": match_count,
        "offline_live_position_difference_mm_p50_p90_max": percentiles(position_errors, (50, 90, 100)),
        "offline_live_rotation_difference_deg_p50_p90_max": percentiles(rotation_errors, (50, 90, 100)),
        "offline_live_position_difference_mm_values": position_errors,
        "offline_live_rotation_difference_deg_values": rotation_errors,
    }


def _trial_p0(trial: dict, objects: dict, april_cfg: dict) -> dict:
    rel, path = trial["rel"], trial["path"]
    check_data_root()
    if trial["missing"]:
        return {"trial": rel, "excluded": True, "missing": trial["missing"]}
    data = _csv(path / "data.csv")
    index = _csv(path / "images_index.csv")
    if "head_capture_monotonic_time_ns" in index.columns:
        head = index[index["camera"].astype(str).isin(("head", "head_camera"))]
    else:
        head = index[index["camera"].astype(str).isin(("head", "head_camera"))]
    row_time = _numeric(data, "recorded_monotonic_ns")
    row_interval_ms = np.diff(row_time) / 1e6
    sequence = pd.to_numeric(head["sequence"], errors="coerce").to_numpy(dtype=np.float64)
    capture = pd.to_numeric(head["capture_monotonic_time_ns"], errors="coerce").to_numpy(dtype=np.float64)
    receive = pd.to_numeric(head["receive_monotonic_ns"], errors="coerce").to_numpy(dtype=np.float64)
    frame_interval_ms = np.diff(capture) / 1e6
    frame_gaps = np.diff(sequence)
    receive_delay_ms = (receive - capture) / 1e6
    delay_percentiles = percentiles(receive_delay_ms, (50, 90, 100))
    if any(value is None or value < 0 or value > 100 for value in delay_percentiles[:2]):
        raise InputError(f"head receive-capture delay outside 0-100 ms in {rel}: {delay_percentiles}")

    required_valid = [
        "robot_state_valid", "dex1_left_valid", "dex1_right_valid",
        "dex1_left_cmd_valid", "dex1_right_cmd_valid", "left_wrist_valid", "right_wrist_valid",
    ]
    validity = {}
    for name in required_valid:
        vals = _numeric(data, name)
        validity[name] = float(np.nanmean(vals)) if np.isfinite(vals).any() else None
    rv = _numeric(data, "robot_state_valid") == 1
    lv = _numeric(data, "dex1_left_valid") == 1
    rv2 = _numeric(data, "dex1_right_valid") == 1

    image_dir = path / "images"
    image_count = 0
    image_bytes = 0
    head_image_count = 0
    head_image_bytes = 0
    for image_row in head.itertuples(index=False):
        check_data_root()
        image_path = path / str(image_row.file)
        try:
            stat = image_path.stat()
        except OSError as exc:
            raise InputError(f"head image metadata read failed: {image_path}: {exc}") from exc
        head_image_count += 1
        head_image_bytes += stat.st_size
    try:
        for file_path in image_dir.rglob("*"):
            if file_path.is_file():
                stat = file_path.stat()
                image_count += 1
                image_bytes += stat.st_size
    except OSError as exc:
        raise InputError(f"image directory metadata read failed for {rel}: {exc}") from exc

    # The observation and live files are only parsed here; JPEG contents stay unread until overlays.
    tag_stats = _tag_counts(path, objects, april_cfg, path / LIVE_TAG_FILE)
    return {
        "trial": rel,
        "excluded": False,
        "rows": int(len(data)),
        "row_interval_ms_p50_p90_max": percentiles(row_interval_ms, (50, 90, 100)),
        "valid_fraction": validity,
        "row_valid_fraction": float(np.mean(rv & lv & rv2)) if len(data) else None,
        "head_frame_count": int(len(head)),
        "head_capture_interval_ms_p50_max": percentiles(frame_interval_ms, (50, 100)),
        "head_sequence_gap_count": int(np.nansum(np.maximum(frame_gaps - 1, 0))),
        "head_receive_capture_delay_ms_p50_p90_max": delay_percentiles,
        "image_count": image_count,
        "image_bytes": image_bytes,
        "head_image_count": head_image_count,
        "head_image_bytes": head_image_bytes,
        "offline_tags": tag_stats,
    }


def run_p0() -> dict:
    check_data_root()
    manifest = load_or_create_manifest()
    verify_manifest(manifest)
    objects_cfg = load_yaml(OBJECTS_CONFIG)
    april_cfg = load_yaml(Path(__file__).resolve().parents[3] / "configs/perception/apriltag.yaml")
    trials = discover_trials()
    results = {}
    for trial in trials:
        check_data_root()
        rel = trial["rel"]
        if stage_done("P0", rel, manifest):
            results[rel] = read_json(trial_output(rel) / "P0.done.json")["result"]
            continue
        result = _trial_p0(trial, objects_cfg["objects"], april_cfg)
        write_stage_done("P0", rel, manifest, result)
        results[rel] = result
    return {"trial_count": len(trials), "expected_trial_count": EXPECTED_TRIAL_COUNT, "results": results}
