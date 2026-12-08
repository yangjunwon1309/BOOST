#!/usr/bin/env python3
"""Re-evaluate static head-tag orientation after the tag-frame sign correction."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boost.perception.object_pose_graph.common import OUTPUT_ROOT, check_data_root, discover_trials
from boost.perception.object_pose_graph.geometry import inverse, transform_from_quat
from boost.perception.object_pose_graph.kinematics import G1Dex1Kinematics, StateSeries


UPRIGHT_NAME = "apriltag_head_offline_upright.csv"
OUTPUT_PATH = OUTPUT_ROOT / "report/U3_continue6.json"
GRIP_MARGIN_NS = 500_000_000
UP_THRESHOLD = math.cos(math.radians(20.0))
OLD_QUAT = {
    "box": [0.0, 1.0, 0.0, 0.0],
    "parcel_orange": [0.0046, 0.7073, 0.7069, -0.0076],
}


def percentiles(values, q=(50, 90, 100)):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return [float(value) for value in np.percentile(values, q)] if len(values) else [None] * len(q)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_observations(path: Path) -> list[dict]:
    values = []
    check_data_root()
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            for item in json.loads(row["detections_json"]):
                values.append({**item, "t_img_ns": int(row["capture_monotonic_time_ns"])})
    return values


def _static_mask(times: np.ndarray, static_rows: np.ndarray, aligned_ns: int, events: list[dict]) -> tuple[bool, bool]:
    index = int(np.searchsorted(times, aligned_ns, side="left"))
    candidates = [candidate for candidate in (index - 1, index) if 0 <= candidate < len(times)]
    if not candidates:
        return False, False
    row_index = min(candidates, key=lambda candidate: abs(int(times[candidate]) - aligned_ns))
    static = bool(static_rows[row_index])
    if not static:
        return False, False
    in_grip_window = False
    for event in events:
        tc = int(event["t_c_ns"])
        te = event.get("t_e_ns")
        # Events with no detected engagement use release as the end of their closed phase.
        end = int(te) if te is not None else int(event["t_r_ns"])
        if tc - GRIP_MARGIN_NS <= aligned_ns <= end + GRIP_MARGIN_NS:
            in_grip_window = True
            break
    return not in_grip_window, in_grip_window


def _pose(item: dict, time_ns: int, kin: G1Dex1Kinematics, series: StateSeries,
          t_parent_cam: np.ndarray, t_obj_tag: dict[str, np.ndarray]):
    placements = kin.at(series, int(time_ns))
    if placements is None:
        return None
    t_cam_tag = transform_from_quat(np.asarray(item["p"], dtype=np.float64), np.asarray(item["q_wxyz"], dtype=np.float64))
    t_f_cam = placements["torso_link"] @ t_parent_cam
    return t_f_cam @ t_cam_tag @ inverse(t_obj_tag[str(item["object_id"])])


def _tag_transform(spec: dict, quaternion: list[float]) -> np.ndarray:
    return transform_from_quat(np.asarray(spec["T_obj_tag"]["xyz_m"], dtype=np.float64), np.asarray(quaternion, dtype=np.float64))


def collect_trial(trial: dict, objects: dict, camera: dict, sim: dict, delta_ns: int) -> dict:
    check_data_root()
    rel, path = trial["rel"], trial["path"]
    table = pd.read_csv(path / "data.csv")
    series = StateSeries.from_table(table)
    pose_rows = pd.read_csv(OUTPUT_ROOT / rel / "objects_pose.csv")
    pose_times = pd.to_numeric(pose_rows["t_row_ns"], errors="coerce").to_numpy(dtype=np.int64)
    static_by_object = {
        name: (pd.to_numeric(pose_rows[f"{name}_valid"], errors="coerce").to_numpy(dtype=np.int64) == 1)
        & (pose_rows[f"{name}_source"].astype(str).to_numpy() == "static")
        for name in objects["objects"]
    }
    kin = G1Dex1Kinematics(ROOT, sim)
    ext = camera["head_camera"]["T_parent_cam"]
    t_parent_cam = transform_from_quat(np.asarray(ext["xyz_m"], dtype=np.float64), np.asarray(ext["quat_wxyz"], dtype=np.float64))
    p4 = json.loads((OUTPUT_ROOT / rel / "grasp_segments.json").read_text(encoding="utf-8"))
    events = p4["grasp_segments"]
    tags = {
        "before": {name: _tag_transform(spec, OLD_QUAT[name]) for name, spec in objects["objects"].items()},
        "after": {name: _tag_transform(spec, spec["T_obj_tag"]["quat_wxyz"]) for name, spec in objects["objects"].items()},
    }
    per_mode = {mode: {name: [] for name in objects["objects"]} for mode in ("before", "after")}
    counts = {name: {"static_candidate": 0, "excluded_grip_window": 0, "used": 0, "fk_unavailable": 0} for name in objects["objects"]}
    observations = load_observations(path / UPRIGHT_NAME)
    for item in observations:
        name = str(item["object_id"])
        aligned_ns = int(item["t_img_ns"]) - int(delta_ns)
        accepted, in_grip = _static_mask(pose_times, static_by_object[name], aligned_ns, events)
        if in_grip:
            counts[name]["static_candidate"] += 1
            counts[name]["excluded_grip_window"] += 1
            continue
        if not accepted:
            continue
        counts[name]["static_candidate"] += 1
        for mode in ("before", "after"):
            pose = _pose(item, aligned_ns, kin, series, t_parent_cam, tags[mode])
            if pose is None:
                if mode == "after":
                    counts[name]["fk_unavailable"] += 1
                continue
            if mode == "after":
                counts[name]["used"] += 1
            per_mode[mode][name].append({
                "time_ns": int(item["t_img_ns"]),
                "position_m": pose[:3, 3].tolist(),
                "up_axis": pose[:3, 2].tolist(),
                "up_z": float(pose[2, 2]),
                "yaw_deg": math.degrees(math.atan2(float(pose[1, 0]), float(pose[0, 0]))),
            })
    return {"trial": rel, "counts": counts, "observations": per_mode}


def _summarize(trials: list[dict]) -> dict:
    result = {"before": {}, "after": {}}
    for mode in ("before", "after"):
        for name in ("box", "parcel_orange"):
            values = [item for trial in trials for item in trial["observations"][mode][name]]
            up_z = np.asarray([item["up_z"] for item in values], dtype=np.float64)
            angles = np.degrees(np.arccos(np.clip(up_z, -1.0, 1.0)))
            entry = {
                "observation_count": len(values),
                "up_z_p50_p90_min": percentiles(up_z, (50, 90, 0)),
                "up_fraction_angle_le_20_deg": float(np.mean(angles <= 20.0)) if len(angles) else None,
                "up_fraction_angle_le_30_deg": float(np.mean(angles <= 30.0)) if len(angles) else None,
                "mean_up_axis": None,
                "mean_up_axis_tilt_deg": None,
                "mean_up_axis_pitch_xz_deg": None,
                "mean_up_axis_roll_yz_deg": None,
                "position_median_pelvis_m": None,
                "yaw_deg_p50_p90_min_max": None,
            }
            if len(values):
                axes = np.asarray([item["up_axis"] for item in values], dtype=np.float64)
                mean_axis = np.mean(axes, axis=0)
                mean_axis /= np.linalg.norm(mean_axis)
                entry["mean_up_axis"] = mean_axis.tolist()
                entry["mean_up_axis_tilt_deg"] = math.degrees(math.acos(float(np.clip(mean_axis[2], -1.0, 1.0))))
                entry["mean_up_axis_pitch_xz_deg"] = math.degrees(math.atan2(float(mean_axis[0]), float(mean_axis[2])))
                entry["mean_up_axis_roll_yz_deg"] = math.degrees(math.atan2(float(mean_axis[1]), float(mean_axis[2])))
                entry["position_median_pelvis_m"] = np.median(np.asarray([item["position_m"] for item in values]), axis=0).tolist()
                entry["yaw_deg_p50_p90_min_max"] = percentiles([item["yaw_deg"] for item in values], (50, 90, 0)) + [float(max(item["yaw_deg"] for item in values))]
            result[mode][name] = entry
    box_passed = result["after"]["box"]["up_fraction_angle_le_20_deg"] is not None and result["after"]["box"]["up_fraction_angle_le_20_deg"] >= 0.90
    parcel_median = result["after"]["parcel_orange"]["up_z_p50_p90_min"][0]
    parcel_passed = parcel_median is not None and parcel_median > 0.0
    return {
        "by_mode": result,
        "gates": {
            "box_up_angle_le_20_fraction_min": 0.90,
            "box_passed": bool(box_passed),
            "parcel_up_z_median_gt_zero": parcel_passed,
            "parcel_passed": bool(parcel_passed),
            "stop_required": not (box_passed and parcel_passed),
        },
    }


def _cad_checks(objects: dict) -> dict:
    rows = {}
    for name, spec in objects["objects"].items():
        cad = Path(spec["cad_path"])
        if not cad.is_absolute():
            cad = ROOT / cad
        if not cad.is_file():
            cad = Path("/media/yjw/Extreme SSD") / spec["cad_path"]
        mesh = trimesh.load(cad, force="mesh", process=False)
        center = np.asarray(spec["T_obj_tag"]["xyz_m"], dtype=np.float64).reshape(1, 3)
        closest, distance, face_id = trimesh.proximity.closest_point_naive(mesh, center)
        tag_rotation = transform_from_quat(np.zeros(3), np.asarray(spec["T_obj_tag"]["quat_wxyz"], dtype=np.float64))[:3, :3]
        tag_normal = tag_rotation[:, 2]
        surface_normal = np.asarray(mesh.face_normals[int(face_id[0])], dtype=np.float64)
        angle = math.degrees(math.acos(float(np.clip(tag_normal @ surface_normal, -1.0, 1.0))))
        rows[name] = {
            "cad_path": str(cad),
            "sha256": file_sha256(cad),
            "bbox_m": (mesh.bounds[1] - mesh.bounds[0]).tolist(),
            "tag_center_to_surface_mm": float(distance[0] * 1000.0),
            "tag_front_normal_to_surface_normal_deg": angle,
            "nearest_surface_point_object_m": closest[0].tolist(),
            "quaternion_norm": float(np.linalg.norm(spec["T_obj_tag"]["quat_wxyz"])),
            "tag_z_dot_object_z": float(tag_normal[2]),
        }
    return rows


def main() -> int:
    start = time.monotonic()
    check_data_root()
    trials = discover_trials()
    if len(trials) != 101:
        raise RuntimeError(f"expected 101 trials, got {len(trials)}")
    objects = yaml.safe_load((ROOT / "configs/perception/objects.yaml").read_text(encoding="utf-8"))
    camera = yaml.safe_load((ROOT / "configs/perception/camera_extrinsics.yaml").read_text(encoding="utf-8"))
    sim = yaml.safe_load((ROOT / "configs/sim/mujoco_dex1.yaml").read_text(encoding="utf-8"))
    delta = json.loads((OUTPUT_ROOT / "delta.json").read_text(encoding="utf-8"))["result"]["delta_ns"]
    if delta is None:
        raise RuntimeError("existing continue5 delta.json does not contain delta_ns")
    per_trial = [collect_trial(trial, objects, camera, sim, int(delta)) for trial in trials]
    result = {
        "stage": "U3 continue6",
        "trial_count": len(trials),
        "worker_count": 1,
        "delta_ns_used_for_static_assignment": int(delta),
        "static_rule": "existing objects_pose.csv source=static, then exclude [t_c-0.5s, t_e+0.5s]; t_r used when t_e is missing",
        "grip_margin_ns": GRIP_MARGIN_NS,
        "results": per_trial,
        "summary": _summarize(per_trial),
        "cad_checks": _cad_checks(objects),
        "wall_time_s": time.monotonic() - start,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_PATH.exists():
        raise RuntimeError(f"refusing to overwrite {OUTPUT_PATH}")
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "results"}, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 3 if result["summary"]["gates"]["stop_required"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
