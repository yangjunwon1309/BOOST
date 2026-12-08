#!/usr/bin/env python3
"""Evaluate object orientation and placement from single head-tag observations."""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boost.perception.object_pose_graph.common import DATA_ROOT, OUTPUT_ROOT, check_data_root, discover_trials
from boost.perception.object_pose_graph.geometry import inverse, quat_wxyz_to_matrix, transform_from_quat
from boost.perception.object_pose_graph.kinematics import G1Dex1Kinematics, StateSeries


RAW_NAME = "apriltag_head_offline.csv"
UPRIGHT_NAME = "apriltag_head_offline_upright.csv"
OUTPUT_PATH = OUTPUT_ROOT / "report/U3_orientation_gate.r1.json"


def percentile(values, quantiles=(50, 90, 100)):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return [None for _ in quantiles]
    return [float(value) for value in np.percentile(values, quantiles)]


def observations(path: Path) -> list[dict]:
    result = []
    check_data_root()
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            for item in json.loads(row["detections_json"]):
                result.append({
                    **item,
                    "capture_monotonic_time_ns": int(row["capture_monotonic_time_ns"]),
                    "frame_sequence": int(row["frame_sequence"]),
                })
    return result


def pose_in_pelvis(item: dict, time_ns: int, kin: G1Dex1Kinematics, series: StateSeries,
                   t_parent_cam: np.ndarray, t_obj_tag: dict[str, np.ndarray]):
    placements = kin.at(series, int(time_ns))
    if placements is None:
        return None
    t_cam_tag = transform_from_quat(
        np.asarray(item["p"], dtype=np.float64),
        np.asarray(item["q_wxyz"], dtype=np.float64),
    )
    t_f_cam = placements["torso_link"] @ t_parent_cam
    return t_f_cam @ t_cam_tag @ inverse(t_obj_tag[str(item["object_id"])])


def collect_trial(trial: dict, objects: dict, camera: dict, sim: dict) -> dict:
    rel, path = trial["rel"], trial["path"]
    check_data_root()
    data = pd.read_csv(path / "data.csv")
    series = StateSeries.from_table(data)
    kin = G1Dex1Kinematics(ROOT, sim)
    ext = camera["head_camera"]["T_parent_cam"]
    t_parent_cam = transform_from_quat(np.asarray(ext["xyz_m"], dtype=np.float64), np.asarray(ext["quat_wxyz"], dtype=np.float64))
    t_obj_tag = {
        name: transform_from_quat(np.asarray(spec["T_obj_tag"]["xyz_m"], dtype=np.float64),
                                  np.asarray(spec["T_obj_tag"]["quat_wxyz"], dtype=np.float64))
        for name, spec in objects["objects"].items()
    }
    result = {mode: {name: {"poses": [], "up_cos": []} for name in objects["objects"]}
              for mode in ("before", "after")}
    by_time_tag = {mode: {} for mode in ("before", "after")}
    for mode, filename in (("before", RAW_NAME), ("after", UPRIGHT_NAME)):
        for item in observations(path / filename):
            name = str(item["object_id"])
            pose = pose_in_pelvis(item, item["capture_monotonic_time_ns"], kin, series, t_parent_cam, t_obj_tag)
            if pose is None:
                continue
            result[mode][name]["poses"].append(pose)
            result[mode][name]["up_cos"].append(float(pose[2, 2]))
            by_time_tag[mode][(item["capture_monotonic_time_ns"], name)] = (item, pose)

    first_static_time = None
    objects_pose_path = OUTPUT_ROOT / rel / "objects_pose.csv"
    if objects_pose_path.is_file():
        pose_rows = pd.read_csv(objects_pose_path)
        static = pose_rows[(pose_rows["parcel_orange_valid"] == 1) & (pose_rows["parcel_orange_source"] == "static")]
        if len(static):
            first_static_time = int(static.iloc[0]["t_row_ns"])
    parcel_initial = {}
    if first_static_time is not None:
        for mode in ("before", "after"):
            candidates = [
                (abs(int(time_ns) - first_static_time), int(time_ns), item, pose)
                for (time_ns, name), (item, pose) in by_time_tag[mode].items()
                if name == "parcel_orange"
            ]
            if candidates:
                offset, time_ns, _item, pose = min(candidates, key=lambda value: value[0])
                parcel_initial[mode] = {
                    "time_ns": time_ns,
                    "offset_from_first_static_row_ns": int(time_ns - first_static_time),
                    "position_pelvis_m": pose[:3, 3].tolist(),
                    "yaw_deg": math.degrees(math.atan2(float(pose[1, 0]), float(pose[0, 0]))),
                }
    box_summary = {}
    for mode in ("before", "after"):
        box = result[mode]["box"]["poses"]
        box_positions = np.asarray([pose[:3, 3] for pose in box], dtype=np.float64) if box else np.empty((0, 3))
        box_yaw = np.asarray([math.atan2(float(pose[1, 0]), float(pose[0, 0])) for pose in box], dtype=np.float64)
        box_median = np.median(box_positions, axis=0).tolist() if len(box_positions) else None
        yaw_center = math.atan2(float(np.mean(np.sin(box_yaw))), float(np.mean(np.cos(box_yaw)))) if len(box_yaw) else None
        box_summary[mode] = {
            "observation_count": len(box),
            "median_position_pelvis_m": box_median,
            "median_yaw_deg": float(math.degrees(yaw_center)) if yaw_center is not None else None,
        }
    return {
        "trial": rel,
        "observation_pose_count": {mode: {name: len(values["poses"]) for name, values in per_object.items()}
                                   for mode, per_object in result.items()},
        "up_cos": {mode: {name: values["up_cos"] for name, values in per_object.items()}
                   for mode, per_object in result.items()},
        "parcel_initial": parcel_initial,
        "box_median_by_mode": box_summary,
    }


def aggregate(trial_results: list[dict]) -> dict:
    modes, up_counts = {}, {}
    for mode in ("before", "after"):
        modes[mode] = {}
        up_counts[mode] = {}
        for name in ("box", "parcel_orange"):
            values = [value for trial in trial_results for value in trial["up_cos"][mode][name]]
            passes = [value >= math.cos(math.radians(20.0)) for value in values]
            modes[mode][name] = {
                "observation_count": len(values),
                "up_cos_z_p50_p90_min": percentile(values, (50, 90, 0)),
                "up_fraction": float(np.mean(passes)) if passes else None,
            }
            up_counts[mode][name] = {"passing": int(sum(passes)), "total": len(passes)}

    parcel_positions = {}
    parcel_y = {}
    for mode in ("before", "after"):
        rows = [(trial["trial"], trial["parcel_initial"][mode]) for trial in trial_results if mode in trial["parcel_initial"]]
        positions = np.asarray([row[1]["position_pelvis_m"] for row in rows], dtype=np.float64)
        ys = positions[:, 1] if len(positions) else np.asarray([])
        distances_to_median = np.linalg.norm(positions - np.median(positions, axis=0), axis=1) if len(positions) else []
        pairwise = pdist(positions) if len(positions) > 1 else []
        y_negative = [row[1]["position_pelvis_m"][1] < 0 for row in rows]
        yaws = np.asarray([row[1]["yaw_deg"] for row in rows], dtype=np.float64)
        parcel_positions[mode] = {
            "trial_count": len(rows),
            "trial_names_missing_static_sample": [trial["trial"] for trial in trial_results if mode not in trial["parcel_initial"]],
            "xyz_median_m": np.median(positions, axis=0).tolist() if len(positions) else None,
            "y_negative_fraction": float(np.mean(y_negative)) if y_negative else None,
            "distance_from_median_m_p50_p90_max": percentile(distances_to_median),
            "pairwise_distance_m_p50_p90_max": percentile(pairwise),
            "pairwise_distance_m_p90": float(np.percentile(pairwise, 90)) if len(pairwise) else None,
            "yaw_deg_p50_p90_min_max": percentile(yaws, (50, 90, 0)) + [float(np.max(yaws))] if len(yaws) else [None] * 4,
            "y_median_m": float(np.median(ys)) if len(ys) else None,
        }
        parcel_y[mode] = {
            "negative_count": int(sum(y_negative)),
            "trial_count": len(y_negative),
            "fraction": float(np.mean(y_negative)) if y_negative else None,
        }

    box_summary = {}
    for mode in ("before", "after"):
        box_rows = [trial["box_median_by_mode"][mode] for trial in trial_results if trial["box_median_by_mode"][mode]["median_position_pelvis_m"] is not None]
        box_positions = np.asarray([row["median_position_pelvis_m"] for row in box_rows], dtype=np.float64)
        box_yaws = np.asarray([row["median_yaw_deg"] for row in box_rows], dtype=np.float64)
        box_position_distance = np.linalg.norm(box_positions - np.median(box_positions, axis=0), axis=1) if len(box_positions) else []
        pairwise_box = pdist(box_positions) if len(box_positions) > 1 else []
        pairwise_yaw = []
        for i in range(len(box_yaws)):
            for j in range(i + 1, len(box_yaws)):
                delta = abs(float(box_yaws[i] - box_yaws[j])) % 360.0
                pairwise_yaw.append(min(delta, 360.0 - delta))
        box_summary[mode] = {
            "trial_count": len(box_positions),
            "trial_median_position_m": np.median(box_positions, axis=0).tolist() if len(box_positions) else None,
            "distance_from_overall_median_m_p50_p90_max": percentile(box_position_distance),
            "pairwise_trial_distance_m_p50_p90_max": percentile(pairwise_box),
            "pairwise_yaw_difference_deg_p50_p90_max": percentile(pairwise_yaw),
            "expected_median_distance_m_max": 0.020,
        }
    up_gate_passed = all(modes["after"][name]["up_fraction"] is not None and modes["after"][name]["up_fraction"] >= 0.90 for name in ("box", "parcel_orange"))
    parcel_y_gate_passed = parcel_y["after"]["fraction"] is not None and parcel_y["after"]["fraction"] >= 0.90
    return {
        "object_plus_z_up": modes,
        "object_plus_z_up_counts": up_counts,
        "parcel_first_static": parcel_positions,
        "parcel_y_negative": parcel_y,
        "box_stability": box_summary,
        "gates": {
            "object_plus_z_up_fraction_min": 0.90,
            "parcel_y_negative_fraction_min": 0.90,
            "parcel_pairwise_distance_p90_m_max_expected": 0.30,
            "upright_passed": bool(up_gate_passed),
            "parcel_y_passed": bool(parcel_y_gate_passed),
            "stop_required": not (up_gate_passed and parcel_y_gate_passed),
        },
    }


def main() -> int:
    started = time.monotonic()
    check_data_root()
    trials = discover_trials()
    if len(trials) != 101:
        raise RuntimeError(f"expected 101 trials, got {len(trials)}")
    objects = yaml.safe_load((ROOT / "configs/perception/objects.yaml").read_text(encoding="utf-8"))
    camera = yaml.safe_load((ROOT / "configs/perception/camera_extrinsics.yaml").read_text(encoding="utf-8"))
    sim = yaml.safe_load((ROOT / "configs/sim/mujoco_dex1.yaml").read_text(encoding="utf-8"))
    results = [collect_trial(trial, objects, camera, sim) for trial in trials]
    result = {"trial_count": len(trials), "worker_count": 1, "results": results,
              "summary": aggregate(results), "wall_time_s": time.monotonic() - started}
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_PATH.exists():
        raise RuntimeError(f"refusing to overwrite {OUTPUT_PATH}")
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "results"}, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 3 if result["summary"]["gates"]["stop_required"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
