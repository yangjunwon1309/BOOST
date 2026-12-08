#!/usr/bin/env python3
"""Run continue6's supplementary checks against the saved U3 observation set."""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boost.perception.object_pose_graph.common import OUTPUT_ROOT, check_data_root, discover_trials
from boost.perception.object_pose_graph.geometry import inverse, quat_wxyz_to_matrix, transform, transform_from_quat
from boost.perception.object_pose_graph.kinematics import G1Dex1Kinematics, StateSeries
from boost.perception.object_pose_graph.stages import tag_corners


U3_PATH = OUTPUT_ROOT / "report/U3_continue6.json"
OUTPUT_PATH = OUTPUT_ROOT / "report/U3_continue6_checks.json"
U3_STATIC_ANGLE_LIMIT_DEG = 30.0
UP_ANGLE_LIMIT_DEG = 20.0


def pstats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return [float(value) for value in np.percentile(values, [50, 90, 100])] if len(values) else [None, None, None]


def signed_angle(value: float) -> float:
    return float((value + 180.0) % 360.0 - 180.0)


def pose_from_item(item: dict, time_ns: int, kin: G1Dex1Kinematics, series: StateSeries,
                   t_parent_cam: np.ndarray, t_obj_tag: np.ndarray) -> np.ndarray | None:
    placements = kin.at(series, int(time_ns))
    if placements is None:
        return None
    t_cam_tag = transform_from_quat(np.asarray(item["p"], dtype=np.float64), np.asarray(item["q_wxyz"], dtype=np.float64))
    return placements["torso_link"] @ t_parent_cam @ t_cam_tag @ inverse(t_obj_tag)


def _yaw_supplement(u3: dict) -> dict:
    result = {}
    for name, target in (("box", 0.0), ("parcel_orange", 180.0)):
        before, after, errors, deltas = [], [], [], []
        for trial in u3["results"]:
            a = trial["observations"]["before"][name]
            b = trial["observations"]["after"][name]
            if len(a) != len(b):
                raise RuntimeError(f"saved U3 before/after sample count differs: {trial['trial']} {name}")
            for old, new in zip(a, b):
                if old["time_ns"] != new["time_ns"]:
                    raise RuntimeError(f"saved U3 before/after timestamps differ: {trial['trial']} {name}")
                raw = float(new["yaw_deg"] - old["yaw_deg"])
                delta = raw % 360.0
                deltas.append(delta)
                before.append(float(old["yaw_deg"]))
                after.append(float(new["yaw_deg"]))
                errors.append(signed_angle(raw - target))
        # Keep modulo values in the neighborhood of the expected angle for meaningful
        # p50/p90/max while retaining the literal modulo range in the result below.
        centered = [target + signed_angle(value - target) for value in deltas]
        result[name] = {
            "expected_delta_deg": target,
            "observation_count": len(deltas),
            "delta_mod_360_centered_at_expected_p50_p90_max_deg": pstats(centered),
            "absolute_error_from_expected_p50_p90_max_deg": pstats(np.abs(errors)),
            "raw_delta_mod_360_min_max_deg": [float(np.min(deltas)), float(np.max(deltas))] if deltas else [None, None],
            "within_0_1_deg_count": int(sum(abs(value) <= 0.1 for value in errors)),
            "within_0_1_deg_fraction": float(np.mean(np.abs(errors) <= 0.1)) if errors else None,
        }
    return result


def _row_and_pose_data(trial: dict, objects: dict, camera: dict, sim: dict):
    rel, path = trial["rel"], trial["path"]
    table = pd.read_csv(path / "data.csv")
    series = StateSeries.from_table(table)
    kin = G1Dex1Kinematics(ROOT, sim)
    ext = camera["head_camera"]["T_parent_cam"]
    t_parent_cam = transform_from_quat(np.asarray(ext["xyz_m"], dtype=np.float64), np.asarray(ext["quat_wxyz"], dtype=np.float64))
    obj_tag = {
        name: transform_from_quat(np.asarray(spec["T_obj_tag"]["xyz_m"], dtype=np.float64), np.asarray(spec["T_obj_tag"]["quat_wxyz"], dtype=np.float64))
        for name, spec in objects["objects"].items()
    }
    by_time_tag = {}
    with (path / "apriltag_head_offline_upright.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            t_ns = int(row["capture_monotonic_time_ns"])
            for item in json.loads(row["detections_json"]):
                by_time_tag[(t_ns, int(item["tag_id"]))] = item
    return kin, series, t_parent_cam, obj_tag, by_time_tag


def _second_ippe_check(u3: dict, trials_by_rel: dict, objects: dict, camera: dict, april: dict, sim: dict) -> dict:
    cam = april["head_camera_upright"]
    k = np.array([[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.asarray(cam["dist"], dtype=np.float64)
    spec = objects["objects"]["box"]
    size = float(spec["tag_size_m"])
    angles = []
    no_second = 0
    missing_detection = 0
    considered = 0
    per_trial = {}
    for trial_data in u3["results"]:
        rel = trial_data["trial"]
        trial = trials_by_rel[rel]
        kin, series, t_parent_cam, obj_tag, observations = _row_and_pose_data(trial, objects, camera, sim)
        delta_ns = int(json.loads((OUTPUT_ROOT / rel / "object_fit.json").read_text(encoding="utf-8"))["delta_ns"])
        trial_angles = []
        for value in trial_data["observations"]["after"]["box"]:
            current_angle = math.degrees(math.acos(float(np.clip(value["up_z"], -1.0, 1.0))))
            if current_angle <= U3_STATIC_ANGLE_LIMIT_DEG:
                continue
            considered += 1
            item = observations.get((int(value["time_ns"]), int(spec["tag_id"])))
            if item is None:
                missing_detection += 1
                continue
            corners = np.asarray(item["corners_px"], dtype=np.float64).reshape(4, 2)
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(tag_corners(size), corners, k, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok or len(rvecs) < 2:
                no_second += 1
                continue
            rotation, _ = cv2.Rodrigues(np.asarray(rvecs[1], dtype=np.float64))
            t_cam_tag_second = transform(np.asarray(tvecs[1], dtype=np.float64).reshape(3), rotation)
            aligned_ns = int(value["time_ns"]) - delta_ns
            placements = kin.at(series, aligned_ns)
            if placements is None:
                continue
            t_f_obj = placements["torso_link"] @ t_parent_cam @ t_cam_tag_second @ inverse(obj_tag["box"])
            axis = t_f_obj[:3, 2]
            angle = math.degrees(math.acos(float(np.clip(axis[2] / np.linalg.norm(axis), -1.0, 1.0))))
            angles.append(angle)
            trial_angles.append(angle)
        if trial_angles:
            per_trial[rel] = {"count": len(trial_angles), "fraction_le_20_deg": float(np.mean(np.asarray(trial_angles) <= UP_ANGLE_LIMIT_DEG)), "angle_deg_p50_p90_max": pstats(trial_angles)}
    return {
        "selection": "saved U3 after box observations with angle >30 deg",
        "considered_count": considered,
        "solved_second_hypothesis_count": len(angles),
        "no_second_solution_count": no_second,
        "missing_detection_count": missing_detection,
        "second_hypothesis_angle_deg_p50_p90_max": pstats(angles),
        "second_hypothesis_fraction_le_20_deg": float(np.mean(np.asarray(angles) <= 20.0)) if angles else None,
        "per_trial": per_trial,
    }


def _parcel_object_frame_up(u3: dict, trials_by_rel: dict, objects: dict, camera: dict, sim: dict) -> dict:
    per_trial_vectors = {}
    all_vectors = []
    for trial_data in u3["results"]:
        rel = trial_data["trial"]
        trial = trials_by_rel[rel]
        kin, series, t_parent_cam, obj_tag, observations = _row_and_pose_data(trial, objects, camera, sim)
        delta_ns = int(json.loads((OUTPUT_ROOT / rel / "object_fit.json").read_text(encoding="utf-8"))["delta_ns"])
        vectors = []
        for value in trial_data["observations"]["after"]["parcel_orange"]:
            item = observations.get((int(value["time_ns"]), int(objects["objects"]["parcel_orange"]["tag_id"])))
            if item is None:
                continue
            pose = pose_from_item(item, int(value["time_ns"]) - delta_ns, kin, series, t_parent_cam, obj_tag["parcel_orange"])
            if pose is None:
                continue
            up_object = pose[:3, :3].T @ np.array([0.0, 0.0, 1.0])
            up_object /= np.linalg.norm(up_object)
            vectors.append(up_object)
            all_vectors.append(up_object)
        if vectors:
            mean_trial = np.mean(vectors, axis=0)
            mean_trial /= np.linalg.norm(mean_trial)
            per_trial_vectors[rel] = mean_trial
    global_mean = np.mean(all_vectors, axis=0)
    global_mean /= np.linalg.norm(global_mean)
    trial_angles = [math.degrees(math.acos(float(np.clip(v @ global_mean, -1.0, 1.0)))) for v in per_trial_vectors.values()]

    spec = objects["objects"]["parcel_orange"]
    cad_path = Path(spec["cad_path"])
    if not cad_path.is_absolute():
        cad_path = ROOT / cad_path
    mesh = trimesh.load(cad_path, force="mesh", process=False)
    tag_center = np.asarray(spec["T_obj_tag"]["xyz_m"], dtype=np.float64).reshape(1, 3)
    surface_point, _, face_id = trimesh.proximity.closest_point_naive(mesh, tag_center)
    surface_normal = np.asarray(mesh.face_normals[int(face_id[0])], dtype=np.float64)
    surface_normal /= np.linalg.norm(surface_normal)
    angle = math.degrees(math.acos(float(np.clip(global_mean @ surface_normal, -1.0, 1.0))))
    tag_normal = quat_wxyz_to_matrix(np.asarray(spec["T_obj_tag"]["quat_wxyz"], dtype=np.float64))[:, 2]
    return {
        "static_observation_count": len(all_vectors),
        "trial_count": len(per_trial_vectors),
        "mean_pelvis_up_in_object_frame": global_mean.tolist(),
        "trial_to_global_mean_angle_deg_p50_p90_max": pstats(trial_angles),
        "cad_tag_center_surface_point_object_m": surface_point[0].tolist(),
        "cad_surface_normal_object": surface_normal.tolist(),
        "tag_front_normal_object": tag_normal.tolist(),
        "mean_up_to_cad_surface_normal_angle_deg": angle,
        "mean_up_to_tag_front_normal_angle_deg": math.degrees(math.acos(float(np.clip(global_mean @ tag_normal, -1.0, 1.0)))),
        "candidate_note": "T_obj_tag surface-normal alignment candidate only; no config change",
    }


def main() -> int:
    start = time.monotonic()
    check_data_root()
    u3 = json.loads(U3_PATH.read_text(encoding="utf-8"))
    trials = discover_trials()
    trials_by_rel = {trial["rel"]: trial for trial in trials}
    objects = yaml.safe_load((ROOT / "configs/perception/objects.yaml").read_text(encoding="utf-8"))
    camera = yaml.safe_load((ROOT / "configs/perception/camera_extrinsics.yaml").read_text(encoding="utf-8"))
    april = yaml.safe_load((ROOT / "configs/perception/head_camera_upright.yaml").read_text(encoding="utf-8"))
    sim = yaml.safe_load((ROOT / "configs/sim/mujoco_dex1.yaml").read_text(encoding="utf-8"))
    result = {
        "yaw_delta_after_minus_before_mod_360": _yaw_supplement(u3),
        "box_second_ippe": _second_ippe_check(u3, trials_by_rel, objects, camera, april, sim),
        "parcel_static_up_in_object_frame": _parcel_object_frame_up(u3, trials_by_rel, objects, camera, sim),
        "worker_count": 1,
        "wall_time_s": time.monotonic() - start,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_PATH.exists():
        raise RuntimeError(f"refusing to overwrite {OUTPUT_PATH}")
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
