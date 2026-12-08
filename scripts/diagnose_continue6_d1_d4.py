#!/usr/bin/env python3
"""Produce continue6 D1-D4 diagnostics from saved U3 static observations."""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boost.perception.object_pose_graph.common import OUTPUT_ROOT, check_data_root, discover_trials, process_map_ordered
from boost.perception.object_pose_graph.geometry import inverse, transform_from_quat
from boost.perception.object_pose_graph.grasp import row_times
from boost.perception.object_pose_graph.kinematics import G1Dex1Kinematics, StateSeries
from boost.perception.object_pose_graph.stages import configs, offline_observations


U3_PATH = OUTPUT_ROOT / "report/U3_continue6.json"
U4_PATH = OUTPUT_ROOT / "report/U4_continue6_pre.json"
P3_PATH = OUTPUT_ROOT / "report/P3_continue6.json"
OUTPUT_JSON = OUTPUT_ROOT / "report/diagnostic_D_continue6.json"
OUTPUT_MD = OUTPUT_ROOT / "report/diagnostic_D_continue6.md"
MAX_WORKERS = 4
OBJECT_NAMES = ("box", "parcel_orange")
HAND_SIDES = ("left", "right")
_MESH_CACHE: dict[str, trimesh.Trimesh] = {}


def _mesh(objects_cfg: dict, name: str) -> trimesh.Trimesh:
    spec = objects_cfg["objects"][name]
    path = Path(spec["cad_path"])
    if not path.is_absolute():
        path = ROOT / path
    key = str(path)
    if key not in _MESH_CACHE:
        check_data_root()
        _MESH_CACHE[key] = trimesh.load(path, force="mesh", process=False)
    return _MESH_CACHE[key]


def _center(placements: dict, side: str) -> np.ndarray:
    return 0.5 * (
        placements[f"{side}_dex1_finger_link_1"][:3, 3]
        + placements[f"{side}_dex1_finger_link_2"][:3, 3]
    )


def _surface_distances(mesh: trimesh.Trimesh, pose: np.ndarray, centers_f: np.ndarray) -> np.ndarray:
    if len(centers_f) == 0:
        return np.zeros(0, dtype=np.float64)
    centers_obj = (pose[:3, :3].T @ (centers_f - pose[:3, 3]).T).T
    _, distances, _ = trimesh.proximity.closest_point_naive(mesh, centers_obj)
    return np.asarray(distances, dtype=np.float64)


def _static_pose_samples(
    rel: str,
    trial_u3: dict,
    observations: list[dict],
    kin: G1Dex1Kinematics,
    series: StateSeries,
    t_parent_cam: np.ndarray,
) -> dict[str, list[dict]]:
    by_key = {(obs["object"], int(obs["t_img_ns"])): obs for obs in observations}
    result: dict[str, list[dict]] = {name: [] for name in OBJECT_NAMES}
    delta_ns = int(trial_u3["delta_ns"])
    for name in OBJECT_NAMES:
        tag_values = trial_u3["observations"]["after"][name]
        for sample in tag_values:
            time_ns = int(sample["time_ns"])
            obs = by_key.get((name, time_ns))
            if obs is None:
                continue
            placements = kin.at(series, time_ns - delta_ns)
            if placements is None:
                continue
            pose = placements["torso_link"] @ t_parent_cam @ obs["t_cam_tag"] @ inverse(obs["t_obj_tag"])
            result[name].append({
                "time_ns": time_ns,
                "pose": pose,
                "position_m": pose[:3, 3].copy(),
                "yaw_deg": math.degrees(math.atan2(float(pose[1, 0]), float(pose[0, 0]))),
                "source": "U3 static single-observation pose",
            })
    for name in OBJECT_NAMES:
        result[name].sort(key=lambda item: item["time_ns"])
    return result


def _pose_before(samples: list[dict], time_ns: int) -> tuple[dict | None, bool]:
    earlier = [sample for sample in samples if int(sample["time_ns"]) <= int(time_ns)]
    if earlier:
        return earlier[-1], False
    if samples:
        return samples[0], True
    return None, True


def _event_distances(
    rel: str,
    event_index: int,
    event: dict,
    samples: dict[str, list[dict]],
    data: pd.DataFrame,
    row_ns: np.ndarray,
    series: StateSeries,
    kin: G1Dex1Kinematics,
    objects_cfg: dict,
) -> dict:
    t_c, t_r = int(event["t_c_ns"]), int(event["t_r_ns"])
    t_e = int(event["t_e_ns"]) if event.get("t_e_ns") is not None else None
    poses, pose_source_times, pose_missing = {}, {}, {}
    for name in OBJECT_NAMES:
        source, missing = _pose_before(samples[name], t_c)
        if source is not None:
            poses[name] = source["pose"]
            pose_source_times[name] = int(source["time_ns"])
        else:
            poses[name] = None
            pose_source_times[name] = None
        pose_missing[name] = bool(missing)

    def placements_at(time_ns: int):
        placements = kin.at(series, int(time_ns))
        if placements is not None:
            return placements
        index = int(np.argmin(np.abs(row_ns - int(time_ns))))
        try:
            return kin.sample_row(data.iloc[index])
        except (KeyError, ValueError, FloatingPointError):
            return None

    p_c = placements_at(t_c)
    p_e = placements_at(t_e) if t_e is not None else None
    i0 = int(np.searchsorted(row_ns, t_c, side="left"))
    i1 = int(np.searchsorted(row_ns, t_r, side="right"))
    row_centers = {side: [] for side in HAND_SIDES}
    row_times_selected = []
    for index in range(i0, i1):
        try:
            placements = kin.sample_row(data.iloc[index])
        except (KeyError, ValueError, FloatingPointError):
            continue
        row_times_selected.append(int(row_ns[index]))
        for side in HAND_SIDES:
            row_centers[side].append(_center(placements, side))
    row_centers = {
        side: np.asarray(values, dtype=np.float64).reshape(-1, 3)
        for side, values in row_centers.items()
    }

    result = {
        "trial": rel,
        "event_index": int(event_index),
        "event_arm": event["arm"],
        "t_c_ns": t_c,
        "t_e_ns": t_e,
        "t_r_ns": t_r,
        "p4_held_object": event.get("held_object", ""),
        "p4_empty_grasp": bool(event.get("empty_grasp")),
        "p4_nearest_surface_distance_m": event.get("nearest_surface_distance_m"),
        "static_pose_source": "U3 static single-observation pose, last observation at/before t_c; held constant through [t_c,t_r]",
        "object_pose_source_time_ns": pose_source_times,
        "used_first_future_static_pose": pose_missing,
        "hand_object": {},
    }
    for side in HAND_SIDES:
        center_c = _center(p_c, side) if p_c is not None else None
        center_e = _center(p_e, side) if p_e is not None else None
        interval_centers = row_centers[side]
        result["hand_object"][side] = {}
        for name in OBJECT_NAMES:
            pose = poses[name]
            if pose is None:
                result["hand_object"][side][name] = {
                    "t_c_surface_m": None, "t_c_origin_m": None,
                    "t_e_surface_m": None, "t_e_origin_m": None,
                    "interval_min_surface_m": None, "interval_min_origin_m": None,
                    "interval_min_time_ns": None,
                }
                continue
            mesh = _mesh(objects_cfg, name)
            c_surface = float(_surface_distances(mesh, pose, center_c.reshape(1, 3))[0]) if center_c is not None else None
            e_surface = float(_surface_distances(mesh, pose, center_e.reshape(1, 3))[0]) if center_e is not None else None
            c_origin = float(np.linalg.norm(center_c - pose[:3, 3])) if center_c is not None else None
            e_origin = float(np.linalg.norm(center_e - pose[:3, 3])) if center_e is not None else None
            surfaces = _surface_distances(mesh, pose, interval_centers)
            origins = np.linalg.norm(interval_centers - pose[:3, 3], axis=1) if len(interval_centers) else np.zeros(0)
            if len(surfaces):
                index = int(np.argmin(surfaces))
                min_surface = float(surfaces[index])
                min_origin = float(origins[index])
                min_time = int(row_times_selected[index])
            else:
                min_surface = min_origin = None
                min_time = None
            result["hand_object"][side][name] = {
                "t_c_surface_m": c_surface,
                "t_c_origin_m": c_origin,
                "t_e_surface_m": e_surface,
                "t_e_origin_m": e_origin,
                "interval_min_surface_m": min_surface,
                "interval_min_origin_m": min_origin,
                "interval_min_time_ns": min_time,
                "interval_row_count": len(interval_centers),
            }
    return result


def _trial_worker(task: tuple) -> tuple[str, dict]:
    trial, trial_u3, p4_result, objects_cfg, camera_cfg, april_cfg, sim_cfg = task
    check_data_root()
    rel, path = trial["rel"], trial["path"]
    data = pd.read_csv(path / "data.csv")
    series = StateSeries.from_table(data)
    row_ns = row_times(data)
    kin = G1Dex1Kinematics(ROOT, sim_cfg)
    observations = offline_observations(path, objects_cfg, april_cfg)
    ext = camera_cfg["head_camera"]["T_parent_cam"]
    t_parent_cam = transform_from_quat(
        np.asarray(ext["xyz_m"], dtype=np.float64),
        np.asarray(ext["quat_wxyz"], dtype=np.float64),
    )
    static = _static_pose_samples(rel, trial_u3, observations, kin, series, t_parent_cam)
    events = p4_result.get("grasp_segments", [])
    d1 = [_event_distances(rel, index, event, static, data, row_ns, series, kin, objects_cfg)
          for index, event in enumerate(events)]
    sample_doc = {
        name: [{
            "time_ns": int(item["time_ns"]),
            "pose": item["pose"].tolist(),
            "position_m": item["position_m"].tolist(),
            "yaw_deg": float(item["yaw_deg"]),
            "source": item["source"],
        } for item in static[name]]
        for name in OBJECT_NAMES
    }
    return rel, {
        "D1": d1,
        "static_pose_samples": sample_doc,
        "trial_start_time_ns": int(row_ns[0]) if len(row_ns) else None,
    }


def _yaw_range_deg(values: list[float]) -> float | None:
    if not values:
        return None
    angles = np.sort(np.mod(np.asarray(values, dtype=np.float64), 360.0))
    gaps = np.diff(np.r_[angles, angles[0] + 360.0])
    return float(360.0 - np.max(gaps))


def _circular_median_deg(values: list[float]) -> float | None:
    if not values:
        return None
    angles = np.deg2rad(np.asarray(values, dtype=np.float64))
    candidates = np.asarray(values, dtype=np.float64)
    costs = [np.sum(np.abs((angles - np.deg2rad(candidate) + np.pi) % (2 * np.pi) - np.pi)) for candidate in candidates]
    return float((candidates[int(np.argmin(costs))] + 180.0) % 360.0 - 180.0)


def _surface_separation(
    box_pose: np.ndarray, parcel_pose: np.ndarray,
    box_mesh: trimesh.Trimesh, parcel_mesh: trimesh.Trimesh,
) -> tuple[float, float, float]:
    # Query both surface vertex sets against the opposing triangle mesh. The parcel
    # sample is dense enough for the box's planar faces; the reverse query catches
    # parcel features nearest to box vertices.
    parcel_sample = np.asarray(parcel_mesh.vertices, dtype=np.float64)[::100]
    parcel_world = (parcel_pose[:3, :3] @ parcel_sample.T + parcel_pose[:3, 3:4]).T
    parcel_in_box = (box_pose[:3, :3].T @ (parcel_world - box_pose[:3, 3]).T).T
    _, parcel_to_box, _ = trimesh.proximity.closest_point_naive(box_mesh, parcel_in_box)
    box_sample = np.asarray(box_mesh.vertices, dtype=np.float64)
    box_world = (box_pose[:3, :3] @ box_sample.T + box_pose[:3, 3:4]).T
    box_in_parcel = (parcel_pose[:3, :3].T @ (box_world - parcel_pose[:3, 3]).T).T
    _, box_to_parcel, _ = trimesh.proximity.closest_point_naive(parcel_mesh, box_in_parcel)
    separation = float(min(np.min(parcel_to_box), np.min(box_to_parcel)))
    box_world_vertices = box_world
    parcel_world_vertices = (parcel_pose[:3, :3] @ np.asarray(parcel_mesh.vertices, dtype=np.float64).T + parcel_pose[:3, 3:4]).T
    vertical_gap = float(np.min(parcel_world_vertices[:, 2]) - np.max(box_world_vertices[:, 2]))
    return separation, vertical_gap, float(parcel_pose[2, 3] - box_pose[2, 3])


def _aggregate_d1(events: list[dict]) -> dict:
    result = {}
    metrics = ("t_c_surface_m", "t_c_origin_m", "t_e_surface_m", "t_e_origin_m", "interval_min_surface_m", "interval_min_origin_m")
    for event_arm in HAND_SIDES:
        for hand in HAND_SIDES:
            for name in OBJECT_NAMES:
                selected = [event for event in events if event["event_arm"] == event_arm]
                summary = {metric: [] for metric in metrics}
                for event in selected:
                    values = event["hand_object"].get(hand, {}).get(name, {})
                    for metric in metrics:
                        value = values.get(metric)
                        if value is not None and np.isfinite(value):
                            summary[metric].append(float(value) * 1000.0)
                result[f"event_arm={event_arm},hand={hand},object={name}"] = {
                    metric + "_mm_p10_p50_p90_max": [float(v) for v in np.percentile(values, [10, 50, 90, 100])] if values else [None] * 4
                    for metric, values in summary.items()
                }
    return result


def _render_markdown(result: dict) -> str:
    d1 = result["D1"]
    d2 = result["D2"]
    d3 = result["D3"]
    d4 = result["D4"]
    lines = [
        "# Continue6 D1-D4 diagnostics",
        "",
        "D1-D3 object positions use the current U3 static single-observation poses, selecting the latest sample at or before each `t_c` and holding it through the grip interval. P5 was not run after P4 returned held=0.",
        "",
        "## D1 gripper-to-object distances",
        "",
        "Surface and origin distances are in mm; summaries are p10/p50/p90/max. Both hands are evaluated during every grip event.",
        "",
        "| event arm | hand | object | t_c surface | t_e surface | interval min surface | t_c origin | t_e origin | interval min origin |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, values in d1["distributions"].items():
        parts = dict(part.split("=") for part in key.split(","))
        lines.append("| " + " | ".join([
            parts["event_arm"], parts["hand"], parts["object"],
            *("/".join("—" if v is None else f"{v:.1f}" for v in values[metric + "_mm_p10_p50_p90_max"])
              for metric in ("t_c_surface_m", "t_e_surface_m", "interval_min_surface_m")),
            *("/".join("—" if v is None else f"{v:.1f}" for v in values[metric + "_mm_p10_p50_p90_max"])
              for metric in ("t_c_origin_m", "t_e_origin_m", "interval_min_origin_m")),
        ]) + " |")
    lines.extend([
        "",
        "## D2 box stability",
        "",
        "| trial | static sample count | median xyz pelvis (m) | max deviation (mm) | yaw range (°) | P5.r2 motion count (reference) |",
        "|---|---:|---|---:|---:|---:|",
    ])
    for item in d2["per_trial"]:
        lines.append(f"| {item['trial']} | {item['static_sample_count']} | {item['position_median_pelvis_m']} | {item['max_position_deviation_mm']:.1f} | {item['yaw_range_deg']:.2f} | {item['motion_segment_count_p5_r2_reference']} |")
    lines.extend([
        "",
        f"Between-trial box median-position distance p50/p90/max (mm): {d2['between_trial_position_distance_mm_p50_p90_max']}",
        f"Between-trial absolute yaw difference p50/p90 (°): {d2['between_trial_yaw_abs_difference_deg_p50_p90']}",
        "",
        "## D3 initial parcel positions",
        "",
        f"Parcel first-static trial-pair distance p90 including the 7 near-box candidates: {d3['pairwise_distance_mm_p90_including_7']:.1f} mm; excluding them: {d3['pairwise_distance_mm_p90_excluding_7']:.1f} mm.",
        f"Parcel y < 0 trials: {d3['parcel_y_negative_count']}/{d3['trial_count']}; maximum pairwise distance: {d3['parcel_max_pairwise_distance_mm']:.1f} mm.",
        "",
        "### Seven near-box trials",
        "",
        d3["near_box_seven_selection"],
        "",
        "| trial | parcel xyz (m) | box xyz (m) | center distance (mm) | CAD surface distance (mm) | parcel bottom − box top (mm) | first static (s) | t_c / t_e / t_r (s) | start-range classification |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ])
    for item in d3["near_box_seven"]:
        tc = "—" if item["first_event_t_c_s"] is None else f"{item['first_event_t_c_s']:.2f}"
        te = "—" if item["first_event_t_e_s"] is None else f"{item['first_event_t_e_s']:.2f}"
        tr = "—" if item["first_event_t_r_s"] is None else f"{item['first_event_t_r_s']:.2f}"
        lines.append(f"| {item['trial']} | {item['position_m']} | {item['box_position_m']} | {item['center_distance_mm']:.1f} | {item['cad_surface_distance_mm']:.3f} | {item['parcel_bottom_minus_box_top_mm']:.1f} | {item['first_static_s_from_trial_start']:.2f} | {tc} / {te} / {tr} | {item['initial_range_classification']} |")
    lines.extend([
        "",
        "### Parcel first-static pose by trial",
        "",
        "| trial | xyz pelvis (m) | box y (m) | parcel y − box y (m) | yaw (°) | source |",
        "|---|---|---:|---:|---:|---|",
    ])
    box_by_trial = {item["trial"]: item for item in d3["box_first_static_per_trial"]}
    for item in d3["parcel_first_static_per_trial"]:
        box = box_by_trial.get(item["trial"])
        box_y = box["position_m"][1] if box else None
        dy = item["position_m"][1] - box_y if box_y is not None else None
        lines.append(f"| {item['trial']} | {item['position_m']} | {box_y if box_y is not None else '—'} | {dy if dy is not None else '—'} | {item['yaw_deg']:.2f} | {item['source']} |")
    lines.extend([
        "",
        "## D4 support-height gates",
        "",
        f"New U4 support-z medians (m): {d4['support_z_median_by_object']}",
        f"Old D4: {d4['pre_fix_static_segment_count']} static segments, {d4['pre_fix_support_outlier_count']} support outliers, {d4['pre_fix_zero_observation_count']} raw-observation-zero, {d4['pre_fix_zero_fit_count']} fit/inlier-zero.",
        f"Current U3 static support samples: {d4['support_distribution_by_object']}",
        "Post-U4 static-segment gate list was not generated: P4 returned held=0, so P5 did not run.",
        "",
    ])
    lines.extend([
        "## P4 per-trial held/empty outcome",
        "",
        "| trial | event count | held | empty |",
        "|---|---:|---:|---:|",
    ])
    for item in result["P4"]["by_trial"]:
        lines.append(f"| {item['trial']} | {item['event_count']} | {item['held_count']} | {item['empty_count']} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    started = time.monotonic()
    check_data_root()
    if OUTPUT_JSON.exists() or OUTPUT_MD.exists():
        raise RuntimeError(f"refusing to overwrite continue6 D diagnostics: {OUTPUT_JSON}, {OUTPUT_MD}")
    u3 = json.loads(U3_PATH.read_text(encoding="utf-8"))
    u4 = json.loads(U4_PATH.read_text(encoding="utf-8"))
    p3 = json.loads(P3_PATH.read_text(encoding="utf-8"))
    trials = discover_trials()
    objects_cfg, camera_cfg, april_cfg, sim_cfg = configs()
    u3_by_rel = {value["trial"]: value for value in u3["results"]}
    tasks = []
    for trial in trials:
        p4 = json.loads((OUTPUT_ROOT / trial["rel"] / "P4.done.json").read_text(encoding="utf-8"))["result"]
        tasks.append((trial, u3_by_rel[trial["rel"]], p4, objects_cfg, camera_cfg, april_cfg, sim_cfg))
    processed = process_map_ordered(_trial_worker, tasks, max_workers=MAX_WORKERS)
    by_trial = {rel: value for rel, value in processed}
    d1_events = [event for rel, value in processed for event in value["D1"]]

    box_first, parcel_first, d2_trials = [], [], []
    old_motion_reference = {}
    for trial in trials:
        rel = trial["rel"]
        box_samples = by_trial[rel]["static_pose_samples"]["box"]
        parcel_samples = by_trial[rel]["static_pose_samples"]["parcel_orange"]
        if box_samples:
            bp = np.asarray([sample["position_m"] for sample in box_samples], dtype=np.float64)
            byaw = [float(sample["yaw_deg"]) for sample in box_samples]
            median_position = np.median(bp, axis=0)
            max_deviation = float(np.max(np.linalg.norm(bp - median_position, axis=1)) * 1000.0)
            d2_trials.append({
                "trial": rel,
                "static_sample_count": len(box_samples),
                "position_median_pelvis_m": median_position.tolist(),
                "max_position_deviation_mm": max_deviation,
                "yaw_range_deg": _yaw_range_deg(byaw),
            })
            box_first.append({"trial": rel, **box_samples[0]})
        if parcel_samples:
            parcel_first.append({"trial": rel, **parcel_samples[0]})
        old_fit = OUTPUT_ROOT / rel / "P5.r2/object_fit.json"
        if old_fit.is_file():
            model = json.loads(old_fit.read_text(encoding="utf-8"))
            old_motion_reference[rel] = len(model.get("objects", {}).get("box", {}).get("motions", []))
    for item in d2_trials:
        item["motion_segment_count_p5_r2_reference"] = old_motion_reference.get(item["trial"])

    d2_positions = np.asarray([item["position_median_pelvis_m"] for item in d2_trials], dtype=np.float64)
    d2_global = np.median(d2_positions, axis=0) if len(d2_positions) else np.full(3, np.nan)
    d2_distances = np.linalg.norm(d2_positions - d2_global, axis=1) * 1000.0 if len(d2_positions) else np.zeros(0)
    d2_yaws = [
        _circular_median_deg([sample["yaw_deg"] for sample in by_trial[item["trial"]]["static_pose_samples"]["box"]])
        for item in d2_trials
    ]
    d2_yaw_median = _circular_median_deg([float(value) for value in d2_yaws if value is not None])
    d2_yaw_diff = [abs((float(value) - float(d2_yaw_median) + 180.0) % 360.0 - 180.0) for value in d2_yaws if value is not None and d2_yaw_median is not None]
    d2 = {
        "per_trial": d2_trials,
        "global_position_median_pelvis_m": d2_global.tolist(),
        "global_yaw_median_deg": d2_yaw_median,
        "between_trial_position_distance_mm_p50_p90_max": [float(v) for v in np.percentile(d2_distances, [50, 90, 100])] if len(d2_distances) else [None] * 3,
        "between_trial_yaw_abs_difference_deg_p50_p90": [float(v) for v in np.percentile(d2_yaw_diff, [50, 90])] if d2_yaw_diff else [None, None],
    }

    box_by_trial = {item["trial"]: item for item in box_first}
    d3_parcel_rows = []
    for item in parcel_first:
        box = box_by_trial.get(item["trial"])
        if box is None:
            continue
        p = np.asarray(item["position_m"], dtype=np.float64)
        b = np.asarray(box["position_m"], dtype=np.float64)
        d3_parcel_rows.append({
            "trial": item["trial"], "position_m": item["position_m"], "yaw_deg": item["yaw_deg"],
            "first_static_time_ns": int(item["time_ns"]),
            "source": item["source"], "box_position_m": box["position_m"],
            "y_minus_box_y_m": float(p[1] - b[1]),
            "center_distance_mm": float(np.linalg.norm(p - b) * 1000.0),
        })
    global_parcel = np.median(np.asarray([item["position_m"] for item in d3_parcel_rows]), axis=0) if d3_parcel_rows else np.full(3, np.nan)
    parcel_positions = np.asarray([item["position_m"] for item in d3_parcel_rows], dtype=np.float64)
    pairwise_m = pdist(parcel_positions) if len(parcel_positions) > 1 else np.zeros(0)
    box_mesh = _mesh(objects_cfg, "box")
    parcel_mesh = _mesh(objects_cfg, "parcel_orange")
    for item in d3_parcel_rows:
        box_sample = next(value for value in box_first if value["trial"] == item["trial"])
        parcel_sample = next(value for value in parcel_first if value["trial"] == item["trial"])
        center_distance = item["center_distance_mm"] / 1000.0
        if center_distance > 0.25:
            item["cad_surface_distance_mm"] = None
            item["parcel_bottom_minus_box_top_mm"] = None
            item["classification"] = "not near box by object-origin distance"
            continue
        separation, vertical_gap, center_dz = _surface_separation(
            np.asarray(box_sample["pose"], dtype=np.float64),
            np.asarray(parcel_sample["pose"], dtype=np.float64),
            box_mesh, parcel_mesh,
        )
        item["cad_surface_distance_mm"] = separation * 1000.0
        item["parcel_bottom_minus_box_top_mm"] = vertical_gap * 1000.0
        if separation <= 0.02 and center_dz > 0 and vertical_gap >= -0.02 and vertical_gap <= 0.04:
            item["classification"] = "CAD surfaces near; parcel bottom within 20 mm of box top (on-box candidate)"
        elif vertical_gap < -0.02:
            item["classification"] = "not a box-top placement in this pose: parcel bottom below box top"
        else:
            item["classification"] = "not a box-top placement in this pose: CAD surfaces or vertical order fail"
    # Keep the five trials named in the continue6 request. Fill two slots with
    # the closest remaining first-static parcel/box centers in the same near-y
    # band (|parcel_y - box_y| <= 50 mm).
    named_near_trials = {
        f"path_wrist_experiment_{number}" for number in ("006", "017", "043", "044", "061")
    }
    fill_candidates = sorted(
        [item for item in d3_parcel_rows
         if item["trial"] not in named_near_trials
         and abs(item["y_minus_box_y_m"]) <= 0.05
         and item["cad_surface_distance_mm"] is not None],
        key=lambda item: item["center_distance_mm"],
    )
    near_names = named_near_trials | {item["trial"] for item in fill_candidates[:2]}
    near_seven = sorted(
        [item for item in d3_parcel_rows if item["trial"] in near_names],
        key=lambda item: item["trial"],
    )
    for item in d3_parcel_rows:
        trial_start = by_trial[item["trial"]]["trial_start_time_ns"]
        item["trial_start_time_ns"] = trial_start
        item["first_static_s_from_trial_start"] = (
            (int(item["first_static_time_ns"]) - int(trial_start)) * 1e-9
            if trial_start is not None else None
        )
        events = by_trial[item["trial"]]["D1"]
        first_event = min(events, key=lambda event: event["t_c_ns"]) if events else None
        for key in ("t_c", "t_e", "t_r"):
            event_ns = first_event.get(f"{key}_ns") if first_event else None
            item[f"first_event_{key}_ns"] = int(event_ns) if event_ns is not None else None
            item[f"first_event_{key}_s"] = (
                (int(event_ns) - int(trial_start)) * 1e-9
                if event_ns is not None and trial_start is not None else None
            )
        tc_ns, tr_ns = item["first_event_t_c_ns"], item["first_event_t_r_ns"]
        first_ns = item["first_static_time_ns"]
        if tc_ns is None or tr_ns is None:
            item["initial_range_classification"] = "no P4 grip interval; initial placement unclassified"
        elif first_ns < tc_ns:
            item["initial_range_classification"] = "first static precedes grip interval; initial-placement candidate"
        elif first_ns <= tr_ns:
            item["initial_range_classification"] = "first static lies inside grip interval; not initial placement (range-selection error)"
        else:
            item["initial_range_classification"] = "first static follows grip release; post-grasp range-selection error"
    pairwise_with = pdist(parcel_positions) * 1000.0 if len(parcel_positions) > 1 else np.zeros(0)
    keep = [item for item in d3_parcel_rows if item["trial"] not in near_names]
    pairwise_without = pdist(np.asarray([item["position_m"] for item in keep], dtype=np.float64)) * 1000.0 if len(keep) > 1 else np.zeros(0)
    d3 = {
        "trial_count": len(d3_parcel_rows),
        "parcel_first_static_per_trial": d3_parcel_rows,
        "box_first_static_per_trial": box_first,
        "global_parcel_position_median_pelvis_m": global_parcel.tolist(),
        "parcel_distance_to_global_median_mm_p50_p90_max": [float(v) for v in np.percentile(np.linalg.norm(parcel_positions - global_parcel, axis=1) * 1000.0, [50, 90, 100])] if len(parcel_positions) else [None] * 3,
        "parcel_max_pairwise_distance_mm": float(np.max(pairwise_m) if len(pairwise_m) else 0.0),
        "parcel_y_negative_count": sum(float(item["position_m"][1]) < 0.0 for item in d3_parcel_rows),
        "parcel_y_minus_box_y_m_p50_p90": [float(v) for v in np.percentile([item["y_minus_box_y_m"] for item in d3_parcel_rows], [50, 90])] if d3_parcel_rows else [None, None],
        "parcel_yaw_deg_p10_p50_p90_max": [float(v) for v in np.percentile([item["yaw_deg"] for item in d3_parcel_rows], [10, 50, 90, 100])] if d3_parcel_rows else [None] * 4,
        "near_box_seven_selection": "five user-listed trials (006, 017, 043, 044, 061) plus the two closest remaining centers with |parcel_y - box_y| <= 0.05 m",
        "near_box_seven_trials": sorted(near_names),
        "near_box_seven": near_seven,
        "pairwise_distance_mm_p90_including_7": float(np.percentile(pairwise_with, 90)) if len(pairwise_with) else None,
        "pairwise_distance_mm_p90_excluding_7": float(np.percentile(pairwise_without, 90)) if len(pairwise_without) else None,
    }

    p4_events = d1_events
    held_count = sum(bool(event.get("p4_held_object")) and event.get("t_e_ns") is not None for event in p4_events)
    p4_by_trial = []
    for trial in trials:
        trial_events = [event for event in p4_events if event["trial"] == trial["rel"]]
        p4_by_trial.append({
            "trial": trial["rel"],
            "event_count": len(trial_events),
            "held_count": sum(bool(event.get("p4_held_object")) and event.get("t_e_ns") is not None for event in trial_events),
            "empty_count": sum(bool(event.get("p4_empty_grasp")) for event in trial_events),
        })
    d4 = {
        "support_z_median_by_object": u4["support_z_median_by_object"],
        "support_distribution_by_object": u4["support_distribution_by_object"],
        "pre_fix_static_segment_count": u4["pre_fix_D4"]["static_segment_count"],
        "pre_fix_support_outlier_count": u4["pre_fix_D4"]["support_gate_outside_0.10m_count"],
        "pre_fix_zero_observation_count": u4["pre_fix_D4"]["zero_observation_count"],
        "pre_fix_zero_fit_count": u4["pre_fix_D4"]["zero_fit_observation_count"],
        "support_observation_gate_rejection_counts": u4["observation_gate_rejection_counts"],
        "post_u4_static_segment_gate_counts": "not_run because P4 held=0 stopped P5",
    }
    result = {
        "data_root_read_only": True,
        "trial_count": len(trials),
        "source_note": "D1-D3 use corrected, upright U3 static single-observation poses. P5 was not run because P4 held=0; no post-U4 P5 static-segment gate results exist.",
        "D1": {"events": p4_events, "distributions": _aggregate_d1(p4_events)},
        "D2": d2,
        "D3": d3,
        "D4": d4,
        "P3": {key: value for key, value in p3.items() if key != "per_trial"},
        "P4": {"event_count": len(p4_events), "held_count": int(held_count), "empty_grasp_count": sum(bool(item.get("p4_empty_grasp")) for item in p4_events), "by_trial": p4_by_trial},
        "worker_count": min(MAX_WORKERS, len(tasks)),
        "wall_time_s": time.monotonic() - started,
    }
    OUTPUT_JSON.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    OUTPUT_MD.write_text(_render_markdown(result), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("D1", "D2", "D3", "P3")}, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
