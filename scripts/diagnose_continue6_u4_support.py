#!/usr/bin/env python3
"""Build continue6's support-height baseline from the saved U3 static set."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boost.perception.object_pose_graph.common import OUTPUT_ROOT, check_data_root, discover_trials, process_map_ordered
from boost.perception.object_pose_graph.geometry import inverse, transform_from_quat
from boost.perception.object_pose_graph.kinematics import G1Dex1Kinematics, StateSeries
from boost.perception.object_pose_graph.stages import configs, offline_observations


U3_PATH = OUTPUT_ROOT / "report/U3_continue6.json"
OLD_D_PATH = OUTPUT_ROOT / "report/r2/diagnostic_D.json"
OUTPUT_PATH = OUTPUT_ROOT / "report/U4_continue6_pre.json"
MAX_WORKERS = 4


def _trial_support(task: tuple) -> tuple[str, dict]:
    trial, trial_u3, objects_cfg, camera_cfg, april_cfg, sim_cfg, vertices = task
    check_data_root()
    rel, path = trial["rel"], trial["path"]
    data = pd.read_csv(path / "data.csv")
    series = StateSeries.from_table(data)
    kin = G1Dex1Kinematics(ROOT, sim_cfg)
    observations = offline_observations(path, objects_cfg, april_cfg)
    by_key = {(obs["object"], int(obs["t_img_ns"])): obs for obs in observations}
    ext = camera_cfg["head_camera"]["T_parent_cam"]
    t_parent_cam = transform_from_quat(
        np.asarray(ext["xyz_m"], dtype=np.float64),
        np.asarray(ext["quat_wxyz"], dtype=np.float64),
    )
    result = {}
    for name, spec in objects_cfg["objects"].items():
        values = []
        missing_detection = 0
        missing_fk = 0
        depth_rejected = 0
        for sample in trial_u3["observations"]["after"][name]:
            t_img_ns = int(sample["time_ns"])
            obs = by_key.get((name, t_img_ns))
            if obs is None:
                missing_detection += 1
                continue
            aligned_ns = t_img_ns - int(trial_u3["delta_ns"])
            placements = kin.at(series, aligned_ns)
            if placements is None:
                missing_fk += 1
                continue
            depth = float(obs["t_cam_tag"][2, 3])
            if depth < 0.2 or depth > 1.5:
                depth_rejected += 1
                continue
            t_f_obj = (
                placements["torso_link"] @ t_parent_cam @ obs["t_cam_tag"]
                @ inverse(obs["t_obj_tag"])
            )
            transformed = t_f_obj[:3, :3] @ vertices[name].T + t_f_obj[:3, 3:4]
            values.append(float(np.min(transformed[2])))
        result[name] = {
            "u3_static_samples": len(trial_u3["observations"]["after"][name]),
            "support_z_samples": values,
            "missing_camera_facing_detection": missing_detection,
            "missing_fk": missing_fk,
            "depth_outside_0.2_1.5m": depth_rejected,
        }
    return rel, result


def _old_u4_summary() -> dict:
    old = json.loads(OLD_D_PATH.read_text(encoding="utf-8"))["D4"]
    outliers = old["outliers"]
    return {
        "static_segment_count_by_object": old["static_segment_count_by_object"],
        "static_segment_count": int(sum(old["static_segment_count_by_object"].values())),
        "outlier_count": len(outliers),
        "zero_observation_count": sum(int(item.get("raw_observation_count", -1)) == 0 for item in outliers),
        "zero_fit_observation_count": sum(int(item.get("fit_observation_count", -1)) == 0 for item in outliers),
        "zero_fit_inlier_count": sum(int(item.get("fit_inlier_count", -1)) == 0 for item in outliers),
        "support_gate_outside_0.10m_count": sum(abs(float(item["support_delta_m"])) > 0.10 for item in outliers),
        "support_z_median_by_object": old["support_z_median_by_object"],
    }


def main() -> int:
    started = time.monotonic()
    check_data_root()
    if OUTPUT_PATH.exists():
        raise RuntimeError(f"refusing to overwrite {OUTPUT_PATH}")
    u3 = json.loads(U3_PATH.read_text(encoding="utf-8"))
    objects_cfg, camera_cfg, april_cfg, sim_cfg = configs()
    vertices = {}
    for name, spec in objects_cfg["objects"].items():
        cad_path = Path(spec["cad_path"])
        if not cad_path.is_absolute():
            cad_path = ROOT / cad_path
        mesh = trimesh.load(cad_path, force="mesh", process=False)
        vertices[name] = np.asarray(mesh.vertices, dtype=np.float64)
    trials = discover_trials()
    u3_by_rel = {item["trial"]: item for item in u3["results"]}
    tasks = [
        (trial, u3_by_rel[trial["rel"]], objects_cfg, camera_cfg, april_cfg, sim_cfg, vertices)
        for trial in trials
    ]
    results = process_map_ordered(_trial_support, tasks, max_workers=MAX_WORKERS)
    by_object = {name: [] for name in objects_cfg["objects"]}
    trial_results = {}
    rejection_counts = {name: {"missing_camera_facing_detection": 0, "missing_fk": 0, "depth_outside_0.2_1.5m": 0} for name in by_object}
    for rel, value in results:
        trial_results[rel] = {}
        for name, item in value.items():
            by_object[name].extend(item["support_z_samples"])
            for key in rejection_counts[name]:
                rejection_counts[name][key] += int(item[key])
            trial_results[rel][name] = {
                key: value for key, value in item.items() if key != "support_z_samples"
            }
    support = {}
    for name, values in by_object.items():
        if not values:
            raise RuntimeError(f"no valid U3 static support samples for {name}")
        support[name] = float(np.median(values))
        by_object[name] = {
            "sample_count": len(values),
            "support_z_m_p10_p50_p90_max": [float(x) for x in np.percentile(values, [10, 50, 90, 100])],
        }
    result = {
        "trial_count": len(trials),
        "input_static_set": str(U3_PATH),
        "input_delta_ns_by_trial": {item["trial"]: int(item["delta_ns"]) for item in u3["results"]},
        "support_baseline_method": "per-observation CAD minimum z from U3 static timestamps; upright offline camera-facing IPPE solution; FK at saved U3 delta",
        "support_z_median_by_object": support,
        "support_distribution_by_object": by_object,
        "observation_gate_rejection_counts": rejection_counts,
        "pre_fix_D4": _old_u4_summary(),
        "per_trial": trial_results,
        "worker_count": min(MAX_WORKERS, len(tasks)),
        "wall_time_s": time.monotonic() - started,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "per_trial" and key != "input_delta_ns_by_trial"}, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
