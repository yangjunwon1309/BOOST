from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from boost.perception.dataset_config import PARCEL_NAME
from .common import (
    DATA_ROOT,
    LIVE_TAG_FILE,
    OFFLINE_TAG_FILE,
    OUTPUT_ROOT,
    ROOT,
    InputError,
    MAX_WORKERS,
    check_data_root,
    code_commit,
    discover_trials,
    load_or_create_manifest,
    load_yaml,
    process_map_ordered,
    read_json,
    stage_done,
    signature_matches_inputs,
    trial_output,
    verify_manifest,
    write_json_once,
    write_stage_done,
)
from .geometry import (
    inverse,
    perturb_right,
    quat_wxyz_to_matrix,
    robust_transform_mean,
    rotation_distance,
    transform,
    transform_from_quat,
)
from .grasp import row_times, segment_grasps
from .kinematics import G1Dex1Kinematics, StateSeries
from .preprocess import _csv


def configs() -> tuple[dict, dict, dict, dict]:
    april_cfg = load_yaml(ROOT / "configs/perception/apriltag.yaml")
    upright_cfg = load_yaml(ROOT / "configs/perception/head_camera_upright.yaml")["head_camera_upright"]
    april_cfg["cameras"]["head_camera"] = {
        "width": 640, "height": 480,
        "fx": upright_cfg["fx"], "fy": upright_cfg["fy"],
        "cx": upright_cfg["cx"], "cy": upright_cfg["cy"],
        "dist": upright_cfg["dist"], "crop": None,
    }
    return (
        load_yaml(ROOT / "configs/perception/objects.yaml"),
        load_yaml(ROOT / "configs/perception/camera_extrinsics.yaml"),
        april_cfg,
        load_yaml(ROOT / "configs/sim/mujoco_dex1.yaml"),
    )


def camera_parameters(april_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    camera = april_cfg["cameras"]["head_camera"]
    fx, fy, cx, cy = (float(camera[key]) for key in ("fx", "fy", "cx", "cy"))
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.asarray(camera["dist"], dtype=np.float64).reshape(-1)
    if len(dist) != 5:
        raise InputError("head_camera distortion must have 5 coefficients")
    return k, dist


def tag_corners(size_m: float) -> np.ndarray:
    s = float(size_m) * 0.5
    return np.array([[-s, s, 0.0], [s, s, 0.0], [s, -s, 0.0], [-s, -s, 0.0]], dtype=np.float64)


def project_tag(t_cam_tag: np.ndarray, size_m: float, k: np.ndarray, dist: np.ndarray) -> np.ndarray:
    rotvec, _ = cv2.Rodrigues(np.asarray(t_cam_tag[:3, :3], dtype=np.float64))
    image, _ = cv2.projectPoints(tag_corners(size_m), rotvec, t_cam_tag[:3, 3], k, dist)
    return image.reshape(4, 2)


def offline_observations(
    path: Path, objects_cfg: dict, april_cfg: dict | None = None,
    gate_counts: dict[str, dict[str, int]] | None = None,
) -> list[dict]:
    check_data_root()
    table = _csv(path / OFFLINE_TAG_FILE)
    if april_cfg is None:
        _, _, april_cfg, _ = configs()
    k, dist = camera_parameters(april_cfg)
    expected = {name: spec for name, spec in objects_cfg["objects"].items()}
    if gate_counts is not None:
        for name in expected:
            gate_counts.setdefault(name, {}).setdefault("detections", 0)
            gate_counts[name].setdefault("camera_facing_hypotheses", 0)
            gate_counts[name].setdefault("detections_without_camera_facing_hypothesis", 0)
            gate_counts[name].setdefault("camera_facing_rejected_times_ns", [])
            gate_counts[name].setdefault("accepted_detections", 0)
    result = []
    for row in table.itertuples(index=False):
        if str(row.camera) != "head_camera":
            continue
        items = json.loads(row.detections_json)
        for item in items:
            name = str(item["object_id"])
            if name not in expected:
                continue
            spec = expected[name]
            if gate_counts is not None:
                gate_counts[name]["detections"] += 1
            t_cam_tag = transform_from_quat(np.asarray(item["p"], dtype=np.float64), np.asarray(item["q_wxyz"], dtype=np.float64))
            corners = np.asarray(item["corners_px"], dtype=np.float64).reshape(4, 2)
            # Keep the recorded IPPE solution as the first initialization. Re-solve
            # both planar hypotheses from stored corners; no JPEG is read here.
            hypotheses = [t_cam_tag]
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                tag_corners(float(spec["tag_size_m"])), corners, k, dist,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if ok:
                for rvec, tvec in zip(rvecs, tvecs):
                    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
                    candidate = transform(np.asarray(tvec, dtype=np.float64).reshape(3), rotation)
                    hypotheses.append(candidate)
            scored = []
            facing_hypotheses = 0
            ippe_metrics = []
            for candidate in hypotheses:
                normal = candidate[:3, 2]
                ray = candidate[:3, 3]
                ray_norm = float(np.linalg.norm(ray))
                camera_facing = ray_norm > 1e-12 and float(normal @ (ray / ray_norm)) < 0.0
                projected = project_tag(candidate, float(spec["tag_size_m"]), k, dist)
                rms = float(np.sqrt(np.mean(np.sum((projected - corners) ** 2, axis=1))))
                if candidate is not t_cam_tag:
                    ippe_metrics.append({
                        "reproj_px": rms,
                        "depth_m": float(candidate[2, 3]),
                        "camera_facing": bool(camera_facing),
                    })
                if not camera_facing:
                    continue
                facing_hypotheses += 1
                if not any(np.allclose(candidate, prior, atol=1e-9) for _, prior in scored):
                    scored.append((rms, candidate))
            if gate_counts is not None:
                gate_counts[name]["camera_facing_hypotheses"] += facing_hypotheses
            if not scored:
                if gate_counts is not None:
                    gate_counts[name]["detections_without_camera_facing_hypothesis"] += 1
                    gate_counts[name]["camera_facing_rejected_times_ns"].append(int(row.capture_monotonic_time_ns))
                continue
            if gate_counts is not None:
                gate_counts[name]["accepted_detections"] += 1
            t_cam_tag = min(scored, key=lambda pair: pair[0])[1]
            result.append({
                "object": name,
                "tag_id": int(item["tag_id"]),
                "t_img_ns": int(row.capture_monotonic_time_ns),
                "frame_seq": int(row.frame_sequence),
                "corners_px": corners,
                "t_cam_tag": t_cam_tag,
                "reproj_px": float(item["reproj_px"]),
                "detection_pass": str(item.get("detection_pass", "")),
                "ippe_solutions": ippe_metrics,
                "tag_size_m": float(spec["tag_size_m"]),
                "t_obj_tag": transform_from_quat(
                    np.asarray(spec["T_obj_tag"]["xyz_m"], dtype=np.float64),
                    np.asarray(spec["T_obj_tag"]["quat_wxyz"], dtype=np.float64),
                ),
            })
    return result


def _row_hand_speed(table: pd.DataFrame, kin: G1Dex1Kinematics) -> dict[str, np.ndarray]:
    times = row_times(table).astype(np.float64) * 1e-9
    valid = pd.to_numeric(table["robot_state_valid"], errors="coerce").to_numpy(dtype=np.float64) == 1
    positions = {side: np.full((len(table), 3), np.nan, dtype=np.float64) for side in ("left", "right")}
    for i in range(len(table)):
        check_data_root()
        if not valid[i]:
            continue
        row = table.iloc[i]
        try:
            pose = kin.sample_row(row)
            for side in ("left", "right"):
                positions[side][i] = pose[f"{side}_dex1_base_link"][:3, 3]
        except (ValueError, KeyError):
            continue
    speed = {}
    for side in ("left", "right"):
        p = positions[side]
        values = np.full(len(p), np.nan, dtype=np.float64)
        for i in range(len(p)):
            if not np.all(np.isfinite(p[i])):
                continue
            before = i - 1
            while before >= 0 and not np.all(np.isfinite(p[before])):
                before -= 1
            after = i + 1
            while after < len(p) and not np.all(np.isfinite(p[after])):
                after += 1
            if before >= 0 and after < len(p) and times[after] > times[before]:
                values[i] = np.linalg.norm(p[after] - p[before]) / (times[after] - times[before])
            elif after < len(p) and times[after] > times[i]:
                values[i] = np.linalg.norm(p[after] - p[i]) / (times[after] - times[i])
            elif before >= 0 and times[i] > times[before]:
                values[i] = np.linalg.norm(p[i] - p[before]) / (times[i] - times[before])
        speed[side] = values
    return speed


def _speed_at(times_ns: np.ndarray, speed: np.ndarray, time_ns: int) -> float:
    finite = np.isfinite(speed)
    if not finite.any():
        return float("nan")
    return float(np.interp(float(time_ns), times_ns[finite].astype(np.float64), speed[finite]))


def _held_fit_cost(observations: list[dict], k: np.ndarray, dist: np.ndarray) -> float:
    if len(observations) < 2:
        return 0.0
    initial = robust_transform_mean([item["y_candidate"] for item in observations])

    def residual(xi):
        y = perturb_right(initial, xi)
        chunks = []
        for item in observations:
            t_cam_obj = inverse(item["t_f_cam"]) @ item["t_f_hand"] @ y @ item["t_obj_tag"]
            predicted = project_tag(t_cam_obj, item["tag_size_m"], k, dist)
            chunks.append((predicted - item["corners_px"]).reshape(-1))
        return np.concatenate(chunks)

    fit = least_squares(residual, np.zeros(6), method="trf", loss="cauchy", f_scale=1.5, x_scale="jac")
    return float(fit.cost)


def _delta_trial_costs(trial: dict, objects_cfg: dict, camera_cfg: dict, april_cfg: dict, sim_cfg: dict) -> dict:
    rel, path = trial["rel"], trial["path"]
    check_data_root()
    table = _csv(path / "data.csv")
    row_ns = row_times(table).astype(np.int64)
    series = StateSeries.from_table(table)
    p4 = read_json(trial_output(rel) / "grasp_segments.json")
    events = [
        (event["arm"], event)
        for event in p4.get("grasp_segments", [])
        if event.get("held_object") and event.get("t_e_ns") is not None
    ]
    observations = offline_observations(path, objects_cfg, april_cfg)
    speed = _row_hand_speed(table, G1Dex1Kinematics(ROOT, sim_cfg))
    kin = G1Dex1Kinematics(ROOT, sim_cfg)
    k, dist = camera_parameters(april_cfg)
    ext_cfg = camera_cfg["head_camera"]["T_parent_cam"]
    t_parent_cam = transform_from_quat(np.asarray(ext_cfg["xyz_m"], dtype=np.float64), np.asarray(ext_cfg["quat_wxyz"], dtype=np.float64))
    by_object = objects_cfg["objects"]
    offsets_ms = list(range(-80, 81, 5))
    costs = []
    eligible_by_offset = []
    for offset_ms in offsets_ms:
        check_data_root()
        offset_ns = int(offset_ms * 1e6)
        trial_cost = 0.0
        eligible = 0
        for side, event in events:
            selected = [
                obs for obs in observations
                if event["t_e_ns"] <= obs["t_img_ns"] - offset_ns <= event["t_r_ns"]
                and _speed_at(row_ns, speed[side], obs["t_img_ns"] - offset_ns) > 0.05
            ]
            if len(selected) < 2:
                continue
            best_cost = None
            for object_name in (event["held_object"],):
                object_obs = [obs for obs in selected if obs["object"] == object_name]
                if len(object_obs) < 2:
                    continue
                fit_obs = []
                for obs in object_obs:
                    t_state = obs["t_img_ns"] - offset_ns
                    placements = kin.at(series, t_state)
                    if placements is None:
                        continue
                    t_f_cam = placements["torso_link"] @ t_parent_cam
                    t_f_hand = placements[f"{side}_dex1_base_link"]
                    t_f_obj = t_f_cam @ obs["t_cam_tag"] @ inverse(obs["t_obj_tag"])
                    y = inverse(t_f_hand) @ t_f_obj
                    fit_obs.append({**obs, "t_f_cam": t_f_cam, "t_f_hand": t_f_hand, "y_candidate": y})
                if len(fit_obs) < 2:
                    continue
                value = _held_fit_cost(fit_obs, k, dist)
                best_cost = value if best_cost is None else min(best_cost, value)
                eligible += len(fit_obs)
            if best_cost is not None:
                trial_cost += best_cost
        costs.append(trial_cost)
        eligible_by_offset.append(eligible)
    return {"trial": rel, "offsets_ms": offsets_ms, "costs": costs, "eligible_observation_counts": eligible_by_offset, "held_event_count": len(events)}


def run_p1() -> dict:
    check_data_root()
    manifest = load_or_create_manifest()
    verify_manifest(manifest)
    objects_cfg, camera_cfg, april_cfg, sim_cfg = configs()
    trials = discover_trials()
    costs_by_trial = {}
    pending = []
    for trial in trials:
        rel = trial["rel"]
        if stage_done("P1", rel, manifest):
            costs_by_trial[rel] = read_json(trial_output(rel) / "P1.done.json")["result"]
        else:
            pending.append((trial, manifest, objects_cfg, camera_cfg, april_cfg, sim_cfg))
    for rel, result in process_map_ordered(_p1_trial_worker, pending):
        costs_by_trial[rel] = result
    costs_by_trial = {trial["rel"]: costs_by_trial[trial["rel"]] for trial in trials}
    delta_path = OUTPUT_ROOT / "delta.json"
    signature = {
        "configuration_sha256": manifest["configuration_sha256"],
        "trials": {rel: entry["sha256"] for rel, entry in manifest["trials"].items()},
        "code_commit": code_commit(),
    }
    if delta_path.exists():
        saved = read_json(delta_path)
        if not signature_matches_inputs(saved.get("signature", {}), signature):
            raise InputError("delta.json input/configuration hashes differ; use prep_v2 per §12")
        return saved["result"]
    offsets = list(range(-80, 81, 5))
    total = np.zeros(len(offsets), dtype=np.float64)
    for value in costs_by_trial.values():
        if value.get("excluded"):
            continue
        total += np.asarray(value["costs"], dtype=np.float64)
    eligible_total = sum(
        sum(int(count) for count in value.get("eligible_observation_counts", []))
        for value in costs_by_trial.values() if not value.get("excluded")
    )
    best = int(np.argmin(total)) if eligible_total else None
    result = {
        "delta_ms": int(offsets[best]) if best is not None else None,
        "delta_ns": int(offsets[best] * 1e6) if best is not None else None,
        "eligible_observation_count": int(eligible_total),
        "offsets_ms": offsets,
        "costs": total.tolist(),
        "trial_costs": costs_by_trial,
    }
    write_json_once(delta_path, {"signature": signature, "result": result})
    return {**result, "worker_count": min(MAX_WORKERS, len(pending))}


def _p2_percentiles(values: np.ndarray) -> list[float | None]:
    return [float(x) for x in np.percentile(values, [50, 90, 100])] if len(values) else [None] * 3


def _p2_pose_summary(position_local_mm: np.ndarray, rotation_local_deg: np.ndarray) -> dict:
    position_local_mm = np.asarray(position_local_mm, dtype=np.float64).reshape(-1, 3)
    rotation_local_deg = np.asarray(rotation_local_deg, dtype=np.float64).reshape(-1, 3)
    position_error = np.linalg.norm(position_local_mm, axis=1)
    rotation_error = np.linalg.norm(rotation_local_deg, axis=1)
    p_std = np.std(position_local_mm, axis=0, ddof=0) if len(position_local_mm) else np.full(3, np.nan)
    r_std = np.std(rotation_local_deg, axis=0, ddof=0) if len(rotation_local_deg) else np.full(3, np.nan)
    return {
        "rows": int(len(position_error)),
        "position_error_mm_p50_p90_max": _p2_percentiles(position_error),
        "rotation_error_deg_p50_p90_max": _p2_percentiles(rotation_error),
        "position_offset_local_mean_mm": np.mean(position_local_mm, axis=0).tolist() if len(position_local_mm) else [None] * 3,
        "position_offset_local_std_mm": p_std.tolist() if len(position_local_mm) else [None] * 3,
        "position_offset_local_scatter_mm": float(np.linalg.norm(p_std)) if len(position_local_mm) else None,
        "rotation_offset_local_mean_deg": np.mean(rotation_local_deg, axis=0).tolist() if len(rotation_local_deg) else [None] * 3,
        "rotation_offset_local_std_deg": r_std.tolist() if len(rotation_local_deg) else [None] * 3,
        "rotation_offset_local_scatter_deg": float(np.linalg.norm(r_std)) if len(rotation_local_deg) else None,
    }


def _p2_distance_summary(position_error_mm: np.ndarray, rotation_error_deg: np.ndarray) -> dict:
    return {
        "rows": int(len(position_error_mm)),
        "position_difference_mm_p50_p90_max": _p2_percentiles(position_error_mm),
        "rotation_difference_deg_p50_p90_max": _p2_percentiles(rotation_error_deg),
    }


def _pose_error_rows(table: pd.DataFrame, kin: G1Dex1Kinematics, t_wd: dict) -> tuple[dict, dict]:
    result, raw = {}, {"waist_q_abs_deg": []}
    robot_valid = pd.to_numeric(table["robot_state_valid"], errors="coerce").to_numpy(dtype=np.float64) == 1
    waist_names = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
    waist_indices = [kin.joint_names.index(name) for name in waist_names]
    waist_columns = [f"q_{name}" for name in waist_names]
    waist_rows = table.loc[robot_valid, waist_columns].to_numpy(dtype=np.float64)
    raw["waist_q_abs_deg"] = np.abs(np.degrees(waist_rows[np.all(np.isfinite(waist_rows), axis=1)]))
    for side in ("left", "right"):
        wrist_valid = pd.to_numeric(table[f"{side}_wrist_valid"], errors="coerce").to_numpy(dtype=np.float64) == 1
        indices = np.flatnonzero(robot_valid & wrist_valid)
        local_a_p, local_a_r, waist_p, waist_r = [], [], [], []
        local_c_p, local_c_r = [], []
        reference = {frame: {"position_error_mm": [], "rotation_error_deg": []}
                     for frame in (f"{side}_wrist_yaw_link", f"{side}_dex1_base_link")}
        for i in indices:
            check_data_root()
            row = table.iloc[int(i)]
            try:
                q29 = np.asarray([float(row[f"q_{name}"]) for name in kin.joint_names], dtype=np.float64)
                grip = {s: float(row[f"dex1_{s}_q"]) for s in ("left", "right")}
                if not np.all(np.isfinite(q29)):
                    continue
                placements_full = kin.placements(q29, grip)
                q_waist_zero = q29.copy()
                q_waist_zero[waist_indices] = 0.0
                placements_zero = kin.placements(q_waist_zero, grip)
                p_data = np.array([float(row[f"{side}_wrist_pos_{axis}"]) for axis in "xyz"], dtype=np.float64)
                r_data = np.array([[float(row[f"{side}_wrist_rot_{r}{c}"]) for c in range(3)] for r in range(3)], dtype=np.float64)
                if not np.all(np.isfinite(p_data)) or not np.all(np.isfinite(r_data)):
                    continue
                t_recorded = transform(p_data, r_data)
                t_recorded_dex = t_recorded @ t_wd[side]
                t_zero_wrist = placements_zero[f"{side}_wrist_yaw_link"]
                t_full_wrist = placements_full[f"{side}_wrist_yaw_link"]
                t_zero_dex = placements_zero[f"{side}_dex1_base_link"]

                a_error = inverse(t_recorded) @ t_zero_wrist
                local_a_p.append(a_error[:3, 3] * 1000.0)
                local_a_r.append(Rotation.from_matrix(a_error[:3, :3]).as_rotvec() * (180.0 / math.pi))
                waist_p.append(float(np.linalg.norm(t_full_wrist[:3, 3] - t_zero_wrist[:3, 3]) * 1000.0))
                waist_r.append(math.degrees(rotation_distance(t_full_wrist[:3, :3], t_zero_wrist[:3, :3])))

                c_error = inverse(t_recorded_dex) @ t_zero_dex
                local_c_p.append(c_error[:3, 3] * 1000.0)
                local_c_r.append(Rotation.from_matrix(c_error[:3, :3]).as_rotvec() * (180.0 / math.pi))
                for frame in reference:
                    t_full = placements_full[frame]
                    reference[frame]["position_error_mm"].append(float(np.linalg.norm(t_full[:3, 3] - p_data) * 1000.0))
                    reference[frame]["rotation_error_deg"].append(math.degrees(rotation_distance(t_full[:3, :3], r_data)))
            except (ValueError, KeyError, FloatingPointError):
                continue
        a_p = np.asarray(local_a_p, dtype=np.float64).reshape(-1, 3)
        a_r = np.asarray(local_a_r, dtype=np.float64).reshape(-1, 3)
        c_p = np.asarray(local_c_p, dtype=np.float64).reshape(-1, 3)
        c_r = np.asarray(local_c_r, dtype=np.float64).reshape(-1, 3)
        b_p = np.asarray(waist_p, dtype=np.float64)
        b_r = np.asarray(waist_r, dtype=np.float64)
        reference_summary = {}
        for frame, values in reference.items():
            frame_short = "wrist_yaw_link" if frame.endswith("_wrist_yaw_link") else "dex1_base_link"
            reference_summary[frame_short] = _p2_distance_summary(
                np.asarray(values["position_error_mm"], dtype=np.float64),
                np.asarray(values["rotation_error_deg"], dtype=np.float64),
            )
        result[side] = {
            "same_model_wrist_yaw": _p2_pose_summary(a_p, a_r),
            "waist_effect_wrist_yaw": _p2_distance_summary(b_p, b_r),
            "dex1_base_adjusted": _p2_pose_summary(c_p, c_r),
            "whole_fk_vs_recorded_wrist": reference_summary,
        }
        raw[side] = {
            "same_model_wrist_yaw": {"position_local_mm": a_p, "rotation_local_deg": a_r},
            "waist_effect_wrist_yaw": {"position_mm": b_p, "rotation_deg": b_r},
            "dex1_base_adjusted": {"position_local_mm": c_p, "rotation_local_deg": c_r},
            "whole_fk_vs_recorded_wrist": {
                frame: {key: np.asarray(value, dtype=np.float64) for key, value in stats.items()}
                for frame, stats in reference.items()
            },
        }
    return result, raw


def _fk_candidate_pass(position_error_m: float | None, rotation_error_deg: float | None) -> bool:
    return position_error_m is not None and rotation_error_deg is not None and position_error_m <= 0.001 and rotation_error_deg <= 0.5


def _pose_errors(table: pd.DataFrame, kin: G1Dex1Kinematics) -> dict:
    return _pose_error_rows(table, kin)[0]


def _p1_trial_worker(task: tuple) -> tuple[str, dict]:
    trial, manifest, objects_cfg, camera_cfg, april_cfg, sim_cfg = task
    check_data_root()
    rel = trial["rel"]
    result = {"trial": rel, "excluded": True, "missing": trial["missing"]} if trial["missing"] else _delta_trial_costs(trial, objects_cfg, camera_cfg, april_cfg, sim_cfg)
    write_stage_done("P1", rel, manifest, result)
    return rel, result


def _p2_trial_worker(task: tuple) -> tuple[str, dict, dict]:
    trial, manifest, sim_cfg, t_wd, replace_done = task
    check_data_root()
    rel = trial["rel"]
    done = stage_done("P2", rel, manifest)
    if trial["missing"]:
        result, raw = {"trial": rel, "excluded": True, "missing": trial["missing"]}, {}
    else:
        kin = G1Dex1Kinematics(ROOT, sim_cfg)
        table = _csv(trial["path"] / "data.csv")
        result, raw = _pose_error_rows(table, kin, t_wd)
        result["trial"] = rel
    if not done or replace_done:
        done_path = trial_output(rel) / "P2.done.json"
        if done_path.exists():
            done_path.unlink()
        write_stage_done("P2", rel, manifest, result)
    return rel, result, raw


def _aggregate_p2(raw_by_trial: dict, t_wd: dict, previous_checkpoint: dict | None) -> dict:
    combined = {}
    for side in ("left", "right"):
        side_raw = [value[side] for value in raw_by_trial.values() if side in value]
        combined[side] = {
            "same_model_wrist_yaw": _p2_pose_summary(
                np.concatenate([item["same_model_wrist_yaw"]["position_local_mm"] for item in side_raw], axis=0),
                np.concatenate([item["same_model_wrist_yaw"]["rotation_local_deg"] for item in side_raw], axis=0),
            ),
            "waist_effect_wrist_yaw": _p2_distance_summary(
                np.concatenate([item["waist_effect_wrist_yaw"]["position_mm"] for item in side_raw]),
                np.concatenate([item["waist_effect_wrist_yaw"]["rotation_deg"] for item in side_raw]),
            ),
            "dex1_base_adjusted": _p2_pose_summary(
                np.concatenate([item["dex1_base_adjusted"]["position_local_mm"] for item in side_raw], axis=0),
                np.concatenate([item["dex1_base_adjusted"]["rotation_local_deg"] for item in side_raw], axis=0),
            ),
            "whole_fk_vs_recorded_wrist": {},
        }
        for frame in (f"{side}_wrist_yaw_link", f"{side}_dex1_base_link"):
            frame_short = "wrist_yaw_link" if frame.endswith("wrist_yaw_link") else "dex1_base_link"
            p_values = np.concatenate([item["whole_fk_vs_recorded_wrist"][frame]["position_error_mm"] for item in side_raw])
            r_values = np.concatenate([item["whole_fk_vs_recorded_wrist"][frame]["rotation_error_deg"] for item in side_raw])
            combined[side]["whole_fk_vs_recorded_wrist"][frame_short] = _p2_distance_summary(p_values, r_values)
    all_waist = np.concatenate([value["waist_q_abs_deg"] for value in raw_by_trial.values() if len(value["waist_q_abs_deg"])], axis=0)
    waist_q = {
        name: {"abs_q_deg_p50_p90_max": _p2_percentiles(all_waist[:, index])}
        for index, name in enumerate(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"))
    }
    stop_required = False
    for summary in combined.values():
        p50 = summary["same_model_wrist_yaw"]["position_error_mm_p50_p90_max"][0]
        r50 = summary["same_model_wrist_yaw"]["rotation_error_deg_p50_p90_max"][0]
        stop_required |= (p50 is not None and p50 > 20.0) or (r50 is not None and r50 > 5.0)
    return {
        "diagnostic_schema": 2,
        "by_side": combined,
        "waist_q_abs_deg": waist_q,
        "T_wd": {side: {"translation_mm": (value[:3, 3] * 1000.0).tolist(),
                         "rotation_deg": math.degrees(rotation_distance(np.eye(3), value[:3, :3]))}
                 for side, value in t_wd.items()},
        "whole_fk_vs_recorded_previous_checkpoint": previous_checkpoint or {
            f"{side}_{frame}": stat
            for side, values in combined.items()
            for frame, stat in values["whole_fk_vs_recorded_wrist"].items()
        },
        "stop_required": bool(stop_required),
        "stop_condition": "same_model_wrist_yaw position p50 > 20 mm or rotation p50 > 5 deg",
        "camera_hand_fk_same_q_waist_included": True,
    }


def run_p2() -> dict:
    check_data_root()
    manifest = load_or_create_manifest()
    verify_manifest(manifest)
    _, _, _, sim_cfg = configs()
    trials = discover_trials()
    results, raw_by_trial = {}, {}
    summary_path = OUTPUT_ROOT / "P2_summary.json"
    summary_signature = {"configuration_sha256": manifest["configuration_sha256"],
                         "trials": {name: item["sha256"] for name, item in manifest["trials"].items()},
                         "code_commit": code_commit()}
    previous_checkpoint = None
    if summary_path.exists():
        saved = read_json(summary_path)
        if not signature_matches_inputs(saved.get("signature", {}), summary_signature):
            raise InputError("P2 summary input/configuration hashes differ; use prep_v2 per §12")
        if saved.get("result", {}).get("diagnostic_schema") == 2:
            return {**saved["result"], "worker_count": 0}
        previous_checkpoint = saved.get("result", {}).get("links")
    kin = G1Dex1Kinematics(ROOT, sim_cfg)
    zero_q = np.zeros(len(kin.joint_names), dtype=np.float64)
    zero_grip = {side: 0.0 for side in ("left", "right")}
    zero_placements = kin.placements(zero_q, zero_grip)
    t_wd = {side: inverse(zero_placements[f"{side}_wrist_yaw_link"]) @ zero_placements[f"{side}_dex1_base_link"]
            for side in ("left", "right")}
    pending = []
    for trial in trials:
        check_data_root()
        rel = trial["rel"]
        done = stage_done("P2", rel, manifest)
        replace_done = done is not None and "same_model_wrist_yaw" not in done["result"].get("left", {})
        pending.append((trial, manifest, sim_cfg, t_wd, replace_done))
    for rel, result, raw in process_map_ordered(_p2_trial_worker, pending):
        results[rel] = result
        if raw:
            raw_by_trial[rel] = raw
    gate = _aggregate_p2(raw_by_trial, t_wd, previous_checkpoint)
    summary = {"trial_count": len(trials), "results": results, **gate,
               "worker_count": min(MAX_WORKERS, len(pending))}
    if summary_path.exists():
        summary_path.unlink()
    write_json_once(summary_path, {"signature": summary_signature, "result": summary})
    return summary


def _load_mesh(path: Path) -> trimesh.Trimesh:
    check_data_root()
    mesh = trimesh.load(path, force="mesh", process=False)
    return mesh if isinstance(mesh, trimesh.Trimesh) else mesh.dump(concatenate=True)


def _diagnostic_support_z_medians() -> dict[str, float]:
    path = OUTPUT_ROOT / "report/U4_continue6_pre.json"
    if not path.is_file():
        path = OUTPUT_ROOT / "report/diagnostic_D.json"
    if not path.is_file():
        raise InputError(f"missing U4 D4 support-z baseline: {path}")
    document = read_json(path)
    values = document.get("support_z_median_by_object", document.get("D4", {}).get("support_z_median_by_object", {}))
    required = {"box", PARCEL_NAME}
    if not required.issubset(values):
        raise InputError(f"D4 support-z medians missing objects: {path}")
    return {name: float(values[name]) for name in required}


def _grasp_associations(
    trial: dict, events: dict, delta_ns: int, objects_cfg: dict, camera_cfg: dict,
    april_cfg: dict, sim_cfg: dict, support_z_median: dict[str, float],
) -> list[dict]:
    path = trial["path"]
    table = _csv(path / "data.csv")
    row_ns = row_times(table)
    series = StateSeries.from_table(table)
    kin = G1Dex1Kinematics(ROOT, sim_cfg)
    observations = offline_observations(path, objects_cfg, april_cfg)
    k, dist = camera_parameters(april_cfg)
    ext = camera_cfg["head_camera"]["T_parent_cam"]
    t_parent_cam = transform_from_quat(np.asarray(ext["xyz_m"], dtype=np.float64), np.asarray(ext["quat_wxyz"], dtype=np.float64))
    meshes = {}
    specs = objects_cfg["objects"]
    for name, spec in specs.items():
        cad = Path(spec["cad_path"])
        if not cad.is_absolute():
            cad = ROOT / cad
        meshes[name] = _load_mesh(cad)
    all_events = [event for side in ("left", "right") for event in events[side]["events"]]
    result = []
    for side in ("left", "right"):
        for event in events[side]["events"]:
            associated = None
            nearest_distance = None
            if event.get("t_e_ns") is not None:
                previous_settle = max((int(e["t_s_ns"]) for e in all_events if int(e["t_s_ns"]) <= int(event["t_c_ns"])), default=int(row_ns[0]))
                static_observations = [
                    obs for obs in observations
                    if previous_settle <= obs["t_img_ns"] - delta_ns < int(event["t_c_ns"])
                ]
                placements_e = kin.at(series, int(event["t_e_ns"]))
                if placements_e is not None and static_observations:
                    center = 0.5 * (
                        placements_e[f"{side}_dex1_finger_link_1"][:3, 3]
                        + placements_e[f"{side}_dex1_finger_link_2"][:3, 3]
                    )
                    static_by_object = {}
                    for name in objects_cfg["objects"]:
                        selected = sorted(
                            [obs for obs in static_observations if obs["object"] == name],
                            key=lambda item: int(item["t_img_ns"]),
                        )
                        if not selected:
                            continue
                        fits = []
                        for obs in selected:
                            t_state = obs["t_img_ns"]
                            placements = kin.at(series, t_state)
                            if placements is None:
                                continue
                            t_f_cam = placements["torso_link"] @ t_parent_cam
                            t_f_obj = t_f_cam @ obs["t_cam_tag"] @ inverse(obs["t_obj_tag"])
                            fits.append({**obs, "t_f_cam": t_f_cam, "initial": t_f_obj})
                        if not fits:
                            continue

                        def fit_static(items):
                            initial = robust_transform_mean([item["initial"] for item in items])
                            def residual(xi):
                                pose = perturb_right(initial, xi)
                                values = []
                                for item in items:
                                    t_cam_obj = inverse(item["t_f_cam"]) @ pose @ item["t_obj_tag"]
                                    values.extend((project_tag(t_cam_obj, item["tag_size_m"], k, dist) - item["corners_px"]).reshape(-1))
                                return np.asarray(values, dtype=np.float64)
                            fit = least_squares(residual, np.zeros(6), method="trf", loss="cauchy", f_scale=1.5, x_scale="jac")
                            pose = perturb_right(initial, fit.x)
                            errors = []
                            for item in items:
                                t_cam_obj = inverse(item["t_f_cam"]) @ pose @ item["t_obj_tag"]
                                projected = project_tag(t_cam_obj, item["tag_size_m"], k, dist)
                                errors.append(float(np.sqrt(np.mean(np.sum((projected - item["corners_px"]) ** 2, axis=1)))))
                            return pose, np.asarray(errors, dtype=np.float64)

                        _, static_errors = fit_static(fits)
                        moving = np.zeros(len(fits), dtype=bool)
                        begin = None
                        for index, error in enumerate(static_errors):
                            if error > 4.0 and begin is None:
                                begin = index
                            if begin is not None and (error <= 4.0 or index == len(static_errors) - 1):
                                end = index if error > 4.0 else index - 1
                                if end - begin + 1 >= 5:
                                    moving[begin:end + 1] = True
                                begin = None
                        static_indices = np.flatnonzero(~moving)
                        if not len(static_indices):
                            continue
                        boundaries = np.flatnonzero(np.diff(static_indices) > 1) + 1
                        static_runs = [run for run in np.split(static_indices, boundaries) if len(run)]
                        mesh = meshes[name]
                        vertices = np.asarray(mesh.vertices, dtype=np.float64)
                        for static_run in reversed(static_runs):
                            run_fits = [fits[int(index)] for index in static_run]
                            static_pose, errors = fit_static(run_fits)
                            inliers = [item for item, error in zip(run_fits, errors) if error <= 4.0]
                            if len(inliers) < 3:
                                continue
                            static_pose, errors = fit_static(inliers)
                            inliers = [item for item, error in zip(inliers, errors) if error <= 4.0]
                            if len(inliers) < 3:
                                continue
                            support_z = float(np.min((static_pose[:3, :3] @ vertices.T + static_pose[:3, 3:4])[2]))
                            depths = [float(item["t_cam_tag"][2, 3]) for item in inliers]
                            if abs(support_z - support_z_median[name]) > 0.10:
                                continue
                            if not depths or any(depth < 0.2 or depth > 1.5 for depth in depths):
                                continue
                            static_by_object[name] = static_pose
                            break
                    for name, t_f_obj in static_by_object.items():
                        mesh = meshes[name]
                        center_obj = (inverse(t_f_obj) @ np.r_[center, 1.0])[:3]
                        _, distances, _ = trimesh.proximity.closest_point_naive(mesh, center_obj.reshape(1, 3))
                        distance = float(distances[0])
                        if nearest_distance is None or distance < nearest_distance:
                            nearest_distance, associated = distance, name
            if nearest_distance is None or nearest_distance > 0.05:
                associated = None
            result.append({
                "arm": side,
                "t_c_ns": event["t_c_ns"],
                "t_e_ns": event.get("t_e_ns"),
                "t_r_ns": event["t_r_ns"],
                "t_s_ns": event["t_s_ns"],
                "held_object": associated or "",
                "empty_grasp": associated is None,
                "nearest_surface_distance_m": nearest_distance,
            })
    return result


def run_p4() -> dict:
    check_data_root()
    manifest = load_or_create_manifest()
    verify_manifest(manifest)
    objects_cfg, camera_cfg, april_cfg, sim_cfg = configs()
    delta_ns = 0
    support_z_median = _diagnostic_support_z_medians()
    trials = discover_trials()
    results = {}
    pending = []
    for trial in trials:
        check_data_root()
        rel = trial["rel"]
        if stage_done("P4", rel, manifest):
            results[rel] = read_json(trial_output(rel) / "P4.done.json")["result"]
            continue
        pending.append((trial, manifest, delta_ns, objects_cfg, camera_cfg, april_cfg, sim_cfg, support_z_median))
    for rel, result in process_map_ordered(_p4_trial_worker, pending):
        results[rel] = result
    results = {trial["rel"]: results[trial["rel"]] for trial in trials}
    return {"trial_count": len(trials), "results": results,
            "worker_count": min(MAX_WORKERS, len(pending))}


def _p4_trial_worker(task: tuple) -> tuple[str, dict]:
    trial, manifest, delta_ns, objects_cfg, camera_cfg, april_cfg, sim_cfg, support_z_median = task
    check_data_root()
    rel = trial["rel"]
    if trial["missing"]:
        result = {"trial": rel, "excluded": True, "missing": trial["missing"], "grasp_segments": []}
    else:
        table = _csv(trial["path"] / "data.csv")
        events = segment_grasps(table)
        grasp_list = _grasp_associations(
            trial, events, delta_ns, objects_cfg, camera_cfg, april_cfg, sim_cfg, support_z_median,
        )
        result = {
            "trial": rel,
            "grasp_segments": grasp_list,
            "contact_agreement_fraction": {s: events[s]["contact_agreement_fraction"] for s in ("left", "right")},
        }
        write_json_once(trial_output(rel) / "grasp_segments.json", result)
    write_stage_done("P4", rel, manifest, result)
    return rel, result
