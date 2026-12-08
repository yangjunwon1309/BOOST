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

from .common import (
    MAX_WORKERS, OUTPUT_ROOT, InputError, check_data_root, code_commit, discover_trials,
    load_or_create_manifest, percentiles, process_map_ordered, read_json, stage_done, trial_output, verify_manifest,
    write_json_once, write_stage_done,
)
from .geometry import (
    inverse, matrix_to_quat_wxyz, perturb_right, robust_transform_mean,
    se3_log, transform, transform_from_quat,
)
from .grasp import row_times, segment_grasps
from .kinematics import G1Dex1Kinematics, StateSeries
from .preprocess import _csv
from .stages import (
    _diagnostic_support_z_medians, camera_parameters, configs,
    offline_observations, project_tag, tag_corners,
)

_CAD_VERTICES: dict[str, np.ndarray] = {}


def _vec3(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(3)


def _pose_from_observation(obs: dict, placements: dict, t_parent_cam: np.ndarray) -> np.ndarray:
    t_f_cam = placements["torso_link"] @ t_parent_cam
    return t_f_cam @ obs["t_cam_tag"] @ inverse(obs["t_obj_tag"])


def _row_valid(table: pd.DataFrame) -> np.ndarray:
    names = ("robot_state_valid", "dex1_left_valid", "dex1_right_valid")
    return np.logical_and.reduce([
        pd.to_numeric(table[name], errors="coerce").to_numpy(dtype=np.float64) == 1
        for name in names
    ])


def _raw_grasps(table: pd.DataFrame) -> dict:
    raw = segment_grasps(table)
    return {
        side: {
            "events": raw[side]["events"],
            "phase": raw[side]["phase"],
            "held": raw[side]["held"],
            "contact_agreement_fraction": raw[side]["contact_agreement_fraction"],
            "contact_samples": raw[side]["contact_samples"],
        }
        for side in ("left", "right")
    }


def _residual_for_pose(
    xi: np.ndarray,
    initial: np.ndarray,
    observations: list[dict],
    object_to_tag: np.ndarray,
    k: np.ndarray,
    dist: np.ndarray,
) -> np.ndarray:
    t_f_obj = perturb_right(initial, xi)
    chunks = []
    for obs in observations:
        t_cam_obj = inverse(obs["t_f_cam"]) @ t_f_obj
        predicted = project_tag(t_cam_obj @ object_to_tag, obs["tag_size_m"], k, dist)
        chunks.append((predicted - obs["corners_px"]).reshape(-1))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)


def _fit_pose(initial: np.ndarray, observations: list[dict], object_to_tag: np.ndarray, k: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    if not observations:
        return initial, np.eye(6) * np.inf, {"observations": 0, "inliers": 0, "outliers": 0, "reproj_rms_px": None}

    def solve(items: list[dict]):
        return least_squares(
            lambda xi: _residual_for_pose(xi, initial, items, object_to_tag, k, dist),
            np.zeros(6), method="trf", loss="cauchy", f_scale=1.5, x_scale="jac",
        )

    first = solve(observations)
    estimate = perturb_right(initial, first.x)
    errors = []
    for obs in observations:
        pred = project_tag(inverse(obs["t_f_cam"]) @ estimate @ object_to_tag, obs["tag_size_m"], k, dist)
        errors.append(float(np.sqrt(np.mean(np.sum((pred - obs["corners_px"]) ** 2, axis=1)))))
    inlier_mask = np.asarray(errors) <= 4.0
    kept = [obs for obs, yes in zip(observations, inlier_mask) if yes]
    fit = solve(kept) if kept and len(kept) != len(observations) else first
    estimate = perturb_right(initial, fit.x)
    residual = _residual_for_pose(np.zeros(6), estimate, kept or observations, object_to_tag, k, dist)
    dof = max(1, len(residual) - 6)
    variance = float(residual @ residual) / dof
    information = fit.jac.T @ fit.jac
    covariance = np.linalg.pinv(information, rcond=1e-12) * variance
    final_errors = []
    for obs in observations:
        pred = project_tag(inverse(obs["t_f_cam"]) @ estimate @ object_to_tag, obs["tag_size_m"], k, dist)
        final_errors.append(float(np.sqrt(np.mean(np.sum((pred - obs["corners_px"]) ** 2, axis=1)))))
    final_inlier = np.asarray(final_errors) <= 4.0
    return estimate, covariance, {
        "observations": len(observations),
        "inliers": int(final_inlier.sum()),
        "outliers": int(len(observations) - final_inlier.sum()),
        "reproj_rms_px": float(np.sqrt(np.mean(np.square(np.asarray(final_errors)[final_inlier])))) if final_inlier.any() else None,
        "first_fit_outlier_count": int((~inlier_mask).sum()),
        "success": bool(fit.success),
        "cost": float(fit.cost),
        "covariance": covariance.tolist(),
    }


def _prior_residual(w: np.ndarray, hand: np.ndarray, y: np.ndarray, position_sigma: float, rotation_sigma_deg: float) -> np.ndarray:
    predicted = hand @ y
    translation = (w[:3, 3] - predicted[:3, 3]) / position_sigma
    rotation = Rotation.from_matrix(predicted[:3, :3].T @ w[:3, :3]).as_rotvec()
    return np.r_[translation, rotation / math.radians(rotation_sigma_deg)]


def _is_motion(obs: dict, static_pose: np.ndarray) -> bool:
    position = float(np.linalg.norm(obs["t_f_obj_ippe"][:3, 3] - static_pose[:3, 3]))
    rotation = math.degrees(float(Rotation.from_matrix(
        static_pose[:3, :3].T @ obs["t_f_obj_ippe"][:3, :3]
    ).magnitude()))
    return position > 0.008 or rotation > 4.0


def _cad_vertices(cad_path: str) -> np.ndarray:
    path = Path(cad_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[3] / path
    key = str(path)
    if key not in _CAD_VERTICES:
        check_data_root()
        mesh = trimesh.load(path, force="mesh", process=False)
        _CAD_VERTICES[key] = np.asarray(mesh.vertices, dtype=np.float64)
    return _CAD_VERTICES[key]


def _static_reprojection_rms(obs: dict, pose: np.ndarray, object_to_tag: np.ndarray, k: np.ndarray, dist: np.ndarray) -> float:
    predicted = project_tag(
        inverse(obs["t_f_cam"]) @ pose @ object_to_tag,
        obs["tag_size_m"], k, dist,
    )
    return float(np.sqrt(np.mean(np.sum((predicted - obs["corners_px"]) ** 2, axis=1))))


def _motion_runs(
    observations: list[dict], static_pose: np.ndarray, object_to_tag: np.ndarray, k: np.ndarray, dist: np.ndarray,
) -> list[list[dict]]:
    errors = [_static_reprojection_rms(obs, static_pose, object_to_tag, k, dist) for obs in observations]
    runs, begin = [], None
    for index, error in enumerate(errors):
        if error > 4.0 and begin is None:
            begin = index
        if begin is not None and (error <= 4.0 or index == len(errors) - 1):
            end = index if error > 4.0 else index - 1
            if end - begin + 1 >= 5:
                runs.append(observations[begin:end + 1])
            begin = None
    return runs


def _fit_object(
    object_name: str,
    observations: list[dict],
    events: list[dict],
    row_ns: np.ndarray,
    series: StateSeries,
    kin: G1Dex1Kinematics,
    t_obj_tag: np.ndarray,
    k: np.ndarray,
    dist: np.ndarray,
    support_z_median: dict[str, float],
    cad_path: str,
    camera_facing_rejected_times_ns: list[int] | None = None,
) -> dict:
    if not observations:
        return {"valid": False, "observations": [], "variables": [], "events": [], "motions": [], "static_ranges": [], "invalid_static_ranges": [], "static_validation": []}

    # Split a trial/object timeline into static intervals around associated grasps.
    associated = sorted((e for e in events if e.get("held_object") == object_name), key=lambda e: e["t_c_ns"])
    t0, t1 = int(row_ns[0]), int(row_ns[-1])
    event_windows = []
    for index, event in enumerate(associated):
        event_windows.append({**event, "event_id": index, "window_start": int(event["t_c_ns"]), "window_end": int(event["t_s_ns"])})
    boundaries = [t0] + [e["window_start"] for e in event_windows] + [e["window_end"] for e in event_windows] + [t1 + 1]
    static_ranges = []
    cursor = t0
    for event in event_windows:
        start, end = max(cursor, event["window_start"]), min(t1 + 1, event["window_end"])
        if start > cursor:
            static_ranges.append((cursor, start, len(static_ranges)))
        cursor = max(cursor, end)
    if cursor <= t1:
        static_ranges.append((cursor, t1 + 1, len(static_ranges)))
    if not event_windows:
        static_ranges = [(t0, t1 + 1, 0)]

    # First-pass static fits provide the prescribed static-pose motion test.
    for obs in observations:
        aligned = int(obs["t_aligned_ns"])
        obs["mode"] = "unassigned"
        for event in event_windows:
            if event.get("t_e_ns") is not None and event["t_e_ns"] <= aligned <= event["t_r_ns"]:
                obs["mode"] = "held"
                obs["event_id"] = event["event_id"]
                obs["side"] = event["arm"]
                break
            if event["window_start"] <= aligned <= event["window_end"]:
                obs["mode"] = "transient"
                obs["event_id"] = event["event_id"]
                break
        if obs["mode"] == "unassigned":
            for lo, hi, segment in static_ranges:
                if lo <= aligned < hi:
                    obs["mode"] = "static"
                    obs["static_segment"] = segment
                    break
    all_static_fits: dict[int, np.ndarray] = {}
    for _, _, segment in static_ranges:
        selected = sorted(
            [o for o in observations if o.get("mode") == "static" and o.get("static_segment") == segment],
            key=lambda item: item["t_aligned_ns"],
        )
        if selected:
            initial = robust_transform_mean([o["t_f_obj_ippe"] for o in selected])
            all_static_fits[segment] = _fit_pose(initial, selected, t_obj_tag, k, dist)[0]

    motions = []
    for lo, hi, segment in static_ranges:
        selected = sorted(
            [o for o in observations if o.get("mode") == "static" and o.get("static_segment") == segment],
            key=lambda item: item["t_aligned_ns"],
        )
        if segment not in all_static_fits:
            continue
        for run in _motion_runs(selected, all_static_fits[segment], t_obj_tag, k, dist):
            motion = {
                "source_segment": segment,
                "start_ns": min(o["t_aligned_ns"] for o in run),
                "end_ns": max(o["t_aligned_ns"] for o in run),
                "observations": run,
            }
            motions.append(motion)
            for obs in run:
                obs["mode"] = "motion"
                obs["motion_id"] = len(motions) - 1

    # Re-split static intervals on either side of detected motion spans.
    variables: list[dict] = []
    static_lookup = []
    invalid_static_ranges = []
    static_validation = []
    vertices = _cad_vertices(cad_path)
    object_support_median = float(support_z_median[object_name])
    for lo, hi, source_segment in static_ranges:
        intervals = [(lo, hi)]
        for motion in motions:
            if lo <= motion["start_ns"] < hi:
                next_intervals = []
                for a, b in intervals:
                    if a < motion["start_ns"]:
                        next_intervals.append((a, motion["start_ns"]))
                    if motion["end_ns"] + 1 < b:
                        next_intervals.append((motion["end_ns"] + 1, b))
                intervals = next_intervals
        for a, b in intervals:
            selected = sorted(
                [o for o in observations if o.get("mode") == "static" and a <= int(o["t_aligned_ns"]) < b],
                key=lambda item: int(item["t_aligned_ns"]),
            )
            if selected:
                initial = robust_transform_mean([o["t_f_obj_ippe"] for o in selected])
                candidate, _, fit_info = _fit_pose(initial, selected, t_obj_tag, k, dist)
                inliers = [o for o in selected if _static_reprojection_rms(o, candidate, t_obj_tag, k, dist) <= 4.0]
                support_z = float(np.min((candidate[:3, :3] @ vertices.T + candidate[:3, 3:4])[2]))
                depths = [float(o["t_cam_tag"][2, 3]) for o in inliers]
            else:
                candidate = np.eye(4)
                fit_info = {"observations": 0, "inliers": 0}
                inliers = []
                support_z = None
                depths = []
            depth_min = min(depths) if depths else None
            depth_max = max(depths) if depths else None
            ippe_stats = {}
            for solution_index in (0, 1):
                for field, suffix in (("reproj_px", "reproj_px"), ("depth_m", "depth_m")):
                    values = [
                        float(obs["ippe_solutions"][solution_index][field])
                        for obs in selected if len(obs.get("ippe_solutions", [])) > solution_index
                    ]
                    ippe_stats[f"ippe_h{solution_index + 1}_{suffix}_p50_p90_max"] = percentiles(values)
            camera_facing_rejected = sum(
                int(a) <= int(time_ns) < int(b)
                for time_ns in (camera_facing_rejected_times_ns or [])
            )
            source_motions = [motion for motion in motions if motion["source_segment"] == source_segment]
            reasons = []
            if len(inliers) < 3:
                reasons.append("inlier_observations_lt_3")
            if support_z is None or abs(support_z - object_support_median) > 0.10:
                reasons.append("support_z_outside_global_median_0.10m")
            if not depths or any(depth < 0.2 or depth > 1.5 for depth in depths):
                reasons.append("depth_outside_0.2_1.5m")
            valid_static = not reasons
            record = {
                "source_segment": int(source_segment), "start_ns": int(a), "end_ns": int(b),
                "observations": len(selected), "inliers": len(inliers), "support_z_m": support_z,
                "support_z_median_m": object_support_median, "depth_min_m": depth_min,
                "depth_max_m": depth_max, "depth_p50_p90_max_m": percentiles(depths),
                "camera_facing_rejected_detections": int(camera_facing_rejected),
                "source_segment_motion_count": len(source_motions),
                "source_segment_motion_observation_count": sum(len(motion["observations"]) for motion in source_motions),
                **ippe_stats, "valid": valid_static, "reasons": reasons,
            }
            static_validation.append(record)
            if not valid_static:
                invalid_static_ranges.append({
                    "source_segment": int(source_segment), "start_ns": int(a), "end_ns": int(b),
                    "observations": len(selected), "inliers": len(inliers), "reasons": reasons,
                })
                continue
            idx = len(variables)
            variables.append({
                "kind": "static", "id": idx, "start_ns": int(a), "end_ns": int(b),
                "source_segment": source_segment, "initial": candidate,
                "support_z_m": support_z, "static_validation": record,
            })
            static_lookup.append((a, b, idx))
    held_variables = {}
    for event in event_windows:
        if event.get("t_e_ns") is None:
            continue
        idx = len(variables)
        variables.append({"kind": "held", "id": idx, "event_id": event["event_id"], "side": event["arm"], "start_ns": int(event["t_e_ns"]), "end_ns": int(event["t_r_ns"])})
        held_variables[event["event_id"]] = idx
    for obs in observations:
        if obs.get("mode") == "static":
            obs["variable_id"] = next((idx for a, b, idx in static_lookup if a <= obs["t_aligned_ns"] < b), None)
        elif obs.get("mode") == "held":
            obs["variable_id"] = held_variables.get(obs.get("event_id"))

    # Transform observations into the variable frame for robust initial values.
    placements_by_obs = {}
    for obs in observations:
        if obs.get("mode") in ("static", "held", "motion"):
            placements = kin.at(series, int(obs["t_aligned_ns"]))
            if placements is None:
                obs["mode"] = "unassigned"
                continue
            obs["placements"] = placements
            obs["t_f_cam"] = placements["torso_link"] @ obs["t_parent_cam"]
            obs["t_f_obj_ippe"] = _pose_from_observation(obs, placements, obs["t_parent_cam"])
            placements_by_obs[id(obs)] = placements
            if obs.get("mode") == "held":
                obs["initial_variable_pose"] = inverse(placements[f"{obs['side']}_dex1_base_link"]) @ obs["t_f_obj_ippe"]
            else:
                obs["initial_variable_pose"] = obs["t_f_obj_ippe"]

    for variable in variables:
        items = [o for o in observations if o.get("variable_id") == variable["id"] and "initial_variable_pose" in o]
        if items:
            if not (variable["kind"] == "static" and "static_validation" in variable):
                variable["initial"] = robust_transform_mean([o["initial_variable_pose"] for o in items])
        else:
            nearest = min(observations, key=lambda o: abs(o["t_aligned_ns"] - variable["start_ns"]))
            placements = kin.at(series, int(nearest["t_aligned_ns"]))
            if variable["kind"] == "held" and placements is not None:
                variable["initial"] = inverse(placements[f"{variable['side']}_dex1_base_link"]) @ nearest["t_f_obj_ippe"]
            else:
                variable["initial"] = nearest["t_f_obj_ippe"].copy()

    # Soft continuity factors connect adjacent static/held/static variables.
    priors = []
    for event in event_windows:
        held_id = held_variables.get(event["event_id"])
        if held_id is None:
            continue
        prev = [idx for a, b, idx in static_lookup if b <= event["window_start"] + 1]
        nxt = [idx for a, b, idx in static_lookup if a >= event["window_end"]]
        side = event["arm"]
        if prev:
            priors.append({"w": prev[-1], "h": held_id, "time": int(event["t_e_ns"]), "position_sigma": 0.005, "rotation_sigma_deg": 3.0})
        if nxt:
            priors.append({"w": nxt[0], "h": held_id, "time": int(event["t_r_ns"]), "position_sigma": 0.010, "rotation_sigma_deg": 5.0})

    def residual(vector: np.ndarray, obs_set: list[dict]) -> np.ndarray:
        poses = [perturb_right(v["initial"], vector[6 * v["id"]:6 * v["id"] + 6]) for v in variables]
        chunks = []
        for obs in obs_set:
            vid = obs.get("variable_id")
            if vid is None or "t_f_cam" not in obs:
                continue
            variable = variables[vid]
            t_f_obj = poses[vid]
            if variable["kind"] == "held":
                t_f_hand = obs["placements"][f"{variable['side']}_dex1_base_link"]
                t_f_obj = t_f_hand @ t_f_obj
            pred = project_tag(inverse(obs["t_f_cam"]) @ t_f_obj @ obs["t_obj_tag"], obs["tag_size_m"], k, dist)
            chunks.append((pred - obs["corners_px"]).reshape(-1))
        for prior in priors:
            placements = kin.at(series, prior["time"])
            if placements is None:
                continue
            t_f_hand = placements[f"{variables[prior['h']]['side']}_dex1_base_link"]
            chunks.append(_prior_residual(
                poses[prior["w"]], t_f_hand, poses[prior["h"]],
                prior["position_sigma"], prior["rotation_sigma_deg"],
            ))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)

    usable = [o for o in observations if o.get("variable_id") is not None and "t_f_cam" in o]
    if variables and usable:
        initial_vector = np.zeros(len(variables) * 6, dtype=np.float64)
        fit = least_squares(lambda x: residual(x, usable), initial_vector, method="trf", loss="cauchy", f_scale=1.5, x_scale="jac")
        fitted = [perturb_right(v["initial"], fit.x[6*v["id"]:6*v["id"]+6]) for v in variables]
        errors = []
        for obs in usable:
            vi = obs["variable_id"]
            pose = fitted[vi]
            if variables[vi]["kind"] == "held":
                pose = obs["placements"][f"{variables[vi]['side']}_dex1_base_link"] @ pose
            image = project_tag(inverse(obs["t_f_cam"]) @ pose @ obs["t_obj_tag"], obs["tag_size_m"], k, dist)
            errors.append(float(np.sqrt(np.mean(np.sum((image - obs["corners_px"]) ** 2, axis=1)))))
        inlier = np.asarray(errors) <= 4.0
        inlier_obs = [o for o, yes in zip(usable, inlier) if yes]
        if inlier_obs and len(inlier_obs) != len(usable):
            fit = least_squares(lambda x: residual(x, inlier_obs), fit.x, method="trf", loss="cauchy", f_scale=1.5, x_scale="jac")
            fitted = [perturb_right(v["initial"], fit.x[6*v["id"]:6*v["id"]+6]) for v in variables]
        final_errors = []
        for obs in usable:
            vi = obs["variable_id"]
            pose = fitted[vi]
            if variables[vi]["kind"] == "held":
                pose = obs["placements"][f"{variables[vi]['side']}_dex1_base_link"] @ pose
            image = project_tag(inverse(obs["t_f_cam"]) @ pose @ obs["t_obj_tag"], obs["tag_size_m"], k, dist)
            final_errors.append(float(np.sqrt(np.mean(np.sum((image - obs["corners_px"]) ** 2, axis=1)))))
        res = residual(fit.x, inlier_obs or usable)
        dof = max(1, len(res) - len(fit.x))
        covariance_all = np.linalg.pinv(fit.jac.T @ fit.jac, rcond=1e-12) * (float(res @ res) / dof)
        for v in variables:
            sl = slice(6 * v["id"], 6 * v["id"] + 6)
            v["pose"] = fitted[v["id"]]
            v["covariance"] = covariance_all[sl, sl]
            inlier_ids = {id(o) for o in inlier_obs}
            rms_values = [e for o, e in zip(usable, final_errors) if o.get("variable_id") == v["id"] and id(o) in inlier_ids]
            v["fit"] = {
                "observations": sum(o.get("variable_id") == v["id"] for o in usable),
                "inliers": sum(o.get("variable_id") == v["id"] for o in inlier_obs),
                "outliers": sum(o.get("variable_id") == v["id"] for o in usable) - sum(o.get("variable_id") == v["id"] for o in inlier_obs),
                "success": bool(fit.success),
                "reproj_rms_px": float(np.sqrt(np.mean(np.square(rms_values)))) if rms_values else None,
            }
    else:
        fitted = []
        for v in variables:
            v["pose"] = v["initial"]
            v["covariance"] = np.full((6, 6), np.nan)
            v["fit"] = {"observations": 0, "inliers": 0, "outliers": 0, "success": False, "reproj_rms_px": None}

    # Motion is solved independently per observation from its single-frame pose hypothesis.
    for motion_id, motion in enumerate(motions):
        for obs in motion["observations"]:
            obs["t_f_cam"] = obs.get("t_f_cam")
            estimate, covariance, fit = _fit_pose(obs["t_f_obj_ippe"], [obs], obs["t_obj_tag"], k, dist)
            obs["motion_pose"] = estimate
            obs["motion_covariance"] = covariance
            obs["motion_fit"] = fit
            obs["motion_id"] = motion_id

    return {
        "valid": True,
        "observations": observations,
        "variables": variables,
        "events": event_windows,
        "motions": motions,
        "static_ranges": static_ranges,
        "invalid_static_ranges": invalid_static_ranges,
        "static_validation": static_validation,
    }


def _std_from_covariance(covariance: np.ndarray) -> tuple[float | None, float | None]:
    if covariance is None or not np.all(np.isfinite(covariance)):
        return None, None
    p = np.sqrt(np.maximum(np.diag(covariance)[:3], 0.0))
    r = np.sqrt(np.maximum(np.diag(covariance)[3:], 0.0))
    return float(np.linalg.norm(p) * 1000.0), float(math.degrees(np.linalg.norm(r)))


def _pose_row(estimate: np.ndarray, valid: bool, source: str, segment_id: int | str, covariance: np.ndarray | None, gap_s: float | None) -> dict:
    q = matrix_to_quat_wxyz(estimate[:3, :3])
    pos_std, rot_std = _std_from_covariance(covariance)
    return {
        "valid": int(valid), "p": estimate[:3, 3].tolist(), "q": q.tolist(), "source": source,
        "segment_id": segment_id, "pos_std_mm": pos_std, "rot_std_deg": rot_std, "gap_s": gap_s,
    }


def _model_at(model: dict, time_ns: int, side: str, kin: G1Dex1Kinematics, series: StateSeries) -> dict | None:
    for event in model["events"]:
        if event.get("t_e_ns") is None:
            continue
        if event["t_e_ns"] <= time_ns <= event["t_r_ns"]:
            variable = next((v for v in model["variables"] if v["kind"] == "held" and v["event_id"] == event["event_id"]), None)
            placements = kin.at(series, time_ns)
            if variable is not None and placements is not None:
                return {"pose": placements[f"{variable['side']}_dex1_base_link"] @ variable["pose"], "source": f"held_{variable['side']}", "segment_id": variable["id"], "covariance": variable["covariance"], "gap_s": None, "variable": variable}
        if event["window_start"] <= time_ns < event.get("t_e_ns", event["window_end"]):
            held = next((v for v in model["variables"] if v["kind"] == "held" and v["event_id"] == event["event_id"]), None)
            before = [v for v in model["variables"] if v["kind"] == "static" and v["end_ns"] <= event["window_start"] + 1]
            if held is not None:
                start = before[-1]["pose"] if before else held["pose"]
                placements = kin.at(series, int(event["t_e_ns"]))
                finish = placements[f"{event['arm']}_dex1_base_link"] @ held["pose"] if placements is not None else held["pose"]
                u = (time_ns - event["window_start"]) / max(1, event["t_e_ns"] - event["window_start"])
                from .geometry import interpolate_transform
                pose = interpolate_transform(start, finish, u)
                gap = min((abs(time_ns - o["t_aligned_ns"]) for o in model["observations"]), default=0) * 1e-9
                return {"pose": pose, "source": "transient", "segment_id": f"{event['event_id']}_close", "covariance": held["covariance"], "gap_s": gap}
        if event["t_r_ns"] < time_ns <= event["window_end"]:
            held = next((v for v in model["variables"] if v["kind"] == "held" and v["event_id"] == event["event_id"]), None)
            after = [v for v in model["variables"] if v["kind"] == "static" and v["start_ns"] >= event["window_end"]]
            if held is not None:
                placements = kin.at(series, int(event["t_r_ns"]))
                start = placements[f"{event['arm']}_dex1_base_link"] @ held["pose"] if placements is not None else held["pose"]
                finish = after[0]["pose"] if after else start
                u = (time_ns - event["t_r_ns"]) / max(1, event["window_end"] - event["t_r_ns"])
                from .geometry import interpolate_transform
                pose = interpolate_transform(start, finish, u)
                gap = min((abs(time_ns - o["t_aligned_ns"]) for o in model["observations"]), default=0) * 1e-9
                return {"pose": pose, "source": "transient", "segment_id": f"{event['event_id']}_release", "covariance": held["covariance"], "gap_s": gap}
    for motion in model["motions"]:
        if motion["start_ns"] <= time_ns <= motion["end_ns"]:
            values = motion["observations"]
            stamps = np.asarray([o["t_aligned_ns"] for o in values], dtype=np.int64)
            index = int(np.searchsorted(stamps, time_ns, side="left"))
            if index <= 0:
                pose, covariance = values[0]["motion_pose"], values[0]["motion_covariance"]
                gap = abs(time_ns - int(stamps[0])) * 1e-9
            elif index >= len(values):
                pose, covariance = values[-1]["motion_pose"], values[-1]["motion_covariance"]
                gap = abs(time_ns - int(stamps[-1])) * 1e-9
            else:
                left, right = values[index - 1], values[index]
                from .geometry import interpolate_transform
                u = (time_ns - int(stamps[index - 1])) / max(1, int(stamps[index] - stamps[index - 1]))
                pose = interpolate_transform(left["motion_pose"], right["motion_pose"], u)
                covariance = (1 - u) * left["motion_covariance"] + u * right["motion_covariance"]
                gap = min(time_ns - int(stamps[index - 1]), int(stamps[index]) - time_ns) * 1e-9
            return {"pose": pose, "source": "motion", "segment_id": f"motion_{motion['observations'][0]['motion_id']}", "covariance": covariance, "gap_s": gap}
    for invalid in model.get("invalid_static_ranges", []):
        if int(invalid["start_ns"]) <= time_ns < int(invalid["end_ns"]):
            if int(invalid.get("observations", 0)) == 0:
                return None
            before = [
                v for v in model["variables"]
                if v["kind"] == "static" and int(v["end_ns"]) <= int(invalid["start_ns"])
            ]
            after = [
                v for v in model["variables"]
                if v["kind"] == "static" and int(v["start_ns"]) >= int(invalid["end_ns"])
            ]
            if before and after:
                left = max(before, key=lambda value: int(value["end_ns"]))
                right = min(after, key=lambda value: int(value["start_ns"]))
                from .geometry import interpolate_transform
                u = (time_ns - int(invalid["start_ns"])) / max(
                    1, int(invalid["end_ns"]) - int(invalid["start_ns"]),
                )
                pose = interpolate_transform(left["pose"], right["pose"], u)
                covariance = (1.0 - u) * left["covariance"] + u * right["covariance"]
                gap = min(
                    (abs(time_ns - int(o["t_aligned_ns"])) for o in model["observations"]),
                    default=0,
                ) * 1e-9
                return {
                    "pose": pose, "source": "transient",
                    "segment_id": int(invalid["source_segment"]),
                    "covariance": covariance, "gap_s": gap,
                }
            return None
    statics = [v for v in model["variables"] if v["kind"] == "static" and v["start_ns"] <= time_ns < v["end_ns"]]
    if statics:
        variable = statics[0]
        return {"pose": variable["pose"], "source": "static", "segment_id": variable["id"], "covariance": variable["covariance"], "gap_s": None, "variable": variable}
    return None


def _serialize_model(model: dict) -> dict:
    variables = []
    for variable in model["variables"]:
        variables.append({
            key: (value.tolist() if isinstance(value, np.ndarray) else value)
            for key, value in variable.items() if key not in ("initial",)
        })
    return {
        "valid": model["valid"],
        "variables": variables,
        "events": [{key: value for key, value in event.items() if key != "observations"} for event in model["events"]],
        "motions": [{
            "source_segment": m.get("source_segment"),
            "start_ns": m["start_ns"], "end_ns": m["end_ns"], "observation_count": len(m["observations"]),
            "outlier_count": sum(o.get("motion_fit", {}).get("outliers", 0) for o in m["observations"]),
            "inlier_count": sum(o.get("motion_fit", {}).get("inliers", 0) for o in m["observations"]),
        } for m in model["motions"]],
        "static_ranges": model["static_ranges"],
        "invalid_static_ranges": model.get("invalid_static_ranges", []),
        "static_validation": model.get("static_validation", []),
        "observation_count": len(model["observations"]),
        "outlier_count": sum(v.get("fit", {}).get("outliers", 0) for v in model["variables"]),
        "inlier_count": sum(v.get("fit", {}).get("inliers", 0) for v in model["variables"]),
    }


def _trial_p5(
    trial: dict, objects_cfg: dict, camera_cfg: dict, april_cfg: dict,
    sim_cfg: dict, delta_ns: int, support_z_median: dict[str, float],
) -> dict:
    check_data_root()
    path, rel = trial["path"], trial["rel"]
    table = _csv(path / "data.csv")
    row_ns = row_times(table)
    series = StateSeries.from_table(table)
    kin = G1Dex1Kinematics(Path(__file__).resolve().parents[3], sim_cfg)
    grasps = _raw_grasps(table)
    p4 = read_json(trial_output(rel) / "grasp_segments.json")
    events = p4["grasp_segments"]
    observation_gate_counts: dict[str, dict[str, int]] = {}
    observations = offline_observations(path, objects_cfg, april_cfg, observation_gate_counts)
    k, dist = camera_parameters(april_cfg)
    ext = camera_cfg["head_camera"]["T_parent_cam"]
    t_parent_cam = transform_from_quat(_vec3(ext["xyz_m"]), np.asarray(ext["quat_wxyz"], dtype=np.float64))
    prepared = []
    for obs in observations:
        aligned = int(obs["t_img_ns"] - delta_ns)
        placements = kin.at(series, aligned)
        if placements is None:
            continue
        obs = dict(obs)
        obs["t_aligned_ns"] = aligned
        obs["t_parent_cam"] = t_parent_cam
        obs["placements"] = placements
        obs["t_f_cam"] = placements["torso_link"] @ t_parent_cam
        obs["t_f_obj_ippe"] = _pose_from_observation(obs, placements, t_parent_cam)
        prepared.append(obs)

    object_models = {}
    for name, spec in objects_cfg["objects"].items():
        object_obs = [o for o in prepared if o["object"] == name]
        object_gate_counts = observation_gate_counts.setdefault(name, {})
        rejected_times = object_gate_counts.pop("camera_facing_rejected_times_ns", [])
        object_gate_counts["camera_facing_rejected_detections"] = len(rejected_times)
        object_gate_counts["fk_available_observations"] = len(object_obs)
        object_gate_counts["fk_unavailable_observations"] = (
            object_gate_counts.get("accepted_detections", 0) - len(object_obs)
        )
        object_to_tag = transform_from_quat(_vec3(spec["T_obj_tag"]["xyz_m"]), np.asarray(spec["T_obj_tag"]["quat_wxyz"], dtype=np.float64))
        object_models[name] = _fit_object(
            name, object_obs, events, row_ns, series, kin, object_to_tag, k, dist,
            support_z_median, spec["cad_path"],
            [int(value) - int(delta_ns) for value in rejected_times],
        )
        static_validation = object_models[name].get("static_validation", [])
        object_gate_counts.update({
            "static_segments": len(static_validation),
            "zero_observation_static_segments": sum(int(item["observations"]) == 0 for item in static_validation),
            "static_segments_inliers_lt_3": sum(int(item["inliers"]) < 3 for item in static_validation),
            "static_segments_support_z_outside_0.10m": sum(
                "support_z_outside_global_median_0.10m" in item["reasons"] for item in static_validation
            ),
            "static_segments_depth_outside_0.2_1.5m": sum(
                "depth_outside_0.2_1.5m" in item["reasons"] for item in static_validation
            ),
            "motion_segments": len(object_models[name].get("motions", [])),
            "motion_observations": sum(len(item["observations"]) for item in object_models[name].get("motions", [])),
            "static_segments_with_camera_facing_rejections": sum(
                int(item["camera_facing_rejected_detections"]) > 0 for item in static_validation
            ),
        })

    rows = []
    valid_rows = _row_valid(table)
    for i in range(len(table)):
        check_data_root()
        time_ns = int(row_ns[i])
        row = table.iloc[i]
        try:
            placements = kin.sample_row(row)
        except (KeyError, ValueError, FloatingPointError):
            placements = {}
        result = {"row": i, "t_row_ns": time_ns, "row_valid": int(valid_rows[i])}
        for side in ("left", "right"):
            hand = placements.get(f"{side}_dex1_base_link", np.eye(4))
            q = matrix_to_quat_wxyz(hand[:3, :3])
            result.update({
                f"{side}_hand_px": float(hand[0, 3]), f"{side}_hand_py": float(hand[1, 3]), f"{side}_hand_pz": float(hand[2, 3]),
                f"{side}_hand_qw": float(q[0]), f"{side}_hand_qx": float(q[1]), f"{side}_hand_qy": float(q[2]), f"{side}_hand_qz": float(q[3]),
                f"{side}_grip_q": float(row[f"dex1_{side}_q"]), f"{side}_grip_cmd_q": float(row[f"dex1_{side}_cmd_q"]),
                f"{side}_phase": int(grasps[side]["phase"][i]), f"{side}_held_object": "",
            })
            for event in events:
                if event["arm"] == side and event.get("held_object") and event.get("t_e_ns") is not None and event["t_e_ns"] <= time_ns <= event["t_r_ns"]:
                    result[f"{side}_held_object"] = event["held_object"]
                    break
        for name, model in object_models.items():
            pose_data = _model_at(model, time_ns, "", kin, series) if model["valid"] else None
            prefix = name
            if pose_data is None:
                pose = np.eye(4)
                result.update({
                    f"{prefix}_valid": 0, f"{prefix}_px": 0.0, f"{prefix}_py": 0.0, f"{prefix}_pz": 0.0,
                    f"{prefix}_qw": 1.0, f"{prefix}_qx": 0.0, f"{prefix}_qy": 0.0, f"{prefix}_qz": 0.0,
                    f"{prefix}_source": "", f"{prefix}_segment_id": "", f"{prefix}_pos_std_mm": "",
                    f"{prefix}_rot_std_deg": "", f"{prefix}_gap_s": "",
                })
                continue
            packed = _pose_row(pose_data["pose"], True, pose_data["source"], pose_data["segment_id"], pose_data.get("covariance"), pose_data.get("gap_s"))
            p, q = packed["p"], packed["q"]
            result.update({
                f"{prefix}_valid": 1, f"{prefix}_px": p[0], f"{prefix}_py": p[1], f"{prefix}_pz": p[2],
                f"{prefix}_qw": q[0], f"{prefix}_qx": q[1], f"{prefix}_qy": q[2], f"{prefix}_qz": q[3],
                f"{prefix}_source": packed["source"], f"{prefix}_segment_id": packed["segment_id"],
                f"{prefix}_pos_std_mm": packed["pos_std_mm"] if packed["pos_std_mm"] is not None else "",
                f"{prefix}_rot_std_deg": packed["rot_std_deg"] if packed["rot_std_deg"] is not None else "",
                f"{prefix}_gap_s": packed["gap_s"] if packed["gap_s"] is not None else "",
            })
        rows.append(result)
    pose_table = pd.DataFrame(rows)
    out_csv = trial_output(rel) / "objects_pose.csv"
    if out_csv.exists():
        raise InputError(f"refusing to overwrite existing output: {out_csv}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pose_table.to_csv(out_csv, index=False)
    fit_doc = {
        "trial": rel,
        "delta_ns": delta_ns,
        "row_count": len(table),
        "row_valid_count": int(valid_rows.sum()),
        "contact_agreement_fraction": {side: grasps[side]["contact_agreement_fraction"] for side in ("left", "right")},
        "objects": {name: _serialize_model(model) for name, model in object_models.items()},
        "observation_gate_counts": observation_gate_counts,
        "imu_rotation_range_deg": _imu_rotation_range(table),
    }
    write_json_once(trial_output(rel) / "object_fit.json", fit_doc)
    return fit_doc


def _imu_rotation_range(table: pd.DataFrame) -> dict:
    from .geometry import quat_wxyz_to_matrix
    values = []
    for row in table[["base_quat_w", "base_quat_x", "base_quat_y", "base_quat_z"]].to_numpy(dtype=np.float64):
        if np.all(np.isfinite(row)) and np.linalg.norm(row) > 0:
            rotation = Rotation.from_matrix(quat_wxyz_to_matrix(row))
            values.append(rotation.as_euler("xyz", degrees=True))
    if not values:
        return {"roll_pitch_yaw_deg_max_minus_min": [None, None, None]}
    array = np.asarray(values)
    return {"roll_pitch_yaw_deg_max_minus_min": (np.max(array, axis=0) - np.min(array, axis=0)).tolist()}


def run_p5() -> dict:
    check_data_root()
    manifest = load_or_create_manifest()
    verify_manifest(manifest)
    objects_cfg, camera_cfg, april_cfg, sim_cfg = configs()
    delta = read_json(OUTPUT_ROOT / "delta.json")["result"]
    support_z_median = _diagnostic_support_z_medians()
    trials = discover_trials()
    results = {}
    pending = []
    for trial in trials:
        check_data_root()
        rel = trial["rel"]
        if stage_done("P5", rel, manifest):
            results[rel] = read_json(trial_output(rel) / "P5.done.json")["result"]
            continue
        pending.append((
            trial, manifest, objects_cfg, camera_cfg, april_cfg, sim_cfg,
            int(delta["delta_ns"]), support_z_median,
        ))
    for rel, result in process_map_ordered(_p5_trial_worker, pending):
        results[rel] = result
    results = {trial["rel"]: results[trial["rel"]] for trial in trials}
    return {"trial_count": len(trials), "results": results,
            "worker_count": min(MAX_WORKERS, len(pending))}


def _p5_trial_worker(task: tuple) -> tuple[str, dict]:
    trial, manifest, objects_cfg, camera_cfg, april_cfg, sim_cfg, delta_ns, support_z_median = task
    check_data_root()
    rel = trial["rel"]
    if trial["missing"]:
        result = {"trial": rel, "excluded": True, "missing": trial["missing"]}
    else:
        result = _trial_p5(
            trial, objects_cfg, camera_cfg, april_cfg, sim_cfg, delta_ns, support_z_median,
        )
    write_stage_done("P5", rel, manifest, result)
    return rel, result
