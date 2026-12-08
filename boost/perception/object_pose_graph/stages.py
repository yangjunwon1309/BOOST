from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import trimesh
from scipy.optimize import least_squares

from .common import (
    DATA_ROOT,
    LIVE_TAG_FILE,
    OFFLINE_TAG_FILE,
    OUTPUT_ROOT,
    ROOT,
    InputError,
    check_data_root,
    code_commit,
    discover_trials,
    load_or_create_manifest,
    load_yaml,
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
    return (
        load_yaml(ROOT / "configs/perception/objects.yaml"),
        load_yaml(ROOT / "configs/perception/camera_extrinsics.yaml"),
        load_yaml(ROOT / "configs/perception/apriltag.yaml"),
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


def offline_observations(path: Path, objects_cfg: dict) -> list[dict]:
    check_data_root()
    table = _csv(path / OFFLINE_TAG_FILE)
    k, dist = camera_parameters(load_yaml(ROOT / "configs/perception/apriltag.yaml"))
    expected = {name: spec for name, spec in objects_cfg["objects"].items()}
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
                    hypotheses.append(transform(np.asarray(tvec, dtype=np.float64).reshape(3), rotation))
            scored = []
            for candidate in hypotheses:
                projected = project_tag(candidate, float(spec["tag_size_m"]), k, dist)
                rms = float(np.sqrt(np.mean(np.sum((projected - corners) ** 2, axis=1))))
                if not any(np.allclose(candidate, prior, atol=1e-9) for _, prior in scored):
                    scored.append((rms, candidate))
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
    grasps = segment_grasps(table)
    events = [(side, event) for side in ("left", "right") for event in grasps[side]["events"] if event.get("t_e_ns") is not None]
    observations = offline_observations(path, objects_cfg)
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
            for object_name in sorted(by_object):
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
    for trial in trials:
        check_data_root()
        rel = trial["rel"]
        if stage_done("P1", rel, manifest):
            costs_by_trial[rel] = read_json(trial_output(rel) / "P1.done.json")["result"]
            continue
        result = {"trial": rel, "excluded": True, "missing": trial["missing"]} if trial["missing"] else _delta_trial_costs(trial, objects_cfg, camera_cfg, april_cfg, sim_cfg)
        write_stage_done("P1", rel, manifest, result)
        costs_by_trial[rel] = result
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
    best = int(np.argmin(total))
    result = {
        "delta_ms": int(offsets[best]),
        "delta_ns": int(offsets[best] * 1e6),
        "offsets_ms": offsets,
        "costs": total.tolist(),
        "trial_costs": costs_by_trial,
    }
    write_json_once(delta_path, {"signature": signature, "result": result})
    return result


def _pose_errors(table: pd.DataFrame, kin: G1Dex1Kinematics) -> dict:
    result = {}
    robot_valid = pd.to_numeric(table["robot_state_valid"], errors="coerce").to_numpy(dtype=np.float64) == 1
    for side in ("left", "right"):
        wrist_valid = pd.to_numeric(table[f"{side}_wrist_valid"], errors="coerce").to_numpy(dtype=np.float64) == 1
        indices = np.flatnonzero(robot_valid & wrist_valid)
        trans = {frame: [] for frame in (f"{side}_wrist_yaw_link", f"{side}_dex1_base_link")}
        rot = {frame: [] for frame in trans}
        for i in indices:
            check_data_root()
            row = table.iloc[int(i)]
            try:
                placements = kin.sample_row(row)
                p_data = np.array([float(row[f"{side}_wrist_pos_{axis}"]) for axis in "xyz"], dtype=np.float64)
                r_data = np.array([[float(row[f"{side}_wrist_rot_{r}{c}"]) for c in range(3)] for r in range(3)], dtype=np.float64)
                for frame in trans:
                    t = placements[frame]
                    trans[frame].append(float(np.linalg.norm(t[:3, 3] - p_data)))
                    rot[frame].append(math.degrees(rotation_distance(t[:3, :3], r_data)))
            except (ValueError, KeyError, FloatingPointError):
                continue
        candidates = {}
        for frame in trans:
            candidates[frame] = {
                "rows": len(trans[frame]),
                "position_error_m_p50": float(np.median(trans[frame])) if trans[frame] else None,
                "rotation_error_deg_p50": float(np.median(rot[frame])) if rot[frame] else None,
            }
        selected = [frame for frame, values in candidates.items() if _fk_candidate_pass(
            values["position_error_m_p50"], values["rotation_error_deg_p50"]
        )]
        result[side] = {"candidates": candidates, "selected_frame": selected[0] if selected else None, "valid_rows": len(indices)}
        if not selected:
            raise InputError(f"P2 FK hard validation failed for {side}: {candidates}")
    return result


def _fk_candidate_pass(position_error_m: float | None, rotation_error_deg: float | None) -> bool:
    return position_error_m is not None and rotation_error_deg is not None and position_error_m <= 0.001 and rotation_error_deg <= 0.5


def run_p2() -> dict:
    check_data_root()
    manifest = load_or_create_manifest()
    verify_manifest(manifest)
    _, _, _, sim_cfg = configs()
    kin = G1Dex1Kinematics(ROOT, sim_cfg)
    trials = discover_trials()
    results = {}
    for trial in trials:
        check_data_root()
        rel = trial["rel"]
        if stage_done("P2", rel, manifest):
            results[rel] = read_json(trial_output(rel) / "P2.done.json")["result"]
            continue
        result = {"trial": rel, "excluded": True, "missing": trial["missing"]} if trial["missing"] else _pose_errors(_csv(trial["path"] / "data.csv"), kin)
        write_stage_done("P2", rel, manifest, result)
        results[rel] = result
    return {"trial_count": len(trials), "results": results}


def _load_mesh(path: Path) -> trimesh.Trimesh:
    check_data_root()
    mesh = trimesh.load(path, force="mesh", process=False)
    return mesh if isinstance(mesh, trimesh.Trimesh) else mesh.dump(concatenate=True)


def _grasp_associations(trial: dict, events: dict, delta_ns: int, objects_cfg: dict, camera_cfg: dict, april_cfg: dict, sim_cfg: dict) -> list[dict]:
    path = trial["path"]
    table = _csv(path / "data.csv")
    row_ns = row_times(table)
    series = StateSeries.from_table(table)
    kin = G1Dex1Kinematics(ROOT, sim_cfg)
    observations = offline_observations(path, objects_cfg)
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
                        selected = [obs for obs in static_observations if obs["object"] == name]
                        if not selected:
                            continue
                        fits = []
                        for obs in selected:
                            t_state = obs["t_img_ns"] - delta_ns
                            placements = kin.at(series, t_state)
                            if placements is None:
                                continue
                            t_f_cam = placements["torso_link"] @ t_parent_cam
                            t_f_obj = t_f_cam @ obs["t_cam_tag"] @ inverse(obs["t_obj_tag"])
                            fits.append({**obs, "t_f_cam": t_f_cam, "initial": t_f_obj})
                        if not fits:
                            continue
                        initial = robust_transform_mean([item["initial"] for item in fits])
                        def residual(xi):
                            pose = perturb_right(initial, xi)
                            values = []
                            for item in fits:
                                t_cam_obj = inverse(item["t_f_cam"]) @ pose @ item["t_obj_tag"]
                                values.extend((project_tag(t_cam_obj, item["tag_size_m"], k, dist) - item["corners_px"]).reshape(-1))
                            return np.asarray(values, dtype=np.float64)
                        fit = least_squares(residual, np.zeros(6), method="trf", loss="cauchy", f_scale=1.5, x_scale="jac")
                        static_by_object[name] = perturb_right(initial, fit.x)
                    for name, t_f_obj in static_by_object.items():
                        mesh = meshes[name]
                        center_obj = (inverse(t_f_obj) @ np.r_[center, 1.0])[:3]
                        _, distances, _ = trimesh.proximity.closest_point_naive(mesh, center_obj.reshape(1, 3))
                        distance = float(distances[0])
                        if nearest_distance is None or distance < nearest_distance:
                            nearest_distance, associated = distance, name
            if nearest_distance is None or nearest_distance > 0.03:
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
    delta_doc = read_json(OUTPUT_ROOT / "delta.json")
    delta_ns = int(delta_doc["result"]["delta_ns"])
    trials = discover_trials()
    results = {}
    for trial in trials:
        check_data_root()
        rel = trial["rel"]
        if stage_done("P4", rel, manifest):
            results[rel] = read_json(trial_output(rel) / "P4.done.json")["result"]
            continue
        if trial["missing"]:
            result = {"trial": rel, "excluded": True, "missing": trial["missing"], "grasp_segments": []}
        else:
            table = _csv(trial["path"] / "data.csv")
            events = segment_grasps(table)
            grasp_list = _grasp_associations(trial, events, delta_ns, objects_cfg, camera_cfg, april_cfg, sim_cfg)
            result = {
                "trial": rel,
                "grasp_segments": grasp_list,
                "contact_agreement_fraction": {s: events[s]["contact_agreement_fraction"] for s in ("left", "right")},
            }
            write_json_once(trial_output(rel) / "grasp_segments.json", result)
        write_stage_done("P4", rel, manifest, result)
        results[rel] = result
    return {"trial_count": len(trials), "results": results}
