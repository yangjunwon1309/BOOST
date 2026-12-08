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
    best = int(np.argmin(total))
    result = {
        "delta_ms": int(offsets[best]),
        "delta_ns": int(offsets[best] * 1e6),
        "offsets_ms": offsets,
        "costs": total.tolist(),
        "trial_costs": costs_by_trial,
    }
    write_json_once(delta_path, {"signature": signature, "result": result})
    return {**result, "worker_count": min(MAX_WORKERS, len(pending))}


def _pose_error_rows(table: pd.DataFrame, kin: G1Dex1Kinematics) -> tuple[dict, dict]:
    result = {}
    raw = {}
    robot_valid = pd.to_numeric(table["robot_state_valid"], errors="coerce").to_numpy(dtype=np.float64) == 1
    for side in ("left", "right"):
        wrist_valid = pd.to_numeric(table[f"{side}_wrist_valid"], errors="coerce").to_numpy(dtype=np.float64) == 1
        indices = np.flatnonzero(robot_valid & wrist_valid)
        frames = (f"{side}_wrist_yaw_link", f"{side}_dex1_base_link")
        trans = {frame: [] for frame in frames}
        rot = {frame: [] for frame in frames}
        for i in indices:
            check_data_root()
            row = table.iloc[int(i)]
            try:
                placements = kin.sample_row(row)
                p_data = np.array([float(row[f"{side}_wrist_pos_{axis}"]) for axis in "xyz"], dtype=np.float64)
                r_data = np.array([[float(row[f"{side}_wrist_rot_{r}{c}"]) for c in range(3)] for r in range(3)], dtype=np.float64)
                if not np.all(np.isfinite(p_data)) or not np.all(np.isfinite(r_data)):
                    continue
                for frame in trans:
                    t = placements[frame]
                    # Express the pose residual in the recorded wrist frame. A fixed
                    # link offset then remains constant as the arm changes posture.
                    trans[frame].append(r_data.T @ (t[:3, 3] - p_data))
                    rot[frame].append(Rotation.from_matrix(r_data.T @ t[:3, :3]).as_rotvec())
            except (ValueError, KeyError, FloatingPointError):
                continue
        candidates = {}
        raw[side] = {}
        for frame in trans:
            p_local_m = np.asarray(trans[frame], dtype=np.float64).reshape(-1, 3)
            r_local_rad = np.asarray(rot[frame], dtype=np.float64).reshape(-1, 3)
            p_error_mm = np.linalg.norm(p_local_m, axis=1) * 1000.0
            r_error_deg = np.linalg.norm(r_local_rad, axis=1) * (180.0 / math.pi)
            p_std_mm = np.std(p_local_m, axis=0, ddof=0) * 1000.0 if len(p_local_m) else np.full(3, np.nan)
            r_local_deg = r_local_rad * (180.0 / math.pi)
            r_std_deg = np.std(r_local_deg, axis=0, ddof=0) if len(r_local_deg) else np.full(3, np.nan)
            candidates[frame] = {
                "rows": int(len(p_error_mm)),
                "position_error_mm_p50_p90_max": [float(x) for x in np.percentile(p_error_mm, [50, 90, 100])] if len(p_error_mm) else [None] * 3,
                "rotation_error_deg_p50_p90_max": [float(x) for x in np.percentile(r_error_deg, [50, 90, 100])] if len(r_error_deg) else [None] * 3,
                "position_offset_local_mean_mm": (np.mean(p_local_m, axis=0) * 1000.0).tolist() if len(p_local_m) else [None] * 3,
                "position_offset_local_std_mm": p_std_mm.tolist() if len(p_local_m) else [None] * 3,
                "position_offset_local_scatter_mm": float(np.linalg.norm(p_std_mm)) if len(p_local_m) else None,
                "position_error_norm_std_mm": float(np.std(p_error_mm, ddof=0)) if len(p_error_mm) else None,
                "rotation_offset_local_mean_deg": np.mean(r_local_deg, axis=0).tolist() if len(r_local_deg) else [None] * 3,
                "rotation_offset_local_std_deg": r_std_deg.tolist() if len(r_local_deg) else [None] * 3,
                "rotation_offset_local_scatter_deg": float(np.linalg.norm(r_std_deg)) if len(r_local_deg) else None,
                "rotation_error_norm_std_deg": float(np.std(r_error_deg, ddof=0)) if len(r_error_deg) else None,
            }
            raw[side][frame] = {"position_error_mm": p_error_mm, "rotation_error_deg": r_error_deg,
                                "position_offset_local_mm": p_local_m * 1000.0,
                                "rotation_offset_local_deg": r_local_deg}
        selected = [frame for frame, values in candidates.items() if _fk_candidate_pass(
            None if values["position_error_mm_p50_p90_max"][0] is None else values["position_error_mm_p50_p90_max"][0] / 1000.0,
            values["rotation_error_deg_p50_p90_max"][0]
        )]
        result[side] = {"candidates": candidates, "selected_frame": selected[0] if selected else None, "valid_rows": len(indices)}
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
    trial, manifest, sim_cfg, recompute = task
    check_data_root()
    rel = trial["rel"]
    done = stage_done("P2", rel, manifest)
    if done and not recompute:
        return rel, done["result"], {}
    if trial["missing"]:
        result, raw = {"trial": rel, "excluded": True, "missing": trial["missing"]}, {}
    else:
        kin = G1Dex1Kinematics(ROOT, sim_cfg)
        table = _csv(trial["path"] / "data.csv")
        result, raw = _pose_error_rows(table, kin)
        result["trial"] = rel
    if not done:
        write_stage_done("P2", rel, manifest, result)
    return rel, result, raw


def _aggregate_p2(results: dict, raw_by_trial: dict) -> dict:
    links = {}
    for side in ("left", "right"):
        for suffix in ("wrist_yaw_link", "dex1_base_link"):
            frame = f"{side}_{suffix}"
            raw_items = [trial_raw[side][frame] for trial_raw in raw_by_trial.values() if side in trial_raw and frame in trial_raw[side]]
            p_err = np.concatenate([item["position_error_mm"] for item in raw_items]) if raw_items else np.zeros(0)
            r_err = np.concatenate([item["rotation_error_deg"] for item in raw_items]) if raw_items else np.zeros(0)
            p_offsets = np.concatenate([item["position_offset_local_mm"] for item in raw_items], axis=0) if raw_items else np.zeros((0, 3))
            r_offsets = np.concatenate([item["rotation_offset_local_deg"] for item in raw_items], axis=0) if raw_items else np.zeros((0, 3))
            p_std = np.std(p_offsets, axis=0, ddof=0) if len(p_offsets) else np.full(3, np.nan)
            r_std = np.std(r_offsets, axis=0, ddof=0) if len(r_offsets) else np.full(3, np.nan)
            p_pcts = [float(x) for x in np.percentile(p_err, [50, 90, 100])] if len(p_err) else [None] * 3
            r_pcts = [float(x) for x in np.percentile(r_err, [50, 90, 100])] if len(r_err) else [None] * 3
            p_scatter = float(np.linalg.norm(p_std)) if len(p_offsets) else None
            r_scatter = float(np.linalg.norm(r_std)) if len(r_offsets) else None
            median_ok = p_pcts[0] is not None and p_pcts[0] <= 5.0 and r_pcts[0] <= 2.0
            constant_ok = p_scatter is not None and p_scatter <= 2.0 and r_scatter <= 1.0
            links[frame] = {
                "rows": int(len(p_err)),
                "position_error_mm_p50_p90_max": p_pcts,
                "rotation_error_deg_p50_p90_max": r_pcts,
                "position_offset_local_mean_mm": np.mean(p_offsets, axis=0).tolist() if len(p_offsets) else [None] * 3,
                "position_offset_local_std_mm": p_std.tolist() if len(p_offsets) else [None] * 3,
                "position_offset_local_scatter_mm": p_scatter,
                "position_error_norm_std_mm": float(np.std(p_err, ddof=0)) if len(p_err) else None,
                "rotation_offset_local_mean_deg": np.mean(r_offsets, axis=0).tolist() if len(r_offsets) else [None] * 3,
                "rotation_offset_local_std_deg": r_std.tolist() if len(r_offsets) else [None] * 3,
                "rotation_offset_local_scatter_deg": r_scatter,
                "rotation_error_norm_std_deg": float(np.std(r_err, ddof=0)) if len(r_err) else None,
                "median_gate_pass": bool(median_ok),
                "constant_offset_gate_pass": bool(constant_ok),
                "continue_gate_pass": bool(median_ok or constant_ok),
            }
    # The recorder's L_ee frame uses a zero offset by default, so the measured
    # wrist pose is compared with wrist_yaw_link. Dex1 base is reported as a
    # frame diagnostic but its fixed physical offset cannot release the gate.
    continue_gate = all(links[f"{side}_wrist_yaw_link"]["continue_gate_pass"] for side in ("left", "right"))
    return {"links": links, "continue_to_p5": continue_gate,
            "measurement_frame": "wrist_yaw_link",
            "gate_reason": "median_threshold" if all(links[f"{side}_wrist_yaw_link"]["median_gate_pass"] for side in ("left", "right")) else ("constant_offset" if continue_gate else "failed")}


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
    if summary_path.exists():
        saved = read_json(summary_path)
        if not signature_matches_inputs(saved.get("signature", {}), summary_signature):
            raise InputError("P2 summary input/configuration hashes differ; use prep_v2 per §12")
        return {**saved["result"], "worker_count": 0}
    pending = []
    for trial in trials:
        check_data_root()
        rel = trial["rel"]
        done = stage_done("P2", rel, manifest)
        recompute = done is not None
        pending.append((trial, manifest, sim_cfg, recompute))
    for rel, result, raw in process_map_ordered(_p2_trial_worker, pending):
        results[rel] = result
        if raw:
            raw_by_trial[rel] = raw
    gate = _aggregate_p2(results, raw_by_trial)
    summary = {"trial_count": len(trials), "results": results, **gate,
               "worker_count": min(MAX_WORKERS, len(pending))}
    write_json_once(summary_path, {"signature": summary_signature, "result": summary})
    return summary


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
    pending = []
    for trial in trials:
        check_data_root()
        rel = trial["rel"]
        if stage_done("P4", rel, manifest):
            results[rel] = read_json(trial_output(rel) / "P4.done.json")["result"]
            continue
        pending.append((trial, manifest, delta_ns, objects_cfg, camera_cfg, april_cfg, sim_cfg))
    for rel, result in process_map_ordered(_p4_trial_worker, pending):
        results[rel] = result
    results = {trial["rel"]: results[trial["rel"]] for trial in trials}
    return {"trial_count": len(trials), "results": results,
            "worker_count": min(MAX_WORKERS, len(pending))}


def _p4_trial_worker(task: tuple) -> tuple[str, dict]:
    trial, manifest, delta_ns, objects_cfg, camera_cfg, april_cfg, sim_cfg = task
    check_data_root()
    rel = trial["rel"]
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
    return rel, result
