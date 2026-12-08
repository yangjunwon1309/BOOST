from __future__ import annotations

import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .common import (
    MAX_WORKERS, OUTPUT_ROOT, InputError, check_data_root, code_commit, discover_trials, load_or_create_manifest,
    percentiles, process_map_ordered, read_json, signature_matches_inputs, stage_done, trial_output, verify_manifest,
    write_json_once, write_stage_done,
)
from .geometry import inverse, interpolate_transform, perturb_right, rotation_distance, transform_from_quat
from .grasp import row_times
from .kinematics import G1Dex1Kinematics, StateSeries
from .preprocess import _csv
from .stages import camera_parameters, configs, offline_observations, project_tag
from .trajectory import _fit_pose, _pose_from_observation, _row_valid


def _pose_from_columns(row: pd.Series, prefix: str) -> np.ndarray:
    p = np.asarray([row[f"{prefix}_p{axis}"] for axis in "xyz"], dtype=np.float64)
    q = np.asarray([row[f"{prefix}_q{axis}"] for axis in ("w", "x", "y", "z")], dtype=np.float64)
    return transform_from_quat(p, q)


def _assign_observation(obs: dict, variables: list[dict], events: list[dict], motions: list[dict]) -> tuple[int | None, str]:
    t = int(obs["t_aligned_ns"])
    for motion_id, motion in enumerate(motions):
        if int(motion["start_ns"]) <= t <= int(motion["end_ns"]):
            return None, "motion"
    for event in events:
        if event.get("t_e_ns") is not None and int(event["t_e_ns"]) <= t <= int(event["t_r_ns"]):
            variable = next((v for v in variables if v["kind"] == "held" and int(v["event_id"]) == int(event["event_id"])), None)
            return (int(variable["id"]) if variable else None), "held"
        if int(event["window_start"]) <= t <= int(event["window_end"]):
            return None, "transient"
    variable = next((v for v in variables if v["kind"] == "static" and int(v["start_ns"]) <= t < int(v["end_ns"])), None)
    return (int(variable["id"]) if variable else None), "static" if variable else "unassigned"


def _holdout_fit(train: list[dict], variables: list[dict], events: list[dict], series: StateSeries, kin: G1Dex1Kinematics, k: np.ndarray, dist: np.ndarray) -> list[np.ndarray]:
    if not variables:
        return []
    initial = [np.asarray(v["pose"], dtype=np.float64) for v in variables]
    priors = []
    for event in events:
        if event.get("t_e_ns") is None:
            continue
        held = next((v for v in variables if v["kind"] == "held" and int(v["event_id"]) == int(event["event_id"])), None)
        if held is None:
            continue
        previous = [v for v in variables if v["kind"] == "static" and int(v["end_ns"]) <= int(event["window_start"]) + 1]
        following = [v for v in variables if v["kind"] == "static" and int(v["start_ns"]) >= int(event["window_end"])]
        if previous:
            priors.append((int(previous[-1]["id"]), int(held["id"]), int(event["t_e_ns"]), event["arm"], 0.005, 3.0))
        if following:
            priors.append((int(following[0]["id"]), int(held["id"]), int(event["t_r_ns"]), event["arm"], 0.010, 5.0))

    def fun(x: np.ndarray, observation_set: list[dict]) -> np.ndarray:
        poses = [perturb_right(initial[i], x[6*i:6*i+6]) for i in range(len(initial))]
        chunks = []
        for obs in observation_set:
            vid = obs.get("variable_id")
            if vid is None:
                continue
            pose = poses[vid]
            variable = variables[vid]
            if variable["kind"] == "held":
                pose = obs["placements"][f"{variable['side']}_dex1_base_link"] @ pose
            predicted = project_tag(inverse(obs["t_f_cam"]) @ pose @ obs["t_obj_tag"], obs["tag_size_m"], k, dist)
            chunks.append((predicted - obs["corners_px"]).reshape(-1))
        for wid, hid, time_ns, side, pos_sigma, rot_sigma in priors:
            placements = kin.at(series, time_ns)
            if placements is None:
                continue
            target = placements[f"{side}_dex1_base_link"] @ poses[hid]
            delta = poses[wid]
            chunks.append((delta[:3, 3] - target[:3, 3]) / pos_sigma)
            chunks.append(Rotation.from_matrix(target[:3, :3].T @ delta[:3, :3]).as_rotvec() / math.radians(rot_sigma))
        return np.concatenate(chunks) if chunks else np.zeros(0)

    x0 = np.zeros(6 * len(variables), dtype=np.float64)
    if not train:
        return initial
    fit = least_squares(lambda x: fun(x, train), x0, method="trf", loss="cauchy", f_scale=1.5, x_scale="jac")
    poses = [perturb_right(initial[i], fit.x[6*i:6*i+6]) for i in range(len(initial))]
    inliers = []
    for obs in train:
        pose = poses[obs["variable_id"]]
        variable = variables[obs["variable_id"]]
        if variable["kind"] == "held":
            pose = obs["placements"][f"{variable['side']}_dex1_base_link"] @ pose
        predicted = project_tag(inverse(obs["t_f_cam"]) @ pose @ obs["t_obj_tag"], obs["tag_size_m"], k, dist)
        rms = float(np.sqrt(np.mean(np.sum((predicted - obs["corners_px"]) ** 2, axis=1))))
        if rms <= 4.0:
            inliers.append(obs)
    if inliers and len(inliers) != len(train):
        fit = least_squares(lambda x: fun(x, inliers), fit.x, method="trf", loss="cauchy", f_scale=1.5, x_scale="jac")
        poses = [perturb_right(initial[i], fit.x[6*i:6*i+6]) for i in range(len(initial))]
    return poses


def _trial_holdout(trial: dict, fit_doc: dict, objects_cfg: dict, camera_cfg: dict, april_cfg: dict, sim_cfg: dict, delta_ns: int) -> dict:
    rel, path = trial["rel"], trial["path"]
    table = _csv(path / "data.csv")
    series = StateSeries.from_table(table)
    kin = G1Dex1Kinematics(Path(__file__).resolve().parents[3], sim_cfg)
    k, dist = camera_parameters(april_cfg)
    ext = camera_cfg["head_camera"]["T_parent_cam"]
    t_parent_cam = transform_from_quat(np.asarray(ext["xyz_m"], dtype=np.float64), np.asarray(ext["quat_wxyz"], dtype=np.float64))
    all_objects = {}
    for name, spec in objects_cfg["objects"].items():
        record = fit_doc["objects"][name]
        if not record["valid"]:
            all_objects[name] = {"source": {}, "folds": 0}
            continue
        variables = record["variables"]
        events = record["events"]
        motions = record["motions"]
        for variable in variables:
            variable["pose"] = np.asarray(variable["pose"], dtype=np.float64)
            if variable["kind"] == "held":
                event = next(e for e in events if int(e["event_id"]) == int(variable["event_id"]))
                variable["side"] = event["arm"]
        obj_tag_cfg = spec["T_obj_tag"]
        t_obj_tag = transform_from_quat(np.asarray(obj_tag_cfg["xyz_m"], dtype=np.float64), np.asarray(obj_tag_cfg["quat_wxyz"], dtype=np.float64))
        observations = []
        for obs in offline_observations(path, {"objects": {name: spec}}, april_cfg):
            aligned = int(obs["t_img_ns"] - delta_ns)
            placements = kin.at(series, aligned)
            if placements is None:
                continue
            obs = dict(obs)
            obs["t_aligned_ns"] = aligned
            obs["placements"] = placements
            obs["t_f_cam"] = placements["torso_link"] @ t_parent_cam
            obs["t_obj_tag"] = t_obj_tag
            obs["t_f_obj_ippe"] = _pose_from_observation(obs, placements, t_parent_cam)
            vid, source = _assign_observation(obs, variables, events, motions)
            obs["variable_id"] = vid
            obs["source"] = source
            if source != "unassigned" and source != "transient":
                observations.append(obs)
        if not observations:
            all_objects[name] = {"source": {}, "folds": 0}
            continue
        start_ns = min(o["t_aligned_ns"] for o in observations)
        for obs in observations:
            obs["block"] = int((obs["t_aligned_ns"] - start_ns) // 1_000_000_000)
        hold_blocks = sorted(block for block in {o["block"] for o in observations} if block % 5 == 4)
        stats = {source: {"corner": [], "position_mm": [], "rotation_deg": []} for source in ("held", "static", "motion")}
        for block in hold_blocks:
            heldout = [o for o in observations if o["block"] == block]
            training = [o for o in observations if o["block"] != block and o["variable_id"] is not None]
            fitted = _holdout_fit(training, variables, events, series, kin, k, dist)
            for obs in heldout:
                source = obs["source"]
                if source == "motion":
                    train_motion = [o for o in training if o["source"] == "motion"]
                    if train_motion:
                        poses = []
                        for candidate in train_motion:
                            estimate, _, _ = _fit_pose(candidate["t_f_obj_ippe"], [candidate], t_obj_tag, k, dist)
                            poses.append((candidate["t_aligned_ns"], estimate))
                        poses.sort(key=lambda item: item[0])
                        right = int(np.searchsorted([p[0] for p in poses], obs["t_aligned_ns"], side="left"))
                        if right <= 0:
                            predicted_pose = poses[0][1]
                        elif right >= len(poses):
                            predicted_pose = poses[-1][1]
                        else:
                            left = right - 1
                            u = (obs["t_aligned_ns"] - poses[left][0]) / max(1, poses[right][0] - poses[left][0])
                            predicted_pose = interpolate_transform(poses[left][1], poses[right][1], u)
                    else:
                        continue
                else:
                    if obs["variable_id"] is None:
                        continue
                    variable = variables[obs["variable_id"]]
                    predicted_pose = fitted[obs["variable_id"]]
                    if variable["kind"] == "held":
                        predicted_pose = obs["placements"][f"{variable['side']}_dex1_base_link"] @ predicted_pose
                projected = project_tag(inverse(obs["t_f_cam"]) @ predicted_pose @ t_obj_tag, obs["tag_size_m"], k, dist)
                stats[source]["corner"].append(float(np.sqrt(np.mean(np.sum((projected - obs["corners_px"]) ** 2, axis=1)))))
                stats[source]["position_mm"].append(float(np.linalg.norm(predicted_pose[:3, 3] - obs["t_f_obj_ippe"][:3, 3]) * 1000))
                stats[source]["rotation_deg"].append(math.degrees(rotation_distance(predicted_pose[:3, :3], obs["t_f_obj_ippe"][:3, :3])))
        all_objects[name] = {
            "folds": len(hold_blocks),
            "held_out_block_count": len(hold_blocks),
            "by_source": {
                source: {
                    "heldout_observation_count": len(values["corner"]),
                    "corner_reprojection_px_p50_p90": percentiles(values["corner"], (50, 90)),
                    "ippe_position_difference_mm_p50_p90": percentiles(values["position_mm"], (50, 90)),
                    "ippe_rotation_difference_deg_p50_p90": percentiles(values["rotation_deg"], (50, 90)),
                }
                for source, values in stats.items()
            },
        }
    return {"trial": rel, "objects": all_objects}


def _ray_width(mesh: trimesh.Trimesh, origin: np.ndarray, direction: np.ndarray) -> float | None:
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    hits = []
    for ray in (direction, -direction):
        v0 = triangles[:, 0]
        e1 = triangles[:, 1] - v0
        e2 = triangles[:, 2] - v0
        h = np.cross(np.broadcast_to(ray, e2.shape), e2)
        a = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(a) > 1e-12
        f = np.zeros_like(a)
        f[valid] = 1.0 / a[valid]
        s = origin[None, :] - v0
        u = f * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1)
        v = f * (q @ ray)
        t = f * np.einsum("ij,ij->i", e2, q)
        mask = valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0)
        if mask.any():
            hits.append(float(np.min(t[mask])))
        else:
            return None
    return float(sum(hits))


def _cad_diagnostics(trials: list[dict], objects_cfg: dict, sim_cfg: dict) -> dict:
    meshes = {}
    for name, spec in objects_cfg["objects"].items():
        path = Path(spec["cad_path"])
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[3] / path
        check_data_root()
        meshes[name] = trimesh.load(path, force="mesh", process=False)
    width = {name: [] for name in objects_cfg["objects"]}
    supports = {name: [] for name in objects_cfg["objects"]}
    for trial in trials:
        if trial["missing"]:
            continue
        fit_doc = read_json(trial_output(trial["rel"]) / "object_fit.json")
        data = _csv(trial["path"] / "data.csv")
        series = StateSeries.from_table(data)
        data_times = row_times(data)
        kin = G1Dex1Kinematics(Path(__file__).resolve().parents[3], sim_cfg)
        for name, model in fit_doc["objects"].items():
            for variable in model["variables"]:
                if variable["kind"] == "static":
                    mesh = meshes[name]
                    pose = np.asarray(variable["pose"], dtype=np.float64)
                    vertices = np.asarray(mesh.vertices, dtype=np.float64)
                    z_min = float(np.min((pose[:3, :3] @ vertices.T + pose[:3, 3:4])[2]))
                    supports[name].append({"trial": trial["rel"], "z_min_m": z_min})
                if variable["kind"] == "held":
                    event = next(e for e in model["events"] if int(e["event_id"]) == int(variable["event_id"]))
                    if event.get("t_e_ns") is None:
                        continue
                    row_id = int(np.argmin(np.abs(data_times - int(event["t_e_ns"]))))
                    hand = kin.sample_row(data.iloc[row_id])
                    side = event["arm"]
                    finger1 = hand[f"{side}_dex1_finger_link_1"][:3, 3]
                    finger2 = hand[f"{side}_dex1_finger_link_2"][:3, 3]
                    center = 0.5 * (finger1 + finger2)
                    hand_base = hand[f"{side}_dex1_base_link"]
                    # URDF finger_joint_1 axis is (0,-1,0) in dex1_base_link.
                    axis_f = hand_base[:3, :3] @ np.asarray([0.0, -1.0, 0.0])
                    t_h_obj = np.asarray(variable["pose"], dtype=np.float64)
                    t_obj_h = inverse(t_h_obj)
                    origin_obj = (t_obj_h @ np.r_[center, 1.0])[:3]
                    axis_obj = t_obj_h[:3, :3] @ axis_f
                    cad_width = _ray_width(meshes[name], origin_obj, axis_obj)
                    measured = float(np.linalg.norm(finger1 - finger2))
                    width[name].append({
                        "trial": trial["rel"], "arm": side,
                        "cad_width_m": cad_width, "measured_gap_m": measured,
                        "difference_mm": None if cad_width is None else (cad_width - measured) * 1000.0,
                    })
    return {
        "held_width_by_object": {
            name: {"events": values, "difference_mm_p50_p90": percentiles([x["difference_mm"] for x in values if x["difference_mm"] is not None], (50, 90))}
            for name, values in width.items()
        },
        "support_height_by_object": {
            name: {"values": values, "z_min_m_p50_p90": percentiles([x["z_min_m"] for x in values], (50, 90))}
            for name, values in supports.items()
        },
    }


def _source_summary(trial: dict, fit_doc: dict, holdout: dict, p0_result: dict) -> dict:
    table = pd.read_csv(trial_output(trial["rel"]) / "objects_pose.csv")
    duration = float((table["t_row_ns"].iloc[-1] - table["t_row_ns"].iloc[0]) * 1e-9) if len(table) else 0.0
    objects = {}
    for name, model in fit_doc["objects"].items():
        values = table[table[f"{name}_valid"] == 1]
        source_counts = values[f"{name}_source"].value_counts().to_dict()
        total = max(1, len(values))
        source_fraction = {source: float(count / total) for source, count in source_counts.items()}
        p0_obj = p0_result.get("offline_tags", {}).get("by_object", {}).get(name, {})
        outliers = sum(v.get("fit", {}).get("outliers", 0) for v in model["variables"]) + sum(m.get("outlier_count", 0) for m in model.get("motions", []))
        inliers = sum(v.get("fit", {}).get("inliers", 0) for v in model["variables"]) + sum(m.get("inlier_count", 0) for m in model.get("motions", []))
        motion_count = len(model.get("motions", []))
        objects[name] = {
            "head_observation_count": int(p0_obj.get("detections", 0)),
            "outlier_fraction": float(outliers / max(1, outliers + inliers)),
            "reprojection_rms_px": [v.get("fit", {}).get("reproj_rms_px") for v in model["variables"] if v.get("fit", {}).get("reproj_rms_px") is not None],
            "source_frame_fraction": source_fraction,
            "position_std_mm_p90": percentiles(pd.to_numeric(values[f"{name}_pos_std_mm"], errors="coerce").dropna(), (90,))[0],
            "gap_s_max": float(pd.to_numeric(values[f"{name}_gap_s"], errors="coerce").max()) if pd.to_numeric(values[f"{name}_gap_s"], errors="coerce").notna().any() else None,
            "held_segment_count": sum(v["kind"] == "held" for v in model["variables"]),
            "motion_segment_count": motion_count,
            "holdout": holdout.get("objects", {}).get(name, {}),
        }
    p4 = read_json(trial_output(trial["rel"]) / "grasp_segments.json")
    segments = p4.get("grasp_segments", [])
    return {
        "trial": trial["rel"], "duration_s": duration, "objects": objects,
        "empty_grasp_count": sum(bool(e.get("empty_grasp")) for e in segments),
        "held_segment_count": sum(not bool(e.get("empty_grasp")) and e.get("t_e_ns") is not None for e in segments),
        "motion_segment_count": sum(len(m.get("motions", [])) for m in fit_doc["objects"].values()),
        "imu_rotation_range_deg": fit_doc.get("imu_rotation_range_deg"),
    }


def _project_axes(frame: np.ndarray, t_cam_obj: np.ndarray, k: np.ndarray, dist: np.ndarray, length: float = 0.05) -> None:
    points = np.asarray([[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]], dtype=np.float64)
    rvec, _ = cv2.Rodrigues(t_cam_obj[:3, :3])
    pixels, _ = cv2.projectPoints(points, rvec, t_cam_obj[:3, 3], k, dist)
    p = np.rint(pixels.reshape(-1, 2)).astype(int)
    origin = tuple(p[0])
    for end, color in zip(p[1:], ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        cv2.line(frame, origin, tuple(end), color, 2)


def _generate_overlays(trials: list[dict], objects_cfg: dict, camera_cfg: dict, april_cfg: dict, sim_cfg: dict, delta_ns: int) -> list[dict]:
    eligible = []
    for trial in trials:
        if trial["missing"]:
            continue
        table = pd.read_csv(trial_output(trial["rel"]) / "objects_pose.csv", usecols=["t_row_ns"])
        duration = float((table["t_row_ns"].iloc[-1] - table["t_row_ns"].iloc[0]) * 1e-9) if len(table) else 0.0
        eligible.append((duration, trial))
    eligible.sort(key=lambda item: item[0])
    selected = []
    for index in (0, (len(eligible) - 1) // 2, len(eligible) - 1):
        if eligible and eligible[index][1] not in selected:
            selected.append(eligible[index][1])
    k, dist = camera_parameters(april_cfg)
    ext = camera_cfg["head_camera"]["T_parent_cam"]
    t_parent_cam = transform_from_quat(np.asarray(ext["xyz_m"], dtype=np.float64), np.asarray(ext["quat_wxyz"], dtype=np.float64))
    report_dir = OUTPUT_ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(trial, objects_cfg, camera_cfg, april_cfg, sim_cfg, delta_ns, k, dist, t_parent_cam, report_dir) for trial in selected]
    return process_map_ordered(_generate_overlay_worker, tasks, max_workers=3)


def _generate_overlay_worker(task: tuple) -> dict:
    trial, objects_cfg, camera_cfg, april_cfg, sim_cfg, delta_ns, k, dist, t_parent_cam, report_dir = task
    check_data_root()
    path = trial["path"]
    poses = pd.read_csv(trial_output(trial["rel"]) / "objects_pose.csv")
    data = _csv(path / "data.csv")
    row_ns = pd.to_numeric(poses["t_row_ns"], errors="coerce").to_numpy(dtype=np.int64)
    series = StateSeries.from_table(data)
    kin = G1Dex1Kinematics(Path(__file__).resolve().parents[3], sim_cfg)
    offline = offline_observations(path, objects_cfg, april_cfg)
    by_frame = {}
    for obs in offline:
        by_frame.setdefault((obs["frame_seq"], obs["t_img_ns"]), []).append(obs)
    index = _csv(path / "images_index.csv")
    head = index[index["camera"].astype(str).isin(("head", "head_camera"))].sort_values("sequence")
    selected_frames = head.iloc[::3]
    rel_name = trial["rel"].replace("/", "_")
    out_path = report_dir / f"overlay_{rel_name}.mp4"
    if out_path.exists():
        return {"trial": trial["rel"], "path": str(out_path), "frame_count": int(len(selected_frames)), "image_bytes_read": None, "wall_time_s": None, "read_MB_s": None}
    meshes = {}
    for name, spec in objects_cfg["objects"].items():
        mesh_path = Path(spec["cad_path"])
        if not mesh_path.is_absolute():
            mesh_path = Path(__file__).resolve().parents[3] / mesh_path
        check_data_root()
        meshes[name] = trimesh.load(mesh_path, force="mesh", process=False)
    writer = None
    overlay_started = time.monotonic()
    image_bytes = 0
    written_frames = 0
    for frame_row in selected_frames.itertuples(index=False):
        check_data_root()
        image_path = path / str(frame_row.file)
        image_bytes += image_path.stat().st_size
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise InputError(f"overlay image read failed: {image_path}")
        frame = frame[:480, :640].copy()
        t_img = int(frame_row.capture_monotonic_time_ns)
        t_state = int(t_img - delta_ns)
        row_id = int(np.argmin(np.abs(row_ns - t_state)))
        placements = kin.at(series, t_state)
        if placements is not None:
            t_f_cam = placements["torso_link"] @ t_parent_cam
            t_cam_f = inverse(t_f_cam)
            for name, spec in objects_cfg["objects"].items():
                if int(poses.iloc[row_id][f"{name}_valid"]) != 1:
                    continue
                t_f_obj = _pose_from_columns(poses.iloc[row_id], name)
                mesh = meshes[name]
                vertices = np.asarray(mesh.vertices, dtype=np.float64)
                t_cam_obj = t_cam_f @ t_f_obj
                rvec, _ = cv2.Rodrigues(t_cam_obj[:3, :3])
                pixels, _ = cv2.projectPoints(vertices, rvec, t_cam_obj[:3, 3], k, dist)
                points = np.rint(pixels.reshape(-1, 2)).astype(int)
                color = (50, 150, 255) if name == "box" else (0, 200, 255)
                good = (points[:, 0] >= 0) & (points[:, 0] < 640) & (points[:, 1] >= 0) & (points[:, 1] < 480)
                for x, y in points[good]:
                    frame[y, x] = color
                _project_axes(frame, t_cam_obj, k, dist)
                cv2.putText(frame, str(poses.iloc[row_id][f"{name}_source"]), (10, 25 + 24 * (0 if name == "box" else 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            for obs in by_frame.get((int(frame_row.sequence), t_img), []):
                corners = np.rint(obs["corners_px"]).astype(int)
                cv2.polylines(frame, [corners.reshape(-1, 1, 2)], True, (0, 255, 255), 2)
        if writer is None:
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
            if not writer.isOpened():
                raise InputError("OpenCV mp4v VideoWriter could not be opened")
        writer.write(frame)
        written_frames += 1
    if writer is not None:
        writer.release()
    elapsed = time.monotonic() - overlay_started
    return {"trial": trial["rel"], "path": str(out_path), "frame_count": written_frames,
            "image_bytes_read": image_bytes, "wall_time_s": elapsed,
            "read_MB_s": (image_bytes / 1e6 / elapsed) if elapsed > 0 else None}


def run_p6() -> dict:
    check_data_root()
    manifest = load_or_create_manifest()
    verify_manifest(manifest)
    summary_path = OUTPUT_ROOT / "P6_summary.json"
    summary_signature = {
        "code_commit": code_commit(),
        "configuration_sha256": manifest["configuration_sha256"],
        "trials": {name: item["sha256"] for name, item in manifest["trials"].items()},
    }
    if summary_path.exists():
        saved = read_json(summary_path)
        if not signature_matches_inputs(saved.get("signature", {}), summary_signature):
            raise InputError("P6 summary input/configuration hashes differ; use prep_v2 per §12")
        missing_overlays = [
            item.get("path") for item in saved.get("result", {}).get("overlay_paths", [])
            if not Path(item.get("path", "")).is_file()
        ]
        if missing_overlays:
            raise InputError(f"P6 overlay artifacts are missing: {missing_overlays}")
        return saved["result"]
    objects_cfg, camera_cfg, april_cfg, sim_cfg = configs()
    delta_ns = int(read_json(OUTPUT_ROOT / "delta.json")["result"]["delta_ns"])
    trials = discover_trials()
    results = {}
    pending = []
    for trial in trials:
        check_data_root()
        rel = trial["rel"]
        if stage_done("P6", rel, manifest):
            results[rel] = read_json(trial_output(rel) / "P6.done.json")["result"]
            continue
        pending.append((trial, manifest, objects_cfg, camera_cfg, april_cfg, sim_cfg, delta_ns))
    for rel, result in process_map_ordered(_p6_trial_worker, pending):
        results[rel] = result
    results = {trial["rel"]: results[trial["rel"]] for trial in trials}
    diagnostics = _cad_diagnostics(trials, objects_cfg, sim_cfg)
    overlays = _generate_overlays(trials, objects_cfg, camera_cfg, april_cfg, sim_cfg, delta_ns)
    summary = {"trial_count": len(trials), "results": results, "cad_diagnostics": diagnostics,
               "overlay_paths": overlays, "worker_count": min(MAX_WORKERS, len(pending)),
               "overlay_worker_count": min(3, len(overlays))}
    write_json_once(summary_path, {"signature": summary_signature, "result": summary})
    return summary


def _p6_trial_worker(task: tuple) -> tuple[str, dict]:
    trial, manifest, objects_cfg, camera_cfg, april_cfg, sim_cfg, delta_ns = task
    check_data_root()
    rel = trial["rel"]
    if trial["missing"]:
        result = {"trial": rel, "excluded": True, "missing": trial["missing"]}
    else:
        fit_doc = read_json(trial_output(rel) / "object_fit.json")
        holdout = _trial_holdout(trial, fit_doc, objects_cfg, camera_cfg, april_cfg, sim_cfg, delta_ns)
        p0 = read_json(trial_output(rel) / "P0.done.json")["result"]
        result = _source_summary(trial, fit_doc, holdout, p0)
    write_stage_done("P6", rel, manifest, result)
    return rel, result
