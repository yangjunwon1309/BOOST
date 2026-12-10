from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from boost.perception.dataset_config import BOOST_DATASET
from boost.perception.object_pose_graph.common import (
    ROOT as BOOST_ROOT, configure_worker_threads, load_yaml,
)
from boost.perception.object_pose_graph.geometry import inverse, transform
from boost.perception.object_pose_graph.kinematics import G1Dex1Kinematics

from .common import (
    CAMERAS, MAX_WORKERS, OUTPUT_ROOT, ROOT, ImageGraphError, check_data_root,
    git_commit, load_inputs_manifest, sha256_file, sha256_json, stage_signature,
    trial_input_signature, trial_path, validate_done, write_json_once, write_npz_once,
)


def _row_valid(table: pd.DataFrame) -> np.ndarray:
    columns = ("robot_state_valid", "dex1_left_valid", "dex1_right_valid")
    return np.logical_and.reduce([
        pd.to_numeric(table[name], errors="coerce").to_numpy(dtype=np.float64) == 1
        for name in columns
    ])


def _camera_links(capture_ns: np.ndarray, frame_seq: np.ndarray, row_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.lexsort((frame_seq, capture_ns))
    capture_ns, frame_seq = capture_ns[order], frame_seq[order]
    selected = np.searchsorted(capture_ns, row_ns, side="right") - 1
    valid = selected >= 0
    idx = np.maximum(selected, 0)
    age = row_ns - capture_ns[idx]
    valid &= (age >= 0) & (age <= 100_000_000)
    seq = np.full(len(row_ns), -1, dtype=np.int64)
    seq[valid] = frame_seq[idx[valid]]
    age_ns = np.full(len(row_ns), -1, dtype=np.int64)
    age_ns[valid] = age[valid]
    return seq, age_ns


def _phase(row_ns: np.ndarray, grasp_path: Path) -> np.ndarray:
    phase = np.zeros((len(row_ns), 2), dtype=np.uint8)
    with grasp_path.open(encoding="utf-8") as stream:
        events = json.load(stream).get("grasp_segments", [])
    for event in events:
        side = event.get("arm")
        if side not in ("left", "right"):
            continue
        col = 0 if side == "left" else 1
        tc = int(event["t_c_ns"])
        tr = int(event["t_r_ns"])
        phase[(row_ns >= tc) & (row_ns < tr), col] = 1
        phase[row_ns >= tr, col] = np.maximum(phase[row_ns >= tr, col], 2)
    return phase


def _rotation6(rotation: np.ndarray) -> np.ndarray:
    return np.asarray(rotation, dtype=np.float64)[:, :2].T.reshape(6)


def _p2_first_row_check(table: pd.DataFrame, valid: np.ndarray, kin: G1Dex1Kinematics,
                        sim_cfg: dict, rel: str) -> dict:
    p2_path = OUTPUT_ROOT.parent / "P2_summary.json"
    if not p2_path.is_file():
        return {"trial": rel, "available": False, "reason": "P2_summary.json missing"}
    with p2_path.open(encoding="utf-8") as stream:
        p2 = json.load(stream)["result"]
    rows = np.flatnonzero(valid)
    if not len(rows):
        return {"trial": rel, "available": False, "reason": "no first valid row"}
    idx = int(rows[0])
    row = table.iloc[idx]
    q29 = np.asarray([float(row[f"q_{name}"]) for name in kin.joint_names], dtype=np.float64)
    if not np.all(np.isfinite(q29)):
        return {"trial": rel, "available": False, "reason": "nonfinite first valid q"}
    zero_q = np.zeros(len(kin.joint_names), dtype=np.float64)
    zero_grip = {side: 0.0 for side in ("left", "right")}
    zero_places = kin.placements(zero_q, zero_grip)
    t_wd = {side: inverse(zero_places[f"{side}_wrist_yaw_link"]) @ zero_places[f"{side}_dex1_base_link"]
            for side in ("left", "right")}
    waist_ids = [kin.joint_names.index(f"waist_{name}_joint") for name in ("yaw", "roll", "pitch")]
    q_zero = q29.copy()
    q_zero[waist_ids] = 0.0
    grip = {side: float(row[f"dex1_{side}_q"]) for side in ("left", "right")}
    placements = kin.placements(q_zero, grip)
    output = {"trial": rel, "available": True, "row": idx, "by_side": {}}
    for side in ("left", "right"):
        if int(pd.to_numeric(pd.Series([row.get(f"{side}_wrist_valid", 0)]), errors="coerce").fillna(0).iloc[0]) != 1:
            output["by_side"][side] = {"available": False, "reason": "recorded wrist pose invalid at first row_valid"}
            continue
        pos = np.asarray([float(row[f"{side}_wrist_pos_{axis}"]) for axis in "xyz"], dtype=np.float64)
        rot = np.asarray([[float(row[f"{side}_wrist_rot_{i}{j}"]) for j in range(3)] for i in range(3)], dtype=np.float64)
        if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(rot)):
            output["by_side"][side] = {"available": False, "reason": "nonfinite recorded wrist pose at first row_valid"}
            continue
        recorded_dex = transform(pos, rot) @ t_wd[side]
        err = inverse(recorded_dex) @ placements[f"{side}_dex1_base_link"]
        pe = float(np.linalg.norm(err[:3, 3]) * 1000.0)
        re = float(np.degrees(Rotation.from_matrix(err[:3, :3]).magnitude()))
        p2_side = p2["by_side"][side]["dex1_base_adjusted"]
        p50p90max = p2_side["position_error_mm_p50_p90_max"]
        r50r90max = p2_side["rotation_error_deg_p50_p90_max"]
        output["by_side"][side] = {
            "position_error_mm": pe,
            "rotation_error_deg": re,
            "P2_position_p50_p90_max_mm": p50p90max,
            "P2_rotation_p50_p90_max_deg": r50r90max,
            "within_P2_max": bool(pe <= p50p90max[2] and re <= r50r90max[2]),
        }
    return output


def _i2_worker(task: tuple) -> dict:
    (rel, manifest_sha, config_hash, signature, sim_cfg, grasp_sha) = task
    configure_worker_threads()
    check_data_root()
    source = trial_path(rel)
    out = OUTPUT_ROOT / "hand_pose" / Path(rel).with_suffix(".npz")
    done_path = OUTPUT_ROOT / "hand_pose" / Path(rel).with_suffix(".done.json")
    if validate_done(done_path, signature, [out]):
        with done_path.open(encoding="utf-8") as stream:
            return {**json.load(stream)["result"], "skipped": True}
    started = time.monotonic()
    table = pd.read_csv(source / "data.csv")
    row_ns = pd.to_numeric(table["recorded_monotonic_ns"], errors="coerce").to_numpy(dtype=np.int64)
    valid = _row_valid(table)
    n = len(table)
    pose = {side: np.full((n, 4, 4), np.nan, dtype=np.float64) for side in ("left", "right")}
    kin = G1Dex1Kinematics(ROOT, sim_cfg)
    for idx in np.flatnonzero(valid):
        check_data_root()
        try:
            placements = kin.sample_row(table.iloc[int(idx)])
        except (ValueError, KeyError, FloatingPointError):
            valid[idx] = False
            continue
        for side in ("left", "right"):
            pose[side][idx] = placements[f"{side}_dex1_base_link"]

    embed_path = OUTPUT_ROOT / "emb" / Path(rel).with_suffix(".npz")
    if not embed_path.is_file():
        raise ImageGraphError(f"I1 embedding missing for {rel}")
    with np.load(embed_path) as embed:
        links = {}
        for camera in CAMERAS:
            seq, age = _camera_links(
                embed[f"{camera}_capture_monotonic_time_ns"],
                embed[f"{camera}_frame_sequence"], row_ns,
            )
            all_seq = embed[f"{camera}_frame_sequence"]
            seq_to_i = {int(value): i for i, value in enumerate(all_seq)}
            exists = np.asarray([int(value) in seq_to_i for value in seq], dtype=bool)
            exists &= seq >= 0
            pooled = embed[f"{camera}_pooled"]
            good = np.zeros(n, dtype=bool)
            selected_idx = np.flatnonzero(exists)
            if len(selected_idx):
                feat_idx = np.asarray([seq_to_i[int(seq[i])] for i in selected_idx], dtype=np.int64)
                good[selected_idx] = np.all(np.isfinite(pooled[feat_idx]), axis=1)
            camera_valid = exists & good & valid
            timed_valid = exists & good
            links[f"{camera}_frame_sequence"] = np.where(timed_valid, seq, -1)
            links[f"{camera}_age_ns"] = np.where(timed_valid, age, -1)
            links[f"{camera}_valid"] = camera_valid
        grasp_path = OUTPUT_ROOT.parent / rel / "grasp_segments.json"
        if not grasp_path.is_file() or sha256_file(grasp_path) != grasp_sha:
            raise ImageGraphError(f"P4 event input changed for {rel}")
        phases = _phase(row_ns, grasp_path)
    fk_check = _p2_first_row_check(table, valid, kin, sim_cfg, rel)
    arrays = {
        "row": np.arange(n, dtype=np.int64),
        "row_valid": valid.astype(np.uint8),
        "recorded_monotonic_ns": row_ns,
        "phase": phases,
        "left_p": pose["left"][:, :3, 3].copy(),
        "left_R": pose["left"][:, :3, :3].copy(),
        "right_p": pose["right"][:, :3, 3].copy(),
        "right_R": pose["right"][:, :3, :3].copy(),
        **links,
    }
    write_npz_once(out, **arrays)
    age_stats = {}
    for camera in CAMERAS:
        good = links[f"{camera}_age_ns"] >= 0
        ages = links[f"{camera}_age_ns"][good]
        age_stats[camera] = {
            "linked_rows": int(good.sum()), "missing_rows": int(n - good.sum()),
            "age_ms_p50_p90_max": ([float(x) for x in np.percentile(ages, [50, 90, 100]) / 1e6] if len(ages) else [None] * 3),
        }
    result = {
        "trial": rel, "rows": n, "row_valid_count": int(valid.sum()),
        "all_camera_valid_count": int(np.logical_and.reduce([links[f"{c}_valid"] for c in CAMERAS]).sum()),
        "camera_link": age_stats, "first_valid_row_P2_check": fk_check,
        "grasp_events_sha256": grasp_sha, "wall_time_s": time.monotonic() - started,
    }
    write_json_once(done_path, {"signature": signature, "code_commit": git_commit(), "result": result})
    return result


def run_i2() -> dict:
    check_data_root()
    manifest, manifest_sha = load_inputs_manifest()
    config_hash = sha256_json({"p0_configuration_sha256": manifest["configuration_sha256"], "stage": "I2", "fk": "G1Dex1Kinematics.sample_row_full_measured_q29"})
    if BOOST_DATASET == "gray":
        sim_cfg = load_yaml(BOOST_ROOT / "configs/sim/mujoco_dex1.yaml")
    else:
        from boost.perception.object_pose_graph.stages import configs

        _, _, _, sim_cfg = configs()
    tasks = []
    event_hashes = {}
    for rel in sorted(manifest["trials"]):
        check_data_root()
        grasp_path = OUTPUT_ROOT.parent / rel / "grasp_segments.json"
        if not grasp_path.is_file():
            raise ImageGraphError(f"reused P4 event file missing: {grasp_path}")
        grasp_sha = sha256_file(grasp_path)
        event_hashes[rel] = grasp_sha
        p0_input = trial_input_signature(manifest, rel)
        trial_input = {"p0": p0_input, "grasp_segments_sha256": grasp_sha}
        params = {"trial": rel, "row_valid": "robot_state_valid==1 && dex1_left_valid==1 && dex1_right_valid==1", "frame_link_max_age_ns": 100_000_000, "fk": "full_waist_inclusive"}
        signature = stage_signature(manifest_sha, config_hash, params, trial_input)
        tasks.append((rel, manifest_sha, config_hash, signature, sim_cfg, grasp_sha))
    stage_params = {"trial_p4_grasp_segment_sha256": event_hashes, "row_valid": "robot_state_valid==1 && dex1_left_valid==1 && dex1_right_valid==1", "camera_age_ns": 100_000_000}
    stage_sig = stage_signature(manifest_sha, config_hash, stage_params)
    stage_done = OUTPUT_ROOT / "I2.done.json"
    stage_outputs = []
    for rel in sorted(manifest["trials"]):
        stem = Path(rel).with_suffix("")
        stage_outputs.extend([OUTPUT_ROOT / "hand_pose" / stem.with_suffix(".npz"),
                              OUTPUT_ROOT / "hand_pose" / stem.with_suffix(".done.json")])
    if validate_done(stage_done, stage_sig, stage_outputs):
        with stage_done.open(encoding="utf-8") as stream:
            return {**json.load(stream)["result"], "skipped": True}
    worker_count = min(MAX_WORKERS, len(tasks))
    with ProcessPoolExecutor(max_workers=worker_count, initializer=configure_worker_threads) as pool:
        results = list(pool.map(_i2_worker, tasks, chunksize=1))
    result = {"stage": "I2", "trial_count": len(results), "worker_count": worker_count,
            "rows": sum(item["rows"] for item in results),
            "row_valid_count": sum(item["row_valid_count"] for item in results),
            "all_camera_valid_count": sum(item["all_camera_valid_count"] for item in results),
            "trial_results": results}
    write_json_once(stage_done, {"signature": stage_sig, "code_commit": git_commit(), "result": result})
    return result
