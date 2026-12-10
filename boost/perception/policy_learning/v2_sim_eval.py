from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from boost.perception.image_graph_theia_t.graph_right import _project_pca

from .common import GRAPH_ROOT, OUTPUT_ROOT as V1_ROOT, PolicyLearningError, sha256_file, sha256_json
from .dual_nolw import AlignNoLeftHead
from .graph_train import GRAPH_TRAIN_DIR
from .v2_common import V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import NORM_PATH, ROWS_PATH
from .v2_runtime import CAMERAS as POLICY_CAMERAS, _load_policy, _projection_centers, _pca_stats
from .v2_sim import CALIB_SUMMARY_PATH, PARAMS_PATH, _assert_sim_data_current
from .v2_sim_data import (
    CAMERAS, PAIR_MAP_PATH, POOLED_PATH, SIM_DATA_DIR, SIM_DATA_SUMMARY,
    SIM_INPUTS, _read_json,
)
from .v2_labels import ALPHA, CANDIDATES, GRIP_EPSILON, _successors
from .flow_model import flow_sample


DUAL_ROOT = V1_ROOT / "dual_nolw"
ALIGN_ROOT = DUAL_ROOT / "align"
PCA_ROOT = DUAL_ROOT / "pca"
GRAPH_NODES_PATH = GRAPH_TRAIN_DIR / "nodes.npz"
SIM_EVAL_DIR = V2_ROOT / "sim_eval"
SIM_EVAL_SUMMARY = SIM_EVAL_DIR / "summary.json"
MODES = ("raw", "mean_shift", "hybrid")
ALIGN_CHECKPOINT = ALIGN_ROOT / "checkpoints/step_20000.pt"
POLICY_CHECKPOINTS = {
    "bc": V2_ROOT / "bc/ema_100000.pt",
    "gc": V2_ROOT / "gc/ema_100000.pt",
}


def _input_paths() -> list[Path]:
    context = _assert_sim_data_current()
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        trial_names = saved["trial_names"].astype(str).tolist()
    paths = [
        *context["input_paths"], context["data_marker"],
        POOLED_PATH, PAIR_MAP_PATH, SIM_DATA_SUMMARY,
        V2_ROOT / "sim_data.done.json", PARAMS_PATH, CALIB_SUMMARY_PATH,
        V2_ROOT / "sim_calib.done.json", ROWS_PATH, NORM_PATH,
        GRAPH_NODES_PATH, GRAPH_ROOT / "graph/nodes.npz",
        ALIGN_ROOT / "normalization.npz", ALIGN_CHECKPOINT, ALIGN_ROOT / "features_rows.npy",
        ALIGN_ROOT / "graph/features.npy", ALIGN_ROOT / "graph/D_raw.npy", ALIGN_ROOT / "graph/D.npy",
        PCA_ROOT / "graph/features.npy", PCA_ROOT / "graph/D_raw.npy", PCA_ROOT / "graph/D.npy",
        DUAL_ROOT / "a1.5/graph/node_cost.npy",
        *(GRAPH_ROOT / "graph" / f"pca_{camera}.npz" for camera in POLICY_CAMERAS),
        *POLICY_CHECKPOINTS.values(),
    ]
    paths.extend(GRAPH_ROOT / "emb" / f"{name}.npz" for name in trial_names)
    return paths


def _fit_fold_calibration(real: np.ndarray, sim: np.ndarray, train_pair_ids: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    from .v2_sim_data import fit_pooled_calibration

    result = {}
    for camera_index, camera in enumerate(CAMERAS):
        result[camera] = fit_pooled_calibration(
            real[train_pair_ids, camera_index], sim[train_pair_ids, camera_index],
        )
    return result


def _adapt(pooled: np.ndarray, camera: str, mode: str,
           params: dict[str, np.ndarray]) -> np.ndarray:
    value = np.asarray(pooled, dtype=np.float32)
    if mode == "raw":
        return value.copy()
    mu_real = params["mu_real"]
    mu_sim = params["mu_sim"]
    if mode == "mean_shift" or camera == "head":
        return (value + mu_real - mu_sim).astype(np.float32)
    if mode != "hybrid":
        raise ValueError(f"unknown sim calibration mode: {mode}")
    e = float(params["e"][0])
    scale = np.clip(np.maximum(params["sigma_real"], e) /
                    np.maximum(params["sigma_sim"], e), 0.5, 2.0)
    matched = mu_real + scale * (value - mu_sim)
    return (value + 0.5 * (matched - value)).astype(np.float32)


def _pca_features(pooled: np.ndarray, stats: dict, centers: dict[str, np.ndarray]) -> np.ndarray:
    if pooled.shape != (len(pooled), len(CAMERAS), 768):
        raise PolicyLearningError(f"paired pooled feature shape must be (N,2,768), got {pooled.shape}")
    parts = []
    for index, camera in enumerate(CAMERAS):
        parts.append(_project_pca(pooled[:, index], stats[camera]) - centers[camera])
    result = np.concatenate(parts, axis=1).astype(np.float32)
    if result.shape != (len(pooled), 128) or not np.all(np.isfinite(result)):
        raise PolicyLearningError("PCA paired features are non-finite or have an invalid shape")
    return result


def _align_input(pooled: np.ndarray, normalization: dict[str, np.ndarray]) -> np.ndarray:
    mean = normalization["mean"].astype(np.float32, copy=False)
    std = normalization["std"].astype(np.float32, copy=False)
    if mean.shape != (2, 768) or std.shape != (2, 768) or np.any(std <= 0):
        raise PolicyLearningError(f"aligned input normalization must be (2,768), got {mean.shape}, {std.shape}")
    return np.concatenate(((pooled[:, 0] - mean[0]) / std[0],
                           (pooled[:, 1] - mean[1]) / std[1]), axis=1).astype(np.float32)


def _align_features(model: AlignNoLeftHead, features: np.ndarray, device: torch.device) -> np.ndarray:
    with torch.inference_mode():
        tensor = torch.as_tensor(features, dtype=torch.float32, device=device)
        output = model(tensor).detach().cpu().numpy().astype(np.float32)
    if output.shape != (len(features), 128) or not np.all(np.isfinite(output)):
        raise PolicyLearningError(f"aligned feature output is invalid: {output.shape}")
    return output


def _state_from_features(image: np.ndarray, proprio: np.ndarray,
                         norm: dict[str, np.ndarray]) -> np.ndarray:
    raw = np.concatenate((image.astype(np.float32), proprio.astype(np.float32)), axis=1)
    if raw.ndim != 2 or raw.shape[1] != 156:
        raise PolicyLearningError(f"sim policy state must be N×156, got {raw.shape}")
    return ((raw - norm["state_mean"]) / norm["state_std"]).astype(np.float32)


def _flow(model, condition: np.ndarray, device: torch.device) -> np.ndarray:
    tensor = torch.as_tensor(condition, dtype=torch.float32, device=device)
    return flow_sample(model, tensor, steps=10).detach().cpu().numpy().astype(np.float32)


def _percentiles(values: np.ndarray, points=(50, 90)) -> dict:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return {f"p{point}": (float(np.percentile(values, point)) if len(values) else None)
            for point in points} | {"count": int(len(values))}


def _nearest(query: np.ndarray, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances = cdist(np.asarray(query, dtype=np.float32)[None],
                      np.asarray(features, dtype=np.float32), metric="euclidean")[0].astype(np.float32)
    picked = np.argpartition(distances, CANDIDATES)[:CANDIDATES + 1]
    order = np.argsort(distances[picked], kind="stable")
    picked = picked[order]
    return picked, distances[picked]


def _candidate_result(query_a: np.ndarray, query_p: np.ndarray, query_grip: float,
                      own_node: int, a_nodes: np.ndarray, p_nodes: np.ndarray,
                      a_raw: np.ndarray, a_tol: np.ndarray,
                      p_raw: np.ndarray, p_tol: np.ndarray,
                      nodes: dict, valid_nodes: np.ndarray) -> dict:
    a_ids65, a_dists65 = _nearest(query_a, a_nodes)
    p_ids65, _ = _nearest(query_p, p_nodes)

    def query_tolerance(ids: np.ndarray, raw: np.ndarray) -> float:
        selected = ids if own_node < 0 else ids[ids != own_node]
        if len(selected) < 16:
            raise PolicyLearningError("sim query tolerance has fewer than 16 neighbors")
        return float(np.mean(raw[selected[:16]], dtype=np.float64))

    da_query = query_tolerance(a_ids65, a_raw)
    dp_query = query_tolerance(p_ids65, p_raw)
    candidate_ids = a_ids65[:CANDIDATES]
    candidate_da = a_dists65[:CANDIDATES]
    candidate_dp = np.linalg.norm(p_nodes[candidate_ids] - query_p[None, :], axis=1)
    grip_difference = np.abs(float(query_grip) - nodes["right_gripper_q"][candidate_ids])
    mask = (
        valid_nodes[candidate_ids]
        & (candidate_da < np.minimum(da_query, a_tol[candidate_ids]))
        & (candidate_dp < ALPHA * np.minimum(dp_query, p_tol[candidate_ids]))
        & (grip_difference < GRIP_EPSILON)
    )
    actual = candidate_ids[mask]
    fallback = None
    if len(actual):
        selected = int(actual[np.argmin(np.linalg.norm(a_nodes[actual] - query_a[None, :], axis=1))])
    else:
        valid_ids = np.flatnonzero(valid_nodes)
        all_distances = cdist(query_a[None].astype(np.float32), a_nodes[valid_ids].astype(np.float32))[0].astype(np.float32)
        grips = np.abs(float(query_grip) - nodes["right_gripper_q"][valid_ids])
        grip_match = np.flatnonzero(grips < GRIP_EPSILON)
        if len(grip_match):
            local = int(grip_match[np.argmin(all_distances[grip_match])])
            fallback = "nearest_grip"
        else:
            local = int(np.argmin(all_distances))
            fallback = "nearest_any"
        selected = int(valid_ids[local])
    return {
        "ids": actual.astype(np.int64), "selected": selected,
        "coverage": bool(len(actual)), "fallback": fallback,
    }


def _candidate_metrics(results: list[dict], baseline: list[dict],
                       pair_rows: np.ndarray, rows: dict, nodes: dict) -> dict:
    phase_match = []
    hand_error = []
    covered_phase_match = []
    covered_hand_error = []
    jaccard = []
    for index, result in enumerate(results):
        chosen = int(result["selected"])
        actual_phase = int(rows["phase"][pair_rows[index]])
        match = int(nodes["phase"][chosen]) == actual_phase
        error = float(np.linalg.norm(nodes["right_hand_p"][chosen] - rows["hand_p"][pair_rows[index]]))
        phase_match.append(float(match))
        hand_error.append(error)
        if result["coverage"]:
            covered_phase_match.append(float(match))
            covered_hand_error.append(error)
        a = set(map(int, result["ids"]))
        b = set(map(int, baseline[index]["ids"]))
        union = a | b
        jaccard.append(float(len(a & b) / len(union)) if union else 1.0)
    fallbacks = {name: sum(item["fallback"] == name for item in results)
                 for name in ("nearest_grip", "nearest_any")}
    return {
        "coverage_fraction_before_fallback": float(np.mean([item["coverage"] for item in results])),
        "covered_count": int(sum(item["coverage"] for item in results)),
        "fallback_count": fallbacks,
        "nearest_fallback_phase_match_fraction_all_pairs": float(np.mean(phase_match)),
        "nearest_fallback_hand_error_mm_p50_p90": [float(v * 1000.0) for v in np.percentile(hand_error, [50, 90])],
        "covered_nearest_phase_match_fraction": float(np.mean(covered_phase_match)) if covered_phase_match else None,
        "covered_nearest_hand_error_mm_p50_p90": ([float(v * 1000.0) for v in np.percentile(covered_hand_error, [50, 90])]
                                                      if covered_hand_error else [None, None]),
        "candidate_set_jaccard_vs_real_p50_p90": [float(v) for v in np.percentile(jaccard, [50, 90])],
    }


def _goal_transforms(z_values: np.ndarray, q_now: np.ndarray, kinematics) -> list[np.ndarray]:
    output = []
    for z, q in zip(z_values, q_now):
        current = kinematics.forward(q.astype(np.float64))
        delta = np.eye(4, dtype=np.float64)
        delta[:3, :3] = Rotation.from_rotvec(z[3:6].astype(np.float64)).as_matrix()
        delta[:3, 3] = z[:3]
        output.append(current @ delta)
    return output


def _transform_differences(reference: list[np.ndarray], candidate: list[np.ndarray]) -> dict:
    position = np.asarray([np.linalg.norm(b[:3, 3] - a[:3, 3]) * 1000.0
                           for a, b in zip(reference, candidate)], dtype=np.float64)
    rotation = np.asarray([np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())
                           for a, b in zip(reference, candidate)], dtype=np.float64)
    return {"position_mm": _percentiles(position), "rotation_deg": _percentiles(rotation)}


def run_sim_proxy_evaluation() -> dict:
    started = time.perf_counter()
    context = _assert_sim_data_current()
    calib_marker = V2_ROOT / "sim_calib.done.json"
    if not calib_marker.is_file():
        raise PolicyLearningError("sim proxy evaluation requires completed sim calibration")
    with calib_marker.open(encoding="utf-8") as stream:
        calib_done = json.load(stream)
    for output in (PARAMS_PATH, CALIB_SUMMARY_PATH):
        rel = str(output.relative_to(V2_ROOT))
        if not output.is_file() or calib_done.get("outputs", {}).get(rel) != sha256_file(output):
            raise PolicyLearningError(f"sim calibration output is missing or changed: {rel}")

    input_paths = _input_paths()
    input_hashes, input_sha = stage_hash(input_paths)
    metrics = _read_json(context["paths"]["metrics.json"])
    config = {
        "pair_count": len(pairs), "folds": metrics["folds"], "modes": list(MODES),
        "image_feature": "sim paired pooled tokens calibrated before saved PCA; real reference is matched cached policy row",
        "policy": "v2 BC and GC ema_100000; Euler 10; paired real row state and proprio reused",
        "candidate": "dual_nolw alpha=1.5; align N64; D query nearest16; v2 valid successor and fallback",
    }
    config_sha = sha256_json(config)
    outputs = [SIM_EVAL_SUMMARY]
    done = validate_stage("sim_eval", input_sha, config_sha, outputs)
    if done is not None:
        return {"stage": "sim_eval", "skipped": True, **done["result"]}

    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model_bc, model_device = _load_policy("bc")
    model_gc, gc_device = _load_policy("gc")
    if model_device != device or gc_device != device:
        raise PolicyLearningError("v2 policy models loaded on inconsistent devices")
    align_model = AlignNoLeftHead().to(device)
    align_checkpoint = torch.load(ALIGN_CHECKPOINT, map_location=device, weights_only=False)
    if not isinstance(align_checkpoint, dict) or "model" not in align_checkpoint:
        raise PolicyLearningError("dual_nolw alignment checkpoint has no model state")
    align_model.load_state_dict(align_checkpoint["model"], strict=True)
    align_model.eval()

    with np.load(POOLED_PATH, allow_pickle=False) as saved:
        pooled_real = saved["pooled_real"].astype(np.float32, copy=True)
        pooled_sim = saved["pooled_sim"].astype(np.float32, copy=True)
    with np.load(PAIR_MAP_PATH, allow_pickle=False) as saved:
        pair_map = {key: saved[key].copy() for key in saved.files}
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        rows = {key: saved[key].copy() for key in (
            "states", "state_raw", "image_features", "q29", "hand_p", "phase",
            "zhat_raw", "mprev", "row_trial", "trial_names", "train_mask",
        )}
        node_z_valid_all = saved["node_z_valid"].copy()
    with np.load(NORM_PATH, allow_pickle=False) as saved:
        norm = {key: saved[key].copy() for key in saved.files}
    with np.load(ALIGN_ROOT / "normalization.npz", allow_pickle=False) as saved:
        align_norm = {key: saved[key].copy() for key in saved.files}
    align_rows = np.load(ALIGN_ROOT / "features_rows.npy", mmap_mode="r", allow_pickle=False)
    a_nodes = np.load(ALIGN_ROOT / "graph/features.npy", allow_pickle=False).astype(np.float32, copy=False)
    a_raw = np.load(ALIGN_ROOT / "graph/D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
    a_tol = np.load(ALIGN_ROOT / "graph/D.npy", allow_pickle=False).astype(np.float32, copy=False)
    p_nodes = np.load(PCA_ROOT / "graph/features.npy", allow_pickle=False).astype(np.float32, copy=False)
    p_raw = np.load(PCA_ROOT / "graph/D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
    p_tol = np.load(PCA_ROOT / "graph/D.npy", allow_pickle=False).astype(np.float32, copy=False)
    node_cost = np.load(DUAL_ROOT / "a1.5/graph/node_cost.npy", allow_pickle=False).astype(np.float64)
    with np.load(GRAPH_NODES_PATH, allow_pickle=False) as saved:
        nodes = {key: saved[key].copy() for key in saved.files}
    expected_nodes = len(nodes["row"])
    if a_nodes.shape != (expected_nodes, 128) or p_nodes.shape != (expected_nodes, 128):
        raise PolicyLearningError(f"dual′ graph node/feature shapes differ from graph_train/nodes.npz: {expected_nodes}×128")
    source_global = nodes["source_global_node_id"].astype(np.int64)
    node_z_valid = node_z_valid_all[source_global].astype(bool)
    valid_nodes, _ = _successors(nodes, node_cost, node_z_valid)

    pca_stats = _pca_stats()
    centers = _projection_centers()
    pair_rows = pair_map["row_global"].astype(np.int64)
    proprio = rows["state_raw"][pair_rows, 128:].astype(np.float32)
    real_pca = rows["image_features"][pair_rows].astype(np.float32)
    real_align = align_rows[pair_rows].astype(np.float32)
    real_states = rows["states"][pair_rows].astype(np.float32)

    nodes_trial_names = nodes["trial_names"].astype(str)
    train_trial_id = {name: index for index, name in enumerate(nodes_trial_names)}
    self_lookup = {(int(tid), int(row)): index for index, (tid, row) in
                   enumerate(zip(nodes["trial"], nodes["row"]))}
    all_trial_names = rows["trial_names"].astype(str)
    all_name_to_id = {name: index for index, name in enumerate(all_trial_names)}
    pair_trials = pair_map["trial_names"].astype(str)
    pair_trial_ids = np.asarray([all_name_to_id[name] for name in pair_trials], dtype=np.int32)
    pair_row_ids = pair_map["source_row"].astype(np.int64)
    own_nodes = np.asarray([
        self_lookup.get((train_trial_id[name], int(row)), -1) if name in train_trial_id else -1
        for name, row in zip(pair_trials, pair_row_ids)
    ], dtype=np.int64)
    pair_grip = rows["state_raw"][pair_rows, 145].astype(np.float64)
    real_candidates = [
        _candidate_result(real_align[index], real_pca[index], pair_grip[index], int(own_nodes[index]),
                          a_nodes, p_nodes, a_raw, a_tol, p_raw, p_tol, nodes, valid_nodes)
        for index in range(len(pair_rows))
    ]

    fold_by_pair = np.full(len(pair_rows), -1, dtype=np.int32)
    for fold_index, fold_values in enumerate(metrics["folds"]):
        test_ids = set(int(value) for value in fold_values)
        mask = np.isin(pair_map["trial_numbers"], list(test_ids))
        if not np.any(mask) or np.any(fold_by_pair[mask] >= 0):
            raise PolicyLearningError(f"invalid or overlapping sim trajectory fold {fold_index}")
        fold_by_pair[mask] = fold_index
    if np.any(fold_by_pair < 0):
        raise PolicyLearningError("sim fold assignment leaves paired frames uncovered")

    from .ik import G1Dex1Model
    kinematics = G1Dex1Model()
    arm_limits = kinematics
    z_mean = norm["z_mean"].astype(np.float32)
    z_std = norm["z_std"].astype(np.float32)
    action_mean = norm["action_mean"].astype(np.float32)
    action_std = norm["action_std"].astype(np.float32)

    fold_results = []
    mode_values: dict[str, dict[str, list]] = {
        mode: {key: [] for key in (
            "image_pca_distance", "bc_arm_rmse", "bc_gripper_rmse",
            "gc_goal_pos_mm", "gc_goal_rot_deg", "coverage", "phase_match",
            "hand_error_m", "jaccard", "covered_phase_match", "covered_hand_error_m",
        )} for mode in MODES
    }
    fold_ids_json = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for fold_index, fold_values in enumerate(metrics["folds"]):
        test_mask = fold_by_pair == fold_index
        test_ids = np.flatnonzero(test_mask)
        fit_ids = np.flatnonzero(~test_mask)
        fold_params = _fit_fold_calibration(pooled_real, pooled_sim, fit_ids)
        fold_ids_json.append({"fold": fold_index, "test_trial_numbers": [int(value) for value in fold_values],
                              "fit_pair_count": int(len(fit_ids)), "test_pair_count": int(len(test_ids))})
        for mode in MODES:
            sim_pooled_mode = np.empty((len(test_ids), 2, 768), dtype=np.float32)
            for camera_index, camera in enumerate(CAMERAS):
                sim_pooled_mode[:, camera_index] = _adapt(
                    pooled_sim[test_ids, camera_index], camera, mode, fold_params[camera],
                )
            sim_pca = _pca_features(sim_pooled_mode, pca_stats, centers)
            sim_align = _align_features(align_model, _align_input(sim_pooled_mode, align_norm), device)
            sim_states = _state_from_features(sim_pca, proprio[test_ids], norm)

            # BC: same ten-step deterministic flow path for the real and sim paired states.
            bc_condition = np.concatenate((real_states[test_ids], sim_states), axis=0)
            bc_pred = _flow(model_bc, bc_condition, device)
            bc_action = bc_pred * action_std + action_mean
            bc_action[:, :7] = np.clip(bc_action[:, :7], arm_limits.arm_lower, arm_limits.arm_upper)
            count = len(test_ids)
            arm_diff = bc_action[count:, :7] - bc_action[:count, :7]
            arm_rmse = np.sqrt(np.mean(np.square(arm_diff), axis=1))
            grip_rmse = np.abs(bc_action[count:, 7] - bc_action[:count, 7])

            # GC: reproduce v2's 164-D condition and compare T_goal before IK.
            mprev = rows["mprev"][pair_rows[test_ids]].astype(np.float32)
            zhat = rows["zhat_raw"][pair_rows[test_ids]].astype(np.float32)
            zhat_norm = ((zhat - z_mean) / z_std) * mprev[:, None]
            gc_prefix = np.concatenate((real_states[test_ids], sim_states), axis=0)
            gc_zhat = np.concatenate((zhat_norm, zhat_norm), axis=0)
            gc_m = np.concatenate((mprev, mprev), axis=0)[:, None]
            gc_condition = np.concatenate((gc_prefix, gc_zhat, gc_m), axis=1).astype(np.float32)
            gc_pred = _flow(model_gc, gc_condition, device)
            gc_z = gc_pred * z_std + z_mean
            q_now = rows["q29"][pair_rows[test_ids]].astype(np.float64)
            gc_goals = _goal_transforms(gc_z, np.concatenate((q_now, q_now), axis=0), kinematics)
            gc_difference = _transform_differences(gc_goals[:count], gc_goals[count:])

            sim_candidates = [
                _candidate_result(sim_align[local], sim_pca[local], pair_grip[index], int(own_nodes[index]),
                                  a_nodes, p_nodes, a_raw, a_tol, p_raw, p_tol, nodes, valid_nodes)
                for local, index in enumerate(test_ids)
            ]
            candidate_metrics = _candidate_metrics(
                sim_candidates, [real_candidates[index] for index in test_ids],
                pair_rows[test_ids], rows, nodes,
            )
            image_distance = np.linalg.norm(sim_pca - real_pca[test_ids], axis=1)
            fold_metric = {
                "fold": fold_index, "mode": mode, "paired_count": int(count),
                "image_pca_l2": _percentiles(image_distance),
                "bc_arm_action_rmse": _percentiles(arm_rmse),
                "bc_gripper_action_rmse": _percentiles(grip_rmse),
                "gc_goal_difference": gc_difference,
                "candidate": candidate_metrics,
            }
            fold_results.append(fold_metric)
            mode_values[mode]["image_pca_distance"].extend(image_distance.tolist())
            mode_values[mode]["bc_arm_rmse"].extend(arm_rmse.tolist())
            mode_values[mode]["bc_gripper_rmse"].extend(grip_rmse.tolist())
            mode_values[mode]["gc_goal_pos_mm"].extend([
                np.linalg.norm(b[:3, 3] - a[:3, 3]) * 1000.0
                for a, b in zip(gc_goals[:count], gc_goals[count:])
            ])
            mode_values[mode]["gc_goal_rot_deg"].extend([
                np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())
                for a, b in zip(gc_goals[:count], gc_goals[count:])
            ])
            mode_values[mode]["coverage"].extend([float(item["coverage"]) for item in sim_candidates])
            mode_values[mode]["phase_match"].extend([
                float(nodes["phase"][item["selected"]] == rows["phase"][pair_rows[index]])
                for item, index in zip(sim_candidates, test_ids)
            ])
            mode_values[mode]["hand_error_m"].extend([
                float(np.linalg.norm(nodes["right_hand_p"][item["selected"]] - rows["hand_p"][pair_rows[index]]))
                for item, index in zip(sim_candidates, test_ids)
            ])
            mode_values[mode]["jaccard"].extend([
                float(np.intersect1d(item["ids"], real_candidates[index]["ids"]).size /
                      np.union1d(item["ids"], real_candidates[index]["ids"]).size)
                if np.union1d(item["ids"], real_candidates[index]["ids"]).size else 1.0
                for item, index in zip(sim_candidates, test_ids)
            ])
            mode_values[mode]["covered_phase_match"].extend([
                float(nodes["phase"][item["selected"]] == rows["phase"][pair_rows[index]])
                for item, index in zip(sim_candidates, test_ids) if item["coverage"]
            ])
            mode_values[mode]["covered_hand_error_m"].extend([
                float(np.linalg.norm(nodes["right_hand_p"][item["selected"]] - rows["hand_p"][pair_rows[index]]))
                for item, index in zip(sim_candidates, test_ids) if item["coverage"]
            ])

    aggregate = {}
    for mode in MODES:
        values = mode_values[mode]
        aggregate[mode] = {
            "paired_count": int(len(values["image_pca_distance"])),
            "image_pca_l2": _percentiles(values["image_pca_distance"]),
            "bc_arm_action_rmse": _percentiles(values["bc_arm_rmse"]),
            "bc_gripper_action_rmse": _percentiles(values["bc_gripper_rmse"]),
            "gc_goal_difference": {
                "position_mm": _percentiles(values["gc_goal_pos_mm"]),
                "rotation_deg": _percentiles(values["gc_goal_rot_deg"]),
            },
            "candidate": {
                "coverage_fraction_before_fallback": float(np.mean(values["coverage"])),
                "nearest_fallback_phase_match_fraction_all_pairs": float(np.mean(values["phase_match"])),
                "nearest_fallback_hand_error_mm_p50_p90": [
                    float(value * 1000.0) for value in np.percentile(values["hand_error_m"], [50, 90])],
                "covered_nearest_phase_match_fraction": (
                    float(np.mean(values["covered_phase_match"])) if values["covered_phase_match"] else None),
                "covered_nearest_hand_error_mm_p50_p90": (
                    [float(value * 1000.0) for value in np.percentile(values["covered_hand_error_m"], [50, 90])]
                    if values["covered_hand_error_m"] else [None, None]),
                "candidate_set_jaccard_vs_real_p50_p90": [
                    float(value) for value in np.percentile(values["jaccard"], [50, 90])],
            },
        }

    gpu_allocated = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    gpu_reserved = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
    SIM_EVAL_DIR.mkdir(parents=True, exist_ok=False)
    result = {
        "stage": "sim_eval", "pair_count": len(pairs), "folds": fold_ids_json,
        "mode_aggregate": aggregate, "fold_metrics": fold_results,
        "real_reference": "cached v2 policy row state, PCA features, and aligned features at the matched data.csv elapsed_s row",
        "gpu_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "gpu_memory_peak_allocated_bytes": gpu_allocated,
        "gpu_memory_peak_reserved_bytes": gpu_reserved,
        "input_hashes": input_hashes,
        "seconds": time.perf_counter() - started,
    }
    with SIM_EVAL_SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return finish_stage("sim_eval", input_sha, config_sha, outputs, result)
