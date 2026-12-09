from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from boost.perception.object_pose_graph.common import configure_worker_threads
from boost.perception.image_graph_theia_t.graph import _r6_to_matrix

from .common import (
    OUTPUT_ROOT, PolicyLearningError, finish_stage, read_json, sha256_file,
    sha256_json, validate_done, write_json_once,
)
from .dataset import ROWS_PATH
from .graph_train import GRAPH_TRAIN_DIR


DIAG_DIR = OUTPUT_ROOT / "diag_candidates"
SUMMARY_PATH = DIAG_DIR / "summary.json"
SECTION_PATH = DIAG_DIR / "section.md"
RULES = ("R0", "R1", "R2")
PHASE_NAMES = {0: "pre-grasp", 1: "grasping", 2: "post-release"}
QUERY_NEIGHBORS = 64
TOLERANCE_NEIGHBORS = 16
QUERY_BLOCK = 128
MAX_WORKERS = 4

_QUERY_FEATURES: np.ndarray | None = None
_QUERY_GRAPH_TRIAL: np.ndarray | None = None
_GRAPH_FEATURES: np.ndarray | None = None
_GRAPH_TRIAL: np.ndarray | None = None


def _worker_init(query_features: np.ndarray, query_graph_trial: np.ndarray,
                 graph_features: np.ndarray, graph_trial: np.ndarray) -> None:
    global _QUERY_FEATURES, _QUERY_GRAPH_TRIAL, _GRAPH_FEATURES, _GRAPH_TRIAL
    configure_worker_threads()
    _QUERY_FEATURES = query_features
    _QUERY_GRAPH_TRIAL = query_graph_trial
    _GRAPH_FEATURES = graph_features
    _GRAPH_TRIAL = graph_trial


def _nearest_block(bounds: tuple[int, int]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if (_QUERY_FEATURES is None or _QUERY_GRAPH_TRIAL is None
            or _GRAPH_FEATURES is None or _GRAPH_TRIAL is None):
        raise RuntimeError("candidate diagnostic worker was not initialized")
    lo, hi = bounds
    distances = cdist(_QUERY_FEATURES[lo:hi], _GRAPH_FEATURES, metric="euclidean").astype(np.float32)
    picked = np.argpartition(distances, QUERY_NEIGHBORS, axis=1)[:, :QUERY_NEIGHBORS + 1]
    picked_distances = np.take_along_axis(distances, picked, axis=1)
    order = np.argsort(picked_distances, axis=1, kind="stable")
    picked = np.take_along_axis(picked, order, axis=1)
    picked_distances = np.take_along_axis(picked_distances, order, axis=1)
    nearest_same = np.full(hi - lo, np.nan, dtype=np.float32)
    nearest_other = np.full(hi - lo, np.nan, dtype=np.float32)
    for local, trial_id in enumerate(_QUERY_GRAPH_TRIAL[lo:hi]):
        same = _GRAPH_TRIAL == trial_id if trial_id >= 0 else np.zeros(len(_GRAPH_TRIAL), dtype=bool)
        other = ~same
        if np.any(same):
            nearest_same[local] = np.min(distances[local, same])
        if np.any(other):
            nearest_other[local] = np.min(distances[local, other])
    return lo, picked, picked_distances, nearest_same, nearest_other


def _percentiles(values: np.ndarray, points=(50, 90)) -> dict:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    result = {f"p{point}": (float(np.percentile(values, point)) if len(values) else None)
              for point in points}
    result["count"] = int(len(values))
    return result


def _number(value, digits: int = 5) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "—"
    return f"{number:.{digits}g}"


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _input_paths() -> list[Path]:
    return [
        OUTPUT_ROOT / "split.json", ROWS_PATH, OUTPUT_ROOT / "norm.npz",
        OUTPUT_ROOT / "labels" / "summary.json",
        GRAPH_TRAIN_DIR / "nodes.npz", GRAPH_TRAIN_DIR / "features.npy",
        GRAPH_TRAIN_DIR / "D_raw.npy", GRAPH_TRAIN_DIR / "D.npy",
        GRAPH_TRAIN_DIR / "node_cost.npy", GRAPH_TRAIN_DIR / "tau_kappa.json",
    ]


def _load_inputs() -> dict:
    paths = _input_paths()
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"candidate diagnostic inputs are missing: {missing}")
    split = read_json(OUTPUT_ROOT / "split.json")
    label_summary = read_json(OUTPUT_ROOT / "labels" / "summary.json")
    graph_summary = read_json(GRAPH_TRAIN_DIR / "tau_kappa.json")
    with np.load(ROWS_PATH, allow_pickle=False) as row_file:
        row_data = {name: row_file[name].copy() for name in (
            "image_features", "actions", "hand_p", "hand_r6", "row_trial", "row_ids",
            "phase", "zhat_raw", "mprev", "trial_names", "train_mask", "node_z_raw",
            "node_z_valid",
        )}
    with np.load(OUTPUT_ROOT / "norm.npz", allow_pickle=False) as norm_file:
        norm = {name: norm_file[name].copy() for name in ("z_mean", "z_std")}
    with np.load(GRAPH_TRAIN_DIR / "nodes.npz", allow_pickle=False) as node_file:
        nodes = {name: node_file[name].copy() for name in node_file.files}
    arrays = {
        "split": split, "label_summary": label_summary, "graph_summary": graph_summary,
        "rows": row_data, "norm": norm, "nodes": nodes,
        "features": np.load(GRAPH_TRAIN_DIR / "features.npy", allow_pickle=False),
        "d_raw": np.load(GRAPH_TRAIN_DIR / "D_raw.npy", allow_pickle=False),
        "tolerance": np.load(GRAPH_TRAIN_DIR / "D.npy", allow_pickle=False),
        "node_cost": np.load(GRAPH_TRAIN_DIR / "node_cost.npy", allow_pickle=False),
    }
    return arrays


def _nearest_indices(query_features: np.ndarray, query_graph_trial: np.ndarray,
                     graph_features: np.ndarray, graph_trial: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    n_rows = len(query_features)
    if len(graph_features) <= QUERY_NEIGHBORS:
        raise PolicyLearningError(f"graph_train has too few nodes for N64: {len(graph_features)}")
    workers = min(MAX_WORKERS, max(1, (n_rows + QUERY_BLOCK - 1) // QUERY_BLOCK))
    ranges = [(lo, min(n_rows, lo + QUERY_BLOCK)) for lo in range(0, n_rows, QUERY_BLOCK)]
    indices = np.empty((n_rows, QUERY_NEIGHBORS + 1), dtype=np.int64)
    distances = np.empty((n_rows, QUERY_NEIGHBORS + 1), dtype=np.float32)
    nearest_same = np.full(n_rows, np.nan, dtype=np.float32)
    nearest_other = np.full(n_rows, np.nan, dtype=np.float32)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("fork"),
        initializer=_worker_init,
        initargs=(query_features, query_graph_trial, graph_features, graph_trial),
    ) as pool:
        for lo, block_ids, block_distances, same_min, other_min in pool.map(_nearest_block, ranges, chunksize=1):
            hi = lo + len(block_ids)
            indices[lo:hi] = block_ids
            distances[lo:hi] = block_distances
            nearest_same[lo:hi] = same_min
            nearest_other[lo:hi] = other_min
    return indices, distances, nearest_same, nearest_other, workers


def _distance_summary(nearest_same: np.ndarray, nearest_other: np.ndarray,
                      is_train: np.ndarray, phase: np.ndarray) -> dict:
    result = {}
    for split_name, split_mask in (("train", is_train), ("held-out", ~is_train)):
        result[split_name] = {}
        for phase_id, phase_name in PHASE_NAMES.items():
            mask = split_mask & (phase == phase_id)
            result[split_name][phase_name] = {
                "row_count": int(mask.sum()),
                "nearest_same_trial_node_distance": _percentiles(nearest_same[mask], (10, 50, 90)),
                "nearest_other_trial_node_distance": _percentiles(nearest_other[mask], (10, 50, 90)),
            }
    return result


def _summarize_rule(rule: str, mask: np.ndarray, weights: np.ndarray,
                    candidate_count: np.ndarray, candidate_ids: np.ndarray,
                    candidate_cost: np.ndarray, candidate_z: np.ndarray,
                    candidate_trial: np.ndarray, candidate_phase: np.ndarray,
                    candidate_position: np.ndarray, candidate_g: np.ndarray,
                    query_trial: np.ndarray, query_phase: np.ndarray,
                    query_hand_p: np.ndarray, query_hand_r6: np.ndarray,
                    query_action: np.ndarray, future_index: np.ndarray,
                    is_train: np.ndarray, full64: np.ndarray,
                    z_mean: np.ndarray, z_std: np.ndarray) -> dict:
    metrics = {}
    for split_name, split_mask in (("train", is_train), ("held-out", ~is_train)):
        metrics[split_name] = {}
        for phase_id, phase_name in PHASE_NAMES.items():
            row_mask = split_mask & (query_phase == phase_id)
            row_ids = np.flatnonzero(row_mask)
            n_group = len(row_ids)
            covered = row_mask & (candidate_count > 0)
            covered_ids = np.flatnonzero(covered)
            candidate_mask = mask[covered_ids]
            ids = candidate_ids[covered_ids]
            w = weights[covered_ids]
            node_trial_ids = candidate_trial[covered_ids]
            other = candidate_mask & (node_trial_ids != query_trial[covered_ids, None])
            cross_count = int(other.sum())
            total_candidates = int(candidate_mask.sum())
            other_mass_covered = np.sum(w * other, axis=1) if len(covered_ids) else np.empty(0)
            max_slot = np.argmax(w, axis=1) if len(covered_ids) else np.empty(0, dtype=np.int64)
            max_is_other = (node_trial_ids[np.arange(len(covered_ids)), max_slot]
                            != query_trial[covered_ids]) if len(covered_ids) else np.empty(0, dtype=bool)

            same_candidate = candidate_mask & (node_trial_ids == query_trial[covered_ids, None])
            same_counts = same_candidate.sum(axis=1) if len(covered_ids) else np.empty(0, dtype=np.int64)
            graph_gain_values = []
            if split_name == "train":
                costs = candidate_cost[covered_ids]
                all_min = np.min(np.where(candidate_mask, costs, np.inf), axis=1)
                same_min = np.min(np.where(same_candidate, costs, np.inf), axis=1)
                gain_valid = np.isfinite(same_min)
                graph_gain_values = (same_min[gain_valid] - all_min[gain_valid]).tolist()
                graph_gain_excluded = int(n_group - np.count_nonzero(gain_valid))
                other_candidate_fraction = (cross_count / total_candidates if total_candidates else None)
            else:
                graph_gain_excluded = None
                other_candidate_fraction = None

            gripper_mean = np.sum(w * candidate_g[covered_ids], axis=1) if len(covered_ids) else np.empty(0)
            gripper_var = (np.sum(w * np.square(candidate_g[covered_ids] - gripper_mean[:, None]), axis=1)
                           if len(covered_ids) else np.empty(0))
            gripper_std = np.sqrt(np.maximum(gripper_var, 0.0))
            max_g = (candidate_g[covered_ids][np.arange(len(covered_ids)), max_slot]
                     if len(covered_ids) else np.empty(0))
            future_rows = future_index[covered_ids]
            future_valid = future_rows >= 0
            max_g_error = np.abs(max_g[future_valid] - query_action[future_rows[future_valid], 7])

            target_position_errors = []
            target_rotation_errors = []
            if np.any(future_valid):
                selected_rows = covered_ids[future_valid]
                selected_nodes = ids[future_valid, max_slot[future_valid]]
                z_raw = candidate_z[selected_rows, max_slot[future_valid]] * z_std + z_mean
                current_rot = np.asarray([_r6_to_matrix(query_hand_r6[index]) for index in selected_rows])
                future_rot = np.asarray([_r6_to_matrix(query_hand_r6[index]) for index in future_rows[future_valid]])
                delta_rot = Rotation.from_rotvec(z_raw[:, 3:6]).as_matrix()
                target_rot = np.einsum("nij,njk->nik", current_rot, delta_rot)
                target_pos = query_hand_p[selected_rows] + np.einsum("nij,nj->ni", current_rot, z_raw[:, :3])
                actual_pos = query_hand_p[future_rows[future_valid]]
                target_position_errors = (np.linalg.norm(target_pos - actual_pos, axis=1) * 1000.0).tolist()
                relative_rot = np.einsum("nji,njk->nik", target_rot, future_rot)
                target_rotation_errors = np.degrees(Rotation.from_matrix(relative_rot).magnitude()).tolist()

            if len(covered_ids):
                query_position_grid = np.broadcast_to(
                    query_hand_p[covered_ids, None, :], candidate_position[covered_ids].shape)
                cross_position_delta = candidate_position[covered_ids][other] - query_position_grid[other]
                cross_position_distance = np.linalg.norm(cross_position_delta, axis=1) * 1000.0
                query_phase_grid = np.broadcast_to(query_phase[covered_ids, None], other.shape)
                cross_phase_equal = candidate_phase[covered_ids][other] == query_phase_grid[other]
            else:
                cross_position_distance = np.empty(0)
                cross_phase_equal = np.empty(0, dtype=bool)

            other_mass_all_rows = np.zeros(n_group, dtype=np.float64)
            if len(covered_ids):
                group_local_index = np.searchsorted(row_ids, covered_ids)
                other_mass_all_rows[group_local_index] = other_mass_covered

            candidate_total_by_all_rows = int(candidate_count[row_ids].sum())
            metrics[split_name][phase_name] = {
                "row_count": int(n_group),
                "covered_rows": int(len(covered_ids)),
                "coverage_fraction": float(len(covered_ids) / n_group) if n_group else None,
                "candidate_count_p50_p90_all_rows": {
                    "p50": float(np.percentile(candidate_count[row_ids], 50)) if n_group else None,
                    "p90": float(np.percentile(candidate_count[row_ids], 90)) if n_group else None,
                },
                "candidate_other_trial_node_fraction": other_candidate_fraction,
                "other_trial_weight_mass_p50_p90_mean": {
                    "p50": float(np.percentile(other_mass_all_rows, 50)) if n_group else None,
                    "p90": float(np.percentile(other_mass_all_rows, 90)) if n_group else None,
                    "mean": float(np.mean(other_mass_all_rows)) if n_group else None,
                },
                "max_weight_candidate_other_trial_fraction": (
                    float(np.mean(max_is_other)) if len(max_is_other) else None),
                "max_weight_other_trial_rows": int(np.count_nonzero(max_is_other)),
                "max_weight_denominator_covered_rows": int(len(covered_ids)),
                "R2_full_64_candidate_rows": int(np.count_nonzero(full64[row_ids])) if rule == "R2" else None,
                "graph_gain_steps_p50_p90": _percentiles(np.asarray(graph_gain_values), (50, 90)) if split_name == "train" else None,
                "graph_gain_excluded_rows_no_same_trial_candidate": graph_gain_excluded,
                "candidate_gripper_weighted_std_rad_p50_p90": _percentiles(gripper_std, (50, 90)),
                "max_weight_gripper_abs_error_vs_actual_t_plus_5_rad_p50_p90": _percentiles(max_g_error, (50, 90)),
                "max_weight_gripper_metric_excluded_no_t_plus_5": int(len(covered_ids) - len(max_g_error)),
                "max_weight_goal_position_error_mm_p50_p90": _percentiles(np.asarray(target_position_errors), (50, 90)),
                "max_weight_goal_rotation_error_deg_p50_p90": _percentiles(np.asarray(target_rotation_errors), (50, 90)),
                "max_weight_goal_metric_excluded_no_t_plus_5": int(len(covered_ids) - len(target_position_errors)),
                "other_trial_node_right_hand_position_difference_mm_p50_p90": _percentiles(cross_position_distance, (50, 90)),
                "other_trial_node_phase_match_fraction": (
                    float(np.mean(cross_phase_equal)) if len(cross_phase_equal) else None),
                "other_trial_node_phase_match_count": int(len(cross_phase_equal)),
                "candidate_count_total": candidate_total_by_all_rows,
                "other_trial_candidate_count": cross_count,
            }
    return metrics


def _markdown_section(summary: dict) -> str:
    summary_rows = []
    goal_rows = []
    for rule in RULES:
        for split_name in ("train", "held-out"):
            for phase_name in PHASE_NAMES.values():
                item = summary["rules"][rule][split_name][phase_name]
                counts = item["candidate_count_p50_p90_all_rows"]
                mass = item["other_trial_weight_mass_p50_p90_mean"]
                gain = item["graph_gain_steps_p50_p90"]
                grip_std = item["candidate_gripper_weighted_std_rad_p50_p90"]
                grip_error = item["max_weight_gripper_abs_error_vs_actual_t_plus_5_rad_p50_p90"]
                summary_rows.append([
                    rule, split_name, phase_name, item["row_count"], item["covered_rows"],
                    _number(item["coverage_fraction"]),
                    f"{_number(counts['p50'])}/{_number(counts['p90'])}",
                    _number(item["candidate_other_trial_node_fraction"]),
                    f"{_number(mass['p50'])}/{_number(mass['p90'])}/{_number(mass['mean'])}",
                    _number(item["max_weight_candidate_other_trial_fraction"]),
                    f"{_number(gain['p50'])}/{_number(gain['p90'])}" if gain else "—",
                    _number(item["graph_gain_excluded_rows_no_same_trial_candidate"]),
                    f"{_number(grip_std['p50'])}/{_number(grip_std['p90'])}",
                    f"{_number(grip_error['p50'])}/{_number(grip_error['p90'])}",
                    _number(item["R2_full_64_candidate_rows"]),
                ])
                pos = item["max_weight_goal_position_error_mm_p50_p90"]
                rot = item["max_weight_goal_rotation_error_deg_p50_p90"]
                hand = item["other_trial_node_right_hand_position_difference_mm_p50_p90"]
                goal_rows.append([
                    rule, split_name, phase_name,
                    f"{_number(pos['p50'])}/{_number(pos['p90'])}",
                    f"{_number(rot['p50'])}/{_number(rot['p90'])}",
                    _number(item["max_weight_goal_metric_excluded_no_t_plus_5"]),
                    f"{_number(hand['p50'])}/{_number(hand['p90'])}",
                    _number(item["other_trial_node_phase_match_fraction"]),
                    item["other_trial_node_phase_match_count"],
                ])
    distance_rows = []
    for split_name in ("train", "held-out"):
        for phase_name in PHASE_NAMES.values():
            item = summary["nearest_feature_distance"][split_name][phase_name]
            same = item["nearest_same_trial_node_distance"]
            other = item["nearest_other_trial_node_distance"]
            distance_rows.append([
                split_name, phase_name, item["row_count"],
                "/".join(_number(same[key]) for key in ("p10", "p50", "p90")), same["count"],
                "/".join(_number(other[key]) for key in ("p10", "p50", "p90")), other["count"],
            ])
    run = summary["run"]
    return "\n".join([
        "## 후보 조건 진단",
        "",
        f"τ={_number(run['tau'], 8)}, κ={_number(run['kappa'], 8)}, κ_z={_number(run['kappa_z'], 8)}, 노드={run['node_count']}, 행={run['row_count']}, 워커={run['workers']}, wall={_number(run['seconds'], 8)} s.",
        "",
        "후보 수는 빈 후보 행을 포함한 전체 행 기준 p50/p90. other-trial node fraction은 후보 전체 개수 기준. max-weight 비율은 후보가 있는 행 기준. graph gain의 제외 수는 같은 trial 후보가 없는 행 수.",
        "",
        _table([
            "rule", "split", "phase", "rows", "covered", "coverage", "candidate n p50/p90",
            "other-trial nodes", "other-trial weight mass p50/p90/mean", "max other-trial",
            "gain p50/p90 (step)", "gain excluded", "gripper wstd p50/p90 (rad)",
            "max g error p50/p90 (rad)", "R2 count=64",
        ], summary_rows),
        "",
        _table([
            "rule", "split", "phase", "T_goal pos p50/p90 (mm)", "T_goal rot p50/p90 (deg)",
            "no t+5 excluded", "other-trial hand pos p50/p90 (mm)", "phase match", "other-trial nodes",
        ], goal_rows),
        "",
        "거리 값은 해당 split·phase의 각 행에서 graph_train 노드 중 가장 가까운 동일 trial / 다른 trial 거리의 p10/p50/p90이다. held-out에는 동일 trial 노드가 없다.",
        "",
        _table(["split", "phase", "rows", "same-trial nearest p10/p50/p90", "same count", "other-trial nearest p10/p50/p90", "other count"], distance_rows),
        "",
    ])


def run_candidate_diagnostic() -> dict:
    started = time.perf_counter()
    input_paths = _input_paths()
    missing = [str(path) for path in input_paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"candidate diagnostic inputs are missing: {missing}")
    input_sha = sha256_json({str(path): sha256_file(path) for path in input_paths})
    config = {
        "query_neighbors": QUERY_NEIGHBORS, "tolerance_neighbors": TOLERANCE_NEIGHBORS,
        "self_excluded_for_query_tolerance": True, "candidate_fallback": False,
        "rules": {
            "R0": "N16; d<=tau; kappa*d<=5; exact successor and finite C(successor)",
            "R1": "N16; d<=tau; exact successor and finite C(successor)",
            "R2": "N64; d<min(D(q),D(j)); exact successor and finite C(successor)",
        },
        "query_tolerance": "mean D_raw over the 16 nearest graph_train nodes; query self removed if present",
        "node_energy": "5+C(j+)+kappa*d+m*kappa_z*norm(Zbar_j-zhatbar_t)",
        "weight": "softmax(-energy)", "workers_max": MAX_WORKERS,
        "phase_ids": {str(key): value for key, value in PHASE_NAMES.items()},
    }
    config_sha = sha256_json(config)
    outputs = [SUMMARY_PATH, SECTION_PATH]
    if validate_done("diag_candidates", input_sha, config_sha, outputs):
        done = read_json(OUTPUT_ROOT / "diag_candidates.done.json")
        return {"stage": "diag_candidates", "skipped": True, **done.get("result", {})}

    arrays = _load_inputs()
    rows = arrays["rows"]
    nodes = arrays["nodes"]
    graph_features = np.asarray(arrays["features"], dtype=np.float32)
    graph_trial = nodes["trial"].astype(np.int32, copy=False)
    graph_row = nodes["row"].astype(np.int64, copy=False)
    graph_phase = nodes["phase"].astype(np.uint8, copy=False)
    graph_hand_p = nodes["right_hand_p"].astype(np.float64, copy=False)
    graph_node_z = rows["node_z_raw"][nodes["source_global_node_id"]].astype(np.float64)
    graph_z_valid = rows["node_z_valid"][nodes["source_global_node_id"]].astype(bool)
    graph_d_raw = np.asarray(arrays["d_raw"], dtype=np.float32)
    graph_d = np.asarray(arrays["tolerance"], dtype=np.float32)
    node_cost = np.asarray(arrays["node_cost"], dtype=np.float64)
    if (graph_features.shape != (len(graph_trial), 192)
            or graph_d_raw.shape != (len(graph_trial),) or graph_d.shape != (len(graph_trial),)
            or node_cost.shape != (len(graph_trial),)):
        raise PolicyLearningError("graph_train diagnostic input shapes disagree")
    if (not np.all(np.isfinite(graph_features)) or not np.all(np.isfinite(graph_d_raw))
            or not np.all(np.isfinite(graph_d))):
        raise PolicyLearningError("graph_train diagnostic features or tolerances contain non-finite values")

    tau = float(arrays["graph_summary"]["tau_kappa"]["tau_cross_trial_16th_neighbor_p90"])
    kappa = float(arrays["graph_summary"]["tau_kappa"]["kappa_median_5_over_f_delta_5"])
    kappa_z = float(arrays["label_summary"]["kappa_z"])
    z_mean = arrays["norm"]["z_mean"].astype(np.float64)
    z_std = arrays["norm"]["z_std"].astype(np.float64)
    if z_mean.shape != (7,) or z_std.shape != (7,) or np.any(z_std <= 0.0):
        raise PolicyLearningError("policy z normalization shape or scale is invalid")
    graph_z = (graph_node_z - z_mean) / z_std
    if not np.all(np.isfinite(graph_z[graph_z_valid])):
        raise PolicyLearningError("valid graph node Z targets contain non-finite values")

    names = [str(value) for value in rows["trial_names"]]
    graph_names = [str(value) for value in nodes["trial_names"]]
    graph_trial_lookup = {name: index for index, name in enumerate(graph_names)}
    train_names = set(arrays["split"]["train_trials"])
    if set(graph_names) != train_names:
        raise PolicyLearningError("graph_train trial names differ from split train trials")
    query_trial_names = np.asarray([names[int(tid)] for tid in rows["row_trial"]])
    is_train = np.asarray([name in train_names for name in query_trial_names], dtype=bool)
    if not np.array_equal(is_train, rows["train_mask"]):
        raise PolicyLearningError("rows.npz train_mask differs from split.json")
    query_graph_trial = np.asarray([
        graph_trial_lookup.get(name, -1) for name in query_trial_names
    ], dtype=np.int32)
    query_phase = rows["phase"].astype(np.uint8, copy=False)
    if np.any(query_phase > 2):
        raise PolicyLearningError("rows.npz contains an unsupported phase id")

    row_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(
        zip(rows["row_trial"], rows["row_ids"]))}
    future_index = np.asarray([
        row_lookup.get((int(tid), int(row) + 5), -1)
        for tid, row in zip(rows["row_trial"], rows["row_ids"])
    ], dtype=np.int64)
    graph_successor_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(
        zip(graph_trial, graph_row))}
    successor = np.asarray([
        graph_successor_lookup.get((int(tid), int(row) + 5), -1)
        for tid, row in zip(graph_trial, graph_row)
    ], dtype=np.int64)
    successor_cost = np.full(len(successor), np.inf, dtype=np.float64)
    has_successor = successor >= 0
    successor_cost[has_successor] = node_cost[successor[has_successor]]
    valid_node = has_successor & graph_z_valid & np.isfinite(successor_cost)
    cost = np.full(len(successor), np.inf, dtype=np.float64)
    cost[valid_node] = 5.0 + successor_cost[valid_node]

    self_node_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(
        zip(graph_trial, graph_row))}
    self_node = np.asarray([
        self_node_lookup.get((int(tid), int(row)), -1)
        for tid, row in zip(query_graph_trial, rows["row_ids"])
    ], dtype=np.int64)

    query_features = np.asarray(rows["image_features"], dtype=np.float32)
    neighbor_ids, neighbor_distances, nearest_same, nearest_other, workers = _nearest_indices(
        query_features, query_graph_trial, graph_features, graph_trial)
    # The first 64 are the candidate neighborhood; the extra 65th makes D(q)
    # exact when a train query's own node must be removed.
    candidate_ids = neighbor_ids[:, :QUERY_NEIGHBORS]
    candidate_distances = neighbor_distances[:, :QUERY_NEIGHBORS].astype(np.float64)
    query_tolerance = np.empty(len(query_features), dtype=np.float64)
    for row in range(len(query_features)):
        nearest = neighbor_ids[row]
        if self_node[row] >= 0:
            nearest = nearest[nearest != self_node[row]]
        nearest = nearest[:TOLERANCE_NEIGHBORS]
        if len(nearest) != TOLERANCE_NEIGHBORS:
            raise PolicyLearningError(f"D(q) has fewer than 16 neighbors at row index {row}")
        query_tolerance[row] = float(np.mean(graph_d_raw[nearest], dtype=np.float64))

    d_node = graph_d[candidate_ids].astype(np.float64)
    valid_candidates = valid_node[candidate_ids]
    zhat_bar = np.where(
        rows["mprev"].astype(bool)[:, None],
        (rows["zhat_raw"].astype(np.float64) - z_mean) / z_std,
        0.0,
    )
    query_mprev = rows["mprev"].astype(np.float64)
    rules_masks = {}
    for rule in RULES:
        selected = np.zeros_like(valid_candidates, dtype=bool)
        if rule in ("R0", "R1"):
            d16 = candidate_distances[:, :TOLERANCE_NEIGHBORS]
            valid16 = valid_candidates[:, :TOLERANCE_NEIGHBORS]
            within_tau = d16 <= tau
            if rule == "R0":
                within_tau &= kappa * d16 <= 5.0
            selected[:, :TOLERANCE_NEIGHBORS] = valid16 & within_tau
        else:
            threshold = np.minimum(query_tolerance[:, None], d_node)
            selected = valid_candidates & (candidate_distances < threshold)
        rules_masks[rule] = selected

    query_action = rows["actions"].astype(np.float64)
    query_hand_p = rows["hand_p"].astype(np.float64)
    query_hand_r6 = rows["hand_r6"].astype(np.float64)
    candidate_trial = graph_trial[candidate_ids]
    candidate_phase = graph_phase[candidate_ids]
    candidate_position = graph_hand_p[candidate_ids]
    candidate_g = graph_node_z[candidate_ids, 6]
    candidate_cost = cost[candidate_ids]
    node_zbar = graph_z[candidate_ids]

    rule_results = {}
    full64_by_rule = {}
    for rule in RULES:
        mask = rules_masks[rule]
        candidate_count = mask.sum(axis=1).astype(np.int16)
        full64 = candidate_count == 64
        full64_by_rule[rule] = full64
        z_distance = np.linalg.norm(node_zbar - zhat_bar[:, None, :], axis=2)
        energy = candidate_cost + kappa * candidate_distances
        energy += query_mprev[:, None] * kappa_z * z_distance
        energy[~mask] = np.inf
        min_energy = np.min(energy, axis=1)
        shifted = np.full_like(energy, np.inf)
        np.subtract(energy, min_energy[:, None], out=shifted, where=mask)
        weights = np.exp(-shifted)
        weight_sum = np.sum(weights, axis=1, keepdims=True)
        np.divide(weights, weight_sum, out=weights, where=weight_sum > 0.0)
        weights[~np.isfinite(weights)] = 0.0
        rule_results[rule] = _summarize_rule(
            rule, mask, weights, candidate_count, candidate_ids, candidate_cost,
            node_zbar, candidate_trial, candidate_phase, candidate_position,
            candidate_g, query_graph_trial, query_phase, query_hand_p,
            query_hand_r6, query_action, future_index, is_train, full64,
            z_mean, z_std,
        )

    summary = {
        "stage": "diag_candidates", "skipped": False,
        "run": {
            "row_count": int(len(query_features)), "node_count": int(len(graph_features)),
            "train_row_count": int(is_train.sum()), "held_out_row_count": int((~is_train).sum()),
            "tau": tau, "kappa": kappa, "kappa_z": kappa_z,
            "workers": workers, "query_block": QUERY_BLOCK,
            "seconds": float(time.perf_counter() - started),
            "candidate_energy": "5+C(j+)+kappa*d+m*kappa_z*norm(Zbar_j-zhatbar_t)",
            "candidate_weight": "softmax(-energy); no MAP solve; empty candidate set retained",
        },
        "rules": rule_results,
        "nearest_feature_distance": _distance_summary(
            nearest_same, nearest_other, is_train, query_phase),
    }
    section = _markdown_section(summary)
    DIAG_DIR.mkdir(parents=True, exist_ok=False)
    write_json_once(SUMMARY_PATH, summary)
    try:
        with SECTION_PATH.open("x", encoding="utf-8") as stream:
            stream.write(section)
    except FileExistsError as exc:
        raise PolicyLearningError(f"refusing to overwrite candidate diagnostic section: {SECTION_PATH}") from exc
    result = {
        "stage": "diag_candidates", "skipped": False,
        "row_count": summary["run"]["row_count"], "node_count": summary["run"]["node_count"],
        "workers": workers, "seconds": summary["run"]["seconds"],
    }
    return finish_stage("diag_candidates", input_sha, config_sha, outputs, result)
