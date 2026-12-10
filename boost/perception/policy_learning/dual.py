from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import save_npz
from scipy.spatial.distance import cdist

from boost.perception.image_graph_theia_t.common import ImageGraphError
from boost.perception.image_graph_theia_t.graph import BLOCK, _cost_rows, _graph_costs
from boost.perception.image_graph_theia_t.graph_gsr import (
    _bridge_stats, _independent_measurements,
)
from boost.perception.object_pose_graph.common import configure_worker_threads
from boost.perception.policy_learning.candidate_diag import (
    PHASE_NAMES, QUERY_NEIGHBORS, TOLERANCE_NEIGHBORS, _nearest_indices,
    _percentiles, _summarize_rule,
)
from boost.perception.policy_learning.common import (
    GRAPH_ROOT, OUTPUT_ROOT, PolicyLearningError, read_json, sha256_file,
    sha256_json, write_json_once,
)
from boost.perception.policy_learning.dataset import ROWS_PATH
from boost.perception.policy_learning.graph_train import GRAPH_TRAIN_DIR
from boost.perception.policy_learning.tcn_variant_report import _progress_rows


DUAL_ROOT = OUTPUT_ROOT / "dual"
ALIGN_ROOT = OUTPUT_ROOT / "tcn_align"
ALIGN_GRAPH = ALIGN_ROOT / "graph_train_z"
ALIGN_ROWS = ALIGN_ROOT / "features_rows.npy"
ALPHAS = (1.5, 2.0, 3.0)
MAX_WORKERS = 4
QUERY_BLOCK = 128
GRIP_EPSILON = 0.24
COMPONENTS = ("gripper", "aligned", "physical")
_BRIDGE_CONTEXT: tuple | None = None


def alpha_name(alpha: float) -> str:
    return f"a{alpha:g}"


def alpha_tag(alpha: float) -> str:
    return f"a{alpha:g}".replace(".", "_")


def _graph_dir(alpha: float) -> Path:
    return DUAL_ROOT / alpha_name(alpha) / "graph"


def _diag_dir(alpha: float) -> Path:
    return DUAL_ROOT / alpha_name(alpha) / "diag"


def _base_input_paths() -> list[Path]:
    paths = [
        OUTPUT_ROOT / "split.json", ROWS_PATH, OUTPUT_ROOT / "norm.npz",
        OUTPUT_ROOT / "labels" / "summary.json",
        GRAPH_TRAIN_DIR / "nodes.npz", GRAPH_TRAIN_DIR / "features.npy",
        GRAPH_TRAIN_DIR / "D_raw.npy", GRAPH_TRAIN_DIR / "D.npy",
        GRAPH_TRAIN_DIR / "tau_kappa.json",
        ALIGN_ROWS, ALIGN_GRAPH / "nodes.npz", ALIGN_GRAPH / "features.npy",
        ALIGN_GRAPH / "D_raw.npy", ALIGN_GRAPH / "D.npy",
        ALIGN_GRAPH / "tau_kappa.json",
    ]
    with np.load(ROWS_PATH, allow_pickle=False) as rows:
        names = rows["trial_names"].astype(str).tolist()
    paths.extend(GRAPH_ROOT / "hand_pose" / f"{name}.npz" for name in names)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"dual graph inputs are missing: {missing}")
    return paths


def _load_inputs() -> dict:
    paths = _base_input_paths()
    rows_path = ROWS_PATH
    with np.load(rows_path, allow_pickle=False) as saved:
        rows = {name: saved[name].copy() for name in (
            "states", "image_features", "actions", "hand_p", "hand_r6",
            "row_trial", "row_ids", "phase", "zhat_raw", "mprev",
            "trial_names", "trial_sizes", "train_mask", "node_z_raw",
            "node_z_valid", "node_gripper_q",
        )}
    with np.load(GRAPH_TRAIN_DIR / "nodes.npz", allow_pickle=False) as saved:
        physical_nodes = {name: saved[name].copy() for name in saved.files}
    with np.load(ALIGN_GRAPH / "nodes.npz", allow_pickle=False) as saved:
        nodes = {name: saved[name].copy() for name in saved.files}
    with np.load(OUTPUT_ROOT / "norm.npz", allow_pickle=False) as saved:
        norm = {name: saved[name].copy() for name in saved.files}

    physical_features = np.load(GRAPH_TRAIN_DIR / "features.npy", allow_pickle=False).astype(np.float32, copy=False)
    physical_raw = np.load(GRAPH_TRAIN_DIR / "D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
    physical_tolerance = np.load(GRAPH_TRAIN_DIR / "D.npy", allow_pickle=False).astype(np.float32, copy=False)
    align_features = np.load(ALIGN_GRAPH / "features.npy", allow_pickle=False).astype(np.float32, copy=False)
    align_raw = np.load(ALIGN_GRAPH / "D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
    align_tolerance = np.load(ALIGN_GRAPH / "D.npy", allow_pickle=False).astype(np.float32, copy=False)
    row_align_features = np.load(ALIGN_ROWS, mmap_mode="r", allow_pickle=False)
    split = read_json(OUTPUT_ROOT / "split.json")
    labels = read_json(OUTPUT_ROOT / "labels" / "summary.json")
    align_tau_kappa = read_json(ALIGN_GRAPH / "tau_kappa.json")["tau_kappa"]

    node_count = len(nodes["row"])
    if not np.array_equal(nodes["trial"], physical_nodes["trial"]):
        raise PolicyLearningError("tcn_align and physical graph node trial order differs")
    for key in ("row", "node_order", "phase"):
        if not np.array_equal(nodes[key], physical_nodes[key]):
            raise PolicyLearningError(f"tcn_align and physical graph node {key} order differs")
    if not np.array_equal(nodes["trial_names"].astype(str), physical_nodes["trial_names"].astype(str)):
        raise PolicyLearningError("tcn_align and physical graph trial names differ")
    if not np.array_equal(nodes["right_gripper_q"], physical_nodes["right_gripper_q"]):
        raise PolicyLearningError("tcn_align and physical graph measured gripper q differs")
    expected_node_shapes = {
        "physical_features": (node_count, 192), "physical_raw": (node_count,),
        "physical_tolerance": (node_count,), "align_features": (node_count, 128),
        "align_raw": (node_count,), "align_tolerance": (node_count,),
        "row_align_features": (len(rows["row_ids"]), 128),
        "image_features": (len(rows["row_ids"]), 192),
    }
    actual = {
        "physical_features": physical_features.shape, "physical_raw": physical_raw.shape,
        "physical_tolerance": physical_tolerance.shape, "align_features": align_features.shape,
        "align_raw": align_raw.shape, "align_tolerance": align_tolerance.shape,
        "row_align_features": row_align_features.shape,
        "image_features": rows["image_features"].shape,
    }
    for key, expected in expected_node_shapes.items():
        if actual[key] != expected:
            raise PolicyLearningError(f"dual {key} shape {actual[key]} differs from {expected}")
    for name, values in (("physical features", physical_features), ("physical D_raw", physical_raw),
                         ("physical D", physical_tolerance), ("aligned features", align_features),
                         ("aligned D_raw", align_raw), ("aligned D", align_tolerance)):
        if not np.all(np.isfinite(values)):
            raise PolicyLearningError(f"dual {name} contains non-finite values")

    names = rows["trial_names"].astype(str).tolist()
    train_names = nodes["trial_names"].astype(str).tolist()
    if set(train_names) != set(split["train_trials"]) or len(train_names) != len(split["train_trials"]):
        raise PolicyLearningError("dual train node names differ from split.json")
    global_name = {name: index for index, name in enumerate(names)}
    train_local = {name: index for index, name in enumerate(train_names)}
    row_trial_global = rows["row_trial"].astype(np.int32, copy=False)
    row_ids = rows["row_ids"].astype(np.int64, copy=False)
    row_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(zip(row_trial_global, row_ids))}
    query_names = np.asarray([names[int(tid)] for tid in row_trial_global])
    query_trial = np.asarray([train_local.get(name, -1) for name in query_names], dtype=np.int32)
    train_mask = np.asarray([name in train_local for name in query_names], dtype=bool)
    if not np.array_equal(train_mask, rows["train_mask"].astype(bool)):
        raise PolicyLearningError("dual query train mask differs from split.json")
    node_rows = np.empty(node_count, dtype=np.int64)
    for index, (local_trial, row) in enumerate(zip(nodes["trial"], nodes["row"])):
        trial_name = str(train_names[int(local_trial)])
        global_tid = global_name[trial_name]
        row_index = row_lookup.get((global_tid, int(row)))
        if row_index is None:
            raise PolicyLearningError(f"dual graph node lacks a linked policy row: {trial_name}/{row}")
        node_rows[index] = row_index
    physical_delta = float(np.max(np.abs(rows["image_features"][node_rows] - physical_features)))
    align_delta = float(np.max(np.abs(row_align_features[node_rows] - align_features)))
    if physical_delta > 1e-5:
        raise PolicyLearningError(f"physical node features differ from data rows by {physical_delta}")
    if align_delta > 1e-6:
        raise PolicyLearningError(f"aligned node features differ from row features by {align_delta}")

    state_mean = norm["state_mean"].astype(np.float64)
    state_std = norm["state_std"].astype(np.float64)
    if state_mean.shape != (220,) or state_std.shape != (220,) or state_std[209] <= 0:
        raise PolicyLearningError("dual measured state normalization is invalid")
    query_grip = rows["states"][:, 209].astype(np.float64) * state_std[209] + state_mean[209]
    node_grip = nodes["right_gripper_q"].astype(np.float64, copy=False)
    grip_delta = float(np.max(np.abs(query_grip[node_rows] - node_grip)))
    if grip_delta > 1e-5:
        raise PolicyLearningError(f"reconstructed measured dex1_right_q differs at graph nodes by {grip_delta}")

    row_u, name_lookup, _ = _progress_rows(rows)
    node_u = np.asarray([row_u[int(row)] for row in node_rows], dtype=np.float64)
    if not np.all(np.isfinite(node_u)) or np.any(node_u < -1e-9) or np.any(node_u > 3.0 + 1e-9):
        raise PolicyLearningError("dual P4 progress coordinate is non-finite or outside [0,3]")
    global_node_ids = nodes["source_global_node_id"].astype(np.int64, copy=False)
    node_z_raw = rows["node_z_raw"][global_node_ids].astype(np.float64)
    node_z_valid = rows["node_z_valid"][global_node_ids].astype(bool)
    z_mean = norm["z_mean"].astype(np.float64)
    z_std = norm["z_std"].astype(np.float64)
    if z_mean.shape != (7,) or z_std.shape != (7,) or np.any(z_std <= 0.0):
        raise PolicyLearningError("dual normalized node target configuration is invalid")
    if not np.all(np.isfinite(node_z_raw[node_z_valid])):
        raise PolicyLearningError("dual valid node target contains non-finite values")

    train_rows = np.flatnonzero(train_mask)
    local_row_trial = query_trial[train_rows]
    local_row_ids = row_ids[train_rows]
    trial_sizes = np.asarray([
        rows["trial_sizes"][global_name[name]] for name in train_names
    ], dtype=np.int64)
    input_paths = [*paths]
    input_hashes = {str(path): sha256_file(path) for path in input_paths}
    return {
        "rows": rows, "nodes": nodes, "split": split, "labels": labels,
        "physical_features": physical_features, "physical_raw": physical_raw,
        "physical_tolerance": physical_tolerance, "align_features": align_features,
        "align_raw": align_raw, "align_tolerance": align_tolerance,
        "row_align_features": row_align_features, "node_rows": node_rows,
        "node_z_raw": node_z_raw, "node_z_valid": node_z_valid,
        "node_z_bar": (node_z_raw - z_mean) / z_std, "z_mean": z_mean, "z_std": z_std,
        "node_grip": node_grip, "query_grip": query_grip,
        "query_trial": query_trial, "train_mask": train_mask, "row_u": row_u,
        "node_u": node_u, "train_names": train_names, "global_name": global_name,
        "row_lookup": row_lookup, "train_rows": train_rows,
        "local_row_trial": local_row_trial, "local_row_ids": local_row_ids,
        "trial_sizes": trial_sizes, "align_kappa": float(align_tau_kappa["kappa_median_5_over_f_delta_5"]),
        "kappa_z": float(labels["kappa_z"]), "input_hashes": input_hashes,
        "input_sha256": sha256_json(input_hashes),
        "node_feature_max_abs_diff_physical": physical_delta,
        "node_feature_max_abs_diff_aligned": align_delta,
        "measured_grip_max_abs_diff_at_nodes": grip_delta,
    }


def _bridge_worker_init(align_features: np.ndarray, align_tolerance: np.ndarray,
                        physical_features: np.ndarray, physical_tolerance: np.ndarray,
                        grip: np.ndarray, trial: np.ndarray, order: np.ndarray,
                        alpha: float) -> None:
    global _BRIDGE_CONTEXT
    configure_worker_threads()
    _BRIDGE_CONTEXT = (align_features, align_tolerance, physical_features,
                       physical_tolerance, grip, trial, order, alpha)


def _bridge_block(bounds: tuple[int, int]) -> dict:
    if _BRIDGE_CONTEXT is None:
        raise RuntimeError("dual bridge worker has no initialized context")
    (align_features, align_tolerance, physical_features, physical_tolerance,
     grip, trial, order, alpha) = _BRIDGE_CONTEXT
    lo, hi = bounds
    count = len(trial)
    pairs_out, rho_out = [], []
    first_rejections = np.zeros(3, dtype=np.int64)
    limiting = np.zeros(3, dtype=np.int64)
    pair_count = 0
    for jl in range(lo, count, BLOCK):
        jh = min(count, jl + BLOCK)
        align_distance = cdist(align_features[lo:hi], align_features[jl:jh], metric="euclidean").astype(np.float32)
        physical_distance = cdist(physical_features[lo:hi], physical_features[jl:jh], metric="euclidean").astype(np.float32)
        grip_distance = np.abs(grip[lo:hi, None] - grip[None, jl:jh]).astype(np.float32)
        valid = np.arange(lo, hi, dtype=np.int64)[:, None] < np.arange(jl, jh, dtype=np.int64)[None, :]
        same = trial[lo:hi, None] == trial[None, jl:jh]
        consecutive = same & (np.abs(order[lo:hi, None] - order[None, jl:jh]) == 1)
        eligible = valid & ~consecutive
        pair_count += int(np.count_nonzero(eligible))

        grip_ok = grip_distance < GRIP_EPSILON
        first_rejections[0] += np.count_nonzero(eligible & ~grip_ok)
        after_grip = eligible & grip_ok
        align_base = np.minimum(align_tolerance[lo:hi, None], align_tolerance[None, jl:jh])
        align_ok = align_distance < align_base
        first_rejections[1] += np.count_nonzero(after_grip & ~align_ok)
        after_align = after_grip & align_ok
        physical_base = alpha * np.minimum(
            physical_tolerance[lo:hi, None], physical_tolerance[None, jl:jh],
        )
        physical_ok = physical_distance < physical_base
        first_rejections[2] += np.count_nonzero(after_align & ~physical_ok)
        accepted = after_align & physical_ok
        ii, jj = np.nonzero(accepted)
        if len(ii):
            left, right = lo + ii, jl + jj
            pairs_out.append(np.column_stack((left, right)).astype(np.int64, copy=False))
            align_rho = align_distance[ii, jj] / align_base[ii, jj]
            physical_rho = physical_distance[ii, jj] / physical_base[ii, jj]
            grip_rho = grip_distance[ii, jj] / GRIP_EPSILON
            ratios = np.column_stack((grip_rho, align_rho, physical_rho))
            rho_out.append(np.max(ratios, axis=1).astype(np.float32, copy=False))
            limiting += np.bincount(np.argmax(ratios, axis=1), minlength=3)
    return {
        "pairs": np.concatenate(pairs_out) if pairs_out else np.zeros((0, 2), dtype=np.int64),
        "rho": np.concatenate(rho_out) if rho_out else np.zeros(0, dtype=np.float32),
        "first_rejections": first_rejections, "limiting": limiting,
        "eligible_pair_count": pair_count,
    }


def _dual_bridges(arrays: dict, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    nodes = arrays["nodes"]
    count = len(nodes["trial"])
    bounds = [(lo, min(count, lo + BLOCK)) for lo in range(0, count, BLOCK)]
    workers = min(MAX_WORKERS, len(bounds))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork"),
        initializer=_bridge_worker_init,
        initargs=(arrays["align_features"], arrays["align_tolerance"],
                  arrays["physical_features"], arrays["physical_tolerance"],
                  arrays["node_grip"], nodes["trial"], nodes["node_order"], alpha),
    ) as pool:
        block_results = list(pool.map(_bridge_block, bounds, chunksize=1))
    pair_parts = [value["pairs"] for value in block_results if len(value["pairs"])]
    rho_parts = [value["rho"] for value in block_results if len(value["rho"])]
    pairs = np.concatenate(pair_parts) if pair_parts else np.zeros((0, 2), dtype=np.int64)
    rho = np.concatenate(rho_parts) if rho_parts else np.zeros(0, dtype=np.float32)
    if len(pairs):
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        pairs, rho = pairs[order], rho[order]
    first_rejections = np.sum([value["first_rejections"] for value in block_results], axis=0)
    limiting = np.sum([value["limiting"] for value in block_results], axis=0)
    eligible_pair_count = sum(value["eligible_pair_count"] for value in block_results)
    return pairs, rho, first_rejections, limiting, workers, int(eligible_pair_count)


def _brute_check(arrays: dict, pairs: np.ndarray, alpha: float) -> dict:
    nodes = arrays["nodes"]
    trial = nodes["trial"]
    order = nodes["node_order"]
    sample = np.sort(np.random.default_rng(0).choice(len(trial), size=min(500, len(trial)), replace=False))
    exact: set[tuple[int, int]] = set()
    align = arrays["align_features"]
    physical = arrays["physical_features"]
    align_tol = arrays["align_tolerance"]
    physical_tol = arrays["physical_tolerance"]
    grip = arrays["node_grip"]
    for offset, i_value in enumerate(sample):
        i = int(i_value)
        for j_value in sample[offset + 1:]:
            j = int(j_value)
            if trial[i] == trial[j] and abs(int(order[i] - order[j])) == 1:
                continue
            if not abs(float(grip[i] - grip[j])) < GRIP_EPSILON:
                continue
            if not float(np.linalg.norm(align[i] - align[j])) < min(float(align_tol[i]), float(align_tol[j])):
                continue
            if not float(np.linalg.norm(physical[i] - physical[j])) < alpha * min(float(physical_tol[i]), float(physical_tol[j])):
                continue
            exact.add((i, j))
    selected = set(int(value) for value in sample)
    blocked = {tuple(map(int, pair)) for pair in pairs
               if int(pair[0]) in selected and int(pair[1]) in selected}
    return {
        "sample_nodes": int(len(sample)), "sample_pairs": int(len(sample) * (len(sample) - 1) // 2),
        "brute_force_bridge_count": len(exact), "block_bridge_count": len(blocked),
        "exact_match": exact == blocked,
    }


def _inequality_check(arrays: dict, pairs: np.ndarray, alpha: float) -> bool:
    if not len(pairs):
        return True
    for lo in range(0, len(pairs), 100_000):
        values = pairs[lo:lo + 100_000]
        a, b = values[:, 0], values[:, 1]
        align_distance = np.linalg.norm(arrays["align_features"][a] - arrays["align_features"][b], axis=1)
        physical_distance = np.linalg.norm(arrays["physical_features"][a] - arrays["physical_features"][b], axis=1)
        grip_distance = np.abs(arrays["node_grip"][a] - arrays["node_grip"][b])
        if not np.all(grip_distance < GRIP_EPSILON):
            return False
        if not np.all(align_distance < np.minimum(arrays["align_tolerance"][a], arrays["align_tolerance"][b])):
            return False
        if not np.all(physical_distance < alpha * np.minimum(arrays["physical_tolerance"][a], arrays["physical_tolerance"][b])):
            return False
    return True


def _save_npy(path: Path, values: np.ndarray) -> None:
    with path.open("xb") as stream:
        np.save(stream, values, allow_pickle=False)


def _save_npz(path: Path, **arrays) -> None:
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def _validate_completed(output: Path, input_sha: str, config_sha: str) -> dict | None:
    done_path = output / "done.json"
    if not done_path.is_file():
        if output.exists():
            raise PolicyLearningError(f"dual output exists without done marker; refusing overwrite: {output}")
        return None
    done = read_json(done_path)
    if done.get("input_sha256") != input_sha or done.get("config_sha256") != config_sha:
        raise PolicyLearningError(f"dual output hashes differ; refusing overwrite: {output}")
    for name, digest in done.get("outputs", {}).items():
        path = output / name
        if not path.is_file() or sha256_file(path) != digest:
            raise PolicyLearningError(f"dual output hash mismatch: {path}")
    return done


def _graph_config(alpha: float) -> dict:
    return {
        "node_source": "existing graph_train and tcn_align/graph_train_z; node count from graph_train/nodes.npz",
        "aligned_condition": "d_a < min(D_a_i,D_a_j)",
        "physical_condition": "d_P < alpha*min(D_P_i,D_P_j)",
        "gripper_condition": "abs(dex1_right_q_i-dex1_right_q_j) < 0.24 rad",
        "alpha_physical": alpha, "first_rejection_order": list(COMPONENTS),
        "exclude_same_trial_consecutive": True, "direction": "bidirectional",
        "bridge_weight": 5.0, "block_size": BLOCK, "workers_max": MAX_WORKERS,
        "costs": "existing image graph _graph_costs and _cost_rows",
    }


def _node_timing(nodes: dict) -> tuple[np.ndarray, np.ndarray]:
    starts, ends = [], []
    for name in nodes["trial_names"].astype(str):
        path = GRAPH_ROOT / "hand_pose" / f"{name}.npz"
        with np.load(path, allow_pickle=False) as saved:
            times = saved["recorded_monotonic_ns"]
        starts.append(int(times[0]))
        ends.append(int(times[-1]))
    return np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)


def _quality_phase_2d(phase: np.ndarray) -> np.ndarray:
    values = np.asarray(phase, dtype=np.uint8)
    result = np.zeros((len(values), 2), dtype=np.uint8)
    result[values == 1, 0] = 1
    result[values == 2, 1] = 1
    return result


def _graph_result(arrays: dict, alpha: float, pairs: np.ndarray, rho: np.ndarray,
                  first_rejections: np.ndarray, limiting: np.ndarray, workers: int,
                  eligible_pair_count: int, brute: dict, inequalities: bool,
                  graph, node_cost: np.ndarray, cost_rows: np.ndarray,
                  candidate_trial: np.ndarray, candidate_row: np.ndarray,
                  cost_stats: dict, elapsed: float) -> dict:
    nodes = arrays["nodes"]
    trial = nodes["trial"].astype(np.int32, copy=False)
    phase = nodes["phase"].astype(np.uint8, copy=False)
    cross = pairs[trial[pairs[:, 0]] != trial[pairs[:, 1]]] if len(pairs) else pairs
    phase_cross = int(np.count_nonzero(phase[cross[:, 0]] != phase[cross[:, 1]])) if len(cross) else 0
    before_after = int(np.count_nonzero(
        ((phase[cross[:, 0]] == 0) & (phase[cross[:, 1]] == 2))
        | ((phase[cross[:, 0]] == 2) & (phase[cross[:, 1]] == 0)))) if len(cross) else 0
    stats = _bridge_stats(pairs, rho, trial, brute, workers, alpha)
    start_ns, end_ns = _node_timing(nodes)
    quality_nodes = dict(nodes)
    quality_nodes["phase"] = _quality_phase_2d(phase)
    independent = _independent_measurements(
        quality_nodes, pairs, start_ns, end_ns, random_count=10_000,
    )
    du = np.abs(arrays["node_u"][cross[:, 0]] - arrays["node_u"][cross[:, 1]]) if len(cross) else np.zeros(0)
    hard = {
        "block_matches_double_loop_500": bool(brute["exact_match"]),
        "all_bridges_satisfy_all_three_conditions": bool(inequalities),
        "all_row_costs_finite": bool(cost_stats.get("all_costs_finite", False)),
        "all_row_costs_le_own": bool(cost_stats.get("all_costs_le_own", False)),
    }
    return {
        "stage": "dual_graph", "alpha": alpha,
        "status": "pass" if all(hard.values()) else "failed",
        "node_count": int(len(trial)), "train_trial_count": int(len(nodes["trial_names"])),
        "row_count": int(cost_stats.get("valid_row_count", len(cost_rows))),
        "bridge_stats": {
            **stats, "phase_cross_trial_bridge_count": phase_cross,
            "before_to_after_cross_trial_bridge_count": before_after,
            "rho_max_p50_p90_max": [float(value) for value in np.percentile(rho, [50, 90, 100])] if len(rho) else [None, None, None],
            "component_names": list(COMPONENTS),
            "first_rejection_component_counts": [int(value) for value in first_rejections],
            "rho_limiting_component_counts": [int(value) for value in limiting],
            "eligible_nonconsecutive_pair_count": eligible_pair_count,
        },
        "row_cost": cost_stats,
        "independent_validation": independent,
        "cross_trial_abs_delta_u_p50_p90": [float(value) for value in np.percentile(du, [50, 90])] if len(du) else [None, None],
        "hard_checks": hard, "workers": workers,
        "node_cost_count": int(len(node_cost)),
        "cost_rows_count": int(len(cost_rows)),
        "candidate_rows_count": int(len(candidate_row)),
        "feature_checks": {
            "physical_node_row_max_abs_diff": arrays["node_feature_max_abs_diff_physical"],
            "aligned_node_row_max_abs_diff": arrays["node_feature_max_abs_diff_aligned"],
            "measured_dex1_q_node_max_abs_diff_rad": arrays["measured_grip_max_abs_diff_at_nodes"],
        },
        "seconds": float(elapsed),
    }


def run_dual_graph(alpha: float) -> dict:
    if alpha not in ALPHAS:
        raise PolicyLearningError(f"unsupported dual alpha: {alpha}")
    started = time.perf_counter()
    arrays = _load_inputs()
    config = _graph_config(alpha)
    config_sha = sha256_json(config)
    input_sha = arrays["input_sha256"]
    output = _graph_dir(alpha)
    done = _validate_completed(output, input_sha, config_sha)
    if done is not None:
        return {"stage": "dual_graph", "skipped": True, **done["result"]}
    temp = output.with_name("graph.tmp")
    if temp.exists():
        shutil.rmtree(temp)
    temp.parent.mkdir(parents=True, exist_ok=True)

    pairs, rho, first_rejections, limiting, workers, eligible_count = _dual_bridges(arrays, alpha)
    brute = _brute_check(arrays, pairs, alpha)
    inequalities = _inequality_check(arrays, pairs, alpha)
    nodes = arrays["nodes"]
    graph, node_cost, _ = _graph_costs({
        "node_row": nodes["row"].astype(np.int64, copy=False),
        "node_trial": nodes["trial"].astype(np.int32, copy=False),
    }, pairs)
    cost_stats: dict
    cost_rows = np.zeros(0, dtype=np.dtype([("trial_id", "<i4"), ("row", "<i8"), ("cost", "<f8")]))
    candidate_trial = np.zeros(0, dtype=np.int32)
    candidate_row = np.zeros(0, dtype=np.int64)
    try:
        cost_rows, candidate_trial, candidate_row, cost_stats = _cost_rows({
            "row_trial": arrays["local_row_trial"], "row_ids": arrays["local_row_ids"],
            "node_trial": nodes["trial"].astype(np.int32, copy=False),
            "node_row": nodes["row"].astype(np.int64, copy=False),
            "trial_names": nodes["trial_names"].astype(str),
            "trial_sizes": arrays["trial_sizes"],
        }, node_cost)
    except ImageGraphError as exc:
        cost_stats = {
            "valid_row_count": int(len(arrays["train_rows"])),
            "all_costs_finite": False, "all_costs_le_own": False,
            "C_lt_C_own_fraction": None, "shortening_p50_p90": [None, None],
            "C_start_over_trial_length_median": None, "error": str(exc),
        }
    elapsed = time.perf_counter() - started
    result = _graph_result(
        arrays, alpha, pairs, rho, first_rejections, limiting, workers,
        eligible_count, brute, inequalities, graph, node_cost, cost_rows,
        candidate_trial, candidate_row, cost_stats, elapsed,
    )
    temp.mkdir(parents=True, exist_ok=False)
    with (temp / "edges_csr.npz").open("xb") as stream:
        save_npz(stream, graph)
    _save_npy(temp / "bridge_pairs.npy", pairs)
    _save_npy(temp / "bridge_rho.npy", rho)
    _save_npy(temp / "node_cost.npy", node_cost)
    _save_npy(temp / "cost_rows.npy", cost_rows)
    _save_npz(temp / "candidates.npz", trial=candidate_trial, row=candidate_row)
    write_json_once(temp / "summary.json", result)
    output_hashes = {path.name: sha256_file(path) for path in sorted(temp.iterdir()) if path.is_file()}
    write_json_once(temp / "done.json", {
        "stage": "dual_graph", "alpha": alpha, "input_sha256": input_sha,
        "config_sha256": config_sha, "inputs": arrays["input_hashes"],
        "outputs": output_hashes, "result": result,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise PolicyLearningError(f"refusing to overwrite dual graph: {output}")
    os.replace(temp, output)
    return result


def _row_tolerances(neighbor_ids: np.ndarray, raw: np.ndarray,
                    self_node: np.ndarray) -> np.ndarray:
    values = np.empty(len(neighbor_ids), dtype=np.float64)
    for row, ids in enumerate(neighbor_ids):
        selected = ids
        own = int(self_node[row])
        if own >= 0:
            selected = selected[selected != own]
        selected = selected[:TOLERANCE_NEIGHBORS]
        if len(selected) != TOLERANCE_NEIGHBORS:
            raise PolicyLearningError(f"dual query tolerance has fewer than 16 neighbors at row {row}")
        values[row] = float(np.mean(raw[selected], dtype=np.float64))
    return values


def _physical_candidate_distances(rows: np.ndarray, nodes: np.ndarray,
                                  candidate_ids: np.ndarray) -> np.ndarray:
    output = np.empty(candidate_ids.shape, dtype=np.float32)
    for lo in range(0, len(rows), QUERY_BLOCK):
        hi = min(len(rows), lo + QUERY_BLOCK)
        selected = nodes[candidate_ids[lo:hi]]
        delta = selected - rows[lo:hi, None, :]
        np.sqrt(np.sum(delta * delta, axis=2, dtype=np.float32), out=output[lo:hi])
    return output


def _diag_input_paths(alpha: float) -> list[Path]:
    graph = _graph_dir(alpha)
    paths = [
        ROWS_PATH, OUTPUT_ROOT / "split.json", OUTPUT_ROOT / "norm.npz",
        OUTPUT_ROOT / "labels" / "summary.json", ALIGN_ROWS,
        graph / "done.json", graph / "summary.json", graph / "node_cost.npy",
        graph / "edges_csr.npz", GRAPH_TRAIN_DIR / "features.npy",
        GRAPH_TRAIN_DIR / "D_raw.npy", GRAPH_TRAIN_DIR / "D.npy",
        ALIGN_GRAPH / "features.npy", ALIGN_GRAPH / "D_raw.npy", ALIGN_GRAPH / "D.npy",
    ]
    with np.load(ROWS_PATH, allow_pickle=False) as rows:
        names = rows["trial_names"].astype(str).tolist()
    paths.extend(GRAPH_ROOT / "hand_pose" / f"{name}.npz" for name in names)
    return paths


def _diag_config(alpha: float) -> dict:
    return {
        "alpha_physical": alpha, "query_neighbors_aligned": QUERY_NEIGHBORS,
        "query_tolerances": "mean D_raw of each space's nearest 16 nodes; exact self removed",
        "conditions": [
            "d_a < min(D_a(q),D_a(j))",
            "d_P < alpha*min(D_P(q),D_P(j))",
            "abs(q_grip-q_j) < 0.24 rad",
            "j+ exists and C(j+) is finite",
        ],
        "candidate_fallback": False, "energy": "5+C(j+)+kappa_align*d_a+m*kappa_z*norm(Zbar_j-zhatbar_t)",
        "weight": "softmax(-energy)", "workers_max": MAX_WORKERS,
        "phase_ids": {str(key): value for key, value in PHASE_NAMES.items()},
    }


def run_dual_diag(alpha: float) -> dict:
    if alpha not in ALPHAS:
        raise PolicyLearningError(f"unsupported dual alpha: {alpha}")
    started = time.perf_counter()
    paths = _diag_input_paths(alpha)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"dual candidate inputs are missing: {missing}")
    input_hashes = {str(path): sha256_file(path) for path in paths}
    input_sha = sha256_json(input_hashes)
    config = _diag_config(alpha)
    config_sha = sha256_json(config)
    output = _diag_dir(alpha)
    done = _validate_completed(output, input_sha, config_sha)
    if done is not None:
        return {"stage": "dual_diag", "skipped": True, **done["result"]}
    graph_summary = read_json(_graph_dir(alpha) / "summary.json")
    temp = output.with_name("diag.tmp")
    if temp.exists():
        shutil.rmtree(temp)
    temp.parent.mkdir(parents=True, exist_ok=True)
    if graph_summary["status"] != "pass":
        result = {
            "stage": "dual_diag", "alpha": alpha, "status": "skipped_graph_failed",
            "graph_status": graph_summary["status"], "seconds": float(time.perf_counter() - started),
        }
        temp.mkdir(parents=True, exist_ok=False)
        write_json_once(temp / "summary.json", result)
        hashes = {"summary.json": sha256_file(temp / "summary.json")}
        write_json_once(temp / "done.json", {
            "stage": "dual_diag", "alpha": alpha, "input_sha256": input_sha,
            "config_sha256": config_sha, "inputs": input_hashes,
            "outputs": hashes, "result": result,
        })
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise PolicyLearningError(f"refusing to overwrite dual diagnostic: {output}")
        os.replace(temp, output)
        return result

    arrays = _load_inputs()
    rows = arrays["rows"]
    nodes = arrays["nodes"]
    n_rows = len(rows["row_ids"])
    graph_features_a = arrays["align_features"]
    graph_features_p = arrays["physical_features"]
    row_features_a = np.asarray(arrays["row_align_features"], dtype=np.float32)
    row_features_p = rows["image_features"].astype(np.float32, copy=False)
    graph_trial = nodes["trial"].astype(np.int32, copy=False)
    neighbor_a, distance_a, _, _, workers_a = _nearest_indices(
        row_features_a, arrays["query_trial"], graph_features_a, graph_trial,
    )
    neighbor_p, _, _, _, workers_p = _nearest_indices(
        row_features_p, arrays["query_trial"], graph_features_p, graph_trial,
    )
    candidate_ids = neighbor_a[:, :QUERY_NEIGHBORS].astype(np.int64, copy=False)
    candidate_da = distance_a[:, :QUERY_NEIGHBORS].astype(np.float64)
    candidate_dp = _physical_candidate_distances(row_features_p, graph_features_p, candidate_ids).astype(np.float64)

    self_node_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(
        zip(graph_trial, nodes["row"]))}
    self_node = np.asarray([
        self_node_lookup.get((int(tid), int(row)), -1)
        for tid, row in zip(arrays["query_trial"], rows["row_ids"])
    ], dtype=np.int64)
    query_da = _row_tolerances(neighbor_a, arrays["align_raw"], self_node)
    query_dp = _row_tolerances(neighbor_p, arrays["physical_raw"], self_node)

    graph_dir = _graph_dir(alpha)
    node_cost = np.load(graph_dir / "node_cost.npy", allow_pickle=False).astype(np.float64, copy=False)
    successor_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(
        zip(graph_trial, nodes["row"]))}
    successor = np.asarray([
        successor_lookup.get((int(tid), int(row) + 5), -1)
        for tid, row in zip(graph_trial, nodes["row"])
    ], dtype=np.int64)
    successor_cost = np.full(len(successor), np.inf, dtype=np.float64)
    has_successor = successor >= 0
    successor_cost[has_successor] = node_cost[successor[has_successor]]
    candidate_cost_node = np.full(len(successor), np.inf, dtype=np.float64)
    candidate_cost_node[has_successor] = 5.0 + successor_cost[has_successor]
    valid_node = has_successor & arrays["node_z_valid"] & np.isfinite(successor_cost)

    d_a_node = arrays["align_tolerance"][candidate_ids].astype(np.float64)
    d_p_node = arrays["physical_tolerance"][candidate_ids].astype(np.float64)
    grip_diff = np.abs(arrays["query_grip"][:, None] - arrays["node_grip"][candidate_ids])
    mask = (
        valid_node[candidate_ids]
        & (candidate_da < np.minimum(query_da[:, None], d_a_node))
        & (candidate_dp < alpha * np.minimum(query_dp[:, None], d_p_node))
        & (grip_diff < GRIP_EPSILON)
    )
    candidate_count = mask.sum(axis=1).astype(np.int16)
    full64 = candidate_count == QUERY_NEIGHBORS

    zhat_bar = np.where(
        rows["mprev"].astype(bool)[:, None],
        (rows["zhat_raw"].astype(np.float64) - arrays["z_mean"]) / arrays["z_std"],
        0.0,
    )
    node_z_bar = arrays["node_z_bar"]
    candidate_z_bar = node_z_bar[candidate_ids]
    candidate_cost = candidate_cost_node[candidate_ids]
    kappa = arrays["align_kappa"]
    kappa_z = arrays["kappa_z"]
    energy = candidate_cost + kappa * candidate_da
    energy += rows["mprev"].astype(np.float64)[:, None] * kappa_z * np.linalg.norm(
        candidate_z_bar - zhat_bar[:, None, :], axis=2,
    )
    energy[~mask] = np.inf
    minimum = np.min(energy, axis=1)
    shifted = np.full_like(energy, np.inf)
    np.subtract(energy, minimum[:, None], out=shifted, where=mask)
    weights = np.exp(-shifted)
    weight_sum = np.sum(weights, axis=1, keepdims=True)
    np.divide(weights, weight_sum, out=weights, where=weight_sum > 0.0)
    weights[~np.isfinite(weights)] = 0.0

    candidate_trial = graph_trial[candidate_ids]
    candidate_phase = nodes["phase"].astype(np.uint8, copy=False)[candidate_ids]
    candidate_position = nodes["right_hand_p"].astype(np.float64, copy=False)[candidate_ids]
    candidate_grip = arrays["node_grip"][candidate_ids]
    rows_by_trial = {(int(tid), int(row)): index for index, (tid, row) in enumerate(
        zip(rows["row_trial"], rows["row_ids"]))}
    future_index = np.asarray([
        rows_by_trial.get((int(tid), int(row) + 5), -1)
        for tid, row in zip(rows["row_trial"], rows["row_ids"])
    ], dtype=np.int64)
    candidate_costs = candidate_cost
    rule_summary = _summarize_rule(
        "R2", mask, weights, candidate_count, candidate_ids, candidate_costs,
        candidate_z_bar, candidate_trial, candidate_phase, candidate_position,
        candidate_grip, arrays["query_trial"], rows["phase"].astype(np.uint8, copy=False),
        rows["hand_p"].astype(np.float64, copy=False),
        rows["hand_r6"].astype(np.float64, copy=False),
        rows["actions"].astype(np.float64, copy=False), future_index,
        arrays["train_mask"], full64, arrays["z_mean"], arrays["z_std"],
    )
    summary = {
        "stage": "dual_diag", "alpha": alpha, "status": "pass",
        "row_count": int(n_rows), "node_count": int(len(graph_trial)),
        "train_row_count": int(np.count_nonzero(arrays["train_mask"])),
        "held_out_row_count": int(np.count_nonzero(~arrays["train_mask"])),
        "candidate_count_full64_by_split_phase": {
            split: {
                phase_name: int(rule_summary[split][phase_name]["R2_full_64_candidate_rows"])
                for phase_name in PHASE_NAMES.values()
            }
            for split in ("train", "held-out")
        },
        "query_tolerance": "D_a and D_P each average their feature-space's nearest 16 D_raw nodes; exact self removed",
        "energy": {
            "kappa_align": kappa, "kappa_z": kappa_z,
            "definition": "5+C(j+)+kappa_align*d_a+m*kappa_z*norm(Zbar_j-zhatbar_t)",
        },
        "workers": max(workers_a, workers_p), "seconds": float(time.perf_counter() - started),
        "rules": {"AND": {"train": rule_summary["train"], "held-out": rule_summary["held-out"]}},
    }
    temp.mkdir(parents=True, exist_ok=False)
    write_json_once(temp / "summary.json", summary)
    write_json_once(temp / "query_tolerances.json", {
        "D_a": query_da.tolist(), "D_P": query_dp.tolist(),
        "candidate_count": candidate_count.tolist(),
    })
    hashes = {path.name: sha256_file(path) for path in sorted(temp.iterdir()) if path.is_file()}
    result = {
        "stage": "dual_diag", "alpha": alpha, "status": "pass",
        "row_count": n_rows, "node_count": len(graph_trial),
        "workers": max(workers_a, workers_p), "seconds": summary["seconds"],
    }
    write_json_once(temp / "done.json", {
        "stage": "dual_diag", "alpha": alpha, "input_sha256": input_sha,
        "config_sha256": config_sha, "inputs": input_hashes,
        "outputs": hashes, "result": result,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise PolicyLearningError(f"refusing to overwrite dual diagnostic: {output}")
    os.replace(temp, output)
    return result
