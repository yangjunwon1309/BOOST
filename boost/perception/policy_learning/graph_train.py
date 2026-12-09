from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import save_npz

from boost.perception.image_graph_theia_t.graph import BLOCK, _cost_rows, _graph_costs
from boost.perception.image_graph_theia_t.graph_gsr import (
    _bridge_graph, _brute_check, _inequality_check, _local_tolerances,
)
from boost.perception.image_graph_theia_t.common import write_once, write_json_once as write_graph_json

from .common import (
    GRAPH_ROOT, OUTPUT_ROOT, PolicyLearningError, finish_stage, load_manifest,
    read_json, sha256_file, sha256_json, validate_done,
)
from .dataset import ROWS_PATH


GRAPH_TRAIN_DIR = OUTPUT_ROOT / "graph_train"
OUTPUTS = [
    GRAPH_TRAIN_DIR / name for name in (
        "nodes.npz", "features.npy", "knn_M16.npz", "D_raw.npy", "D.npy",
        "edges_csr.npz", "node_cost.npy", "cost_rows.npy", "candidates.npz", "tau_kappa.json",
    )
]
KNN = 16
TAU_SAMPLE = 5000
TAU_BATCH = 64


def _knn(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(features)
    if n <= KNN:
        raise PolicyLearningError(f"train graph has too few nodes: {n}")
    neighbors = np.empty((n, KNN), dtype=np.int64)
    distances_out = np.empty((n, KNN), dtype=np.float32)
    for lo in range(0, n, BLOCK):
        hi = min(n, lo + BLOCK)
        distances = cdist(features[lo:hi].astype(np.float32), features.astype(np.float32), metric="euclidean").astype(np.float32)
        distances[np.arange(hi - lo), np.arange(lo, hi)] = np.inf
        picked = np.argpartition(distances, KNN - 1, axis=1)[:, :KNN]
        picked_distance = np.take_along_axis(distances, picked, axis=1)
        order = np.argsort(picked_distance, axis=1, kind="stable")
        neighbors[lo:hi] = np.take_along_axis(picked, order, axis=1)
        distances_out[lo:hi] = np.take_along_axis(picked_distance, order, axis=1)
    return neighbors, distances_out


def _row_tau_kappa(features: np.ndarray, row_trial: np.ndarray,
                   row_ids: np.ndarray) -> dict:
    sample_count = min(TAU_SAMPLE, len(features))
    sample = np.sort(np.random.default_rng(0).choice(len(features), sample_count, replace=False))
    tau_distances = []
    for lo in range(0, sample_count, TAU_BATCH):
        selected = sample[lo:lo + TAU_BATCH]
        distances = cdist(features[selected].astype(np.float32), features.astype(np.float32), metric="euclidean").astype(np.float32)
        distances[row_trial[selected, None] == row_trial[None, :]] = np.inf
        tau_distances.extend(np.partition(distances, KNN - 1, axis=1)[:, KNN - 1].astype(np.float64).tolist())
    row_lookup = {(int(tid), int(row)): idx for idx, (tid, row) in enumerate(zip(row_trial, row_ids))}
    deltas = []
    for idx, (tid, row) in enumerate(zip(row_trial, row_ids)):
        next_idx = row_lookup.get((int(tid), int(row) + 5))
        if next_idx is None:
            continue
        distance = float(np.linalg.norm(features[idx].astype(np.float64) - features[next_idx].astype(np.float64)))
        if distance > 0.0:
            deltas.append(5.0 / distance)
    if not tau_distances or not deltas:
        raise PolicyLearningError("cannot compute train-only tau or kappa")
    return {
        "tau_cross_trial_16th_neighbor_p90": float(np.percentile(tau_distances, 90)),
        "kappa_median_5_over_f_delta_5": float(np.median(deltas)),
        "tau_sample_count": len(sample), "candidate_count": len(deltas),
    }


def _input_signature(manifest_sha: str, split_path: Path) -> str:
    paths = [split_path, ROWS_PATH, GRAPH_ROOT / "graph/nodes.npz",
             GRAPH_ROOT / "graph_gsr/features.npy"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"graph_train inputs are missing: {missing}")
    return sha256_json({
        "inputs_manifest_sha256": manifest_sha,
        "artifacts": {str(path): sha256_file(path) for path in paths},
    })


def run_graph_train() -> dict:
    started = time.perf_counter()
    manifest, manifest_sha = load_manifest()
    split_path = OUTPUT_ROOT / "split.json"
    split = read_json(split_path)
    train_trials = list(split["train_trials"])
    input_sha = _input_signature(manifest_sha, split_path)
    config = {
        "source_graph": "img_graph_theia_t/graph_gsr/features.npy",
        "train_trial_count": 91, "knn": KNN, "neighbor_metric": "euclidean_l2",
        "D_raw": "max_same_trial_adjacent_feature_distance",
        "D": "mean_D_raw_over_16_nearest_nodes", "bridge_rule": "strict d < min(D_i,D_j)",
        "bridge_weight": 5.0, "block_size": BLOCK, "workers_max": 4,
        "tau_sample_count": TAU_SAMPLE, "tau_seed": 0,
        "kappa": "median 5 / train_row_feature_distance_at_row_plus_5",
    }
    config_sha = sha256_json(config)
    if validate_done("graph_train", input_sha, config_sha, OUTPUTS):
        return {"stage": "graph_train", "skipped": True,
                **read_json(OUTPUTS[-1]).get("result", {})}

    with np.load(GRAPH_ROOT / "graph/nodes.npz", allow_pickle=False) as saved:
        global_trial = saved["trial"].astype(np.int32, copy=True)
        global_row = saved["row"].astype(np.int64, copy=True)
        all_names = [str(name) for name in saved["trial_names"]]
    global_features = np.load(GRAPH_ROOT / "graph_gsr/features.npy", allow_pickle=False)
    if global_features.shape != (7137, 192) or len(global_row) != len(global_features):
        raise PolicyLearningError(f"shared graph feature/node shape mismatch: {global_features.shape}")
    if all_names != sorted(manifest["trials"]):
        raise PolicyLearningError("shared graph trial order differs from P0 manifest")
    train_set = set(train_trials)
    selected = np.asarray([all_names[int(tid)] in train_set for tid in global_trial], dtype=bool)
    global_node_ids = np.flatnonzero(selected)
    features = global_features[selected].astype(np.float32, copy=True)
    train_names = [name for name in all_names if name in train_set]
    trial_lookup = {name: idx for idx, name in enumerate(train_names)}
    row_data = np.load(ROWS_PATH, allow_pickle=False)
    with row_data as saved:
        if not np.array_equal(saved["node_trial"], global_trial) or not np.array_equal(saved["node_row"], global_row):
            raise PolicyLearningError("data-stage node order differs from graph/nodes.npz")
        node_trial = np.asarray([trial_lookup[all_names[int(tid)]] for tid in global_trial[selected]], dtype=np.int32)
        node_row = saved["node_row"][selected].astype(np.int64, copy=True)
        node_order = saved["node_order"][selected].astype(np.int64, copy=True)
        phase = saved["node_phase"][selected].astype(np.uint8, copy=True)
        node_times = saved["node_times_ns"][selected].astype(np.int64, copy=True)
        nodes = {
            "trial": node_trial, "row": node_row, "node_order": node_order,
            "phase": phase, "node_times": node_times,
            "right_hand_p": saved["node_hand_p"][selected].astype(np.float64, copy=True),
            "right_hand_R6": saved["node_hand_r6"][selected].astype(np.float64, copy=True),
            "right_gripper_q": saved["node_gripper_q"][selected].astype(np.float64, copy=True),
            "trial_names": np.asarray(train_names),
            "source_global_node_id": global_node_ids.astype(np.int64),
        }
        row_mask = np.asarray([all_names[int(tid)] in train_set for tid in saved["row_trial"]], dtype=bool)
        row_ids = saved["row_ids"][row_mask].astype(np.int64, copy=True)
        row_features = saved["image_features"][row_mask].astype(np.float32, copy=True)
        old_tids = saved["row_trial"][row_mask].astype(np.int32, copy=True)
        row_trial = np.asarray([trial_lookup[all_names[int(tid)]] for tid in old_tids], dtype=np.int32)
        trial_sizes = saved["trial_sizes"][np.asarray([name in train_set for name in all_names], dtype=bool)].astype(np.int64, copy=True)
    if len(features) != len(node_trial) or len(row_features) == 0:
        raise PolicyLearningError("empty or inconsistent train graph/row selection")

    neighbors, neighbor_distances = _knn(features)
    raw, tolerance = _local_tolerances(features, neighbors, {
        "trial": node_trial, "node_order": node_order,
    })
    bridges, ratios, workers = _bridge_graph(features, tolerance, node_trial, node_order, "gsr", 1.0)
    brute = _brute_check(features, tolerance, node_trial, node_order, bridges, "gsr", 1.0)
    inequality_ok = _inequality_check(features, tolerance, bridges, "gsr", 1.0)
    graph, node_cost, goals = _graph_costs({"node_row": node_row, "node_trial": node_trial}, bridges)
    row_costs, candidate_trial, candidate_row, cost_stats = _cost_rows({
        "row_trial": row_trial, "row_ids": row_ids, "node_trial": node_trial,
        "node_row": node_row, "trial_names": np.asarray(train_names), "trial_sizes": trial_sizes,
    }, node_cost)
    if not brute["exact_match"] or not inequality_ok or not cost_stats["all_costs_finite"] or not cost_stats["all_costs_le_own"]:
        raise PolicyLearningError("graph_train hard check failed")
    stats = _row_tau_kappa(row_features, row_trial, row_ids)
    cross = bridges[node_trial[bridges[:, 0]] != node_trial[bridges[:, 1]]] if len(bridges) else bridges
    cross_phase = int(np.count_nonzero(phase[cross[:, 0]] != phase[cross[:, 1]])) if len(cross) else 0
    before_after = int(np.count_nonzero(
        ((phase[cross[:, 0]] == 0) & (phase[cross[:, 1]] == 2))
        | ((phase[cross[:, 0]] == 2) & (phase[cross[:, 1]] == 0)))) if len(cross) else 0
    phase_matrix = np.zeros((3, 3), dtype=np.int64)
    for left, right in cross:
        a, b = int(phase[left]), int(phase[right])
        phase_matrix[a, b] += 1
        if a != b:
            phase_matrix[b, a] += 1
    result = {
        "stage": "graph_train", "node_count": int(len(features)),
        "train_trial_count": len(train_names), "row_count": len(row_features),
        "tau_kappa": stats,
        "bridge_stats": {
            "bridge_count": int(len(bridges)),
            "same_trial_bridge_count": int(len(bridges) - len(cross)),
            "cross_trial_bridge_count": int(len(cross)),
            "phase_cross_trial_bridge_count": cross_phase,
            "before_to_after_cross_trial_bridge_count": before_after,
            "worker_count": workers, "block_size": BLOCK,
            "distance_over_tolerance_p50_p90_max": [
                float(x) for x in np.percentile(ratios, [50, 90, 100])
            ] if len(ratios) else [None, None, None],
            "phase_cross_trial_matrix": phase_matrix.tolist(),
        },
        "row_cost": cost_stats,
        "hard_checks": {
            "block_matches_double_loop_500": bool(brute["exact_match"]),
            "all_bridges_satisfy_rule": bool(inequality_ok),
            "all_row_costs_finite": bool(cost_stats["all_costs_finite"]),
            "all_row_costs_le_own": bool(cost_stats["all_costs_le_own"]),
        },
        "worker_count": workers, "wall_time_s": time.perf_counter() - started,
    }

    GRAPH_TRAIN_DIR.mkdir(parents=True, exist_ok=False)
    node_payload = {name: value for name, value in nodes.items()}
    with (GRAPH_TRAIN_DIR / "nodes.npz").open("xb") as stream:
        np.savez_compressed(stream, **node_payload)
    with (GRAPH_TRAIN_DIR / "features.npy").open("xb") as stream:
        np.save(stream, features, allow_pickle=False)
    with (GRAPH_TRAIN_DIR / "knn_M16.npz").open("xb") as stream:
        np.savez_compressed(stream, indices=neighbors, distances=neighbor_distances)
    with (GRAPH_TRAIN_DIR / "D_raw.npy").open("xb") as stream:
        np.save(stream, raw, allow_pickle=False)
    with (GRAPH_TRAIN_DIR / "D.npy").open("xb") as stream:
        np.save(stream, tolerance, allow_pickle=False)
    with (GRAPH_TRAIN_DIR / "edges_csr.npz").open("xb") as stream:
        save_npz(stream, graph)
    with (GRAPH_TRAIN_DIR / "node_cost.npy").open("xb") as stream:
        np.save(stream, node_cost, allow_pickle=False)
    with (GRAPH_TRAIN_DIR / "cost_rows.npy").open("xb") as stream:
        np.save(stream, row_costs, allow_pickle=False)
    with (GRAPH_TRAIN_DIR / "candidates.npz").open("xb") as stream:
        np.savez_compressed(stream, trial=candidate_trial, row=candidate_row)
    payload = {
        "rule": "gsr", "alpha": 1.0, "M": KNN, "strict_inequality": True,
        "bridge_weight": 5.0, "tau_kappa": stats, "hard_checks": result["hard_checks"],
        "brute_check": brute, "result": result,
    }
    write_graph_json(GRAPH_TRAIN_DIR / "tau_kappa.json", payload)
    return finish_stage("graph_train", input_sha, config_sha, OUTPUTS, result)

