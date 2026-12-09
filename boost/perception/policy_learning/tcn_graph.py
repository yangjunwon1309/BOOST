from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz, save_npz
from scipy.sparse.csgraph import connected_components

from boost.perception.image_graph_theia_t.graph import BLOCK, _cost_rows, _graph_costs
from boost.perception.image_graph_theia_t.graph_gsr import (
    _bridge_graph, _brute_check, _bridge_stats, _independent_measurements,
    _inequality_check, _local_tolerances,
)
from boost.perception.policy_learning.common import (
    GRAPH_ROOT, OUTPUT_ROOT, PolicyLearningError, read_json, sha256_file,
    sha256_json, write_json_once,
)
from boost.perception.policy_learning.dataset import ROWS_PATH
from boost.perception.policy_learning.graph_train import _knn, _row_tau_kappa


TCN_DIR = OUTPUT_ROOT / "tcn"
GRAPH_DIR = TCN_DIR / "graph_train_z"
TEMP_DIR = TCN_DIR / "graph_train_z.tmp"
FEATURES_PATH = TCN_DIR / "features_rows.npy"
ROWS_PATHS = [ROWS_PATH, OUTPUT_ROOT / "split.json"]
KNN = 16
ALPHA = 1.0


def _input_hash() -> tuple[dict, str]:
    paths = [
        *ROWS_PATHS, FEATURES_PATH,
        TCN_DIR / "head.done.json",
        OUTPUT_ROOT / "graph_train" / "nodes.npz",
        OUTPUT_ROOT / "graph_train" / "features.npy",
        OUTPUT_ROOT / "graph_train" / "edges_csr.npz",
        OUTPUT_ROOT / "graph_train" / "tau_kappa.json",
    ]
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        trial_names = saved["trial_names"].astype(str).tolist()
    paths.extend(GRAPH_ROOT / "hand_pose" / f"{name}.npz" for name in trial_names)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"TCN graph inputs are missing: {missing}")
    hashes = {str(path): sha256_file(path) for path in paths}
    return hashes, sha256_json(hashes)


def _write_npz_once(path: Path, **arrays) -> None:
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def _write_npy_once(path: Path, values: np.ndarray) -> None:
    with path.open("xb") as stream:
        np.save(stream, values, allow_pickle=False)


def _quality_phase_2d(phase: np.ndarray) -> np.ndarray:
    value = np.asarray(phase, dtype=np.uint8)
    result = np.zeros((len(value), 2), dtype=np.uint8)
    result[value == 1, 0] = 1
    result[value == 2, 1] = 1
    return result


def _bridge_pairs_from_graph(path: Path, nodes: dict, expected_count: int) -> np.ndarray:
    graph = load_npz(path).tocsr()
    coo = graph.tocoo()
    # Temporal arcs point from the later node index to the earlier one. Every
    # bridge is bidirectional, so its row<column orientation appears once.
    selected = coo.row < coo.col
    pairs = np.column_stack((coo.row[selected], coo.col[selected])).astype(np.int64)
    if len(pairs) != expected_count:
        raise PolicyLearningError(
            f"cannot reconstruct existing graph_train bridges: {len(pairs)} != {expected_count}"
        )
    if len(pairs):
        same = nodes["trial"][pairs[:, 0]] == nodes["trial"][pairs[:, 1]]
        adjacent = same & (np.abs(nodes["node_order"][pairs[:, 0]] - nodes["node_order"][pairs[:, 1]]) == 1)
        if np.any(adjacent):
            raise PolicyLearningError("existing graph_train bridge reconstruction included temporal edges")
    return pairs


def _trial_bounds(trial_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    starts, ends = [], []
    for trial in trial_names:
        path = GRAPH_ROOT / "hand_pose" / f"{trial}.npz"
        if not path.is_file():
            raise PolicyLearningError(f"hand pose input missing for graph quality metrics: {path}")
        with np.load(path, allow_pickle=False) as saved:
            times = saved["recorded_monotonic_ns"]
            starts.append(int(times[0]))
            ends.append(int(times[-1]))
    return np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)


def _quality_nodes(nodes: dict, trial_start: np.ndarray, trial_end: np.ndarray) -> dict:
    result = {key: np.asarray(value) for key, value in nodes.items()}
    result["phase"] = _quality_phase_2d(result["phase"])
    result["node_times"] = result["node_times"].astype(np.int64, copy=False)
    return result


def _graph_summary(nodes: dict, pairs: np.ndarray, ratios: np.ndarray, workers: int,
                   exact: dict, features: np.ndarray, tolerance: np.ndarray,
                   graph, node_cost: np.ndarray, row_cost_stats: dict,
                   independent: dict, tau_kappa: dict, brute: dict,
                   inequality_ok: bool) -> dict:
    trial = nodes["trial"]
    cross = pairs[trial[pairs[:, 0]] != trial[pairs[:, 1]]] if len(pairs) else pairs
    phase = nodes["phase"]
    phase_cross = int(np.count_nonzero(phase[cross[:, 0]] != phase[cross[:, 1]])) if len(cross) else 0
    before_after = int(np.count_nonzero(
        ((phase[cross[:, 0]] == 0) & (phase[cross[:, 1]] == 2))
        | ((phase[cross[:, 0]] == 2) & (phase[cross[:, 1]] == 0)))) if len(cross) else 0
    phase_matrix = np.zeros((3, 3), dtype=np.int64)
    for left, right in cross:
        a, b = int(phase[left]), int(phase[right])
        phase_matrix[a, b] += 1
        if a != b:
            phase_matrix[b, a] += 1
    _, labels = connected_components(graph, directed=False, return_labels=True)
    sizes = np.bincount(labels)
    stats = _bridge_stats(pairs, ratios, trial, exact, workers, ALPHA)
    hard = {
        "block_matches_double_loop_500": bool(brute["exact_match"]),
        "all_bridges_satisfy_rule": bool(inequality_ok),
        "all_row_costs_finite": bool(row_cost_stats["all_costs_finite"]),
        "all_row_costs_le_own": bool(row_cost_stats["all_costs_le_own"]),
    }
    if not all(hard.values()):
        raise PolicyLearningError(f"TCN graph hard checks failed: {hard}")
    return {
        "stage": "tcn_graph", "node_count": int(len(features)),
        "row_count": int(row_cost_stats["valid_row_count"]),
        "train_trial_count": int(len(nodes["trial_names"])), "tau_kappa": tau_kappa,
        "bridge_stats": {
            **stats, "phase_cross_trial_bridge_count": phase_cross,
            "before_to_after_cross_trial_bridge_count": before_after,
            "phase_cross_trial_matrix": phase_matrix.tolist(),
        },
        "component_count_undirected": int(len(sizes)),
        "largest_component_size": int(sizes.max()) if len(sizes) else 0,
        "row_cost": row_cost_stats,
        "independent_validation": independent,
        "hard_checks": hard,
    }


def _existing_summary(trial_start: np.ndarray, trial_end: np.ndarray) -> dict:
    old_dir = OUTPUT_ROOT / "graph_train"
    with np.load(old_dir / "nodes.npz", allow_pickle=False) as saved:
        nodes = {name: saved[name].copy() for name in saved.files}
    saved_summary = read_json(old_dir / "tau_kappa.json")["result"]
    expected = int(saved_summary["bridge_stats"]["bridge_count"])
    pairs = _bridge_pairs_from_graph(old_dir / "edges_csr.npz", nodes, expected)
    cross = pairs[nodes["trial"][pairs[:, 0]] != nodes["trial"][pairs[:, 1]]] if len(pairs) else pairs
    cross_stats = _bridge_stats(
        pairs, np.zeros(len(pairs), dtype=np.float32), nodes["trial"], {}, 1, 1.0,
    )
    quality_nodes = _quality_nodes(nodes, trial_start, trial_end)
    independent = _independent_measurements(
        quality_nodes, pairs, trial_start, trial_end, random_count=10_000,
    )
    return {
        "bridge_stats": {
            **saved_summary["bridge_stats"],
            "cross_trial_bridge_node_fraction": cross_stats["cross_trial_bridge_node_fraction"],
            "trial_pair_count": cross_stats["trial_pair_count"],
            "before_to_after_cross_trial_bridge_count": int(np.count_nonzero(
                ((nodes["phase"][cross[:, 0]] == 0) & (nodes["phase"][cross[:, 1]] == 2))
                | ((nodes["phase"][cross[:, 0]] == 2) & (nodes["phase"][cross[:, 1]] == 0)))) if len(cross) else 0,
            "phase_cross_trial_bridge_count": int(np.count_nonzero(
                nodes["phase"][cross[:, 0]] != nodes["phase"][cross[:, 1]])) if len(cross) else 0,
        },
        "row_cost": saved_summary["row_cost"],
        "independent_validation": independent,
    }


def run_tcn_graph() -> dict:
    started = time.perf_counter()
    input_hashes, input_sha = _input_hash()
    config = {
        "features": "tcn/features_rows.npy", "nodes": "same as graph_train",
        "metric": "euclidean_l2", "D_raw": "max_same_trial_adjacent_feature_distance",
        "D": "mean_D_raw_over_16_nearest_nodes", "rule": "strict d < min(D_i,D_j)",
        "alpha": ALPHA, "bridge_weight": 5.0, "block_size": BLOCK,
        "workers_max": 4, "tau_sample_count": 5000, "tau_seed": 0,
        "kappa": "median 5 / train row feature distance at row + 5",
    }
    config_sha = sha256_json(config)
    done_path = GRAPH_DIR / "done.json"
    if done_path.is_file():
        done = read_json(done_path)
        if done.get("input_sha256") != input_sha or done.get("config_sha256") != config_sha:
            raise PolicyLearningError("completed TCN graph hashes differ; refusing rerun")
        for rel, digest in done["outputs"].items():
            path = GRAPH_DIR / rel
            if not path.is_file() or sha256_file(path) != digest:
                raise PolicyLearningError(f"TCN graph output hash mismatch: {rel}")
        return {"stage": "tcn_graph", "skipped": True, **done["result"]}

    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR)
    all_rows = np.load(ROWS_PATH, allow_pickle=False)
    split = read_json(OUTPUT_ROOT / "split.json")
    trial_names = all_rows["trial_names"].astype(str).tolist()
    train_names = list(split["train_trials"])
    local_trial = {name: idx for idx, name in enumerate(train_names)}
    global_trial_lookup = {name: idx for idx, name in enumerate(trial_names)}
    z_rows = np.load(FEATURES_PATH, mmap_mode="r", allow_pickle=False)
    if z_rows.shape != (len(all_rows["row_ids"]), 128):
        raise PolicyLearningError(f"TCN row feature shape differs: {z_rows.shape}")
    with np.load(OUTPUT_ROOT / "graph_train" / "nodes.npz", allow_pickle=False) as saved:
        old_nodes = {key: saved[key].copy() for key in saved.files}
    if [str(value) for value in old_nodes["trial_names"]] != train_names:
        raise PolicyLearningError("graph_train trial order differs from split.json")
    row_trial = all_rows["row_trial"].astype(np.int32, copy=False)
    row_ids = all_rows["row_ids"].astype(np.int64, copy=False)
    node_feature_indices = np.empty(len(old_nodes["row"]), dtype=np.int64)
    per_trial_row_indices = {tid: np.flatnonzero(row_trial == tid) for tid in range(len(trial_names))}
    for node, (local_tid, row) in enumerate(zip(old_nodes["trial"], old_nodes["row"])):
        name = train_names[int(local_tid)]
        global_tid = global_trial_lookup[name]
        candidates = per_trial_row_indices[global_tid]
        position = int(np.searchsorted(row_ids[candidates], int(row)))
        if position >= len(candidates) or int(row_ids[candidates[position]]) != int(row):
            raise PolicyLearningError(f"graph node has no corresponding TCN row feature: {name}/{row}")
        node_feature_indices[node] = candidates[position]
    node_features = np.asarray(z_rows[node_feature_indices], dtype=np.float32)
    if node_features.shape != (len(old_nodes["row"]), 128) or not np.all(np.isfinite(node_features)):
        raise PolicyLearningError("TCN train node feature shape or values invalid")
    nodes = {
        "trial": old_nodes["trial"].astype(np.int32, copy=True),
        "row": old_nodes["row"].astype(np.int64, copy=True),
        "node_order": old_nodes["node_order"].astype(np.int64, copy=True),
        "phase": old_nodes["phase"].astype(np.uint8, copy=True),
        "node_times": old_nodes["node_times"].astype(np.int64, copy=True),
        "right_hand_p": old_nodes["right_hand_p"].astype(np.float64, copy=True),
        "right_hand_R6": old_nodes["right_hand_R6"].astype(np.float64, copy=True),
        "right_gripper_q": old_nodes["right_gripper_q"].astype(np.float64, copy=True),
        "trial_names": old_nodes["trial_names"].astype(str),
        "source_global_node_id": old_nodes["source_global_node_id"].astype(np.int64, copy=True),
    }
    if not np.array_equal(nodes["trial"], old_nodes["trial"]):
        raise PolicyLearningError("TCN node trial order differs from graph_train")
    neighbors, neighbor_distances = _knn(node_features)
    raw, tolerance = _local_tolerances(node_features, neighbors, {
        "trial": nodes["trial"], "node_order": nodes["node_order"],
    })
    bridges, ratios, workers = _bridge_graph(
        node_features, tolerance, nodes["trial"], nodes["node_order"], "gsr", ALPHA,
    )
    brute = _brute_check(node_features, tolerance, nodes["trial"], nodes["node_order"],
                         bridges, "gsr", ALPHA)
    inequality_ok = _inequality_check(node_features, tolerance, bridges, "gsr", ALPHA)
    graph, node_cost, goals = _graph_costs(
        {"node_row": nodes["row"], "node_trial": nodes["trial"]}, bridges,
    )
    all_trial_names = np.asarray(trial_names)
    train_mask = np.isin(all_trial_names[row_trial], train_names)
    row_indices = np.flatnonzero(train_mask)
    row_train_trial = np.asarray([
        local_trial[trial_names[int(tid)]] for tid in row_trial[row_indices]
    ], dtype=np.int32)
    train_row_ids = row_ids[row_indices]
    train_row_features = np.asarray(z_rows[row_indices], dtype=np.float32)
    trial_sizes_all = all_rows["trial_sizes"].astype(np.int64, copy=False)
    train_sizes = np.asarray([trial_sizes_all[global_trial_lookup[name]] for name in train_names], dtype=np.int64)
    row_costs, candidate_trial, candidate_row, cost_stats = _cost_rows({
        "row_trial": row_train_trial, "row_ids": train_row_ids,
        "node_trial": nodes["trial"], "node_row": nodes["row"],
        "trial_names": np.asarray(train_names), "trial_sizes": train_sizes,
    }, node_cost)
    tau_kappa = _row_tau_kappa(train_row_features, row_train_trial, train_row_ids)
    trial_start, trial_end = _trial_bounds(train_names)
    qnodes = _quality_nodes(nodes, trial_start, trial_end)
    independent = _independent_measurements(qnodes, bridges, trial_start, trial_end, random_count=10_000)
    result = _graph_summary(
        nodes, bridges, ratios, workers, brute, node_features, tolerance,
        graph, node_cost, cost_stats, independent, tau_kappa, brute, inequality_ok,
    )
    result["wall_time_s"] = float(time.perf_counter() - started)
    result["tau_kappa"]["worker_count"] = workers
    result["hard_checks"].update({
        "all_bridges_satisfy_rule": bool(inequality_ok),
        "block_matches_double_loop_500": bool(brute["exact_match"]),
        "all_row_costs_finite": bool(cost_stats["all_costs_finite"]),
        "all_row_costs_le_own": bool(cost_stats["all_costs_le_own"]),
    })

    TEMP_DIR.mkdir(parents=True, exist_ok=False)
    _write_npz_once(TEMP_DIR / "nodes.npz", **nodes)
    _write_npy_once(TEMP_DIR / "features.npy", node_features)
    _write_npz_once(TEMP_DIR / "knn_M16.npz", indices=neighbors, distances=neighbor_distances)
    _write_npy_once(TEMP_DIR / "D_raw.npy", raw)
    _write_npy_once(TEMP_DIR / "D.npy", tolerance)
    with (TEMP_DIR / "edges_csr.npz").open("xb") as stream:
        save_npz(stream, graph)
    _write_npy_once(TEMP_DIR / "node_cost.npy", node_cost)
    _write_npy_once(TEMP_DIR / "cost_rows.npy", row_costs)
    _write_npz_once(TEMP_DIR / "candidates.npz", trial=candidate_trial, row=candidate_row)
    payload = {
        "rule": "gsr", "alpha": ALPHA, "M": KNN, "strict_inequality": True,
        "bridge_weight": 5.0, "tau_kappa": tau_kappa,
        "hard_checks": result["hard_checks"], "brute_check": brute, "result": result,
    }
    with (TEMP_DIR / "tau_kappa.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")

    existing = _existing_summary(trial_start, trial_end)
    comparison = {
        "existing_graph_train": existing,
        "tcn_graph_train_z": {
            "bridge_stats": result["bridge_stats"],
            "row_cost": result["row_cost"],
            "independent_validation": result["independent_validation"],
        },
    }
    with (TEMP_DIR / "comparison.json").open("x", encoding="utf-8") as stream:
        json.dump(comparison, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    output_paths = sorted(path for path in TEMP_DIR.iterdir() if path.is_file())
    hashes = {path.name: sha256_file(path) for path in output_paths}
    write_json_once(TEMP_DIR / "done.json", {
        "stage": "tcn_graph", "input_sha256": input_sha, "config_sha256": config_sha,
        "inputs": input_hashes, "outputs": hashes, "result": result,
        "comparison": comparison,
    })
    if GRAPH_DIR.exists():
        raise PolicyLearningError(f"refusing to overwrite existing graph output: {GRAPH_DIR}")
    os.replace(TEMP_DIR, GRAPH_DIR)
    return result
