from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from boost.perception.image_graph_theia_t.common import percentiles
from boost.perception.image_graph_theia_t.graph import _r6_to_matrix
from boost.perception.policy_learning.candidate_diag import (
    PHASE_NAMES, RULES, QUERY_NEIGHBORS, TOLERANCE_NEIGHBORS, _distance_summary,
    _nearest_indices, _number, _percentiles, _summarize_rule, _table,
)
from boost.perception.policy_learning.common import (
    GRAPH_ROOT, OUTPUT_ROOT, PolicyLearningError, read_json, sha256_file,
    sha256_json, write_json_once,
)
from boost.perception.policy_learning.dataset import ROWS_PATH


TCN_DIR = OUTPUT_ROOT / "tcn"
DIAG_DIR = TCN_DIR / "diag_candidates_z"
TEMP_DIR = TCN_DIR / "diag_candidates_z.tmp"
GRAPH_DIR = TCN_DIR / "graph_train_z"
OLD_GRAPH_DIR = OUTPUT_ROOT / "graph_train"
MAX_WORKERS = 4


def _input_paths() -> list[Path]:
    paths = [
        OUTPUT_ROOT / "split.json", ROWS_PATH, OUTPUT_ROOT / "norm.npz",
        OUTPUT_ROOT / "labels" / "summary.json",
        TCN_DIR / "features_rows.npy", TCN_DIR / "head.done.json",
        GRAPH_DIR / "done.json", GRAPH_DIR / "nodes.npz", GRAPH_DIR / "features.npy",
        GRAPH_DIR / "D_raw.npy", GRAPH_DIR / "D.npy", GRAPH_DIR / "node_cost.npy",
        GRAPH_DIR / "tau_kappa.json",
        OLD_GRAPH_DIR / "nodes.npz", OLD_GRAPH_DIR / "features.npy",
        OLD_GRAPH_DIR / "tau_kappa.json",
    ]
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        trial_names = saved["trial_names"].astype(str).tolist()
    paths.extend(GRAPH_ROOT / "hand_pose" / f"{name}.npz" for name in trial_names)
    return paths


def _load_arrays() -> dict:
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        rows = {name: saved[name].copy() for name in (
            "image_features", "actions", "hand_p", "hand_r6", "row_trial", "row_ids",
            "row_times_ns", "phase", "zhat_raw", "mprev", "trial_names", "train_mask",
            "node_z_raw", "node_z_valid",
        )}
    with np.load(OUTPUT_ROOT / "norm.npz", allow_pickle=False) as saved:
        norm = {name: saved[name].copy() for name in ("z_mean", "z_std")}
    with np.load(GRAPH_DIR / "nodes.npz", allow_pickle=False) as saved:
        nodes = {name: saved[name].copy() for name in saved.files}
    with np.load(OLD_GRAPH_DIR / "nodes.npz", allow_pickle=False) as saved:
        old_nodes = {name: saved[name].copy() for name in saved.files}
    return {
        "split": read_json(OUTPUT_ROOT / "split.json"),
        "label_summary": read_json(OUTPUT_ROOT / "labels" / "summary.json"),
        "graph_summary": read_json(GRAPH_DIR / "tau_kappa.json"),
        "old_graph_summary": read_json(OLD_GRAPH_DIR / "tau_kappa.json"),
        "rows": rows, "norm": norm, "nodes": nodes, "old_nodes": old_nodes,
        "features": np.load(GRAPH_DIR / "features.npy", allow_pickle=False),
        "old_features": np.load(OLD_GRAPH_DIR / "features.npy", allow_pickle=False),
        "d_raw": np.load(GRAPH_DIR / "D_raw.npy", allow_pickle=False),
        "tolerance": np.load(GRAPH_DIR / "D.npy", allow_pickle=False),
        "node_cost": np.load(GRAPH_DIR / "node_cost.npy", allow_pickle=False),
        "row_features": np.load(TCN_DIR / "features_rows.npy", mmap_mode="r", allow_pickle=False),
    }


def _step_median(features: np.ndarray, nodes: dict) -> float:
    values = []
    for tid in np.unique(nodes["trial"]):
        ids = np.flatnonzero(nodes["trial"] == tid)
        ids = ids[np.argsort(nodes["node_order"][ids], kind="stable")]
        if len(ids) > 1:
            values.extend(np.linalg.norm(features[ids[1:]] - features[ids[:-1]], axis=1).tolist())
    if not values:
        raise PolicyLearningError("no within-trial one-node feature steps are available")
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _trial_bounds(trial_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    starts, ends = [], []
    for trial in trial_names:
        path = GRAPH_ROOT / "hand_pose" / f"{trial}.npz"
        if not path.is_file():
            raise PolicyLearningError(f"hand pose artifact missing for progress metric: {path}")
        with np.load(path, allow_pickle=False) as saved:
            times = saved["recorded_monotonic_ns"]
            starts.append(int(times[0]))
            ends.append(int(times[-1]))
    return np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)


def _nearest_quality(query_rows: dict, nodes: dict, nearest_ids: np.ndarray,
                     heldout_mask: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> dict:
    ids = nearest_ids[heldout_mask]
    query_ids = np.flatnonzero(heldout_mask)
    if not len(ids):
        return {"count": 0, "phase_match_fraction": None,
                "progress_difference_p50_p90": [None, None]}
    query_names = query_rows["trial_names"][query_rows["row_trial"][query_ids]].astype(str)
    all_name_lookup = {str(name): idx for idx, name in enumerate(query_rows["trial_names"])}
    query_trial = np.asarray([all_name_lookup[name] for name in query_names], dtype=np.int64)
    node_phase = nodes["phase"][ids]
    query_phase = query_rows["phase"][query_ids]
    phase_match = node_phase == query_phase
    query_progress = (query_rows["row_times_ns"][query_ids] - starts[query_trial]) / np.maximum(
        1, ends[query_trial] - starts[query_trial]
    )
    global_name_lookup = {str(name): idx for idx, name in enumerate(query_rows["trial_names"])}
    node_trial = np.asarray([
        global_name_lookup[str(nodes["trial_names"][int(tid)])]
        for tid in nodes["trial"][ids]
    ], dtype=np.int64)
    node_progress = (nodes["node_times"][ids] - starts[node_trial]) / np.maximum(
        1, ends[node_trial] - starts[node_trial]
    )
    return {
        "count": int(len(ids)), "phase_match_fraction": float(np.mean(phase_match)),
        "progress_difference_p50_p90": percentiles(np.abs(query_progress - node_progress), (50, 90)),
    }


def _tcn_section(summary: dict) -> str:
    candidate = summary["candidate_metrics_markdown"]
    candidate = candidate.replace("## 후보 조건 진단", "### 후보 진단 (z 특징)", 1)
    candidate = candidate.replace("graph_train 노드", "graph_train_z 노드")
    rho_rows = []
    for space in ("Theia PCA", "TCN z"):
        item = summary["additional_metrics"]["rho"][space]
        rho_rows.append([
            space, _number(item["same_trial_step_distance_median"]),
            "/".join(_number(item["train"][key]) for key in ("p10", "p50", "p90")),
            "/".join(_number(item["held_out"][key]) for key in ("p10", "p50", "p90")),
        ])
    quality_rows = []
    for space in ("Theia PCA", "TCN z"):
        item = summary["additional_metrics"]["held_out_nearest_other_trial_quality"][space]
        quality_rows.append([
            space, item["count"], _number(item["phase_match_fraction"]),
            "/".join(_number(value) for value in item["progress_difference_p50_p90"]),
        ])
    extra = "\n".join([
        "### 추가 지표",
        "",
        "ρ = 행의 최근접 다른 trial 노드 거리 / train graph의 같은 trial 인접 노드 거리 전체 p50.",
        "",
        _table(["feature space", "denominator p50", "train ρ p10/p50/p90", "held-out ρ p10/p50/p90"], rho_rows),
        "",
        _table(["feature space", "held-out rows", "nearest other-trial phase match", "progress abs diff p50/p90"], quality_rows),
        "",
    ])
    return candidate + "\n" + extra


def run_tcn_candidate_diagnostic() -> dict:
    started = time.perf_counter()
    input_paths = _input_paths()
    missing = [str(path) for path in input_paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"TCN candidate diagnostic inputs missing: {missing}")
    input_hashes = {str(path): sha256_file(path) for path in input_paths}
    input_sha = sha256_json(input_hashes)
    config = {
        "query_neighbors": QUERY_NEIGHBORS, "tolerance_neighbors": TOLERANCE_NEIGHBORS,
        "self_excluded_for_query_tolerance": True, "candidate_fallback": False,
        "rules": {
            "R0": "N16; d<=tau; kappa*d<=5; exact successor and finite C(successor)",
            "R1": "N16; d<=tau; exact successor and finite C(successor)",
            "R2": "N64; d<min(D(q),D(j)); exact successor and finite C(successor)",
        },
        "query_tolerance": "mean D_raw over the 16 nearest graph_train_z nodes; query self removed if present",
        "node_energy": "5+C(j+)+kappa*d+m*kappa_z*norm(Zbar_j-zhatbar_t)",
        "weight": "softmax(-energy)", "workers_max": MAX_WORKERS,
        "phase_ids": {str(key): value for key, value in PHASE_NAMES.items()},
        "additional_metrics": "rho and heldout nearest-node phase/progress, old PCA and TCN z",
    }
    config_sha = sha256_json(config)
    done_path = DIAG_DIR / "done.json"
    if done_path.is_file():
        done = read_json(done_path)
        if done.get("input_sha256") != input_sha or done.get("config_sha256") != config_sha:
            raise PolicyLearningError("completed TCN candidate diagnostic hashes differ; refusing rerun")
        for rel, digest in done["outputs"].items():
            path = DIAG_DIR / rel
            if not path.is_file() or sha256_file(path) != digest:
                raise PolicyLearningError(f"TCN candidate diagnostic output hash mismatch: {rel}")
        return {"stage": "tcn_diag_z", "skipped": True, **done["result"]}
    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR)

    arrays = _load_arrays()
    rows, nodes = arrays["rows"], arrays["nodes"]
    graph_features = np.asarray(arrays["features"], dtype=np.float32)
    graph_trial = nodes["trial"].astype(np.int32, copy=False)
    graph_row = nodes["row"].astype(np.int64, copy=False)
    graph_phase = nodes["phase"].astype(np.uint8, copy=False)
    graph_hand_p = nodes["right_hand_p"].astype(np.float64, copy=False)
    graph_d_raw = np.asarray(arrays["d_raw"], dtype=np.float32)
    graph_d = np.asarray(arrays["tolerance"], dtype=np.float32)
    node_cost = np.asarray(arrays["node_cost"], dtype=np.float64)
    if (graph_features.shape != (len(graph_trial), 128)
            or graph_d_raw.shape != (len(graph_trial),) or graph_d.shape != (len(graph_trial),)
            or node_cost.shape != (len(graph_trial),)):
        raise PolicyLearningError("TCN graph diagnostic input shapes disagree")
    if not all(np.all(np.isfinite(value)) for value in (graph_features, graph_d_raw, graph_d, node_cost)):
        raise PolicyLearningError("TCN graph features, tolerance, or cost has non-finite values")
    tau_kappa = arrays["graph_summary"]["tau_kappa"]
    tau = float(tau_kappa["tau_cross_trial_16th_neighbor_p90"])
    kappa = float(tau_kappa["kappa_median_5_over_f_delta_5"])
    kappa_z = float(arrays["label_summary"]["kappa_z"])
    z_mean = arrays["norm"]["z_mean"].astype(np.float64)
    z_std = arrays["norm"]["z_std"].astype(np.float64)
    if z_mean.shape != (7,) or z_std.shape != (7,) or np.any(z_std <= 0):
        raise PolicyLearningError("policy z normalization is invalid")
    graph_node_z = rows["node_z_raw"][nodes["source_global_node_id"]].astype(np.float64)
    graph_z_valid = rows["node_z_valid"][nodes["source_global_node_id"]].astype(bool)
    graph_zbar = (graph_node_z - z_mean) / z_std
    if not np.all(np.isfinite(graph_zbar[graph_z_valid])):
        raise PolicyLearningError("valid graph node z targets are non-finite")

    trial_names = rows["trial_names"].astype(str).tolist()
    graph_names = nodes["trial_names"].astype(str).tolist()
    train_names = set(arrays["split"]["train_trials"])
    if set(graph_names) != train_names:
        raise PolicyLearningError("graph_train_z trial names differ from split.json")
    graph_trial_lookup = {name: index for index, name in enumerate(graph_names)}
    query_trial_names = np.asarray([trial_names[int(tid)] for tid in rows["row_trial"]])
    is_train = np.isin(query_trial_names, list(train_names))
    if not np.array_equal(is_train, rows["train_mask"]):
        raise PolicyLearningError("rows.npz train mask differs from split.json")
    query_graph_trial = np.asarray([
        graph_trial_lookup.get(name, -1) for name in query_trial_names
    ], dtype=np.int32)
    query_phase = rows["phase"].astype(np.uint8, copy=False)
    if np.any(query_phase > 2):
        raise PolicyLearningError("rows.npz contains unsupported phase ids")

    row_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(
        zip(rows["row_trial"], rows["row_ids"]))}
    future_index = np.asarray([
        row_lookup.get((int(tid), int(row) + 5), -1)
        for tid, row in zip(rows["row_trial"], rows["row_ids"])
    ], dtype=np.int64)
    successor_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(
        zip(graph_trial, graph_row))}
    successor = np.asarray([
        successor_lookup.get((int(tid), int(row) + 5), -1)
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

    z_query = np.asarray(arrays["row_features"], dtype=np.float32)
    if z_query.shape != (len(rows["row_ids"]), 128):
        raise PolicyLearningError(f"TCN row feature shape differs: {z_query.shape}")
    neighbor_ids, neighbor_distances, nearest_same, nearest_other, workers = _nearest_indices(
        z_query, query_graph_trial, graph_features, graph_trial,
    )
    candidate_ids = neighbor_ids[:, :QUERY_NEIGHBORS]
    candidate_distances = neighbor_distances[:, :QUERY_NEIGHBORS].astype(np.float64)
    query_tolerance = np.empty(len(z_query), dtype=np.float64)
    for row in range(len(z_query)):
        nearest = neighbor_ids[row]
        if self_node[row] >= 0:
            nearest = nearest[nearest != self_node[row]]
        nearest = nearest[:TOLERANCE_NEIGHBORS]
        if len(nearest) != TOLERANCE_NEIGHBORS:
            raise PolicyLearningError(f"D(q) has fewer than 16 graph_train_z neighbors at row {row}")
        query_tolerance[row] = float(np.mean(graph_d_raw[nearest], dtype=np.float64))
    d_node = graph_d[candidate_ids].astype(np.float64)
    valid_candidates = valid_node[candidate_ids]
    zhat_bar = np.where(
        rows["mprev"].astype(bool)[:, None],
        (rows["zhat_raw"].astype(np.float64) - z_mean) / z_std,
        0.0,
    )
    query_mprev = rows["mprev"].astype(np.float64)
    rule_masks = {}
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
        rule_masks[rule] = selected

    query_action = rows["actions"].astype(np.float64)
    query_hand_p = rows["hand_p"].astype(np.float64)
    query_hand_r6 = rows["hand_r6"].astype(np.float64)
    candidate_trial = graph_trial[candidate_ids]
    candidate_phase = graph_phase[candidate_ids]
    candidate_position = graph_hand_p[candidate_ids]
    candidate_g = graph_node_z[candidate_ids, 6]
    candidate_cost = cost[candidate_ids]
    rule_results = {}
    for rule in RULES:
        mask = rule_masks[rule]
        candidate_count = mask.sum(axis=1).astype(np.int16)
        energy = candidate_cost + kappa * candidate_distances
        energy += query_mprev[:, None] * kappa_z * np.linalg.norm(
            graph_zbar[candidate_ids] - zhat_bar[:, None, :], axis=2,
        )
        energy[~mask] = np.inf
        minimum = np.min(energy, axis=1)
        shifted = np.full_like(energy, np.inf)
        np.subtract(energy, minimum[:, None], out=shifted, where=mask)
        weights = np.exp(-shifted)
        weight_sum = np.sum(weights, axis=1, keepdims=True)
        np.divide(weights, weight_sum, out=weights, where=weight_sum > 0)
        weights[~np.isfinite(weights)] = 0.0
        rule_results[rule] = _summarize_rule(
            rule, mask, weights, candidate_count, candidate_ids, candidate_cost,
            graph_zbar[candidate_ids], candidate_trial, candidate_phase, candidate_position,
            candidate_g, query_graph_trial, query_phase, query_hand_p, query_hand_r6,
            query_action, future_index, is_train, candidate_count == 64, z_mean, z_std,
        )

    old_features = np.asarray(rows["image_features"], dtype=np.float32)
    old_graph_features = np.asarray(arrays["old_features"], dtype=np.float32)
    old_nodes = arrays["old_nodes"]
    if not np.array_equal(old_nodes["trial"], nodes["trial"]) or not np.array_equal(old_nodes["row"], nodes["row"]):
        raise PolicyLearningError("old and TCN graph node order differs")
    old_step = _step_median(old_graph_features, old_nodes)
    z_step = _step_median(graph_features, nodes)
    z_nearest_other_ids = neighbor_ids[:, 0].astype(np.int64, copy=True)
    old_graph_trial = old_nodes["trial"]
    # The full top-65 list is not retained by the helper. Held-out queries have
    # no same-trial graph nodes, so their first neighbor is their nearest other.
    old_indices, old_distances, old_same, old_nearest_other, old_workers = _nearest_indices(
        old_features, query_graph_trial, old_graph_features, old_graph_trial,
    )
    old_nearest_ids = old_indices[:, 0].astype(np.int64, copy=True)
    del old_indices, old_distances, old_same
    starts, ends = _trial_bounds(trial_names)
    old_quality = _nearest_quality(rows, old_nodes, old_nearest_ids, ~is_train, starts, ends)
    z_quality = _nearest_quality(rows, nodes, z_nearest_other_ids, ~is_train, starts, ends)
    rho = {
        "Theia PCA": {
            "same_trial_step_distance_median": old_step,
            "train": _percentiles(old_nearest_other[is_train] / old_step, (10, 50, 90)),
            "held_out": _percentiles(old_nearest_other[~is_train] / old_step, (10, 50, 90)),
        },
        "TCN z": {
            "same_trial_step_distance_median": z_step,
            "train": _percentiles(nearest_other[is_train] / z_step, (10, 50, 90)),
            "held_out": _percentiles(nearest_other[~is_train] / z_step, (10, 50, 90)),
        },
    }
    summary = {
        "stage": "tcn_diag_z", "row_count": int(len(z_query)),
        "node_count": int(len(graph_features)), "train_row_count": int(is_train.sum()),
        "held_out_row_count": int((~is_train).sum()), "tau": tau, "kappa": kappa,
        "kappa_z": kappa_z, "workers": max(workers, old_workers),
        "seconds": float(time.perf_counter() - started),
        "candidate_energy": "5+C(j+)+kappa*d+m*kappa_z*norm(Zbar_j-zhatbar_t)",
        "candidate_weight": "softmax(-energy); no MAP solve; empty candidate set retained",
        "rules": rule_results,
        "nearest_feature_distance": _distance_summary(nearest_same, nearest_other, is_train, query_phase),
        "additional_metrics": {
            "rho": rho,
            "held_out_nearest_other_trial_quality": {
                "Theia PCA": old_quality, "TCN z": z_quality,
            },
        },
    }
    from boost.perception.policy_learning.candidate_diag import _markdown_section
    section = _tcn_section({**summary, "candidate_metrics_markdown": _markdown_section({
        "rules": rule_results,
        "nearest_feature_distance": _distance_summary(nearest_same, nearest_other, is_train, query_phase),
        "run": {
            "tau": tau, "kappa": kappa, "kappa_z": kappa_z, "node_count": len(graph_features),
            "row_count": len(z_query), "workers": workers, "seconds": summary["seconds"],
        },
    })})
    TEMP_DIR.mkdir(parents=True, exist_ok=False)
    with (TEMP_DIR / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    with (TEMP_DIR / "section.md").open("x", encoding="utf-8") as stream:
        stream.write(section)
    outputs = [TEMP_DIR / "summary.json", TEMP_DIR / "section.md"]
    output_hashes = {path.name: sha256_file(path) for path in outputs}
    result = {
        "stage": "tcn_diag_z", "row_count": summary["row_count"],
        "node_count": summary["node_count"], "workers": summary["workers"],
        "seconds": summary["seconds"],
    }
    write_json_once(TEMP_DIR / "done.json", {
        "stage": "tcn_diag_z", "input_sha256": input_sha, "config_sha256": config_sha,
        "inputs": input_hashes, "outputs": output_hashes, "result": result,
    })
    if DIAG_DIR.exists():
        raise PolicyLearningError(f"refusing to overwrite existing TCN diagnostic: {DIAG_DIR}")
    os.replace(TEMP_DIR, DIAG_DIR)
    return result
