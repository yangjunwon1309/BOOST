from __future__ import annotations

import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from boost.perception.object_pose_graph.common import configure_worker_threads

from .common import (
    CAMERAS, DATA_ROOT, MAX_WORKERS, OUTPUT_ROOT, ImageGraphError, check_data_root,
    load_inputs_manifest, load_json, percentiles, sha256_file, sha256_json, write_once,
)
from .embedding import _read_image_index
from .graph import BLOCK, KNN, _cost_rows, _graph_costs, _quality_phase, _r6_to_matrix
from .graph_right import _assemble_reused_inputs, _load_pca


ALPHAS = (1.0, 1.25, 1.5, 2.0)
RULES = ("gsr", "max")
FRAME_MAX_AGE_NS = 100_000_000
_BRIDGE_GSR = None


def _alpha_label(alpha: float) -> str:
    text = f"{alpha:.2f}".rstrip("0")
    return text if not text.endswith(".") else f"{text}0"


def _row_metadata(trial_names: list[str], time_align: dict, expected_rows: int) -> dict:
    row_trial, row_ids, row_times = [], [], []
    trial_sizes, starts, ends = [], [], []
    for tid, trial in enumerate(trial_names):
        state_path = OUTPUT_ROOT / "hand_pose" / Path(trial).with_suffix(".npz")
        with np.load(state_path) as state:
            times = state["recorded_monotonic_ns"].astype(np.int64, copy=True)
            row_valid = state["row_valid"].astype(bool, copy=True)
        starts.append(int(times[0]))
        ends.append(int(times[-1]))
        trial_sizes.append(len(times))
        camera_valid = []
        frame_index = _read_image_index(DATA_ROOT / trial / "images_index.csv")
        for camera in CAMERAS:
            offset = int(time_align["per_trial"][trial][camera]["offset_ns"])
            frames = frame_index[camera]
            sequence = np.asarray([entry["frame_sequence"] for entry in frames], dtype=np.int64)
            capture = np.asarray([entry["capture_monotonic_time_ns"] for entry in frames], dtype=np.int64)
            host_time = capture + offset
            order = np.lexsort((sequence, host_time))
            sorted_time = host_time[order]
            selected = np.searchsorted(sorted_time, times, side="right") - 1
            timed = selected >= 0
            selected_safe = np.maximum(selected, 0)
            age = times - sorted_time[selected_safe]
            timed &= (age >= 0) & (age <= FRAME_MAX_AGE_NS)
            camera_valid.append(timed)
        eligible = np.flatnonzero(row_valid & np.logical_and.reduce(camera_valid))
        row_trial.append(np.full(len(eligible), tid, dtype=np.int32))
        row_ids.append(eligible.astype(np.int64))
        row_times.append(times[eligible])
    row_count = int(sum(map(len, row_ids)))
    if row_count != int(expected_rows):
        raise ImageGraphError(f"row links from cached time offsets yielded {row_count}; expected {expected_rows}")
    return {
        "row_trial": np.concatenate(row_trial), "row_ids": np.concatenate(row_ids),
        "row_times": np.concatenate(row_times), "trial_names": np.asarray(trial_names),
        "trial_sizes": np.asarray(trial_sizes, dtype=np.int64),
        "trial_start_ns": np.asarray(starts, dtype=np.int64), "trial_end_ns": np.asarray(ends, dtype=np.int64),
    }


def _build_features_and_knn() -> dict:
    check_data_root()
    manifest, manifest_sha = load_inputs_manifest()
    root = OUTPUT_ROOT / "graph_gsr"
    feature_path, knn_path = root / "features.npy", root / "knn_M16.npz"
    if knn_path.exists():
        raise ImageGraphError("graph_gsr KNN output already exists; refusing to rerun")
    resume_features = feature_path.is_file()
    for name in ("I1.done.json", "I2.done.json", "I3.done.json"):
        if not (OUTPUT_ROOT / name).is_file():
            raise ImageGraphError(f"completed input stage missing: {name}")
    required = [OUTPUT_ROOT / "graph/nodes.npz", OUTPUT_ROOT / "graph/time_align.json"]
    for camera in CAMERAS:
        required.append(OUTPUT_ROOT / "graph" / f"pca_{camera}.npz")
    for path in required:
        if not path.is_file():
            raise ImageGraphError(f"shared graph artifact missing: {path}")
    with np.load(OUTPUT_ROOT / "graph/nodes.npz") as saved:
        old_nodes = {key: saved[key].copy() for key in saved.files}
    pca = _load_pca()
    time_align = load_json(OUTPUT_ROOT / "graph/time_align.json")
    arrays = _assemble_reused_inputs(old_nodes, pca, time_align, manifest)
    node_count = len(old_nodes["row"])
    if node_count == 0 or len(old_nodes["trial_names"]) != manifest["trial_count"]:
        raise ImageGraphError(f"shared graph node/trial metadata is incomplete: {node_count} nodes")

    node_feature_blocks, row_feature_blocks = [], []
    camera_centers = {}
    for camera in CAMERAS:
        node_projection = arrays["node_camera"][camera]
        row_projection = arrays["row_camera"][camera]
        center = np.mean(node_projection, axis=0, dtype=np.float64).astype(np.float32)
        camera_centers[camera] = center
        node_feature_blocks.append((node_projection - center).astype(np.float32))
        row_feature_blocks.append((row_projection - center).astype(np.float32))
    features = np.concatenate(node_feature_blocks, axis=1).astype(np.float32)
    row_features = np.concatenate(row_feature_blocks, axis=1).astype(np.float32)
    if features.shape != (node_count, 192):
        raise ImageGraphError(f"GSR feature shape differs from shared graph nodes ({node_count},192): {features.shape}")
    if row_features.shape[0] != int(time_align["row_valid_and_all_three_cameras_linked_rows"]):
        raise ImageGraphError("row feature count differs from cached time alignment")

    neighbors = np.empty((len(features), KNN), dtype=np.int64)
    neighbor_distances = np.empty((len(features), KNN), dtype=np.float32)
    for lo in range(0, len(features), BLOCK):
        hi = min(len(features), lo + BLOCK)
        distances = cdist(features[lo:hi].astype(np.float32), features.astype(np.float32), metric="euclidean").astype(np.float32)
        distances[np.arange(hi - lo), np.arange(lo, hi)] = np.inf
        picked = np.argpartition(distances, KNN - 1, axis=1)[:, :KNN]
        picked_distances = np.take_along_axis(distances, picked, axis=1)
        sorted_order = np.argsort(picked_distances, axis=1, kind="stable")
        neighbors[lo:hi] = np.take_along_axis(picked, sorted_order, axis=1)
        neighbor_distances[lo:hi] = np.take_along_axis(picked_distances, sorted_order, axis=1)

    metadata = _row_metadata(
        [str(name) for name in old_nodes["trial_names"]], time_align,
        int(time_align["row_valid_and_all_three_cameras_linked_rows"]),
    )
    sample_rng = np.random.default_rng(0)
    sample_count = min(5000, len(row_features))
    sample = np.sort(sample_rng.choice(len(row_features), size=sample_count, replace=False))
    tau_distances = []
    for lo in range(0, len(sample), 64):
        ids = sample[lo:lo + 64]
        distances = cdist(row_features[ids].astype(np.float32), row_features.astype(np.float32), metric="euclidean").astype(np.float32)
        distances[metadata["row_trial"][ids, None] == metadata["row_trial"][None, :]] = np.inf
        tau_distances.extend(np.partition(distances, KNN - 1, axis=1)[:, KNN - 1].tolist())
    row_lookup = {(int(tid), int(row)): idx for idx, (tid, row) in enumerate(zip(metadata["row_trial"], metadata["row_ids"]))}
    candidate_rows, kappas = [], []
    for tid, row in zip(metadata["row_trial"], metadata["row_ids"]):
        next_row = int(row) + 5
        left, right = row_lookup.get((int(tid), int(row))), row_lookup.get((int(tid), next_row))
        if left is not None and right is not None:
            candidate_rows.append((int(tid), int(row)))
            distance = float(np.linalg.norm(row_features[left] - row_features[right]))
            if distance > 0:
                kappas.append(5.0 / distance)
    shared_tau_kappa = {
        "tau_cross_trial_16th_neighbor_p90": float(np.percentile(tau_distances, 90)) if tau_distances else None,
        "kappa_median_5_over_f_delta_5": float(np.median(kappas)) if kappas else None,
        "tau_sample_count": len(sample), "candidate_count": len(candidate_rows),
    }
    root.mkdir(parents=True, exist_ok=True)
    if resume_features:
        saved_features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
        if (saved_features.shape != features.shape or saved_features.dtype != features.dtype
                or not np.array_equal(saved_features, features)):
            raise ImageGraphError(
                "partial graph_gsr features.npy differs from the recomputed input features"
            )
    else:
        write_once(feature_path, lambda stream: np.save(stream, features, allow_pickle=False))
    common_signature = {
        "inputs_manifest_sha256": manifest_sha,
        "source_sha256": {
            "I3.done.json": sha256_file(OUTPUT_ROOT / "I3.done.json"),
            "graph_right/nodes.npz": sha256_file(OUTPUT_ROOT / "graph_right/nodes.npz"),
            "graph/time_align.json": sha256_file(OUTPUT_ROOT / "graph/time_align.json"),
            **{f"graph/pca_{camera}.npz": sha256_file(OUTPUT_ROOT / "graph" / f"pca_{camera}.npz") for camera in CAMERAS},
        },
        "camera_center": {camera: camera_centers[camera].tolist() for camera in CAMERAS},
        "feature_dim": int(features.shape[1]), "knn_M": KNN, "block_size": BLOCK,
    }
    def save_knn(stream):
        np.savez_compressed(
            stream, indices=neighbors, distances=neighbor_distances,
            tau_cross_trial_16th_neighbor_p90=np.asarray(shared_tau_kappa["tau_cross_trial_16th_neighbor_p90"]),
            kappa_median_5_over_f_delta_5=np.asarray(shared_tau_kappa["kappa_median_5_over_f_delta_5"]),
            tau_sample_count=np.asarray(shared_tau_kappa["tau_sample_count"], dtype=np.int64),
            candidate_count=np.asarray(shared_tau_kappa["candidate_count"], dtype=np.int64),
            row_count=np.asarray(len(metadata["row_ids"]), dtype=np.int64),
            node_count=np.asarray(len(features), dtype=np.int64),
            signature=np.asarray(json.dumps(common_signature, sort_keys=True)),
        )
    write_once(knn_path, save_knn)
    return {
        "stage": "GSR-common", "node_count": len(features), "row_count": len(metadata["row_ids"]),
        "feature_shape": list(features.shape), "feature_dtype": str(features.dtype),
        "knn_shape": list(neighbors.shape), "knn_block_size": BLOCK,
        "tau_kappa": shared_tau_kappa, "wall_time_s": None,
    }


def run_common() -> dict:
    started = time.monotonic()
    result = _build_features_and_knn()
    result["wall_time_s"] = time.monotonic() - started
    return result


def _load_row_metadata(trial_names: list[str], time_align: dict) -> dict:
    manifest, _ = load_inputs_manifest()
    i1 = load_json(OUTPUT_ROOT / "I1.done.json")["result"]
    for camera in CAMERAS:
        if int(i1["camera"][camera]["decode_failed_count"]) != 0:
            raise ImageGraphError(f"cached I1 contains failed frames for {camera}; row validity needs rebuilding")
    row_trial, row_ids = [], []
    row_times, starts, ends, sizes = [], [], [], []
    for tid, trial in enumerate(trial_names):
        if trial not in manifest["trials"]:
            raise ImageGraphError(f"shared graph trial not in P0 manifest: {trial}")
        with np.load(OUTPUT_ROOT / "hand_pose" / Path(trial).with_suffix(".npz")) as state:
            times = state["recorded_monotonic_ns"].astype(np.int64, copy=True)
            row_valid = state["row_valid"].astype(bool, copy=True)
        starts.append(int(times[0]))
        ends.append(int(times[-1]))
        sizes.append(len(times))
        frames = _read_image_index(DATA_ROOT / trial / "images_index.csv")
        valid_camera = []
        for camera in CAMERAS:
            offset = int(time_align["per_trial"][trial][camera]["offset_ns"])
            sequence = np.asarray([entry["frame_sequence"] for entry in frames[camera]], dtype=np.int64)
            capture = np.asarray([entry["capture_monotonic_time_ns"] for entry in frames[camera]], dtype=np.int64)
            host = capture + offset
            order = np.lexsort((sequence, host))
            sorted_host = host[order]
            selected = np.searchsorted(sorted_host, times, side="right") - 1
            timed = selected >= 0
            safe = np.maximum(selected, 0)
            age = times - sorted_host[safe]
            timed &= (age >= 0) & (age <= FRAME_MAX_AGE_NS)
            valid_camera.append(timed)
        eligible = np.flatnonzero(row_valid & np.logical_and.reduce(valid_camera))
        row_trial.append(np.full(len(eligible), tid, dtype=np.int32))
        row_ids.append(eligible.astype(np.int64))
        row_times.append(times[eligible])
    expected = int(time_align["row_valid_and_all_three_cameras_linked_rows"])
    if sum(map(len, row_ids)) != expected:
        raise ImageGraphError(f"cached camera offsets linked {sum(map(len,row_ids))} rows; expected {expected}")
    return {
        "row_trial": np.concatenate(row_trial), "row_ids": np.concatenate(row_ids),
        "row_times": np.concatenate(row_times), "trial_names": np.asarray(trial_names),
        "trial_sizes": np.asarray(sizes, dtype=np.int64),
        "trial_start_ns": np.asarray(starts, dtype=np.int64), "trial_end_ns": np.asarray(ends, dtype=np.int64),
    }


def _local_tolerances(features: np.ndarray, neighbors: np.ndarray, nodes: dict) -> tuple[np.ndarray, np.ndarray]:
    trial, order = nodes["trial"], nodes["node_order"]
    raw = np.zeros(len(features), dtype=np.float32)
    for tid in np.unique(trial):
        ids = np.flatnonzero(trial == tid)
        ids = ids[np.argsort(order[ids], kind="stable")]
        for position, idx in enumerate(ids):
            distances = []
            if position:
                distances.append(float(np.linalg.norm(features[idx] - features[ids[position - 1]])))
            if position + 1 < len(ids):
                distances.append(float(np.linalg.norm(features[idx] - features[ids[position + 1]])))
            raw[idx] = max(distances)
    smooth = np.mean(raw[neighbors], axis=1, dtype=np.float32).astype(np.float32)
    return raw, smooth


def _bridge_worker_init(features, tolerance, trial, order, rule, alpha):
    global _BRIDGE_GSR
    _BRIDGE_GSR = (features, tolerance, trial, order, rule, alpha)
    configure_worker_threads()


def _bridge_block(task: tuple[int, int]) -> dict:
    features, tolerance, trial, order, rule, alpha = _BRIDGE_GSR
    lo, hi = task
    n = len(trial)
    pairs, ratios = [], []
    for jl in range(lo, n, BLOCK):
        jh = min(n, jl + BLOCK)
        distances = cdist(features[lo:hi].astype(np.float32), features[jl:jh].astype(np.float32), metric="euclidean").astype(np.float32)
        valid = np.arange(lo, hi)[:, None] < np.arange(jl, jh)[None, :]
        same = trial[lo:hi, None] == trial[None, jl:jh]
        consecutive = same & (np.abs(order[lo:hi, None] - order[None, jl:jh]) == 1)
        valid &= ~consecutive
        if rule == "gsr":
            base = np.minimum(tolerance[lo:hi, None], tolerance[None, jl:jh])
        else:
            base = np.maximum(tolerance[lo:hi, None], tolerance[None, jl:jh])
        valid &= distances < alpha * base
        ii, jj = np.nonzero(valid)
        if len(ii):
            left, right = lo + ii, jl + jj
            pairs.append(np.column_stack((left, right)).astype(np.int64, copy=False))
            ratios.append((distances[ii, jj] / base[ii, jj]).astype(np.float32, copy=False))
    return {
        "pairs": np.concatenate(pairs) if pairs else np.zeros((0, 2), dtype=np.int64),
        "ratios": np.concatenate(ratios) if ratios else np.zeros(0, dtype=np.float32),
    }


def _bridge_graph(features: np.ndarray, tolerance: np.ndarray, trial: np.ndarray,
                  node_order: np.ndarray, rule: str, alpha: float) -> tuple[np.ndarray, np.ndarray, int]:
    n = len(trial)
    bounds = [(lo, min(n, lo + BLOCK)) for lo in range(0, n, BLOCK)]
    workers = min(MAX_WORKERS, len(bounds))
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx, initializer=_bridge_worker_init,
        initargs=(features, tolerance, trial, node_order, rule, alpha),
    ) as pool:
        blocks = list(pool.map(_bridge_block, bounds, chunksize=1))
    pair_parts = [part["pairs"] for part in blocks if len(part["pairs"])]
    ratio_parts = [part["ratios"] for part in blocks if len(part["ratios"])]
    pairs = np.concatenate(pair_parts) if pair_parts else np.zeros((0, 2), dtype=np.int64)
    ratios = np.concatenate(ratio_parts) if ratio_parts else np.zeros(0, dtype=np.float32)
    if len(pairs):
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        pairs, ratios = pairs[order], ratios[order]
    return pairs, ratios, workers


def _brute_check(features: np.ndarray, tolerance: np.ndarray, trial: np.ndarray,
                 node_order: np.ndarray, pairs: np.ndarray, rule: str, alpha: float) -> dict:
    sample = np.sort(np.random.default_rng(0).choice(len(trial), size=min(500, len(trial)), replace=False))
    exact = set()
    for a_idx, i0 in enumerate(sample):
        i = int(i0)
        for j0 in sample[a_idx + 1:]:
            j = int(j0)
            if trial[i] == trial[j] and abs(int(node_order[i] - node_order[j])) == 1:
                continue
            distance = float(np.linalg.norm(features[i] - features[j]))
            base = min(float(tolerance[i]), float(tolerance[j])) if rule == "gsr" else max(float(tolerance[i]), float(tolerance[j]))
            if distance < alpha * base:
                exact.add((i, j))
    selected = set(sample.tolist())
    blocked = {tuple(map(int, pair)) for pair in pairs if int(pair[0]) in selected and int(pair[1]) in selected}
    return {
        "sample_nodes": len(sample), "sample_pairs": len(sample) * (len(sample) - 1) // 2,
        "brute_force_bridge_count": len(exact), "block_bridge_count": len(blocked),
        "exact_match": exact == blocked,
    }


def _row_costs_unchecked(arrays: dict, node_cost: np.ndarray):
    records, candidate_trial, candidate_row = [], [], []
    own, cost, starts, lengths = [], [], {}, {}
    for tid in np.unique(arrays["row_trial"]):
        ridx = np.flatnonzero(arrays["row_trial"] == tid)
        nidx = np.flatnonzero(arrays["node_trial"] == tid)
        nidx = nidx[np.argsort(arrays["node_row"][nidx], kind="stable")]
        rows = arrays["row_ids"][ridx]
        node_rows = arrays["node_row"][nidx]
        goal_row = int(node_rows[-1])
        row_cost = np.full(len(rows), np.inf, dtype=np.float64)
        for index, row_value in enumerate(rows):
            row = int(row_value)
            position = int(np.searchsorted(node_rows, row, side="left"))
            if row > goal_row or position >= len(nidx):
                value = 0.0
            else:
                node = int(nidx[position])
                value = min(float(goal_row - row), float(node_cost[node] + node_rows[position] - row))
            row_cost[index] = value
            own.append(float(goal_row - row))
            cost.append(float(value))
            records.append((int(tid), row, float(value)))
        trial_name = str(arrays["trial_names"][int(tid)])
        lengths[trial_name] = int(arrays["trial_sizes"][int(tid)])
        if len(rows):
            starts[trial_name] = float(row_cost[0])
        available = set(map(int, rows))
        for row in rows:
            if int(row) + 5 in available:
                candidate_trial.append(int(tid))
                candidate_row.append(int(row))
    dtype = np.dtype([("trial_id", "<i4"), ("row", "<i8"), ("cost", "<f8")])
    costs_array = np.asarray(records, dtype=dtype)
    own_array, cost_array = np.asarray(own), np.asarray(cost)
    stats = {
        "valid_row_count": len(records),
        "all_costs_finite": bool(np.all(np.isfinite(cost_array))),
        "all_costs_le_own": bool(np.all(cost_array <= own_array)),
        "C_lt_C_own_fraction": float(np.mean(cost_array < own_array)) if len(cost_array) else None,
        "shortening_p50_p90": percentiles(own_array - cost_array, (50, 90)),
        "C_start_by_trial": starts, "trial_length_by_trial": lengths,
        "C_start_over_trial_length_median": float(np.median([
            value / max(1, lengths[name] - 1) for name, value in starts.items()
        ])) if starts else None,
    }
    return costs_array, np.asarray(candidate_trial, dtype=np.int32), np.asarray(candidate_row, dtype=np.int64), stats


def _independent_measurements(nodes: dict, pairs: np.ndarray, trial_start_ns: np.ndarray,
                              trial_end_ns: np.ndarray, *, random_count: int = 10000) -> dict:
    trial = nodes["trial"].astype(np.int32)
    phase = _quality_phase(nodes["phase"])
    rotation = np.asarray([_r6_to_matrix(value) for value in nodes["right_hand_R6"]])
    cross = pairs[trial[pairs[:, 0]] != trial[pairs[:, 1]]] if len(pairs) else np.zeros((0, 2), dtype=np.int64)
    rng = np.random.default_rng(0)
    random_pairs, seen = [], set()
    attempts = 0
    while len(random_pairs) < random_count and attempts < random_count * 20:
        attempts += 1
        a = int(rng.integers(0, len(trial)))
        candidates = np.flatnonzero(trial != trial[a])
        b = int(rng.choice(candidates))
        key = (min(a, b), max(a, b))
        if key not in seen:
            seen.add(key)
            random_pairs.append((a, b))
    if len(random_pairs) != random_count:
        raise ImageGraphError(f"could not sample {random_count} unique random cross-trial pairs")
    random_pairs = np.asarray(random_pairs, dtype=np.int64)

    def measure(values: np.ndarray) -> dict:
        if len(values) == 0:
            return {
                "count": 0, "phase_match_fraction": None,
                "right_hand_position_difference_mm_p50_p90": [None, None],
                "right_hand_rotation_difference_deg_p50_p90": [None, None],
                "right_gripper_q_difference_rad_p50_p90": [None, None],
                "progress_difference_p50_p90": [None, None], "error_fraction": None,
            }
        a, b = values[:, 0], values[:, 1]
        pos_mm = np.linalg.norm(nodes["right_hand_p"][a] - nodes["right_hand_p"][b], axis=1) * 1000.0
        relative = np.matmul(np.swapaxes(rotation[a], 1, 2), rotation[b])
        rot_deg = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)))
        q_diff = np.abs(nodes["right_gripper_q"][a] - nodes["right_gripper_q"][b])
        ta, tb = trial[a], trial[b]
        progress_a = (nodes["node_times"][a] - trial_start_ns[ta]) / np.maximum(1, trial_end_ns[ta] - trial_start_ns[ta])
        progress_b = (nodes["node_times"][b] - trial_start_ns[tb]) / np.maximum(1, trial_end_ns[tb] - trial_start_ns[tb])
        phase_mismatch = phase[a] != phase[b]
        return {
            "count": len(values), "phase_match_fraction": float(np.mean(~phase_mismatch)),
            "right_hand_position_difference_mm_p50_p90": percentiles(pos_mm, (50, 90)),
            "right_hand_rotation_difference_deg_p50_p90": percentiles(rot_deg, (50, 90)),
            "right_gripper_q_difference_rad_p50_p90": percentiles(q_diff, (50, 90)),
            "progress_difference_p50_p90": percentiles(np.abs(progress_a - progress_b), (50, 90)),
            "error_fraction": float(np.mean(phase_mismatch | (pos_mm > 100.0))),
        }

    return {"cross_trial_bridges": measure(cross), "random_other_trial_pairs": measure(random_pairs),
            "random_pair_count": len(random_pairs)}


def _phase_matrix(nodes: dict, pairs: np.ndarray) -> list[list[int]]:
    result = np.zeros((3, 3), dtype=np.int64)
    if not len(pairs):
        return result.tolist()
    cross = pairs[nodes["trial"][pairs[:, 0]] != nodes["trial"][pairs[:, 1]]]
    phases = _quality_phase(nodes["phase"])
    for i, j in cross:
        a, b = int(phases[i]), int(phases[j])
        result[a, b] += 1
        if a != b:
            result[b, a] += 1
    return result.tolist()


def _bridge_stats(pairs: np.ndarray, ratios: np.ndarray, node_trial: np.ndarray,
                  exact: dict, workers: int, alpha: float) -> dict:
    cross = [(int(i), int(j)) for i, j in pairs if node_trial[i] != node_trial[j]]
    cross_nodes = {v for i, j in cross for v in (i, j)}
    return {
        "bridge_count": len(pairs),
        "same_trial_bridge_count": int(len(pairs) - len(cross)),
        "cross_trial_bridge_count": len(cross),
        "cross_trial_bridge_node_fraction": float(len(cross_nodes) / max(1, len(node_trial))),
        "trial_pair_count": int(len({tuple(sorted((int(node_trial[i]), int(node_trial[j])))) for i, j in cross})),
        "distance_over_tolerance_p50_p90_max": percentiles(ratios, (50, 90, 100)),
        "sample_validation": exact, "worker_count": workers, "block_size": BLOCK,
        "alpha": float(alpha),
    }


def _inequality_check(features: np.ndarray, tolerance: np.ndarray, pairs: np.ndarray,
                      rule: str, alpha: float) -> bool:
    for lo in range(0, len(pairs), 100_000):
        current = pairs[lo:lo + 100_000]
        distances = np.linalg.norm(features[current[:, 0]] - features[current[:, 1]], axis=1)
        if rule == "gsr":
            base = np.minimum(tolerance[current[:, 0]], tolerance[current[:, 1]])
        else:
            base = np.maximum(tolerance[current[:, 0]], tolerance[current[:, 1]])
        if not np.all(distances < alpha * base):
            return False
    return True


def _run_graph(rule: str, alpha: float) -> dict:
    started = time.monotonic()
    check_data_root()
    if rule not in RULES or alpha not in ALPHAS:
        raise ImageGraphError(f"unsupported graph_gsr configuration: {rule}/{alpha}")
    root = OUTPUT_ROOT / "graph_gsr"
    label = f"{rule}_a{_alpha_label(alpha)}"
    output = root / label
    if output.exists():
        raise ImageGraphError(f"graph_gsr output already exists; refusing rerun: {output}")
    feature_path, knn_path = root / "features.npy", root / "knn_M16.npz"
    if not feature_path.is_file() or not knn_path.is_file():
        raise ImageGraphError("GSR common features and kNN must be complete before graph stages")
    features = np.load(feature_path, allow_pickle=False)
    with np.load(knn_path) as saved:
        neighbors = saved["indices"].astype(np.int64, copy=True)
        shared_tau_kappa = {
            "tau_cross_trial_16th_neighbor_p90": float(saved["tau_cross_trial_16th_neighbor_p90"]),
            "kappa_median_5_over_f_delta_5": float(saved["kappa_median_5_over_f_delta_5"]),
            "tau_sample_count": int(saved["tau_sample_count"]),
            "candidate_count": int(saved["candidate_count"]),
        }
    with np.load(OUTPUT_ROOT / "graph_right/nodes.npz") as saved:
        nodes = {key: saved[key].copy() for key in saved.files}
    time_align = load_json(OUTPUT_ROOT / "graph/time_align.json")
    if features.shape != (len(nodes["row"]), 192):
        raise ImageGraphError(f"cached GSR feature/node shape mismatch: {features.shape}")
    raw, tolerance = _local_tolerances(features, neighbors, nodes)
    pairs, ratios, workers = _bridge_graph(features, tolerance, nodes["trial"], nodes["node_order"], rule, alpha)
    exact = _brute_check(features, tolerance, nodes["trial"], nodes["node_order"], pairs, rule, alpha)
    inequality_ok = _inequality_check(features, tolerance, pairs, rule, alpha)
    row_meta = _load_row_metadata([str(name) for name in nodes["trial_names"]], time_align)
    graph, node_cost, goals = _graph_costs({"node_row": nodes["row"], "node_trial": nodes["trial"]}, pairs)
    cost_rows, candidate_trial, candidate_row, cost_stats = _row_costs_unchecked({
        **row_meta, "node_trial": nodes["trial"], "node_row": nodes["row"],
    }, node_cost)
    cost_ok = cost_stats["all_costs_finite"] and cost_stats["all_costs_le_own"]
    component_count, labels = connected_components(graph, directed=False, return_labels=True)
    sizes = np.bincount(labels, minlength=component_count)
    bridge_stats = _bridge_stats(pairs, ratios, nodes["trial"], exact, workers, alpha)
    independent = _independent_measurements(
        {"trial": nodes["trial"], "phase": nodes["phase"], "right_hand_R6": nodes["right_hand_R6"],
         "right_hand_p": nodes["right_hand_p"], "right_gripper_q": nodes["right_gripper_q"],
         "node_times": nodes["node_times"]}, pairs,
        row_meta["trial_start_ns"], row_meta["trial_end_ns"],
    )
    phase_matrix = _phase_matrix(nodes, pairs)
    hard_checks = {
        "block_matches_double_loop_500": bool(exact["exact_match"]),
        "all_bridges_satisfy_rule": bool(inequality_ok),
        "all_row_costs_finite": bool(cost_stats["all_costs_finite"]),
        "all_row_costs_le_own": bool(cost_stats["all_costs_le_own"]),
    }
    status = "passed" if all(hard_checks.values()) else "failed"
    bridge_stats["connected_component_count"] = int(component_count)
    bridge_stats["largest_component_size"] = int(sizes.max()) if len(sizes) else 0
    result = {
        "stage": "GSR-graph", "rule": rule, "alpha": float(alpha), "label": label,
        "status": status, "node_count": int(len(features)), "trial_count": int(len(nodes["trial_names"])),
        "bridge_stats": bridge_stats, "row_cost": cost_stats,
        "tau_kappa": shared_tau_kappa, "independent_validation": independent,
        "phase_cross_trial_matrix": phase_matrix, "hard_checks": hard_checks,
        "goal_count": int(len(goals)), "wall_time_s": time.monotonic() - started,
    }
    root.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    try:
        write_once(output / "D_raw.npy", lambda stream: np.save(stream, raw, allow_pickle=False))
        write_once(output / "D.npy", lambda stream: np.save(stream, tolerance, allow_pickle=False))
        from scipy.sparse import save_npz
        write_once(output / "edges_csr.npz", lambda stream: save_npz(stream, graph))
        write_once(output / "cost_rows.npy", lambda stream: np.save(stream, cost_rows, allow_pickle=False))
        write_once(output / "candidates.npz", lambda stream: np.savez_compressed(
            stream, trial=candidate_trial, row=candidate_row))
        signature = {
            "common_features_sha256": sha256_file(feature_path),
            "common_knn_sha256": sha256_file(knn_path),
            "source_time_align_sha256": sha256_file(OUTPUT_ROOT / "graph/time_align.json"),
            "parameters_sha256": sha256_json({"rule": rule, "alpha": alpha, "M": KNN, "block": BLOCK,
                                               "strict_inequality": True, "exclude_consecutive_nodes": True}),
        }
        payload = {"signature": signature, "status": status, "result": result,
                   "hard_checks": hard_checks, "shared_tau_kappa": shared_tau_kappa}
        write_once(output / "tau_kappa.json", lambda stream: stream.write(
            (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()))
    except Exception:
        raise
    return result


def run_graph(rule: str, alpha: float) -> dict:
    return _run_graph(rule, alpha)
