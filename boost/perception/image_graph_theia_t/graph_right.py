from __future__ import annotations

import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from scipy.spatial.distance import cdist

from boost.perception.object_pose_graph.common import configure_worker_threads

from .common import (
    CAMERAS, DATA_ROOT, MAX_WORKERS, OUTPUT_ROOT, ImageGraphError, check_data_root,
    git_commit, load_inputs_manifest, load_json, percentiles, sha256_file, sha256_json,
)
from .embedding import _read_image_index
from .graph import KNN, BLOCK, _cost_rows, _graph_costs, _quality_phase, _r6, _r6_to_matrix, _rot_d


COMPONENTS_RIGHT = (
    "right_gripper", "head", "left_wrist", "right_wrist", "right_hand_pos", "right_hand_rot",
)
EARLY_ORDER_RIGHT = (4, 3, 1, 2, 0, 5)
EPS_GRIP = 0.24
EPS_HAND_POS = 0.003
EPS_HAND_ROT = math.radians(3.0)
FRAME_MAX_AGE_NS = 100_000_000
_BRIDGE_RIGHT = None


def _component_distances(a: list[np.ndarray], b: list[np.ndarray]) -> list[np.ndarray]:
    distances = [None] * len(COMPONENTS_RIGHT)
    distances[0] = np.abs(a[0][:, None, :] - b[0][None, :, :])[..., 0]
    for component in (1, 2, 3, 4):
        distances[component] = np.linalg.norm(a[component][:, None, :] - b[component][None, :, :], axis=-1)
    distances[5] = _rot_d(a[5], b[5])
    return distances


def _normalize_components(node_components: list[np.ndarray], row_components: list[np.ndarray]):
    means, stds, dims, normalized_nodes, normalized_rows = [], [], [], [], []
    for node_values, row_values in zip(node_components, row_components):
        mu = np.mean(node_values, axis=0, dtype=np.float64)
        sigma = np.std(node_values, axis=0, dtype=np.float64)
        sigma[sigma < 1e-8] = 1.0
        dim = node_values.shape[1]
        normalized_nodes.append(((node_values - mu) / sigma / math.sqrt(dim)).astype(np.float32))
        normalized_rows.append(((row_values - mu) / sigma / math.sqrt(dim)).astype(np.float32))
        means.append(mu)
        stds.append(sigma)
        dims.append(dim)
    return (
        np.concatenate(normalized_nodes, axis=1), np.concatenate(normalized_rows, axis=1),
        np.concatenate(means), np.concatenate(stds), np.asarray(dims, dtype=np.int32),
    )


def _project_pca(raw: np.ndarray, stats: dict) -> np.ndarray:
    z = ((raw.astype(np.float32) - stats["mean"]) / stats["std"]).astype(np.float32)
    # The saved component basis is reused. PCA's centering vector is constant across
    # samples and is removed by the node-wise component normalization below.
    return (z @ stats["components"].T).astype(np.float32)


def _load_pca() -> dict:
    result = {}
    for camera in CAMERAS:
        path = OUTPUT_ROOT / "graph" / f"pca_{camera}.npz"
        if not path.is_file():
            raise ImageGraphError(f"shared camera PCA is missing: {path}")
        with np.load(path) as saved:
            result[camera] = {key: saved[key].copy() for key in ("mean", "std", "components", "explained_variance_ratio_sum")}
        if result[camera]["components"].shape != (64, 768):
            raise ImageGraphError(f"unexpected saved PCA shape for {camera}: {result[camera]['components'].shape}")
    return result


def _link_rows(source: Path, row_times: np.ndarray, camera: str, offset_ns: int, pooled: np.ndarray):
    frames = _read_image_index(source / "images_index.csv")[camera]
    if not frames:
        raise ImageGraphError(f"no indexed frames: {source.name}/{camera}")
    sequence = np.asarray([frame["frame_sequence"] for frame in frames], dtype=np.int64)
    capture_ns = np.asarray([frame["capture_monotonic_time_ns"] for frame in frames], dtype=np.int64)
    host_ns = capture_ns + int(offset_ns)
    order = np.lexsort((sequence, host_ns))
    host_sorted, sequence_sorted = host_ns[order], sequence[order]
    selected = np.searchsorted(host_sorted, row_times, side="right") - 1
    timed = selected >= 0
    selected_safe = np.maximum(selected, 0)
    age_ns = row_times - host_sorted[selected_safe]
    timed &= (age_ns >= 0) & (age_ns <= FRAME_MAX_AGE_NS)
    embed_sequence = np.asarray(pooled["sequence"], dtype=np.int64)
    embed_lookup = {int(seq): idx for idx, seq in enumerate(embed_sequence)}
    try:
        frame_indices = np.asarray([embed_lookup[int(seq)] for seq in sequence], dtype=np.int64)
    except KeyError as exc:
        raise ImageGraphError(f"I1 output lacks indexed frame {source.name}/{camera}: {exc}") from exc
    raw_features = pooled["features"]
    feature_valid = np.all(np.isfinite(raw_features[frame_indices]), axis=1)
    valid = timed.copy()
    valid[timed] &= feature_valid[order[selected_safe[timed]]]
    linked_sequence = np.full(len(row_times), -1, dtype=np.int64)
    linked_sequence[valid] = sequence_sorted[selected_safe[valid]]
    return linked_sequence, valid


def _assemble_reused_inputs(old_nodes: dict, pca: dict, time_align: dict, manifest: dict) -> dict:
    trial_names = [str(name) for name in old_nodes["trial_names"]]
    expected_trials = sorted(manifest["trials"])
    if trial_names != expected_trials:
        raise ImageGraphError("shared I3 node trial order differs from the P0 manifest")
    node_trial = old_nodes["trial"].astype(np.int32, copy=True)
    node_row = old_nodes["row"].astype(np.int64, copy=True)
    node_order = np.empty(len(node_row), dtype=np.int64)
    for tid in range(len(trial_names)):
        ids = np.flatnonzero(node_trial == tid)
        order = np.argsort(node_row[ids], kind="stable")
        if not np.array_equal(ids, ids[order]):
            raise ImageGraphError(f"shared node order is not trial/row sorted: {trial_names[tid]}")
        node_order[ids] = np.arange(len(ids), dtype=np.int64)

    node_camera_parts = {camera: [] for camera in CAMERAS}
    row_camera_parts = {camera: [] for camera in CAMERAS}
    node_times_parts, row_times_parts = [], []
    row_trial_parts, row_id_parts, row_phase_parts = [], [], []
    row_grip_parts, row_hand_pos_parts, row_hand_r6_parts = [], [], []
    row_sizes, starts, ends = [], [], []
    node_phase = old_nodes["phase"].copy()
    node_grip = old_nodes["grip_q"][:, 1:2].astype(np.float64, copy=True)
    node_hand_pos = old_nodes["right_hand_p"].astype(np.float64, copy=True)
    node_hand_r6 = old_nodes["right_hand_R6"].astype(np.float64, copy=True)
    for tid, trial in enumerate(trial_names):
        source = DATA_ROOT / trial
        state_path = OUTPUT_ROOT / "hand_pose" / Path(trial).with_suffix(".npz")
        embed_path = OUTPUT_ROOT / "emb" / Path(trial).with_suffix(".npz")
        if not state_path.is_file() or not embed_path.is_file():
            raise ImageGraphError(f"reused I1/I2 artifact missing: {trial}")
        table = pd.read_csv(source / "data.csv")
        with np.load(state_path) as state:
            row_times = state["recorded_monotonic_ns"].astype(np.int64, copy=True)
            row_valid = state["row_valid"].astype(bool, copy=True)
            phase = state["phase"].copy()
            hand_pos = state["right_p"].astype(np.float64, copy=True)
            hand_r6 = _r6(state["right_R"].astype(np.float64, copy=True))
        grip = pd.to_numeric(table["dex1_right_q"], errors="coerce").to_numpy(dtype=np.float64)
        if len(table) != len(row_times) or len(phase) != len(row_times) or len(grip) != len(row_times):
            raise ImageGraphError(f"I2/data row count differs: {trial}")
        if not np.all(np.isfinite(grip[row_valid])):
            raise ImageGraphError(f"non-finite right Dex1 q on valid rows: {trial}")
        starts.append(int(row_times[0]))
        ends.append(int(row_times[-1]))
        row_sizes.append(len(table))
        node_ids = np.flatnonzero(node_trial == tid)
        stored_rows = node_row[node_ids]
        if len(stored_rows) == 0 or np.any(np.diff(stored_rows) <= 0):
            raise ImageGraphError(f"shared node rows are empty or unsorted: {trial}")
        eligible_by_camera = []
        linked_sequences = {}
        with np.load(embed_path) as emb:
            for camera in CAMERAS:
                try:
                    offset = int(time_align["per_trial"][trial][camera]["offset_ns"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ImageGraphError(f"saved time alignment lacks {trial}/{camera}") from exc
                linked, valid = _link_rows(
                    source, row_times, camera, offset,
                    {"sequence": emb[f"{camera}_frame_sequence"], "features": emb[f"{camera}_pooled"]},
                )
                linked_sequences[camera] = linked
                eligible_by_camera.append(valid)
            eligible = np.flatnonzero(row_valid & np.logical_and.reduce(eligible_by_camera))
            picked = np.unique(np.r_[eligible[::5], eligible[-1]]).astype(np.int64) if len(eligible) else np.zeros(0, dtype=np.int64)
            if not np.array_equal(picked, stored_rows):
                raise ImageGraphError(f"reused node set differs from saved time alignment: {trial}")
            node_lookup = np.searchsorted(eligible, stored_rows)
            if not np.array_equal(eligible[node_lookup], stored_rows):
                raise ImageGraphError(f"stored node row is not eligible under reused links: {trial}")
            for camera in CAMERAS:
                linked = linked_sequences[camera][eligible]
                if not np.array_equal(linked[node_lookup], old_nodes[f"{camera}_sequence"][node_ids]):
                    raise ImageGraphError(f"saved camera node sequence differs for {trial}/{camera}")
                seq_to_embedding = {int(seq): idx for idx, seq in enumerate(emb[f"{camera}_frame_sequence"])}
                indices = np.asarray([seq_to_embedding[int(seq)] for seq in linked], dtype=np.int64)
                projected = _project_pca(emb[f"{camera}_pooled"][indices], pca[camera])
                row_camera_parts[camera].append(projected)
                node_camera_parts[camera].append(projected[node_lookup])
        if not np.array_equal(phase[stored_rows], node_phase[node_ids]):
            raise ImageGraphError(f"saved node phase differs from I2: {trial}")
        if not np.allclose(grip[stored_rows], node_grip[node_ids, 0], rtol=0.0, atol=1e-12):
            raise ImageGraphError(f"saved node right gripper q differs from data.csv: {trial}")
        if not np.allclose(hand_pos[stored_rows], node_hand_pos[node_ids], rtol=0.0, atol=1e-12):
            raise ImageGraphError(f"saved node right hand position differs from I2: {trial}")
        if not np.allclose(hand_r6[stored_rows], node_hand_r6[node_ids], rtol=0.0, atol=1e-12):
            raise ImageGraphError(f"saved node right hand rotation differs from I2: {trial}")
        node_times_parts.append(row_times[stored_rows])
        row_times_parts.append(row_times[eligible])
        row_trial_parts.append(np.full(len(eligible), tid, dtype=np.int32))
        row_id_parts.append(eligible.astype(np.int64))
        row_phase_parts.append(phase[eligible])
        row_grip_parts.append(grip[eligible, None])
        row_hand_pos_parts.append(hand_pos[eligible])
        row_hand_r6_parts.append(hand_r6[eligible])

    total_rows = int(sum(map(len, row_id_parts)))
    expected_rows = int(time_align["row_valid_and_all_three_cameras_linked_rows"])
    if total_rows != expected_rows:
        raise ImageGraphError(f"relinked row count {total_rows} differs from saved I3 time alignment {expected_rows}")
    node_camera = {camera: np.concatenate(node_camera_parts[camera]).astype(np.float32) for camera in CAMERAS}
    row_camera = {camera: np.concatenate(row_camera_parts[camera]).astype(np.float32) for camera in CAMERAS}
    return {
        "trial_names": np.asarray(trial_names), "node_trial": node_trial, "node_row": node_row,
        "node_order": node_order, "node_phase": node_phase, "node_grip": node_grip,
        "node_hand_pos": node_hand_pos, "node_hand_r6": node_hand_r6,
        "node_camera": node_camera, "node_times": np.concatenate(node_times_parts),
        "row_trial": np.concatenate(row_trial_parts), "row_ids": np.concatenate(row_id_parts),
        "row_phase": np.concatenate(row_phase_parts), "row_grip": np.concatenate(row_grip_parts),
        "row_hand_pos": np.concatenate(row_hand_pos_parts), "row_hand_r6": np.concatenate(row_hand_r6_parts),
        "row_camera": row_camera, "row_times": np.concatenate(row_times_parts),
        "trial_sizes": np.asarray(row_sizes, dtype=np.int64),
        "trial_start_ns": np.asarray(starts, dtype=np.int64), "trial_end_ns": np.asarray(ends, dtype=np.int64),
    }


def _right_components(arrays: dict, nodes: bool) -> list[np.ndarray]:
    prefix = "node" if nodes else "row"
    return [
        arrays[f"{prefix}_grip"], arrays[f"{prefix}_camera"]["head"],
        arrays[f"{prefix}_camera"]["left_wrist"], arrays[f"{prefix}_camera"]["right_wrist"],
        arrays[f"{prefix}_hand_pos"], arrays[f"{prefix}_hand_r6"],
    ]


def _node_deltas(components: list[np.ndarray], node_trial: np.ndarray, node_order: np.ndarray) -> np.ndarray:
    delta = np.zeros((len(node_trial), len(COMPONENTS_RIGHT)), dtype=np.float64)
    for tid in np.unique(node_trial):
        ids = np.flatnonzero(node_trial == tid)
        ids = ids[np.argsort(node_order[ids], kind="stable")]
        for position, idx in enumerate(ids):
            neighbor = ids[position + 1] if position + 1 < len(ids) else ids[position - 1]
            distances = _component_distances([value[idx:idx + 1] for value in components],
                                             [value[neighbor:neighbor + 1] for value in components])
            delta[idx] = [float(value[0, 0]) for value in distances]
    return delta


def _knn_indices(o: np.ndarray) -> np.ndarray:
    neighbors = np.empty((len(o), min(KNN, len(o) - 1)), dtype=np.int64)
    for lo in range(0, len(o), BLOCK):
        hi = min(len(o), lo + BLOCK)
        distances = cdist(o[lo:hi].astype(np.float32), o.astype(np.float32), metric="euclidean").astype(np.float32)
        distances[np.arange(hi - lo), np.arange(lo, hi)] = np.inf
        neighbors[lo:hi] = np.argpartition(distances, neighbors.shape[1] - 1, axis=1)[:, :neighbors.shape[1]]
    return neighbors


def _bridge_worker_init(components, radii, node_trial, node_order):
    global _BRIDGE_RIGHT
    _BRIDGE_RIGHT = (components, radii, node_trial, node_order)
    configure_worker_threads()


def _bridge_block(task: tuple[int, int]) -> dict:
    components, radii, trial, order = _BRIDGE_RIGHT
    lo, hi = task
    n = len(trial)
    bridges, rejected, limiting, rho_values = [], np.zeros(6, dtype=np.int64), np.zeros(6, dtype=np.int64), []
    for jl in range(lo, n, BLOCK):
        jh = min(n, jl + BLOCK)
        a = [component[lo:hi] for component in components]
        b = [component[jl:jh] for component in components]
        distances = _component_distances(a, b)
        valid = np.ones((hi - lo, jh - jl), dtype=bool)
        valid &= np.arange(lo, hi)[:, None] < np.arange(jl, jh)[None, :]
        same_trial = trial[lo:hi, None] == trial[None, jl:jh]
        consecutive = same_trial & (np.abs(order[lo:hi, None] - order[None, jl:jh]) == 1)
        valid &= ~consecutive
        rho = np.zeros_like(valid, dtype=np.float32)
        for component in EARLY_ORDER_RIGHT:
            threshold = np.minimum(radii[lo:hi, component, None], radii[None, jl:jh, component])
            ratio = np.divide(distances[component], threshold, out=np.full_like(distances[component], np.inf), where=threshold > 0)
            ratio[(threshold == 0) & (distances[component] == 0)] = 0.0
            now = valid & (ratio > 1.0)
            rejected[component] += int(now.sum())
            rho = np.maximum(rho, ratio.astype(np.float32))
            valid &= ~now
            if not valid.any():
                break
        if not valid.any():
            continue
        ii, jj = np.nonzero(valid)
        for i_local, j_local in zip(ii.tolist(), jj.tolist()):
            ratios = [distances[c][i_local, j_local] /
                      min(radii[lo + i_local, c], radii[jl + j_local, c]) for c in range(6)]
            limiting[int(np.argmax(ratios))] += 1
            value = float(max(ratios))
            rho_values.append(value)
            bridges.append((lo + i_local, jl + j_local, value))
    return {"bridges": bridges, "rejected": rejected, "limiting": limiting, "rho": rho_values}


def _bridge_graph(components: list[np.ndarray], radii: np.ndarray, node_trial: np.ndarray,
                  node_order: np.ndarray) -> tuple[np.ndarray, dict]:
    n = len(node_trial)
    bounds = [(lo, min(n, lo + BLOCK)) for lo in range(0, n, BLOCK)]
    estimated = BLOCK * BLOCK * (4 * 64 * 3 + 8 * len(COMPONENTS_RIGHT) + 4 * 8)
    if estimated > 1024**3:
        raise ImageGraphError(f"graph_right bridge block exceeds 1 GiB estimate: {estimated}")
    workers = min(MAX_WORKERS, len(bounds))
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_bridge_worker_init,
                             initargs=(components, radii, node_trial, node_order)) as pool:
        blocks = list(pool.map(_bridge_block, bounds, chunksize=1))
    pairs, rejected, limiting, rho = [], np.zeros(6, dtype=np.int64), np.zeros(6, dtype=np.int64), []
    for block in blocks:
        pairs.extend((i, j) for i, j, _ in block["bridges"])
        rho.extend(block["rho"])
        rejected += block["rejected"]
        limiting += block["limiting"]
    pairs.sort(key=lambda pair: (pair[0], pair[1]))
    if rho and max(rho) > 1.0:
        raise ImageGraphError(f"graph_right bridge ratio exceeded one: {max(rho)}")
    stats = {
        "bridge_count": len(pairs),
        "same_trial_bridge_count": int(sum(node_trial[i] == node_trial[j] for i, j in pairs)),
        "cross_trial_bridge_count": int(sum(node_trial[i] != node_trial[j] for i, j in pairs)),
        "cross_trial_bridge_node_fraction": float(len(
            {i for i, j in pairs if node_trial[i] != node_trial[j]} |
            {j for i, j in pairs if node_trial[i] != node_trial[j]}
        ) / max(n, 1)),
        "trial_pair_count": int(len({tuple(sorted((int(node_trial[i]), int(node_trial[j]))))
                                     for i, j in pairs if node_trial[i] != node_trial[j]})),
        "first_rejection_component_counts": rejected.tolist(),
        "limiting_component_counts": limiting.tolist(),
        "component_names": list(COMPONENTS_RIGHT),
        "rho_p50_p90_max": percentiles(rho, (50, 90, 100)),
        "phase_different_bridge_count": None,
        "worker_count": workers,
        "block_size": BLOCK,
        "block_memory_estimate_bytes": int(estimated),
    }
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2), stats


def _brute_bridge_check(components: list[np.ndarray], radii: np.ndarray, node_trial: np.ndarray,
                        node_order: np.ndarray, bridges: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(len(node_trial), size=min(500, len(node_trial)), replace=False))
    rotations = np.asarray([_r6_to_matrix(value) for value in components[5][sample]])
    exact = set()
    for ai in range(len(sample)):
        i = int(sample[ai])
        for bj in range(ai + 1, len(sample)):
            j = int(sample[bj])
            if node_trial[i] == node_trial[j] and abs(int(node_order[i] - node_order[j])) == 1:
                continue
            distances = [abs(float(components[0][i, 0] - components[0][j, 0]))]
            distances.extend(float(np.linalg.norm(components[c][i] - components[c][j])) for c in (1, 2, 3, 4))
            relative = rotations[ai].T @ rotations[bj]
            angle = math.acos(float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)))
            distances.append(angle)
            if all(distances[c] <= min(radii[i, c], radii[j, c]) for c in range(6)):
                exact.add((i, j))
    selected = set(sample.tolist())
    blocked = {tuple(map(int, pair)) for pair in bridges
               if int(pair[0]) in selected and int(pair[1]) in selected}
    result = {
        "sample_nodes": len(sample), "sample_pairs": len(sample) * (len(sample) - 1) // 2,
        "brute_force_bridge_count": len(exact), "blocked_bridge_count": len(blocked),
        "exact_match": exact == blocked,
    }
    if not result["exact_match"]:
        raise ImageGraphError(f"graph_right 500-node bridge check failed: {result}")
    return result


def _quality_right(nodes: dict, bridges: np.ndarray, radii: np.ndarray, eps: np.ndarray,
                   cost_stats: dict, tau_kappa: dict) -> dict:
    trial = nodes["node_trial"]
    phase = _quality_phase(nodes["node_phase"])
    cross = [(int(i), int(j)) for i, j in bridges if trial[i] != trial[j]]
    rng = np.random.default_rng(0)
    random_pairs, seen = [], set()
    attempts = 0
    while len(random_pairs) < len(cross) and len(trial) > 1 and attempts < max(1000, len(cross) * 20):
        attempts += 1
        a = int(rng.integers(0, len(trial)))
        candidates = np.flatnonzero(trial != trial[a])
        if not len(candidates):
            continue
        b = int(rng.choice(candidates))
        key = tuple(sorted((a, b)))
        if key not in seen:
            seen.add(key)
            random_pairs.append((a, b))
    if len(random_pairs) != len(cross):
        raise ImageGraphError(f"graph_right random pair sample incomplete: {len(random_pairs)} != {len(cross)}")

    def measurements(pairs):
        if not pairs:
            return {"count": 0, "phase_match_fraction": None, "progress_difference_p50_p90": None,
                    "grip_q_difference_rad_p50_p90": None, "right_hand_position_difference_mm_p50_p90": None}
        a = np.asarray([pair[0] for pair in pairs], dtype=np.int64)
        b = np.asarray([pair[1] for pair in pairs], dtype=np.int64)
        tids_a, tids_b = trial[a], trial[b]
        prog_a = (nodes["node_times"][a] - nodes["trial_start_ns"][tids_a]) / np.maximum(
            1, nodes["trial_end_ns"][tids_a] - nodes["trial_start_ns"][tids_a])
        prog_b = (nodes["node_times"][b] - nodes["trial_start_ns"][tids_b]) / np.maximum(
            1, nodes["trial_end_ns"][tids_b] - nodes["trial_start_ns"][tids_b])
        return {
            "count": len(a), "phase_match_fraction": float(np.mean(phase[a] == phase[b])),
            "progress_difference_p50_p90": percentiles(np.abs(prog_a - prog_b), (50, 90)),
            "grip_q_difference_rad_p50_p90": percentiles(np.abs(nodes["node_grip"][a, 0] - nodes["node_grip"][b, 0]), (50, 90)),
            "right_hand_position_difference_mm_p50_p90": percentiles(
                np.linalg.norm(nodes["node_hand_pos"][a] - nodes["node_hand_pos"][b], axis=1) * 1000, (50, 90)),
        }

    phase_pair_counts = []
    phase_labels = {0: "before", 1: "grip", 2: "after"}
    for a_phase in range(3):
        for b_phase in range(a_phase, 3):
            count = sum(phase[i] == a_phase and phase[j] == b_phase or
                        phase[i] == b_phase and phase[j] == a_phase for i, j in cross)
            phase_pair_counts.append({"phase_a": phase_labels[a_phase], "phase_b": phase_labels[b_phase], "cross_trial_bridge_count": int(count)})
    phase_different = sum(phase[i] != phase[j] for i, j in cross)
    radius_stats = {
        COMPONENTS_RIGHT[c]: {
            "p10_p50_p90": percentiles(radii[:, c], (10, 50, 90)),
            "epsilon": float(eps[c]),
            "epsilon_floor_fraction": float(np.mean(radii[:, c] <= eps[c] + 1e-12)),
        } for c in range(len(COMPONENTS_RIGHT))
    }
    return {
        "cross_trial_bridges": measurements(cross), "random_other_trial_pairs": measurements(random_pairs),
        "phase_different_bridge_count": int(phase_different), "phase_pair_cross_trial_bridge_counts": phase_pair_counts,
        "radii": radius_stats, "node_count": len(trial),
        "included_trial_count": len(np.unique(trial)), "row_cost": cost_stats, "tau_kappa": tau_kappa,
    }


def _query_neighbors(nodes: dict, o: np.ndarray, old_montages: list[dict]) -> list[dict]:
    result = []
    for montage in old_montages:
        trial_name = montage["query"]["trial"]
        row = int(montage["query"]["row"])
        tid = int(np.flatnonzero(nodes["trial_names"] == trial_name)[0])
        matches = np.flatnonzero((nodes["node_trial"] == tid) & (nodes["node_row"] == row))
        if len(matches) != 1:
            raise ImageGraphError(f"shared montage query is not one graph_right node: {trial_name}/{row}")
        query = int(matches[0])
        others = np.flatnonzero(nodes["node_trial"] != tid)
        distance = np.linalg.norm(o[others] - o[query], axis=1)
        order = np.argsort(distance, kind="stable")[:5]
        neighbors = others[order]
        result.append({
            "phase": int(montage["phase"]), "query": {"trial": trial_name, "row": row},
            "neighbors": [{
                "trial": str(nodes["trial_names"][int(nodes["node_trial"][neighbor])]),
                "row": int(nodes["node_row"][neighbor]), "o_distance": float(distance[order[k]]),
                "right_hand_position_difference_mm": float(np.linalg.norm(
                    nodes["node_hand_pos"][query] - nodes["node_hand_pos"][neighbor]) * 1000),
            } for k, neighbor in enumerate(neighbors)],
        })
    if len(result) != 6:
        raise ImageGraphError(f"expected 6 shared montage queries, got {len(result)}")
    return result


def run_i3_right() -> dict:
    started = time.monotonic()
    check_data_root()
    manifest, manifest_sha = load_inputs_manifest()
    root = OUTPUT_ROOT
    graph_dir, right_dir = root / "graph", root / "graph_right"
    if right_dir.exists() and not right_dir.is_dir():
        raise ImageGraphError(f"graph_right output path is not a directory: {right_dir}")
    if right_dir.is_dir() and not any(right_dir.iterdir()):
        right_dir.rmdir()
    elif right_dir.exists():
        raise ImageGraphError(f"graph_right output already exists; refusing overwrite: {right_dir}")
    for name in ("I1.done.json", "I2.done.json", "I3.done.json"):
        if not (root / name).is_file():
            raise ImageGraphError(f"required completed stage marker missing: {name}")
    for name in ("nodes.npz", "time_align.json", "tau_kappa.json"):
        if not (graph_dir / name).is_file():
            raise ImageGraphError(f"shared graph artifact missing: {graph_dir / name}")
    old_i3 = load_json(root / "I3.done.json")["result"]
    time_align = load_json(graph_dir / "time_align.json")
    pca = _load_pca()
    with np.load(graph_dir / "nodes.npz") as saved:
        old_nodes = {key: saved[key].copy() for key in saved.files}
    if not len(old_nodes["row"]) or len(old_nodes["trial_names"]) != manifest["trial_count"]:
        raise ImageGraphError(f"shared graph node/trial metadata is incomplete: {len(old_nodes['row'])} nodes")
    arrays = _assemble_reused_inputs(old_nodes, pca, time_align, manifest)
    node_components = _right_components(arrays, True)
    row_components = _right_components(arrays, False)
    node_o, row_o, means, sigmas, dims = _normalize_components(node_components, row_components)
    if node_o.shape[1] != 202:
        raise ImageGraphError(f"graph_right o dimension is not 202: {node_o.shape[1]}")
    deltas = _node_deltas(node_components, arrays["node_trial"], arrays["node_order"])
    eps = np.asarray([
        EPS_GRIP, *[float(np.percentile(deltas[:, c], 10)) for c in (1, 2, 3)],
        EPS_HAND_POS, EPS_HAND_ROT,
    ], dtype=np.float64)
    knn = _knn_indices(node_o)
    radii = np.maximum(eps[None, :], np.mean(deltas[knn], axis=1))
    bridges, bridge_stats = _bridge_graph(node_components, radii, arrays["node_trial"], arrays["node_order"])
    exact_check = _brute_bridge_check(node_components, radii, arrays["node_trial"], arrays["node_order"], bridges)
    graph, node_cost, goals = _graph_costs({
        "node_row": arrays["node_row"], "node_trial": arrays["node_trial"],
    }, bridges)
    cost_rows, candidate_trial, candidate_row, cost_stats = _cost_rows({
        "row_trial": arrays["row_trial"], "row_ids": arrays["row_ids"],
        "node_trial": arrays["node_trial"], "node_row": arrays["node_row"],
        "trial_names": arrays["trial_names"], "trial_sizes": arrays["trial_sizes"],
    }, node_cost)
    if not cost_stats["all_costs_finite"] or not cost_stats["all_costs_le_own"]:
        raise ImageGraphError("graph_right hard row-cost check failed")

    sample_rng = np.random.default_rng(0)
    sample_count = min(5000, len(row_o))
    row_sample = np.sort(sample_rng.choice(len(row_o), size=sample_count, replace=False))
    cross16 = []
    for lo in range(0, len(row_sample), 64):
        ids = row_sample[lo:lo + 64]
        distances = cdist(row_o[ids].astype(np.float32), row_o.astype(np.float32)).astype(np.float32)
        distances[arrays["row_trial"][ids, None] == arrays["row_trial"][None, :]] = np.inf
        kth = min(16, len(row_o) - 1)
        cross16.extend(np.partition(distances, kth - 1, axis=1)[:, kth - 1].tolist())
    adjacent = []
    row_lookup = {(int(tid), int(row)): idx for idx, (tid, row) in enumerate(zip(arrays["row_trial"], arrays["row_ids"]))}
    for tid, row in zip(candidate_trial, candidate_row):
        left = row_lookup.get((int(tid), int(row)))
        right = row_lookup.get((int(tid), int(row) + 5))
        if left is not None and right is not None:
            distance = float(np.linalg.norm(row_o[left] - row_o[right]))
            if distance > 0:
                adjacent.append(5.0 / distance)
    tau_kappa = {
        "tau_cross_trial_16th_neighbor_p90": float(np.percentile(cross16, 90)) if cross16 else None,
        "kappa_median_5_over_o_delta_5": float(np.median(adjacent)) if adjacent else None,
        "tau_sample_count": len(row_sample), "candidate_count": len(candidate_row),
    }
    bridge_stats["sample_validation"] = exact_check
    phase = _quality_phase(arrays["node_phase"])
    bridge_stats["phase_different_bridge_count"] = int(sum(
        phase[i] != phase[j] for i, j in bridges if arrays["node_trial"][i] != arrays["node_trial"][j]))
    component_stats = {
        COMPONENTS_RIGHT[c]: {
            "delta_p10_p50_p90": percentiles(deltas[:, c], (10, 50, 90)),
            "epsilon": float(eps[c]),
            "epsilon_floor_fraction": float(np.mean(radii[:, c] <= eps[c] + 1e-12)),
        } for c in range(len(COMPONENTS_RIGHT))
    }
    nodes = {
        **arrays, "o": node_o, "eps": eps, "phase_aggregate": phase,
        "trial_start_ns": arrays["trial_start_ns"], "trial_end_ns": arrays["trial_end_ns"],
    }
    quality = _quality_right(nodes, bridges, radii, eps, cost_stats, tau_kappa)
    quality.update({"bridges": bridge_stats, "component_delta_and_radii": component_stats})
    queries = _query_neighbors(nodes, node_o, old_i3["montages"])
    quality["same_query_neighbors"] = queries
    pca_sums = {camera: float(pca[camera]["explained_variance_ratio_sum"]) for camera in CAMERAS}
    source_hashes = {
        "I3.done.json": sha256_file(root / "I3.done.json"),
        "time_align.json": sha256_file(graph_dir / "time_align.json"),
        **{f"pca_{camera}.npz": sha256_file(graph_dir / f"pca_{camera}.npz") for camera in CAMERAS},
    }
    signature = {
        "inputs_manifest_sha256": manifest_sha,
        "source_artifacts_sha256": source_hashes,
        "parameters_sha256": sha256_json({
            "node_count": len(old_nodes["row"]), "components": COMPONENTS_RIGHT, "early_order": EARLY_ORDER_RIGHT,
            "epsilon_grip": EPS_GRIP, "epsilon_hand_pos": EPS_HAND_POS,
            "epsilon_hand_rot_rad": EPS_HAND_ROT, "knn": KNN, "block": BLOCK,
            "pca_refit": False, "node_set_reused": True,
        }),
    }
    result = {
        "stage": "I3-right", "node_count": len(node_o), "trial_count": len(arrays["trial_names"]),
        "excluded_trial_count": int(len(manifest["trials"]) - len(arrays["trial_names"])),
        "node_set_reused": True, "node_set_matches_shared_graph": True,
        "o_dimension": int(node_o.shape[1]), "component_names": list(COMPONENTS_RIGHT),
        "bridge_stats": bridge_stats, "row_cost": cost_stats, "tau_kappa": tau_kappa,
        "pca_explained_variance_ratio_sum": pca_sums,
        "component_delta_and_radii": component_stats, "quality": quality,
        "worker_count": int(bridge_stats["worker_count"]), "bridge_block_size": BLOCK,
        "bridge_block_memory_estimate_bytes": bridge_stats["block_memory_estimate_bytes"],
        "pca_refit": False, "wall_time_s": time.monotonic() - started,
    }
    temp = root / f".graph_right.tmp.{os.getpid()}"
    temp.mkdir(parents=False, exist_ok=False)
    try:
        np.savez_compressed(
            temp / "nodes.npz", trial=arrays["node_trial"], row=arrays["node_row"], o=node_o,
            phase=arrays["node_phase"], trial_names=arrays["trial_names"], node_order=arrays["node_order"],
            right_hand_p=arrays["node_hand_pos"], right_hand_R6=arrays["node_hand_r6"],
            right_gripper_q=arrays["node_grip"][:, 0],
            head_sequence=old_nodes["head_sequence"], left_wrist_sequence=old_nodes["left_wrist_sequence"],
            right_wrist_sequence=old_nodes["right_wrist_sequence"],
            head_age_ns=old_nodes["head_age_ns"], left_wrist_age_ns=old_nodes["left_wrist_age_ns"],
            right_wrist_age_ns=old_nodes["right_wrist_age_ns"], node_times=arrays["node_times"],
        )
        np.save(temp / "radii.npy", radii.astype(np.float32), allow_pickle=False)
        save_npz(temp / "edges_csr.npz", graph)
        np.save(temp / "cost_rows.npy", cost_rows, allow_pickle=False)
        np.savez_compressed(temp / "candidates.npz", trial=candidate_trial, row=candidate_row)
        np.savez_compressed(temp / "features_mu_sigma.npz", mu=means, sigma=sigmas, component_dims=dims)
        for name in ["time_align.json", *(f"pca_{camera}.npz" for camera in CAMERAS)]:
            os.link(graph_dir / name, temp / name)
        payload = {"signature": signature, "stage_result": result, "quality": quality, "tau_kappa": tau_kappa}
        (temp / "tau_kappa.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.rename(temp, right_dir)
    except Exception:
        raise
    return result
