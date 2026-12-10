from __future__ import annotations

import json
import math
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .common import (
    MAX_WORKERS, OUTPUT_ROOT, InputError, check_data_root, code_commit, configure_worker_threads, discover_trials, load_or_create_manifest,
    load_yaml, percentiles, read_json, signature_matches_inputs, stage_done, trial_output, verify_manifest,
    write_json_once, write_stage_done,
)
from .geometry import (
    axial_normalize, quat_wxyz_to_matrix,
)
from .stages import configs
from boost.perception.dataset_config import PARCEL_NAME


COMPONENT_ORDER = (10, 2, 4, 6, 8, 0, 1, 11, 3, 5, 7, 9)
POSITION_COMPONENTS = (2, 4, 6, 8, 10)
ROTATION_COMPONENTS = (3, 5, 7, 9, 11)
EPSILON_A = np.asarray(
    [0.24, 0.24, 0.003, math.radians(3), 0.003, math.radians(3),
     0.003, math.radians(3), 0.003, math.radians(3), 0.003, math.radians(3)],
    dtype=np.float64,
)

_BRIDGE_WORKER_CONTEXT = None


def component_features(
    hands: np.ndarray,
    objects: np.ndarray,
    grippers: np.ndarray,
    object_names: tuple[str, ...] = ("box", PARCEL_NAME),
    symmetry: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return 47-D retrieval features and the 12 raw-distance components."""
    hands = np.asarray(hands, dtype=np.float64)
    objects = np.asarray(objects, dtype=np.float64)
    grippers = np.asarray(grippers, dtype=np.float64)
    symmetry = symmetry or {}
    features = list(grippers.reshape(-1))
    components = list(grippers.reshape(-1))
    relative: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for oi, name in enumerate(object_names):
        for side in range(2):
            to = objects[oi]
            th = hands[side]
            r_obj = to[:3, :3]
            p = r_obj.T @ (th[:3, 3] - to[:3, 3])
            r = r_obj.T @ th[:3, :3]
            spec = symmetry.get(name, {"type": "none"})
            if spec.get("type") == "axial":
                p, r, _ = axial_normalize(p, r, np.asarray(spec["axis"], dtype=np.float64))
            relative[(oi, side)] = (p, r)
            features.extend(p.tolist())
            features.extend(r[:, :2].T.reshape(-1).tolist())
            components.extend([float(np.linalg.norm(p)), 0.0])
    # A single state's self-distance for each orientation component is zero.
    if len(object_names) >= 2:
        first, second = objects[0], objects[1]
        p = first[:3, :3].T @ (second[:3, 3] - first[:3, 3])
        r = first[:3, :3].T @ second[:3, :3]
        spec = symmetry.get(object_names[0], {"type": "none"})
        if spec.get("type") == "axial":
            p, r, _ = axial_normalize(p, r, np.asarray(spec["axis"], dtype=np.float64))
        features.extend(p.tolist())
        features.extend(r[:, :2].T.reshape(-1).tolist())
        components.extend([float(np.linalg.norm(p)), 0.0])
    return np.asarray(features, dtype=np.float64), np.asarray(components, dtype=np.float64)


def _pair_components(nodes: dict, i: int, js: np.ndarray, object_names: tuple[str, ...], symmetry: dict, include_absolute: bool) -> np.ndarray:
    js = np.asarray(js, dtype=np.int64)
    out = np.empty((len(js), 12 + (8 if include_absolute else 0)), dtype=np.float64)
    out[:, 0:2] = np.abs(nodes["grip"][i] - nodes["grip"][js])
    cursor = 2
    for oi, name in enumerate(object_names):
        ref = nodes["object"][i, oi]
        ref_j = nodes["object"][js, oi]
        rref = ref[:3, :3]
        for side in range(2):
            a = nodes["hand"][i, side]
            b = nodes["hand"][js, side]
            pi = rref.T @ (a[:3, 3] - ref[:3, 3])
            pj = np.einsum("nij,nj->ni", np.swapaxes(ref_j[:, :3, :3], 1, 2), b[:, :3, 3] - ref_j[:, :3, 3])
            ri = rref.T @ a[:3, :3]
            rj = np.einsum("nij,njk->nik", np.swapaxes(ref_j[:, :3, :3], 1, 2), b[:, :3, :3])
            spec = symmetry.get(name, {"type": "none"})
            if spec.get("type") == "axial":
                axis = np.asarray(spec["axis"], dtype=np.float64)
                pi, ri, _ = axial_normalize(pi, ri, axis)
                pj, rj = _axial_normalize_batch(pj, rj, axis)
            out[:, cursor] = np.linalg.norm(pj - pi, axis=1)
            trace = np.einsum("ab,nba->n", ri.T, rj)
            out[:, cursor + 1] = np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
            cursor += 2
    if len(object_names) >= 2:
        a, b = nodes["object"][i, 0], nodes["object"][i, 1]
        aj, bj = nodes["object"][js, 0], nodes["object"][js, 1]
        ra = a[:3, :3]
        pi = ra.T @ (b[:3, 3] - a[:3, 3])
        pj = np.einsum("nij,nj->ni", np.swapaxes(aj[:, :3, :3], 1, 2), bj[:, :3, 3] - aj[:, :3, 3])
        ri = ra.T @ b[:3, :3]
        rj = np.einsum("nij,njk->nik", np.swapaxes(aj[:, :3, :3], 1, 2), bj[:, :3, :3])
        spec = symmetry.get(object_names[0], {"type": "none"})
        if spec.get("type") == "axial":
            axis = np.asarray(spec["axis"], dtype=np.float64)
            pi, ri, _ = axial_normalize(pi, ri, axis)
            pj, rj = _axial_normalize_batch(pj, rj, axis)
        out[:, cursor] = np.linalg.norm(pj - pi, axis=1)
        target_spec = symmetry.get(object_names[1], {"type": "none"})
        if target_spec.get("type") == "axial":
            axis = np.asarray(target_spec["axis"], dtype=np.float64)
            axis /= np.linalg.norm(axis)
            ai = ri @ axis
            aj = np.einsum("nij,j->ni", rj, axis)
            out[:, cursor + 1] = np.arccos(np.clip(aj @ ai, -1.0, 1.0))
        else:
            trace = np.einsum("ab,nba->n", ri.T, rj)
            out[:, cursor + 1] = np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
        cursor += 2
    if include_absolute:
        for side in range(2):
            a = nodes["hand"][i, side]
            b = nodes["hand"][js, side]
            out[:, cursor] = np.linalg.norm(b[:, :3, 3] - a[:3, 3], axis=1)
            trace = np.einsum("ab,nba->n", a[:3, :3].T, b[:, :3, :3])
            out[:, cursor + 1] = np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
            cursor += 2
        for oi in range(2):
            a = nodes["object"][i, oi]
            b = nodes["object"][js, oi]
            out[:, cursor] = np.linalg.norm(b[:, :3, 3] - a[:3, 3], axis=1)
            spec = symmetry.get(object_names[oi], {"type": "none"})
            if spec.get("type") == "axial":
                axis = np.asarray(spec["axis"], dtype=np.float64)
                axis /= np.linalg.norm(axis)
                ai = a[:3, :3] @ axis
                aj = np.einsum("nij,j->ni", b[:, :3, :3], axis)
                out[:, cursor + 1] = np.arccos(np.clip(aj @ ai, -1.0, 1.0))
            else:
                trace = np.einsum("ab,nba->n", a[:3, :3].T, b[:, :3, :3])
                out[:, cursor + 1] = np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
            cursor += 2
    return out


def _axial_normalize_batch(points: np.ndarray, rotations: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    e1 = np.eye(3)[int(np.argmin(np.abs(axis)))]
    e1 -= axis * float(e1 @ axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    phi = np.arctan2(points @ e2, points @ e1)
    turns = Rotation.from_rotvec(-phi[:, None] * axis[None, :]).as_matrix()
    return np.einsum("nij,nj->ni", turns, points), np.einsum("nij,njk->nik", turns, rotations)


def _feature_vector(hands: np.ndarray, objects: np.ndarray, grips: np.ndarray, object_names: tuple[str, ...], symmetry: dict, include_absolute: bool) -> np.ndarray:
    feature, _ = component_features(hands, objects, grips, object_names, symmetry)
    if include_absolute:
        parts = [feature]
        for side in range(2):
            t = hands[side]
            parts.append(np.r_[t[:3, 3], t[:3, :2].T.reshape(-1)])
        for oi in range(2):
            t = objects[oi]
            parts.append(np.r_[t[:3, 3], t[:3, :2].T.reshape(-1)])
        feature = np.concatenate(parts)
    return feature


def _read_nodes(objects_cfg: dict) -> tuple[dict, list[dict]]:
    object_names = tuple(objects_cfg["objects"].keys())
    symmetry = {name: spec.get("symmetry", {"type": "none"}) for name, spec in objects_cfg["objects"].items()}
    trials = discover_trials()
    records = []
    hands, objects, grips, phases, held, trial_ids, row_ids = [], [], [], [], [], [], []
    trial_names = []
    for trial_idx, trial in enumerate(trials):
        check_data_root()
        if trial["missing"]:
            records.append({"trial": trial["rel"], "excluded": True, "reason": trial["missing"]})
            continue
        table = pd.read_csv(trial_output(trial["rel"]) / "objects_pose.csv")
        poses = []
        for name in object_names:
            valid = pd.to_numeric(table[f"{name}_valid"], errors="coerce").to_numpy(dtype=np.int64) == 1
            if not valid.any():
                poses.append(None)
        if poses:
            records.append({"trial": trial["rel"], "excluded": True, "reason": "object_unobserved"})
            continue
        valid_rows = np.flatnonzero(pd.to_numeric(table["row_valid"], errors="coerce").to_numpy(dtype=np.int64) == 1)
        if not len(valid_rows):
            records.append({"trial": trial["rel"], "excluded": True, "reason": "no_row_valid"})
            continue
        selected = valid_rows[::5]
        if selected[-1] != valid_rows[-1]:
            selected = np.r_[selected, valid_rows[-1]]
        trial_local = []
        for row_idx in selected:
            hand_poses = []
            for side in ("left", "right"):
                row = table.iloc[row_idx]
                p = np.asarray([row[f"{side}_hand_p{axis}"] for axis in "xyz"], dtype=np.float64)
                q = np.asarray([row[f"{side}_hand_q{key}"] for key in ("w", "x", "y", "z")], dtype=np.float64)
                hand_poses.append(np.block([[quat_wxyz_to_matrix(q), p[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
            object_poses = []
            for name in object_names:
                row = table.iloc[row_idx]
                p = np.asarray([row[f"{name}_p{axis}"] for axis in "xyz"], dtype=np.float64)
                q = np.asarray([row[f"{name}_q{key}"] for key in ("w", "x", "y", "z")], dtype=np.float64)
                object_poses.append(np.block([[quat_wxyz_to_matrix(q), p[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
            grips.append([float(table.iloc[row_idx][f"{side}_grip_q"]) for side in ("left", "right")])
            phases.append([int(table.iloc[row_idx][f"{side}_phase"]) for side in ("left", "right")])
            held.append(str(table.iloc[row_idx]["left_held_object"] or table.iloc[row_idx]["right_held_object"]))
            hands.append(hand_poses)
            objects.append(object_poses)
            trial_ids.append(len(trial_names))
            row_ids.append(int(row_idx))
            trial_local.append(len(row_ids) - 1)
        trial_names.append(trial["rel"])
        records.append({"trial": trial["rel"], "excluded": False, "node_count": len(trial_local)})
    node_data = {
        "hand": np.asarray(hands, dtype=np.float64), "object": np.asarray(objects, dtype=np.float64),
        "grip": np.asarray(grips, dtype=np.float64), "phase": np.asarray(phases, dtype=np.uint8),
        "held": np.asarray(held, dtype="U32"), "trial_id": np.asarray(trial_ids, dtype=np.int32),
        "row": np.asarray(row_ids, dtype=np.int64), "trial_names": np.asarray(trial_names, dtype="U256"),
        "object_names": object_names, "symmetry": symmetry,
    }
    return node_data, records


def _all_features(nodes: dict, include_absolute: bool) -> np.ndarray:
    object_names = nodes["object_names"]
    return np.asarray([
        _feature_vector(nodes["hand"][i], nodes["object"][i], nodes["grip"][i], object_names, nodes["symmetry"], include_absolute)
        for i in range(len(nodes["row"]))
    ], dtype=np.float64)


def _epsilon(include_absolute: bool) -> np.ndarray:
    if not include_absolute:
        return EPSILON_A.copy()
    return np.r_[EPSILON_A, [0.003, math.radians(3)] * 4].astype(np.float64)


def _compute_radii(nodes: dict, feature: np.ndarray, include_absolute: bool) -> tuple[np.ndarray, np.ndarray]:
    n = len(feature)
    if n < 2:
        raise InputError("graph requires at least two nodes")
    k = min(16, n - 1)
    tree = cKDTree(feature)
    _, nearest = tree.query(feature, k=k + 1, workers=1)
    nearest = np.asarray(nearest, dtype=np.int64).reshape(n, -1)
    neighbors = np.asarray([[j for j in row if j != i][:k] for i, row in enumerate(nearest)], dtype=np.int64)
    deltas = np.zeros((n, 12 + (8 if include_absolute else 0)), dtype=np.float64)
    for trial_id in np.unique(nodes["trial_id"]):
        ids = np.flatnonzero(nodes["trial_id"] == trial_id)
        ids = ids[np.argsort(nodes["row"][ids])]
        for pos, idx in enumerate(ids):
            other = ids[pos + 1] if pos + 1 < len(ids) else (ids[pos - 1] if pos else None)
            if other is not None:
                deltas[idx] = _pair_components(nodes, int(idx), np.asarray([other]), nodes["object_names"], nodes["symmetry"], include_absolute)[0]
    raw = np.zeros_like(deltas)
    for i in range(n):
        for j in neighbors[i]:
            raw[i] += deltas[int(j)]
    raw /= k
    radius = np.maximum(raw, _epsilon(include_absolute)[None, :])
    return radius, neighbors


def _bridge_worker_init(nodes: dict, radius: np.ndarray, include_absolute: bool, exclude: set) -> None:
    global _BRIDGE_WORKER_CONTEXT
    configure_worker_threads()
    _BRIDGE_WORKER_CONTEXT = (nodes, radius, include_absolute, exclude)


def _bridge_block_worker(bounds: tuple[int, int]) -> dict:
    nodes, radius, include_absolute, exclude = _BRIDGE_WORKER_CONTEXT
    lo, hi = bounds
    n = len(nodes["row"])
    total_components = radius.shape[1]
    rejected = np.zeros(total_components, dtype=np.int64)
    limiting = np.zeros(total_components, dtype=np.int64)
    rho_values = []
    cross_trial_obj_diffs = {name: [] for name in nodes["object_names"]}
    phase_diff = held_diff = same_trial = cross_trial = 0
    order = COMPONENT_ORDER
    if include_absolute:
        order += (12, 14, 16, 18, 13, 15, 17, 19)
    bridges = []
    js_all = np.arange(n, dtype=np.int64)
    for i in range(lo, hi):
        js = np.asarray([j for j in js_all[js_all > i] if (i, int(j)) not in exclude], dtype=np.int64)
        if not len(js):
            continue
        valid = np.ones(len(js), dtype=bool)
        first_reject = np.full(len(js), -1, dtype=np.int16)
        ratios = np.full((len(js), total_components), np.inf, dtype=np.float64)
        for component in order:
            values = _pair_components(nodes, i, js, nodes["object_names"], nodes["symmetry"], include_absolute)[:, component]
            denom = np.minimum(radius[i, component], radius[js, component])
            ratios[:, component] = values / denom
            rejected_now = valid & (values > denom)
            first_reject[rejected_now] = component
            valid[rejected_now] = False
        for component in range(total_components):
            rejected[component] += int(np.sum(first_reject == component))
        chosen = np.flatnonzero(valid)
        for j in chosen:
            pair = (i, int(js[j]))
            ratio = ratios[j] if np.all(np.isfinite(ratios[j])) else np.asarray([
                _pair_components(nodes, i, np.asarray([js[j]]), nodes["object_names"], nodes["symmetry"], include_absolute)[0, c]
                / min(radius[i, c], radius[js[j], c]) for c in range(total_components)
            ])
            max_c = int(np.argmax(ratio))
            limiting[max_c] += 1
            rho_values.append(float(np.max(ratio)))
            bridges.append(pair)
            if nodes["trial_id"][i] == nodes["trial_id"][js[j]]:
                same_trial += 1
            else:
                cross_trial += 1
                for oi, name in enumerate(nodes["object_names"]):
                    cross_trial_obj_diffs[name].append(float(np.linalg.norm(nodes["object"][i, oi, :3, 3] - nodes["object"][js[j], oi, :3, 3]) * 1000.0))
            phase_diff += int(not np.array_equal(nodes["phase"][i], nodes["phase"][js[j]]))
            held_diff += int(nodes["held"][i] != nodes["held"][js[j]])
    return {"bridges": bridges, "rejected": rejected, "limiting": limiting, "rho_values": rho_values,
            "cross_trial_obj_diffs": cross_trial_obj_diffs, "phase_diff": phase_diff,
            "held_diff": held_diff, "same_trial": same_trial, "cross_trial": cross_trial}


def _bridges(nodes: dict, radius: np.ndarray, include_absolute: bool, *, sample_check: bool, max_workers: int = MAX_WORKERS) -> tuple[np.ndarray, dict]:
    n = len(nodes["row"])
    total_components = radius.shape[1]
    rejected = np.zeros(total_components, dtype=np.int64)
    limiting = np.zeros(total_components, dtype=np.int64)
    rho_values = []
    cross_trial_obj_diffs = {name: [] for name in nodes["object_names"]}
    phase_diff = held_diff = same_trial = cross_trial = 0
    exclude = set()
    for trial_id in np.unique(nodes["trial_id"]):
        ids = np.flatnonzero(nodes["trial_id"] == trial_id)
        ids = ids[np.argsort(nodes["row"][ids])]
        exclude.update((int(a), int(b)) for a, b in zip(ids[:-1], ids[1:]))
    bounds = [(lo, min(n, lo + 512)) for lo in range(0, n, 512)]
    estimated_temp_bytes = n * (4 * total_components + 16) * np.dtype(np.float64).itemsize
    if estimated_temp_bytes > 1024**3:
        raise InputError(f"P7 block temporary estimate exceeds 1 GiB: {estimated_temp_bytes}")
    worker_count = min(max(1, int(max_workers)), len(bounds))
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=worker_count, mp_context=context,
        initializer=_bridge_worker_init,
        initargs=(nodes, radius, include_absolute, exclude),
    ) as pool:
        block_results = list(pool.map(_bridge_block_worker, bounds, chunksize=1))
    bridges = []
    for block in block_results:
        bridges.extend(block["bridges"])
        rejected += block["rejected"]
        limiting += block["limiting"]
        rho_values.extend(block["rho_values"])
        for name in nodes["object_names"]:
            cross_trial_obj_diffs[name].extend(block["cross_trial_obj_diffs"][name])
        phase_diff += block["phase_diff"]
        held_diff += block["held_diff"]
        same_trial += block["same_trial"]
        cross_trial += block["cross_trial"]
    bridges.sort(key=lambda pair: (pair[0], pair[1]))
    if bridges:
        bridge_array = np.asarray(bridges, dtype=np.int64)
    else:
        bridge_array = np.empty((0, 2), dtype=np.int64)
    check = {"sample_exact_match": True, "sample_pairs": 0, "max_bridge_rho": max(rho_values, default=0.0)}
    if sample_check and n >= 2:
        rng = np.random.default_rng(0)
        sample = np.sort(rng.choice(n, size=min(500, n), replace=False))
        reference = set()
        for ix, i in enumerate(sample):
            for j in sample[ix + 1:]:
                pair = (int(i), int(j))
                if pair in exclude:
                    continue
                values = _pair_components(nodes, int(i), np.asarray([j]), nodes["object_names"], nodes["symmetry"], include_absolute)[0]
                if np.all(values <= np.minimum(radius[i], radius[j]) + 1e-12):
                    reference.add(pair)
        sample_set = set(sample.tolist())
        computed = {tuple(pair) for pair in bridge_array if pair[0] in sample_set and pair[1] in sample_set}
        check = {"sample_exact_match": computed == reference, "sample_pairs": len(sample) * (len(sample) - 1) // 2, "reference_bridges": len(reference), "computed_bridges": len(computed), "max_bridge_rho": max(rho_values, default=0.0)}
        if computed != reference:
            raise InputError(f"graph exactness sample mismatch: {check}")
    if check["max_bridge_rho"] > 1.0 + 1e-12:
        raise InputError(f"accepted bridge rho exceeds 1: {check['max_bridge_rho']}")
    stats = {
        "bridge_count": len(bridge_array), "same_trial_bridge_count": same_trial, "cross_trial_bridge_count": cross_trial,
        "first_rejection_component_counts": rejected.tolist(), "limiting_component_counts": limiting.tolist(),
        "accepted_rho_p50_p90_max": percentiles(rho_values, (50, 90, 100)),
        "max_bridge_rho": max(rho_values, default=0.0),
        "sample_validation": check,
        "phase_different_bridge_count": phase_diff, "held_object_different_bridge_count": held_diff,
        "cross_trial_object_position_difference_mm": {name: percentiles(values, (50, 90)) for name, values in cross_trial_obj_diffs.items()},
        "worker_count": worker_count, "node_block_size": 512,
    }
    return bridge_array, stats


def _graph_costs(nodes: dict, bridges: np.ndarray) -> tuple[object, np.ndarray, dict]:
    n = len(nodes["row"])
    rows, cols, vals = [], [], []
    goals = []
    trial_groups = {}
    for tid in np.unique(nodes["trial_id"]):
        ids = np.flatnonzero(nodes["trial_id"] == tid)
        ids = ids[np.argsort(nodes["row"][ids])]
        trial_groups[int(tid)] = ids
        goals.append(int(ids[-1]))
        for a, b in zip(ids[:-1], ids[1:]):
            # Reverse temporal edges: source goal can propagate costs to predecessors.
            rows.append(int(b)); cols.append(int(a)); vals.append(5.0)
    for a, b in bridges:
        rows.extend((int(a), int(b))); cols.extend((int(b), int(a))); vals.extend((5.0, 5.0))
    reverse = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    original_rows, original_cols, original_vals = [], [], []
    for tid in np.unique(nodes["trial_id"]):
        ids = np.flatnonzero(nodes["trial_id"] == tid)
        ids = ids[np.argsort(nodes["row"][ids])]
        for a, b in zip(ids[:-1], ids[1:]):
            original_rows.append(int(a)); original_cols.append(int(b)); original_vals.append(5.0)
    for a, b in bridges:
        original_rows.extend((int(a), int(b))); original_cols.extend((int(b), int(a))); original_vals.extend((5.0, 5.0))
    original = coo_matrix((original_vals, (original_rows, original_cols)), shape=(n, n)).tocsr()
    distances = dijkstra(reverse, directed=True, indices=np.asarray(goals, dtype=np.int64), unweighted=False)
    costs = np.min(np.asarray(distances), axis=0)
    row_records = []
    shortened = []
    c_starts = []
    for tid, ids in trial_groups.items():
        name = str(nodes["trial_names"][tid])
        node_rows = nodes["row"][ids]
        goal_row = int(node_rows[-1])
        # The full data.csv row count is available from objects_pose.csv metadata later.
        row_records.append({"trial_id": tid, "trial": name, "node_rows": node_rows.tolist(), "node_costs": costs[ids].tolist(), "goal_row": goal_row})
        c_starts.append(float(costs[ids[0]]))
    return original, costs, {"trial_rows": row_records, "c_start": c_starts}


def _row_cost_arrays(nodes: dict, node_cost: np.ndarray, report: dict, trials: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    records, candidate_trial, candidate_rows = [], [], []
    own_values, cost_values, start_ratios = [], [], []
    nodes_by_trial = {int(tid): np.flatnonzero(nodes["trial_id"] == tid) for tid in np.unique(nodes["trial_id"])}
    node_cost_all = node_cost
    trial_lookup = {trial["rel"]: trial for trial in trials}
    cost_start_by_trial = {}
    for rec in report["trial_rows"]:
        tid, name = int(rec["trial_id"]), rec["trial"]
        trial = trial_lookup[name]
        table = pd.read_csv(trial_output(name) / "objects_pose.csv", usecols=["row_valid"])
        valid = np.flatnonzero(pd.to_numeric(table["row_valid"], errors="coerce").to_numpy(dtype=np.int64) == 1)
        if not len(valid):
            continue
        goal_row = int(valid[-1])
        ids = nodes_by_trial[tid]
        ids = ids[np.argsort(nodes["row"][ids])]
        node_row = nodes["row"][ids]
        trial_node_cost = node_cost_all[ids]
        row_cost = np.full(len(table), np.inf, dtype=np.float64)
        for row in valid:
            if row > goal_row:
                value = 0.0
            else:
                pos = int(np.searchsorted(node_row, row, side="right"))
                own = float(goal_row - row)
                if pos >= len(node_row):
                    value = 0.0
                else:
                    vi = int(trial_node_cost[pos]) + int(node_row[pos]) - int(row)
                    value = min(own, float(vi))
            row_cost[int(row)] = value
            own_values.append(float(goal_row - row))
            cost_values.append(value)
        cost_start_by_trial[name] = float(row_cost[int(valid[0])])
        own_by_row = goal_row - valid.astype(np.float64)
        if not np.all(np.isfinite(row_cost[valid])) or np.any(row_cost[valid] > own_by_row + 1e-12):
            raise InputError(f"row cost hard check failed for {name}")
        for start in range(max(0, len(table) - 5)):
            if np.isfinite(row_cost[start + 5]):
                candidate_trial.append(tid)
                candidate_rows.append(start)
        for row, value in enumerate(row_cost):
            if np.isfinite(value):
                records.append((tid, row, value))
    cost_array = np.asarray(records, dtype=[("trial_id", "<i4"), ("row", "<i8"), ("cost", "<f8")])
    candidate_trial = np.asarray(candidate_trial, dtype=np.int32)
    candidate_rows = np.asarray(candidate_rows, dtype=np.int64)
    return cost_array, candidate_trial, candidate_rows, {
        "own_cost_lt_fraction": float(np.mean(np.asarray(cost_values) < np.asarray(own_values))) if cost_values else None,
        "shortening_rows_p50_p90": percentiles(np.asarray(own_values) - np.asarray(cost_values), (50, 90)),
        "c_start_by_trial": cost_start_by_trial,
        "trial_length_by_trial": {name: int(len(pd.read_csv(trial_output(name) / "objects_pose.csv", usecols=["row_valid"]))) for name in cost_start_by_trial},
        "valid_row_count": int(len(cost_values)),
        "all_costs_finite": bool(np.all(np.isfinite(cost_values))),
        "all_costs_le_own": bool(np.all(np.asarray(cost_values) <= np.asarray(own_values) + 1e-12)),
    }


def _tau_kappa(nodes: dict, row_features: np.ndarray, row_trial: np.ndarray, row_ids: np.ndarray, candidate_trial: np.ndarray, candidate_rows: np.ndarray, feature_mean: np.ndarray, feature_std: np.ndarray) -> dict:
    standardized_rows = (row_features - feature_mean) / feature_std
    n = len(standardized_rows)
    if not n:
        return {"tau": None, "kappa": None, "tau_sample_count": 0}
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(n, size=min(5000, n), replace=False))
    cross16 = []
    for i in sample:
        other = np.flatnonzero(row_trial != row_trial[i])
        if not len(other):
            continue
        distances = np.linalg.norm(standardized_rows[other] - standardized_rows[i], axis=1)
        rank = min(16, len(distances))
        cross16.append(float(np.partition(distances, rank - 1)[rank - 1]))
    row_index = {(int(tid), int(row)): i for i, (tid, row) in enumerate(zip(row_trial, row_ids))}
    adjacent = []
    for tid, row in zip(candidate_trial, candidate_rows):
        a = row_index.get((int(tid), int(row)))
        b = row_index.get((int(tid), int(row) + 5))
        if a is None or b is None:
            continue
        distance = float(np.linalg.norm(standardized_rows[a] - standardized_rows[b]))
        if distance > 0:
            adjacent.append(5.0 / distance)
    kappa = float(np.median(adjacent)) if adjacent else None
    return {
        "tau": float(np.percentile(cross16, 90)) if cross16 else None,
        "kappa": kappa,
        "tau_sample_count": int(len(sample)),
        "tau_other_trial_16th_distance_p90": float(np.percentile(cross16, 90)) if cross16 else None,
        "kappa_sample_count": len(adjacent),
    }


def _all_valid_row_features(nodes: dict, objects_cfg: dict, include_absolute: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trial_names = [str(name) for name in nodes["trial_names"]]
    trial_id_by_name = {name: i for i, name in enumerate(trial_names)}
    features, trial_ids, row_ids = [], [], []
    object_names = nodes["object_names"]
    for name, tid in trial_id_by_name.items():
        check_data_root()
        table = pd.read_csv(trial_output(name) / "objects_pose.csv")
        valid = pd.to_numeric(table["row_valid"], errors="coerce").to_numpy(dtype=np.int64) == 1
        for object_name in object_names:
            valid &= pd.to_numeric(table[f"{object_name}_valid"], errors="coerce").to_numpy(dtype=np.int64) == 1
        for row_id in np.flatnonzero(valid):
            row = table.iloc[int(row_id)]
            hands, objects = [], []
            for side in ("left", "right"):
                p = np.asarray([row[f"{side}_hand_p{axis}"] for axis in "xyz"], dtype=np.float64)
                q = np.asarray([row[f"{side}_hand_q{axis}"] for axis in ("w", "x", "y", "z")], dtype=np.float64)
                hands.append(np.block([[quat_wxyz_to_matrix(q), p[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
            for object_name in object_names:
                p = np.asarray([row[f"{object_name}_p{axis}"] for axis in "xyz"], dtype=np.float64)
                q = np.asarray([row[f"{object_name}_q{axis}"] for axis in ("w", "x", "y", "z")], dtype=np.float64)
                objects.append(np.block([[quat_wxyz_to_matrix(q), p[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
            grips = np.asarray([float(row[f"{side}_grip_q"]) for side in ("left", "right")], dtype=np.float64)
            features.append(_feature_vector(np.asarray(hands), np.asarray(objects), grips, object_names, nodes["symmetry"], include_absolute))
            trial_ids.append(tid)
            row_ids.append(int(row_id))
    return np.asarray(features, dtype=np.float64), np.asarray(trial_ids, dtype=np.int32), np.asarray(row_ids, dtype=np.int64)


def _variant(nodes: dict, include_absolute: bool, *, sample_check: bool) -> dict:
    feature = _all_features(nodes, include_absolute)
    mean = np.mean(feature, axis=0)
    std = np.std(feature, axis=0)
    std[std < 1e-6] = 1.0
    standardized = (feature - mean) / std
    radius, _ = _compute_radii(nodes, standardized, include_absolute)
    bridges, bridge_stats = _bridges(nodes, radius, include_absolute, sample_check=sample_check)
    graph, node_cost, cost_report = _graph_costs(nodes, bridges)
    return {
        "feature": standardized, "mean": mean, "std": std, "radius": radius,
        "bridges": bridges, "bridge_stats": bridge_stats, "graph": graph,
        "node_cost": node_cost, "cost_report": cost_report,
    }


def run_p7() -> dict:
    check_data_root()
    manifest = load_or_create_manifest()
    verify_manifest(manifest)
    objects_cfg, _, _, _ = configs()
    nodes, trial_records = _read_nodes(objects_cfg)
    if len(nodes["row"]) < 2:
        raise InputError("fewer than two eligible graph nodes")
    graph_dir = OUTPUT_ROOT / "graph"
    graph_dir.mkdir(parents=True, exist_ok=True)
    signature = {
        "code_commit": code_commit(),
        "configuration_sha256": manifest["configuration_sha256"],
        "trials": {name: item["sha256"] for name, item in manifest["trials"].items()},
    }
    expected_outputs = [
        graph_dir / "nodes.npz", graph_dir / "radii.npy", graph_dir / "edges_csr.npz",
        graph_dir / "cost_rows.npy", graph_dir / "candidates.npz", graph_dir / "tau_kappa.json",
        graph_dir / "features_mu_sigma.npz", graph_dir / "graph_B_stats.json",
    ]
    existing = [str(path) for path in expected_outputs if path.exists()]
    if len(existing) == len(expected_outputs):
        saved = json.loads((graph_dir / "tau_kappa.json").read_text(encoding="utf-8"))
        if not signature_matches_inputs(saved.get("signature", {}), signature):
            raise InputError("graph input/configuration hashes differ; use prep_v2 per §12")
        return saved["result"]
    if existing:
        raise InputError(f"refusing to overwrite graph artifacts: {existing}")
    a = _variant(nodes, False, sample_check=True)
    b = _variant(nodes, True, sample_check=False)
    cost_rows, candidate_trial, candidate_row, row_stats = _row_cost_arrays(nodes, a["node_cost"], a["cost_report"], discover_trials())
    _, _, _, b_row_stats = _row_cost_arrays(nodes, b["node_cost"], b["cost_report"], discover_trials())
    row_features, row_trial, row_ids = _all_valid_row_features(nodes, objects_cfg, False)
    tau_kappa = _tau_kappa(nodes, row_features, row_trial, row_ids, candidate_trial, candidate_row, a["mean"], a["std"])
    components = ("gripper_left", "gripper_right", "box_hand_left_pos", "box_hand_left_rot", "box_hand_right_pos", "box_hand_right_rot", "parcel_hand_left_pos", "parcel_hand_left_rot", "parcel_hand_right_pos", "parcel_hand_right_rot", "box_parcel_pos", "box_parcel_rot")
    r_stats = {
        name: {"p10_p50_p90": percentiles(a["radius"][:, i], (10, 50, 90)), "epsilon": float(EPSILON_A[i]), "epsilon_floor_fraction": float(np.mean(a["radius"][:, i] <= EPSILON_A[i] + 1e-12))}
        for i, name in enumerate(components)
    }
    goal_stats = {
        "node_count": int(len(nodes["row"])), "trial_count": int(len(np.unique(nodes["trial_id"]))),
        "trial_inclusion": trial_records, "radii": r_stats,
        "component_order": list(components),
        "graph_A": a["bridge_stats"], "row_cost": row_stats,
        "C_start_over_trial_length_median": float(np.median([
            value / max(1, row_stats["trial_length_by_trial"][name] - 1)
            for name, value in row_stats["c_start_by_trial"].items()
        ])) if row_stats["c_start_by_trial"] else None,
        **tau_kappa,
    }
    np.savez_compressed(
        graph_dir / "nodes.npz", trial=nodes["trial_id"], row=nodes["row"], o=a["feature"].astype(np.float32),
        phase=nodes["phase"], held_object=nodes["held"], trial_names=nodes["trial_names"],
    )
    np.save(graph_dir / "radii.npy", a["radius"].astype(np.float32), allow_pickle=False)
    from scipy.sparse import save_npz
    save_npz(graph_dir / "edges_csr.npz", a["graph"])
    np.save(graph_dir / "cost_rows.npy", cost_rows, allow_pickle=False)
    np.savez_compressed(graph_dir / "candidates.npz", trial=candidate_trial, row=candidate_row)
    np.savez_compressed(graph_dir / "features_mu_sigma.npz", mu=a["mean"], sigma=a["std"])
    write_json_once(graph_dir / "tau_kappa.json", {"signature": signature, "result": goal_stats})
    b_stats = {
        "signature": signature,
        "node_count": int(len(nodes["row"])), "graph_B": b["bridge_stats"],
        "row_cost": b_row_stats,
    }
    write_json_once(graph_dir / "graph_B_stats.json", b_stats)
    return goal_stats
