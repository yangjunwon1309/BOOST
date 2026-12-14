from __future__ import annotations

import json
import time

import numpy as np
import torch
from scipy.spatial.distance import cdist

from .common import EXPECTED_TRIAL_COUNT, OUTPUT_ROOT as V1_ROOT, PolicyLearningError, read_json, sha256_file, sha256_json
from .graph_train import _row_tau_kappa
from .v2_common import V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import NORM_PATH, ROWS_PATH
from .v2_labels_abs import (
    CANDIDATES, GRIP_EPSILON, LABEL_OUTPUTS, LABEL_SLOTS, QUERY_BLOCK, SOLVE_BLOCK,
    _solve_pd, _successors,
)
from .v2_absolute import absolute_pose_errors, percentile_summary, rotation6_to_matrix


LABEL_DIR = V2_ROOT / "labels_abs_fullE"
ALIGN_DIR = V1_ROOT / "dual_nolw/align"
GRAPH_DIR = ALIGN_DIR / "graph"
NODE_COST_PATH = V1_ROOT / "dual_nolw/a1.5/graph/node_cost.npy"
KAPPA_Z_PATH = V1_ROOT / "labels/summary.json"


def _node_targets(rows: dict, nodes: dict) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    """Make absolute node-row targets and verify the graph/data row mapping."""
    source = np.asarray(nodes["source_global_node_id"], dtype=np.int64)
    graph_trial = np.asarray(nodes["trial"], dtype=np.int32)
    graph_row = np.asarray(nodes["row"], dtype=np.int64)
    data_names = np.asarray(rows["trial_names"]).astype(str)
    graph_names = np.asarray(nodes["trial_names"]).astype(str)
    if source.shape != graph_row.shape or graph_trial.shape != graph_row.shape:
        raise PolicyLearningError("fullE node source/trial/row arrays have different shapes")
    if np.any(source < 0) or np.any(source >= len(rows["node_row"])):
        raise PolicyLearningError("fullE node source ids fall outside policy rows")
    if np.any(graph_trial < 0) or np.any(graph_trial >= len(graph_names)):
        raise PolicyLearningError("fullE node trial ids fall outside graph trial_names")
    data_name_to_id = {name: index for index, name in enumerate(data_names)}
    node_names = graph_names[graph_trial]
    if set(node_names.tolist()) - set(data_name_to_id):
        missing = sorted(set(node_names.tolist()) - set(data_name_to_id))
        raise PolicyLearningError(f"fullE graph trial names are missing from policy rows: {missing}")
    data_trial = np.asarray([data_name_to_id[name] for name in node_names], dtype=np.int32)
    if not np.array_equal(data_trial, np.asarray(rows["node_trial"], dtype=np.int32)[source]):
        raise PolicyLearningError("fullE node source trial mapping differs from policy rows")
    if not np.array_equal(graph_row, np.asarray(rows["node_row"], dtype=np.int64)[source]):
        raise PolicyLearningError("fullE node source row mapping differs from policy rows")

    row_lookup = {(int(tid), int(row)): index for index, (tid, row) in
                  enumerate(zip(rows["row_trial"], rows["row_ids"]))}
    row_index = np.empty(len(graph_row), dtype=np.int64)
    for node_id, key in enumerate(zip(data_trial, graph_row)):
        row_index[node_id] = row_lookup.get((int(key[0]), int(key[1])), -1)
    if np.any(row_index < 0):
        bad = int(np.flatnonzero(row_index < 0)[0])
        raise PolicyLearningError(f"fullE graph node has no exact row in policy data: {node_names[bad]}/{graph_row[bad]}")

    row_position = np.asarray(rows["hand_p"], dtype=np.float64)[row_index]
    row_rotation = np.asarray(rows["hand_r6"], dtype=np.float64)[row_index]
    source_position = np.asarray(rows["node_hand_p"], dtype=np.float64)[source]
    source_rotation = np.asarray(rows["node_hand_r6"], dtype=np.float64)[source]
    max_position = float(np.max(np.abs(row_position - source_position)))
    max_rotation = float(np.max(np.abs(row_rotation - source_rotation)))
    if max_position > 1e-6 or max_rotation > 1e-6:
        raise PolicyLearningError(
            "fullE node-row pose hard check failed: "
            f"position max abs={max_position:.9g} m, R6 max abs={max_rotation:.9g}"
        )
    grip = np.asarray(rows["actions"], dtype=np.float32)[row_index, 7:8]
    result = np.concatenate((row_position, row_rotation, grip.astype(np.float64)), axis=1).astype(np.float32)
    if result.shape != (len(graph_row), 10) or not np.all(np.isfinite(result)):
        raise PolicyLearningError("fullE node-owned absolute targets have invalid shape or values")
    return result, {
        "node_count": int(len(graph_row)),
        "max_position_abs_difference_m": max_position,
        "max_rotation6_abs_difference": max_rotation,
        "tolerance": 1e-6,
    }, data_trial, row_index


def _target_advance(rows: dict, row_indices: np.ndarray, phases: np.ndarray,
                    goals: np.ndarray, weights: np.ndarray,
                    abs_mean: np.ndarray, abs_std: np.ndarray) -> dict:
    physical = goals.astype(np.float64) * abs_std[None, None, :] + abs_mean[None, None, :]
    expected = np.einsum("bs,bsd->bd", weights.astype(np.float64), physical)
    position, rotation = absolute_pose_errors(
        expected, rows["hand_p"][row_indices], rows["hand_r6"][row_indices]
    )
    result = {
        "count": int(len(row_indices)),
        "position_advance_mm": percentile_summary(position),
        "rotation_advance_deg": percentile_summary(rotation),
        "by_phase": {},
    }
    for phase in (0, 1, 2):
        keep = phases == phase
        result["by_phase"][str(phase)] = {
            "count": int(keep.sum()),
            "position_advance_mm": percentile_summary(position[keep]),
            "rotation_advance_deg": percentile_summary(rotation[keep]),
        }
    return result


def _tau_fallback(a_rows: np.ndarray, train_rows: np.ndarray, query_trial: np.ndarray,
                  row_ids: np.ndarray) -> float:
    result = _row_tau_kappa(
        np.asarray(a_rows[train_rows], dtype=np.float32),
        np.asarray(query_trial, dtype=np.int32),
        np.asarray(row_ids[train_rows], dtype=np.int64),
    )
    return float(result["tau_cross_trial_16th_neighbor_p90"])


def _fullE_targets(query_a: np.ndarray, query_trial: np.ndarray, query_rows: np.ndarray,
                   query_grip: np.ndarray, query_zhat: np.ndarray, query_mprev: np.ndarray,
                   a_nodes: np.ndarray, nodes: dict, node_cost: np.ndarray,
                   node_z: np.ndarray, node_z_valid: np.ndarray, node_targets_norm: np.ndarray,
                   z_mean: np.ndarray, z_std: np.ndarray, tau: float,
                   kappa: float, kappa_z: float, device: torch.device,
                   query_phase: np.ndarray | None = None,
                   node_phase: np.ndarray | None = None) -> dict:
    n_rows, n_nodes = len(query_a), len(a_nodes)
    if query_a.ndim != 2 or query_a.shape[1] != 128 or a_nodes.shape != (n_nodes, 128):
        raise PolicyLearningError(f"fullE align feature shape mismatch: rows={query_a.shape}, nodes={a_nodes.shape}")
    node_trial = np.asarray(nodes["trial"], dtype=np.int32)
    node_row = np.asarray(nodes["row"], dtype=np.int64)
    phase_gate_enabled = query_phase is not None or node_phase is not None
    if phase_gate_enabled:
        if query_phase is None or node_phase is None:
            raise PolicyLearningError("fullE phase gate requires both query_phase and node_phase")
        query_phase = np.asarray(query_phase, dtype=np.int8)
        node_phase = np.asarray(node_phase, dtype=np.int8)
        if query_phase.shape != (n_rows,) or node_phase.shape != (n_nodes,):
            raise PolicyLearningError("fullE phase gates must match query and node counts")
    if len(node_trial) != n_nodes or node_cost.shape != (n_nodes,) or node_targets_norm.shape != (n_nodes, 10):
        raise PolicyLearningError("fullE graph node arrays have inconsistent lengths")
    valid_node, successor_cost = _successors(nodes, node_cost, node_z_valid)
    valid_ids = np.flatnonzero(valid_node)
    if not len(valid_ids):
        raise PolicyLearningError("fullE has no valid node with a finite row+5 successor cost")
    if not np.all(np.isfinite(node_cost[valid_ids])):
        raise PolicyLearningError("fullE valid graph node has a non-finite own node cost")
    zbar = ((node_z.astype(np.float64) - z_mean) / z_std).astype(np.float32)
    zhat_bar = np.where(query_mprev[:, None] > 0,
                        (query_zhat.astype(np.float64) - z_mean) / z_std, 0.0).astype(np.float32)

    candidate_ids = np.zeros((n_rows, CANDIDATES), dtype=np.int64)
    candidate_da = np.zeros((n_rows, CANDIDATES), dtype=np.float32)
    mask = np.zeros((n_rows, CANDIDATES), dtype=bool)
    primary_count = np.zeros(n_rows, dtype=np.int32)
    before_cap_count = np.zeros(n_rows, dtype=np.int32)
    fallback_grip = 0
    fallback_nearest = 0
    node_grip = np.asarray(nodes["right_gripper_q"], dtype=np.float64)
    for lo in range(0, n_rows, QUERY_BLOCK):
        hi = min(n_rows, lo + QUERY_BLOCK)
        distances = cdist(query_a[lo:hi].astype(np.float32), a_nodes[valid_ids].astype(np.float32),
                          metric="euclidean").astype(np.float32)
        grip_delta = np.abs(query_grip[lo:hi, None] - node_grip[valid_ids][None, :])
        for local, row_index in enumerate(range(lo, hi)):
            same_nonfuture = ((node_trial[valid_ids] == query_trial[row_index])
                              & (node_row[valid_ids] <= query_rows[row_index]))
            eligible = ((distances[local] <= tau) & (grip_delta[local] < GRIP_EPSILON)
                        & ~same_nonfuture)
            if phase_gate_enabled:
                if query_phase[row_index] < 0:
                    raise PolicyLearningError("fullE phase-gated queries cannot be MISSING")
                eligible &= node_phase[valid_ids] == query_phase[row_index]
            selected_positions = np.flatnonzero(eligible)
            primary_count[row_index] = len(selected_positions)
            if not len(selected_positions):
                # FullE fallback excludes later same-trial rows, then prefers a grip-compatible node.
                fallback_pool = ~((node_trial[valid_ids] == query_trial[row_index])
                                  & (node_row[valid_ids] > query_rows[row_index]))
                if phase_gate_enabled:
                    fallback_pool &= node_phase[valid_ids] == query_phase[row_index]
                pool_positions = np.flatnonzero(fallback_pool)
                if phase_gate_enabled and not len(pool_positions):
                    raise PolicyLearningError(
                        f"no phase-matched fallback candidate for query {row_index} phase={query_phase[row_index]}"
                    )
                grip_positions = pool_positions[grip_delta[local, pool_positions] < GRIP_EPSILON]
                if len(grip_positions):
                    chosen_position = int(grip_positions[np.argmin(distances[local, grip_positions])])
                    fallback_grip += 1
                elif len(pool_positions):
                    chosen_position = int(pool_positions[np.argmin(distances[local, pool_positions])])
                    fallback_nearest += 1
                else:
                    chosen_position = int(np.argmin(distances[local]))
                    fallback_nearest += 1
                selected_positions = np.asarray([chosen_position], dtype=np.int64)

            selected_ids = valid_ids[selected_positions]
            selected_dist = distances[local, selected_positions]
            delta_z = zbar[selected_ids].astype(np.float64) - zhat_bar[row_index].astype(np.float64)[None, :]
            energies = node_cost[selected_ids] + kappa * selected_dist
            energies = energies + float(query_mprev[row_index]) * kappa_z * np.linalg.norm(delta_z, axis=1)
            order = np.lexsort((selected_ids, energies))[:CANDIDATES]
            chosen_ids = selected_ids[order]
            chosen_dist = selected_dist[order]
            count = len(chosen_ids)
            candidate_ids[row_index, :count] = chosen_ids
            candidate_da[row_index, :count] = chosen_dist
            mask[row_index, :count] = True
            before_cap_count[row_index] = len(selected_ids)

    candidate_count = mask.sum(axis=1).astype(np.int16)
    if np.any(candidate_count < 1) or np.any(candidate_count > CANDIDATES):
        raise PolicyLearningError("fullE candidate selection produced an empty or oversized target set")

    goals = np.zeros((n_rows, LABEL_SLOTS, 10), dtype=np.float32)
    weights = np.zeros((n_rows, LABEL_SLOTS), dtype=np.float32)
    energy = np.full((n_rows, LABEL_SLOTS), np.inf, dtype=np.float32)
    map_slot = np.zeros(n_rows, dtype=bool)
    map_weights = np.zeros((n_rows, CANDIDATES), dtype=np.float32)
    other_weight_mass = np.zeros(n_rows, dtype=np.float64)
    max_node_other = np.zeros(n_rows, dtype=bool)
    solver_fallback = 0
    solver_not_converged = 0
    other_candidates = 0
    for lo in range(0, n_rows, SOLVE_BLOCK):
        hi = min(n_rows, lo + SOLVE_BLOCK)
        ids = candidate_ids[lo:hi]
        active = mask[lo:hi]
        candidate_z = zbar[ids].astype(np.float64)
        candidate_cost = node_cost[ids].astype(np.float64)
        delta_a = a_nodes[ids].astype(np.float64) - query_a[lo:hi, None, :].astype(np.float64)
        delta_z = candidate_z - zhat_bar[lo:hi, None, :].astype(np.float64)
        delta_a[~active] = 0.0
        delta_z[~active] = 0.0
        candidate_cost[~active] = 0.0
        ga = np.einsum("bpd,bqd->bpq", delta_a, delta_a, optimize=True)
        gz = np.einsum("bpd,bqd->bpq", delta_z, delta_z, optimize=True)
        pair_mask = active[:, :, None] & active[:, None, :]
        ga[~pair_mask] = 0.0
        gz[~pair_mask] = 0.0
        lam, solver = _solve_pd(ga, gz, candidate_cost,
                                query_mprev[lo:hi].astype(np.float64), active,
                                kappa, kappa_z, device)
        solver_fallback += int(solver["fallback_count"])
        solver_not_converged += int(solver["not_converged_count"])
        mix_a = np.maximum(np.einsum("bi,bij,bj->b", lam, ga, lam, optimize=True), 0.0)
        mix_z = np.maximum(np.einsum("bi,bij,bj->b", lam, gz, lam, optimize=True), 0.0)
        map_energy = np.einsum("bi,bi->b", lam, candidate_cost, optimize=True)
        map_energy += kappa * np.sqrt(mix_a) + query_mprev[lo:hi] * kappa_z * np.sqrt(mix_z)
        include_map = np.max(lam, axis=1) < 0.999
        map_slot[lo:hi] = include_map
        map_targets = np.einsum("bi,bid->bd", lam, node_targets_norm[ids].astype(np.float64), optimize=True)
        logits = np.full((hi - lo, LABEL_SLOTS), -np.inf, dtype=np.float64)
        candidate_energy = node_cost[ids].astype(np.float64) + kappa * candidate_da[lo:hi].astype(np.float64)
        candidate_energy += query_mprev[lo:hi, None] * kappa_z * np.linalg.norm(delta_z, axis=2)
        candidate_energy[~active] = np.inf
        logits[:, :CANDIDATES] = np.where(active, -candidate_energy, -np.inf)
        logits[include_map, CANDIDATES] = -map_energy[include_map]
        max_logits = np.max(logits, axis=1, keepdims=True)
        row_weights = np.exp(logits - max_logits)
        row_weights[~np.isfinite(logits)] = 0.0
        sums = row_weights.sum(axis=1, keepdims=True)
        if np.any(~np.isfinite(sums)) or np.any(sums <= 0.0):
            raise PolicyLearningError("fullE label softmax has an empty/non-finite row")
        row_weights /= sums
        weights[lo:hi] = row_weights.astype(np.float32)
        goals[lo:hi, :CANDIDATES] = node_targets_norm[ids]
        map_rows = np.flatnonzero(include_map) + lo
        goals[map_rows, CANDIDATES] = map_targets[include_map].astype(np.float32)
        energy[lo:hi, :CANDIDATES] = np.where(active, candidate_energy, np.inf).astype(np.float32)
        energy[map_rows, CANDIDATES] = map_energy[include_map].astype(np.float32)
        map_weights[lo:hi] = lam.astype(np.float32)
        other = node_trial[ids] != query_trial[lo:hi, None]
        other_candidates += int(np.count_nonzero(other & active))
        other_weight_mass[lo:hi] = np.sum(row_weights[:, :CANDIDATES] * other, axis=1)
        max_idx = np.argmax(row_weights[:, :CANDIDATES], axis=1)
        max_node_other[lo:hi] = other[np.arange(hi - lo), max_idx]

    if not np.all(np.isfinite(goals)) or not np.all(np.abs(weights.sum(axis=1) - 1.0) <= 1e-6):
        raise PolicyLearningError("fullE labels must have finite goals and normalized weights")
    return {
        "candidate_ids": candidate_ids, "candidate_mask": mask,
        "candidate_count": candidate_count, "candidate_count_primary": primary_count,
        "candidate_count_before_cap": before_cap_count,
        "fallback_grip_count": fallback_grip, "fallback_nearest_count": fallback_nearest,
        "goals": goals, "weights": weights, "energy": energy,
        "map_weights": map_weights, "map_slot": map_slot,
        "other_candidate_fraction": other_candidates / max(1, int(candidate_count.sum())),
        "other_weight_mass_mean": float(np.mean(other_weight_mass)),
        "max_weight_other_trial_fraction": float(np.mean(max_node_other)),
        "map_slot_fraction": float(np.mean(map_slot)),
        "solver_fallback_count": solver_fallback,
        "solver_not_converged_count": solver_not_converged,
    }


def run_v2_labels_abs_fullE() -> dict:
    started = time.perf_counter()
    input_paths = [
        ROWS_PATH, NORM_PATH, V2_ROOT / "state.done.json", V1_ROOT / "split.json",
        V1_ROOT / "labels/summary.json", V1_ROOT / "graph_train/nodes.npz",
        ALIGN_DIR / "features_rows.npy", GRAPH_DIR / "features.npy", GRAPH_DIR / "tau_kappa.json",
        NODE_COST_PATH, V2_ROOT / "labels_abs/summary.json", V2_ROOT / "labels_abs.done.json",
        *(V2_ROOT / "labels_abs" / f"{name}.npy" for name in ("goals", "weights")),
    ]
    input_hashes, input_sha = stage_hash(input_paths)
    align_info = read_json(GRAPH_DIR / "tau_kappa.json").get("tau_kappa", {})
    graph_count = len(np.load(GRAPH_DIR / "features.npy", mmap_mode="r", allow_pickle=False))
    config = {
        "stage": "labels_abs_fullE", "graph": "dual_nolw/align; valid nodes over full 128-D align space",
        "candidate_rule": "valid nodes; d_align <= tau; abs(grip_q - node_gripper_q) < 0.24; exclude same-trial node_row <= query_row",
        "fallback": "when empty, nearest valid node excluding later same-trial nodes with grip gate; otherwise nearest in that pool; if pool empty nearest valid node",
        "candidate_cap": "lowest node energy, maximum 64", "node_target": "same node row hand_p, hand_r6, actions[row,7]",
        "linear_cost": "node_cost[j]", "node_count": graph_count,
        "kappa": align_info.get("kappa_median_5_over_f_delta_5"),
        "tau": align_info.get("tau_cross_trial_16th_neighbor_p90", "compute with graph_train._row_tau_kappa if absent"),
        "energy": "node_cost[j] + kappa*d_align + mprev*kappa_z*norm(zbar_j-zhatbar)",
        "candidate_slots": CANDIDATES, "map_slot": CANDIDATES,
    }
    config_sha = sha256_json(config)
    outputs = [LABEL_DIR / name for name in LABEL_OUTPUTS] + [LABEL_DIR / "summary.json"]
    done = validate_stage("labels_abs_fullE", input_sha, config_sha, outputs)
    if done is not None:
        return {"stage": "labels_abs_fullE", "skipped": True, **done["result"]}

    split = read_json(V1_ROOT / "split.json")
    if len(split["train_trials"]) + len(split["held_out_trials"]) != EXPECTED_TRIAL_COUNT:
        raise PolicyLearningError("fullE split counts differ from EXPECTED_TRIAL_COUNT")
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        rows = {name: saved[name].copy() for name in (
            "states", "state_raw", "actions", "hand_p", "hand_r6", "row_trial", "row_ids",
            "phase", "zhat_raw", "mprev", "trial_names", "train_mask", "node_z_raw", "node_z_valid",
            "node_hand_p", "node_hand_r6", "node_trial", "node_row",
        )}
    with np.load(NORM_PATH, allow_pickle=False) as saved:
        norm = {name: saved[name].copy() for name in saved.files}
    if norm.get("abs_mean", np.empty(0)).shape != (10,) or norm.get("abs_std", np.empty(0)).shape != (10,):
        raise PolicyLearningError("fullE labels require ten-dimensional abs_mean/abs_std")
    if np.any(norm["abs_std"] <= 0.0) or not np.all(np.isfinite(norm["abs_mean"])):
        raise PolicyLearningError("fullE absolute normalization values are invalid")
    with np.load(V1_ROOT / "graph_train/nodes.npz", allow_pickle=False) as saved:
        nodes = {name: saved[name].copy() for name in saved.files}
    a_nodes = np.load(GRAPH_DIR / "features.npy", mmap_mode="r", allow_pickle=False)
    a_rows = np.load(ALIGN_DIR / "features_rows.npy", mmap_mode="r", allow_pickle=False)
    node_cost = np.load(NODE_COST_PATH, allow_pickle=False).astype(np.float64)
    align_summary = read_json(GRAPH_DIR / "tau_kappa.json").get("tau_kappa", {})
    kappa = float(align_summary["kappa_median_5_over_f_delta_5"])
    tau_from_graph = align_summary.get("tau_cross_trial_16th_neighbor_p90")
    kappa_z = float(read_json(KAPPA_Z_PATH)["kappa_z"])
    if kappa <= 0.0 or not np.isfinite(kappa) or kappa_z <= 0.0 or not np.isfinite(kappa_z):
        raise PolicyLearningError(f"fullE kappa values are invalid: kappa={kappa}, kappa_z={kappa_z}")
    train_mask = np.asarray(rows["train_mask"], dtype=bool)
    train_rows = np.flatnonzero(train_mask)
    row_names = np.asarray(rows["trial_names"]).astype(str)[rows["row_trial"].astype(np.int64)]
    if not np.array_equal(train_mask, np.isin(row_names, split["train_trials"])):
        raise PolicyLearningError("fullE v2 train mask differs from saved split")
    names = np.asarray(rows["trial_names"]).astype(str)
    train_names = np.asarray(nodes["trial_names"]).astype(str)
    if set(train_names.tolist()) != set(split["train_trials"]):
        raise PolicyLearningError("fullE graph node trials differ from train split")
    train_local = {name: index for index, name in enumerate(train_names)}
    query_trial = np.asarray([train_local[row_names[index]] for index in train_rows], dtype=np.int32)
    query_rows = rows["row_ids"][train_rows].astype(np.int64)
    query_grip = rows["state_raw"][train_rows, 145].astype(np.float64)
    query_a = np.asarray(a_rows[train_rows], dtype=np.float32)
    if query_a.shape != (len(train_rows), 128) or not np.all(np.isfinite(query_a)):
        raise PolicyLearningError(f"fullE row align features have invalid shape/values: {query_a.shape}")
    node_targets, node_pose_check, node_data_trial, node_data_rows = _node_targets(rows, nodes)
    source_global = np.asarray(nodes["source_global_node_id"], dtype=np.int64)
    node_z = rows["node_z_raw"][source_global].astype(np.float32)
    node_z_valid = rows["node_z_valid"][source_global].astype(bool)
    a_nodes_array = np.asarray(a_nodes, dtype=np.float32)
    if a_nodes_array.shape != (len(nodes["row"]), 128) or node_cost.shape != (len(nodes["row"]),):
        raise PolicyLearningError("fullE graph features or node costs differ from graph node count")
    if tau_from_graph is None:
        tau = _tau_fallback(a_rows, train_rows, query_trial, rows["row_ids"])
        tau_source = "computed with graph_train._row_tau_kappa from train align rows"
    else:
        tau = float(tau_from_graph)
        tau_source = str(GRAPH_DIR / "tau_kappa.json")
    if not np.isfinite(tau) or tau <= 0.0:
        raise PolicyLearningError(f"fullE tau is invalid: {tau}")
    kappa_tau = kappa * tau
    node_targets_norm = ((node_targets.astype(np.float64) - norm["abs_mean"]) / norm["abs_std"]).astype(np.float32)
    query_zhat = rows["zhat_raw"][train_rows].astype(np.float32)
    query_mprev = rows["mprev"][train_rows].astype(np.uint8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    targets = _fullE_targets(
        query_a, query_trial, query_rows, query_grip, query_zhat, query_mprev,
        a_nodes_array, nodes, node_cost, node_z, node_z_valid, node_targets_norm,
        norm["z_mean"].astype(np.float64), norm["z_std"].astype(np.float64),
        tau, kappa, kappa_z, device,
    )
    source_dtype = np.dtype([("trial", "<U25"), ("row", "<i8")])
    source = np.empty(len(train_rows), dtype=source_dtype)
    source["trial"] = row_names[train_rows]
    source["row"] = query_rows
    target_advance = _target_advance(
        rows, train_rows, rows["phase"][train_rows], targets["goals"], targets["weights"],
        norm["abs_mean"], norm["abs_std"],
    )
    old_goals = np.load(V2_ROOT / "labels_abs/goals.npy", mmap_mode="r", allow_pickle=False)
    old_weights = np.load(V2_ROOT / "labels_abs/weights.npy", mmap_mode="r", allow_pickle=False)
    if old_goals.shape != targets["goals"].shape or old_weights.shape != targets["weights"].shape:
        raise PolicyLearningError("existing labels_abs row or target shape differs from fullE train rows")
    old_advance = _target_advance(
        rows, train_rows, rows["phase"][train_rows], np.asarray(old_goals), np.asarray(old_weights),
        norm["abs_mean"], norm["abs_std"],
    )
    count_before = targets["candidate_count_before_cap"]
    count_after = targets["candidate_count"]
    summary = {
        "stage": "labels_abs_fullE", "row_count": int(len(train_rows)),
        "state_shape": [len(train_rows), 156], "zhat_shape": [len(train_rows), 7],
        "goal_shape": list(targets["goals"].shape), "weight_shape": list(targets["weights"].shape),
        "graph": "dual_nolw/align", "node_count": int(len(nodes["row"])),
        "tau": tau, "tau_source": tau_source, "kappa": kappa, "kappa_tau": kappa_tau,
        "kappa_z": kappa_z, "candidate_rule": config["candidate_rule"],
        "candidate_count_primary_p50_p90_max": [float(x) for x in
                                                (*np.percentile(targets["candidate_count_primary"], [50, 90]),
                                                 np.max(targets["candidate_count_primary"]))],
        "candidate_count_before_cap_p50_p90_max": [float(x) for x in
                                                    (*np.percentile(count_before, [50, 90]), np.max(count_before))],
        "candidate_count_after_cap_p50_p90": [float(x) for x in np.percentile(count_after, [50, 90])],
        "candidate_empty_count": int(np.count_nonzero(targets["candidate_count_primary"] == 0)),
        "fallback_grip_count": int(targets["fallback_grip_count"]),
        "fallback_nearest_count": int(targets["fallback_nearest_count"]),
        "candidate_other_trial_fraction": targets["other_candidate_fraction"],
        "other_trial_weight_mass_mean": targets["other_weight_mass_mean"],
        "max_weight_candidate_other_trial_fraction": targets["max_weight_other_trial_fraction"],
        "map_slot_fraction": targets["map_slot_fraction"],
        "solver_fallback_count": targets["solver_fallback_count"],
        "solver_not_converged_count": targets["solver_not_converged_count"],
        "node_pose_hard_check": node_pose_check,
        "target_advance_fullE": target_advance,
        "target_advance_existing_labels_abs": old_advance,
        "hard_checks": {
            "finite_goals": bool(np.all(np.isfinite(targets["goals"]))),
            "weights_sum_to_one_1e-6": bool(np.all(np.abs(targets["weights"].sum(axis=1) - 1.0) <= 1e-6)),
            "goal_shape_65x10": targets["goals"].shape == (len(train_rows), 65, 10),
            "node_pose_matches_rows_1e-6": max(node_pose_check["max_position_abs_difference_m"],
                                                 node_pose_check["max_rotation6_abs_difference"]) <= 1e-6,
        },
        "seconds": time.perf_counter() - started,
    }
    if not all(summary["hard_checks"].values()):
        raise PolicyLearningError(f"fullE label hard checks failed: {summary['hard_checks']}")
    values = {
        "states.npy": rows["states"][train_rows].astype(np.float32),
        "zhat.npy": np.where(query_mprev[:, None] > 0,
                             (query_zhat - norm["z_mean"]) / norm["z_std"], 0.0).astype(np.float32),
        "mprev.npy": query_mprev.astype(np.uint8),
        "goals.npy": targets["goals"].astype(np.float32),
        "weights.npy": targets["weights"].astype(np.float32),
        "energy.npy": targets["energy"].astype(np.float32),
        "source.npy": source,
    }
    LABEL_DIR.mkdir(parents=True, exist_ok=False)
    for name, value in values.items():
        with (LABEL_DIR / name).open("xb") as stream:
            np.save(stream, value, allow_pickle=False)
    with (LABEL_DIR / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return finish_stage("labels_abs_fullE", input_sha, config_sha, outputs, summary)
