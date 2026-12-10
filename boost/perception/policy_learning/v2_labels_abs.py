from __future__ import annotations

import json
import time
import numpy as np
import torch
from scipy.spatial.distance import cdist

from .common import EXPECTED_TRIAL_COUNT, OUTPUT_ROOT as V1_ROOT, PolicyLearningError, read_json, sha256_file, sha256_json
from .dual import _row_tolerances, _physical_candidate_distances
from .graph_train import GRAPH_TRAIN_DIR
from .labels import EPSILON, RHO, SOLVE_ITERATIONS, SOLVE_SIGMA
from .candidate_diag import _nearest_indices
from .v2_common import V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import ROWS_PATH as V2_ROWS, NORM_PATH as V2_NORM
from .v2_absolute import (
    absolute_pose_errors, node_absolute_targets, percentile_summary,
    row_plus_five_indices, targets_from_future_rows,
)


LABEL_DIR = V2_ROOT / "labels_abs"
LABEL_OUTPUTS = tuple(f"{name}.npy" for name in (
    "states", "zhat", "mprev", "goals", "weights", "energy", "source",
))
QUERY_BLOCK = 128
SOLVE_BLOCK = 64
CANDIDATES = 64
LABEL_SLOTS = CANDIDATES + 1
ALPHA = 1.5
GRIP_EPSILON = 0.24


def _solve_pd(ga: np.ndarray, gz: np.ndarray, lin: np.ndarray, wz: np.ndarray,
              mask: np.ndarray, kappa_t: float, kappa_z: float,
              device: torch.device) -> tuple[np.ndarray, dict]:
    """V1 v2.1pm primal-dual MAP solver, generalized to 64 graph candidates."""
    mask_np = np.asarray(mask, dtype=bool)
    batch, slots = mask_np.shape
    result = np.zeros((batch, slots), dtype=np.float64)
    active = mask_np.sum(axis=1)
    if np.any(active == 0):
        raise PolicyLearningError("MAP simplex received an empty candidate mask")
    single = active == 1
    result[np.flatnonzero(single), np.argmax(mask_np[single], axis=1)] = 1.0
    multi_indices = np.flatnonzero(active > 1)
    if not len(multi_indices):
        return result, {"fallback_count": 0, "not_converged_count": 0}

    dtype = torch.float64

    def tensor(value, *, boolean=False):
        return torch.as_tensor(value, dtype=torch.bool if boolean else dtype, device=device)

    ga_t = tensor(np.asarray(ga)[multi_indices])
    gz_t = tensor(np.asarray(gz)[multi_indices])
    lin_t = tensor(np.asarray(lin)[multi_indices])
    wz_t = tensor(np.asarray(wz)[multi_indices])
    mask_t = tensor(mask_np[multi_indices], boolean=True)
    mask_f = mask_t.to(dtype)
    count = mask_f.sum(dim=1)
    min_lin = torch.where(mask_t, lin_t, torch.inf).min(dim=1).values
    lin_shift = torch.where(mask_t, lin_t - min_lin[:, None], 0.0)
    max_lin = torch.where(mask_t, lin_shift, 0.0).max(dim=1).values
    max_a = torch.where(mask_t, torch.diagonal(ga_t, dim1=1, dim2=2), 0.0).max(dim=1).values
    max_z = torch.where(mask_t, torch.diagonal(gz_t, dim1=1, dim2=2), 0.0).max(dim=1).values
    scale = (1.0 + max_lin + kappa_t * torch.sqrt(torch.clamp(max_a, min=0.0))
             + wz_t * kappa_z * torch.sqrt(torch.clamp(max_z, min=0.0)))
    lin_s = lin_shift / scale[:, None]
    kt_s = kappa_t / scale
    kz_s = kappa_z / scale
    rho_s = RHO / scale
    eye = torch.eye(slots, dtype=dtype, device=device)
    active_count = count

    def value_grad(lam):
        extra = lam.ndim - 2
        ba = torch.einsum("bij,b...j->b...i", ga_t, lam)
        bz = torch.einsum("bij,b...j->b...i", gz_t, lam)
        qa = torch.clamp((lam * ba).sum(dim=-1), min=0.0)
        qz = torch.clamp((lam * bz).sum(dim=-1), min=0.0)
        ra = torch.sqrt(qa + EPSILON * EPSILON)
        rz = torch.sqrt(qz + EPSILON * EPSILON)
        expand = (1,) * extra
        lin_e = lin_s.reshape((len(lin_s),) + expand + (slots,))
        kt_e = kt_s.reshape((len(kt_s),) + expand)
        kz_e = kz_s.reshape((len(kz_s),) + expand)
        rho_e = rho_s.reshape((len(rho_s),) + expand)
        wz_e = wz_t.reshape((len(wz_t),) + expand)
        grad = (lin_e + kt_e[..., None] * ba / ra[..., None]
                + (wz_e * kz_e)[..., None] * bz / rz[..., None]
                + rho_e[..., None] * lam)
        return grad, ba, bz, ra, rz

    def residual(lam, mu, nu):
        grad, _, _, _, _ = value_grad(lam)
        extra = lam.ndim - 2
        expand = (1,) * extra
        mask_e = mask_t.reshape((len(mask_t),) + expand + (slots,))
        active_e = active_count.reshape((len(active_count),) + expand)
        rd = torch.where(mask_e, grad - mu + nu[..., None], 0.0)
        rp = lam.sum(dim=-1) - 1.0
        gap = (lam * mu).sum(dim=-1) / active_e
        rc = torch.where(mask_e, lam * mu - SOLVE_SIGMA * gap[..., None], 0.0)
        norm = torch.sqrt((rd * rd).sum(dim=-1) + rp * rp + (rc * rc).sum(dim=-1))
        return rd, rp, rc, gap, norm

    lam = mask_f / count[:, None]
    mu = mask_f.clone()
    nu = torch.zeros(len(lam), dtype=dtype, device=device)
    rd, rp, _, gap, _ = residual(lam, mu, nu)
    converged = ((gap <= 1e-12) & (rd.abs().max(dim=1).values <= 1e-10) & (rp.abs() <= 1e-12))
    for step in range(SOLVE_ITERATIONS):
        _, ba, bz, ra, rz = value_grad(lam)
        hess_a = ga_t / ra[:, None, None] - (ba[:, :, None] * ba[:, None, :]) / ra[:, None, None] ** 3
        hess_z = gz_t / rz[:, None, None] - (bz[:, :, None] * bz[:, None, :]) / rz[:, None, None] ** 3
        hess = (kt_s[:, None, None] * hess_a
                + (wz_t * kz_s)[:, None, None] * hess_z + rho_s[:, None, None] * eye)
        rd, rp, rc, _, norm0 = residual(lam, mu, nu)
        safe_lam = torch.where(mask_t, lam, 1.0)
        ratio = torch.where(mask_t, mu / safe_lam, 0.0)
        matrix = hess + eye[None] * ratio[:, :, None]
        pair_mask = mask_t[:, :, None] & mask_t[:, None, :]
        matrix = torch.where(pair_mask, matrix, 0.0) + eye[None] * (~mask_t).to(dtype)[:, :, None]
        rhs = torch.where(mask_t, -rd - rc / safe_lam, 0.0)
        diagonal_scale = torch.sqrt(torch.clamp(torch.diagonal(matrix, dim1=1, dim2=2), min=torch.finfo(dtype).tiny))
        matrix_scaled = matrix / diagonal_scale[:, :, None] / diagonal_scale[:, None, :]
        rhs_scaled = rhs / diagonal_scale
        one_scaled = mask_f / diagonal_scale
        solved_scaled = torch.linalg.solve(matrix_scaled, torch.stack((rhs_scaled, one_scaled), dim=-1))
        a = solved_scaled[:, :, 0] / diagonal_scale
        b = solved_scaled[:, :, 1] / diagonal_scale
        schur = (mask_f * b).sum(dim=1)
        dnu = (rp + (mask_f * a).sum(dim=1)) / schur
        dlam = a - b * dnu[:, None]
        dmu = torch.where(mask_t, (-rc - mu * dlam) / safe_lam, 0.0)
        denom_lam = torch.where(dlam < 0.0, dlam, -1.0)
        denom_mu = torch.where(dmu < 0.0, dmu, -1.0)
        ratio_lam = torch.where(mask_t & (dlam < 0.0), -lam / denom_lam, torch.inf)
        ratio_mu = torch.where(mask_t & (dmu < 0.0), -mu / denom_mu, torch.inf)
        step0 = torch.minimum(torch.ones_like(schur), 0.99 * torch.minimum(
            ratio_lam.min(dim=1).values, ratio_mu.min(dim=1).values))
        candidates = step0[:, None] * torch.pow(
            torch.full((20,), 0.5, dtype=dtype, device=device),
            torch.arange(20, dtype=dtype, device=device)[None, :])
        lam_try = lam[:, None, :] + candidates[:, :, None] * dlam[:, None, :]
        mu_try = mu[:, None, :] + candidates[:, :, None] * dmu[:, None, :]
        nu_try = nu[:, None] + candidates * dnu[:, None]
        _, rp_try, _, _, norm_try = residual(lam_try, mu_try, nu_try)
        acceptable = norm_try <= (1.0 - 0.01 * candidates) * norm0[:, None]
        any_ok = acceptable.any(dim=1)
        index = torch.where(any_ok, acceptable.to(torch.int64).argmax(dim=1), torch.full_like(step0, 19, dtype=torch.int64))
        step_size = candidates.gather(1, index[:, None])[:, 0]
        step_size = torch.where(converged, 0.0, step_size)
        next_lam = torch.where(mask_t, lam + step_size[:, None] * dlam, 0.0)
        next_mu = torch.where(mask_t, mu + step_size[:, None] * dmu, 0.0)
        next_nu = nu + step_size * dnu
        rd1, rp1, _, gap1, _ = residual(next_lam, next_mu, next_nu)
        converged = converged | ((gap1 <= 1e-12) & (rd1.abs().max(dim=1).values <= 1e-10)
                                 & (rp1.abs() <= 1e-12))
        lam, mu, nu = next_lam, next_mu, next_nu

    lam_out = torch.where(mask_t & (lam > 1e-10), lam, 0.0)
    lam_out = lam_out / lam_out.sum(dim=1, keepdim=True).clamp_min(torch.finfo(dtype).tiny)
    diag_a = torch.diagonal(ga_t, dim1=1, dim2=2)
    diag_z = torch.diagonal(gz_t, dim1=1, dim2=2)
    vertices = lin_t + kappa_t * torch.sqrt(torch.clamp(diag_a, min=0.0) + EPSILON**2)
    vertices += wz_t[:, None] * kappa_z * torch.sqrt(torch.clamp(diag_z, min=0.0) + EPSILON**2) + 0.5 * RHO
    chosen = torch.where(mask_t, vertices, torch.inf).argmin(dim=1)
    vertex = torch.nn.functional.one_hot(chosen, slots).to(dtype)
    value_out = (lam_out * lin_t).sum(dim=1)
    value_out += kappa_t * torch.sqrt(torch.clamp(torch.einsum("bi,bij,bj->b", lam_out, ga_t, lam_out), min=0.0) + EPSILON**2)
    value_out += wz_t * kappa_z * torch.sqrt(torch.clamp(torch.einsum("bi,bij,bj->b", lam_out, gz_t, lam_out), min=0.0) + EPSILON**2)
    value_out += 0.5 * RHO * (lam_out * lam_out).sum(dim=1)
    row = torch.arange(len(lam_out), device=device)
    fallback = value_out > vertices[row, chosen]
    lam_out = torch.where(fallback[:, None], vertex, lam_out)
    result[multi_indices] = lam_out.detach().cpu().numpy()
    return result, {
        "fallback_count": int(fallback.sum().item()),
        "not_converged_count": int((~converged).sum().item()),
    }


def _successors(nodes: dict, node_cost: np.ndarray, node_z_valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    trial = nodes["trial"].astype(np.int32, copy=False)
    rows = nodes["row"].astype(np.int64, copy=False)
    lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(zip(trial, rows))}
    successor = np.asarray([lookup.get((int(tid), int(row) + 5), -1)
                            for tid, row in zip(trial, rows)], dtype=np.int64)
    has = successor >= 0
    cost = np.full(len(successor), np.inf, dtype=np.float64)
    cost[has] = 5.0 + node_cost[successor[has]]
    valid = has & node_z_valid & np.isfinite(cost)
    return valid, cost


def _v2_targets(query_a: np.ndarray, query_p: np.ndarray, query_trial: np.ndarray,
                query_rows: np.ndarray, query_grip: np.ndarray,
                query_zhat: np.ndarray, query_mprev: np.ndarray,
                a_nodes: np.ndarray, p_nodes: np.ndarray, nodes: dict,
                a_raw: np.ndarray, a_tol: np.ndarray, p_raw: np.ndarray, p_tol: np.ndarray,
                node_cost: np.ndarray, node_z: np.ndarray, node_z_valid: np.ndarray,
                z_mean: np.ndarray, z_std: np.ndarray, kappa: float, kappa_z: float,
                device: torch.device) -> dict:
    n_rows, n_nodes = len(query_a), len(a_nodes)
    expected_nodes = len(nodes["row"])
    if a_nodes.shape != (expected_nodes, 128) or p_nodes.shape != (expected_nodes, 128):
        raise PolicyLearningError(f"dual′ node feature shape differs: {a_nodes.shape}, {p_nodes.shape}")
    node_trial = nodes["trial"].astype(np.int32, copy=False)
    node_row = nodes["row"].astype(np.int64, copy=False)
    align_neighbors, align_dist, _, _, align_workers = _nearest_indices(
        query_a, query_trial, a_nodes, node_trial,
    )
    physical_neighbors, _, _, _, p_workers = _nearest_indices(query_p, query_trial, p_nodes, node_trial)
    self_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(zip(node_trial, node_row))}
    self_node = np.asarray([self_lookup.get((int(tid), int(row)), -1)
                            for tid, row in zip(query_trial, np.asarray(query_rows, dtype=np.int64))], dtype=np.int64)
    query_a_tol = _row_tolerances(align_neighbors, a_raw, self_node)
    query_p_tol = _row_tolerances(physical_neighbors, p_raw, self_node)
    candidate_ids = align_neighbors[:, :CANDIDATES].astype(np.int64, copy=True)
    candidate_da = align_dist[:, :CANDIDATES].astype(np.float32, copy=True)
    candidate_dp = _physical_candidate_distances(query_p, p_nodes, candidate_ids).astype(np.float32, copy=False)
    candidate_grip = np.abs(query_grip[:, None] - nodes["right_gripper_q"][candidate_ids])
    valid_node, cost_node = _successors(nodes, node_cost, node_z_valid)
    mask = (
        valid_node[candidate_ids]
        & (candidate_da < np.minimum(query_a_tol[:, None], a_tol[candidate_ids]))
        & (candidate_dp < ALPHA * np.minimum(query_p_tol[:, None], p_tol[candidate_ids]))
        & (candidate_grip < GRIP_EPSILON)
    )
    pre_fallback_count = mask.sum(axis=1).astype(np.int16)
    empty_rows = np.flatnonzero(pre_fallback_count == 0)
    fallback_grip = 0
    fallback_closest = 0
    valid_ids = np.flatnonzero(valid_node)
    if not len(valid_ids):
        raise PolicyLearningError("dual′ graph has no node with a finite row+5 target")
    for lo in range(0, len(empty_rows), QUERY_BLOCK):
        selected_rows = empty_rows[lo:lo + QUERY_BLOCK]
        distances = cdist(query_a[selected_rows].astype(np.float32), a_nodes[valid_ids].astype(np.float32), metric="euclidean").astype(np.float32)
        grips = np.abs(query_grip[selected_rows, None] - nodes["right_gripper_q"][valid_ids][None, :])
        for local, row_index in enumerate(selected_rows):
            matching = np.flatnonzero(grips[local] < GRIP_EPSILON)
            if len(matching):
                chosen_position = int(matching[int(np.argmin(distances[local, matching]))])
                fallback_grip += 1
            else:
                chosen_position = int(np.argmin(distances[local]))
                fallback_closest += 1
            chosen = int(valid_ids[chosen_position])
            candidate_ids[row_index, 0] = chosen
            candidate_da[row_index, 0] = float(distances[local, chosen_position])
            candidate_dp[row_index, 0] = float(np.linalg.norm(query_p[row_index] - p_nodes[chosen]))
            candidate_grip[row_index, 0] = abs(float(query_grip[row_index] - nodes["right_gripper_q"][chosen]))
            mask[row_index, :] = False
            mask[row_index, 0] = True

    candidate_count = mask.sum(axis=1).astype(np.int16)
    if np.any(candidate_count < 1) or np.any(candidate_count > CANDIDATES):
        raise PolicyLearningError("v2 target fallback left an empty or oversized candidate set")
    zbar = ((node_z.astype(np.float64) - z_mean) / z_std).astype(np.float32)
    zhat_bar = np.where(query_mprev[:, None] > 0,
                        (query_zhat.astype(np.float64) - z_mean) / z_std, 0.0).astype(np.float32)
    goals = np.zeros((n_rows, LABEL_SLOTS, 7), dtype=np.float32)
    weights = np.zeros((n_rows, LABEL_SLOTS), dtype=np.float32)
    energy = np.full((n_rows, LABEL_SLOTS), np.inf, dtype=np.float32)
    map_target = np.zeros((n_rows, 7), dtype=np.float32)
    map_weights = np.zeros((n_rows, CANDIDATES), dtype=np.float32)
    map_slot = np.zeros(n_rows, dtype=bool)
    solver_fallback = 0
    solver_not_converged = 0
    other_candidate_count = 0
    other_weight_mass = np.zeros(n_rows, dtype=np.float64)
    max_node_other = np.zeros(n_rows, dtype=bool)
    max_slot_map = np.zeros(n_rows, dtype=bool)
    for lo in range(0, n_rows, SOLVE_BLOCK):
        hi = min(n_rows, lo + SOLVE_BLOCK)
        ids = candidate_ids[lo:hi]
        active = mask[lo:hi]
        candidate_z = zbar[ids]
        candidate_cost = cost_node[ids].astype(np.float64)
        candidate_da_block = candidate_da[lo:hi].astype(np.float64)
        delta_z = candidate_z.astype(np.float64) - zhat_bar[lo:hi, None, :].astype(np.float64)
        node_energy = candidate_cost + kappa * candidate_da_block
        node_energy += query_mprev[lo:hi, None] * kappa_z * np.linalg.norm(delta_z, axis=2)
        candidate_cost[~active] = 0.0
        node_energy[~active] = 0.0
        delta_a = a_nodes[ids].astype(np.float64) - query_a[lo:hi, None, :].astype(np.float64)
        delta_a[~active] = 0.0
        delta_z[~active] = 0.0
        ga = np.einsum("bpd,bqd->bpq", delta_a, delta_a, optimize=True)
        gz = np.einsum("bpd,bqd->bpq", delta_z, delta_z, optimize=True)
        pair_mask = active[:, :, None] & active[:, None, :]
        ga[~pair_mask] = 0.0
        gz[~pair_mask] = 0.0
        lam, solver = _solve_pd(ga, gz, candidate_cost, query_mprev[lo:hi].astype(np.float64),
                                active, kappa, kappa_z, device)
        solver_fallback += solver["fallback_count"]
        solver_not_converged += solver["not_converged_count"]
        mix_a = np.maximum(np.einsum("bi,bij,bj->b", lam, ga, lam, optimize=True), 0.0)
        mix_z = np.maximum(np.einsum("bi,bij,bj->b", lam, gz, lam, optimize=True), 0.0)
        map_e = np.einsum("bi,bi->b", lam, candidate_cost, optimize=True)
        map_e += kappa * np.sqrt(mix_a) + query_mprev[lo:hi] * kappa_z * np.sqrt(mix_z)
        include_map = np.max(lam, axis=1) < 0.999
        map_slot[lo:hi] = include_map
        map_target[lo:hi] = np.einsum("bi,bid->bd", lam, candidate_z).astype(np.float32)
        map_weights[lo:hi] = lam.astype(np.float32)
        logits = np.full((hi - lo, LABEL_SLOTS), -np.inf, dtype=np.float64)
        logits[:, :CANDIDATES] = np.where(active, -node_energy, -np.inf)
        logits[include_map, CANDIDATES] = -map_e[include_map]
        max_logits = np.max(logits, axis=1, keepdims=True)
        row_weights = np.exp(logits - max_logits)
        row_weights[~np.isfinite(logits)] = 0.0
        sums = row_weights.sum(axis=1, keepdims=True)
        if np.any(~np.isfinite(sums)) or np.any(sums <= 0.0):
            raise PolicyLearningError("v2 label softmax has an empty/non-finite row")
        row_weights /= sums
        weights[lo:hi] = row_weights.astype(np.float32)
        goals[lo:hi, :CANDIDATES] = candidate_z.astype(np.float32)
        map_rows = np.flatnonzero(include_map) + lo
        goals[map_rows, CANDIDATES] = map_target[map_rows]
        energy[lo:hi, :CANDIDATES] = np.where(active, node_energy, np.inf).astype(np.float32)
        energy[map_rows, CANDIDATES] = map_e[include_map].astype(np.float32)
        other = nodes["trial"][ids] != query_trial[lo:hi, None]
        other_candidate_count += int(np.count_nonzero(other & active))
        other_weight_mass[lo:hi] = np.sum(row_weights[:, :CANDIDATES] * other, axis=1)
        max_node = np.argmax(row_weights[:, :CANDIDATES], axis=1)
        max_node_other[lo:hi] = other[np.arange(hi - lo), max_node]
        max_slot_map[lo:hi] = np.argmax(row_weights, axis=1) == CANDIDATES
    if not np.all(np.isfinite(goals)) or not np.all(np.abs(weights.sum(axis=1) - 1.0) <= 1e-6):
        raise PolicyLearningError("v2 label hard check failed: finite goals and normalized weights required")
    return {
        "candidate_ids": candidate_ids, "candidate_count": candidate_count,
        "candidate_count_before_fallback": pre_fallback_count,
        "fallback_grip_nearest_count": fallback_grip,
        "fallback_closest_count": fallback_closest,
        "goals": goals, "weights": weights, "energy": energy,
        "map_target": map_target, "map_weights": map_weights, "map_slot": map_slot,
        "solver_fallback_count": solver_fallback,
        "solver_not_converged_count": solver_not_converged,
        "other_candidate_fraction": other_candidate_count / max(1, int(candidate_count.sum())),
        "other_weight_mass_mean": float(np.mean(other_weight_mass)),
        "max_weight_other_trial_fraction": float(np.mean(max_node_other)),
        "map_slot_fraction": float(np.mean(map_slot)),
        "max_weight_slot_is_map_fraction": float(np.mean(max_slot_map)),
        "workers": max(align_workers, p_workers),
    }


def _v1_comparison(train_v2: np.ndarray) -> dict:
    """Derive the missing cross-trial label metrics without writing to policy_v1."""
    old_rows = V1_ROOT / "data/rows.npz"
    old_norm = V1_ROOT / "norm.npz"
    old_graph = V1_ROOT / "graph_train"
    old_labels = V1_ROOT / "labels"
    with np.load(old_rows, allow_pickle=False) as saved:
        rows = {key: saved[key].copy() for key in (
            "image_features", "row_trial", "row_ids", "train_mask", "trial_names", "node_z_valid",
        )}
    with np.load(old_graph / "nodes.npz", allow_pickle=False) as saved:
        nodes = {key: saved[key].copy() for key in saved.files}
    features = np.load(old_graph / "features.npy", allow_pickle=False)
    costs = np.load(old_graph / "node_cost.npy", allow_pickle=False).astype(np.float64)
    summary = read_json(old_labels / "summary.json")
    weights = np.load(old_labels / "weights.npy", allow_pickle=False).astype(np.float64)
    tau_kappa = read_json(old_graph / "tau_kappa.json")["tau_kappa"]
    tau = float(tau_kappa["tau_cross_trial_16th_neighbor_p90"])
    kappa = float(tau_kappa["kappa_median_5_over_f_delta_5"])
    train_rows = np.flatnonzero(rows["train_mask"].astype(bool))
    if len(train_v2) != len(train_rows) or weights.shape != (len(train_rows), 17):
        raise PolicyLearningError("v1/v2 train row alignment or label weight shape differs")
    trial_names = rows["trial_names"].astype(str).tolist()
    train_names = nodes["trial_names"].astype(str).tolist()
    train_local = {name: index for index, name in enumerate(train_names)}
    query_trial = np.asarray([train_local[trial_names[int(rows["row_trial"][idx])]] for idx in train_rows], dtype=np.int32)
    node_trial = nodes["trial"].astype(np.int32)
    node_row = nodes["row"].astype(np.int64)
    node_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(zip(node_trial, node_row))}
    successor = np.asarray([node_lookup.get((int(tid), int(row) + 5), -1)
                            for tid, row in zip(node_trial, node_row)], dtype=np.int64)
    source_global = nodes["source_global_node_id"].astype(np.int64)
    valid_node = (successor >= 0) & rows["node_z_valid"][source_global].astype(bool)
    valid_node &= np.isfinite(costs[np.maximum(successor, 0)])
    query = rows["image_features"][train_rows].astype(np.float32)
    selected = np.empty((len(query), 16), dtype=np.int64)
    dist = np.empty((len(query), 16), dtype=np.float32)
    for lo in range(0, len(query), QUERY_BLOCK):
        hi = min(len(query), lo + QUERY_BLOCK)
        block = cdist(query[lo:hi], features.astype(np.float32), metric="euclidean").astype(np.float32)
        picked = np.argpartition(block, 15, axis=1)[:, :16]
        picked_dist = np.take_along_axis(block, picked, axis=1)
        order = np.argsort(picked_dist, axis=1, kind="stable")
        selected[lo:hi] = np.take_along_axis(picked, order, axis=1)
        dist[lo:hi] = np.take_along_axis(picked_dist, order, axis=1)
    mask = (dist <= tau) & (kappa * dist <= 5.0) & valid_node[selected]
    counts = mask.sum(axis=1).astype(np.int16)
    for row in np.flatnonzero(counts == 0):
        eligible = np.flatnonzero(valid_node[selected[row]])
        if len(eligible):
            chosen = int(eligible[0])
            selected[row] = selected[row, chosen]
            mask[row] = False
            mask[row, 0] = True
        else:
            global_ids = np.flatnonzero(valid_node)
            d = np.linalg.norm(features[global_ids] - query[row], axis=1)
            selected[row, 0] = int(global_ids[int(np.argmin(d))])
            mask[row] = False
            mask[row, 0] = True
        counts[row] = 1
    other = node_trial[selected] != query_trial[:, None]
    total = int(mask.sum())
    weight_nodes = weights[:, :16]
    node_max = np.argmax(weight_nodes, axis=1)
    return {
        "candidate_count_p50_p90": [float(value) for value in np.percentile(counts, [50, 90])],
        "candidate_other_trial_fraction": float(np.count_nonzero(other & mask) / max(1, total)),
        "other_trial_weight_mass_mean": float(np.mean(np.sum(weight_nodes * other, axis=1))),
        "max_weight_other_trial_fraction": float(np.mean(other[np.arange(len(other)), node_max])),
        "map_slot_fraction": summary["map_slot_fraction"],
        "nearest_replacement_count": summary["nearest_replacement_count"],
        "solver_fallback_count": summary["solver_fallback_count"],
        "solver_not_converged_count": summary["solver_not_converged_count"],
        "max_weight_slot_is_map_fraction": summary["max_weight_slot_is_map_fraction"],
        "candidate_count_summary": summary["candidate_count_p50_p90"],
    }


def _absolute_candidate_error_summary(rows: dict, targets: dict, nodes: dict,
                                     train_rows: np.ndarray, abs_mean: np.ndarray,
                                     abs_std: np.ndarray) -> dict:
    futures = row_plus_five_indices(rows)
    has_future = futures[train_rows] >= 0
    local = np.flatnonzero(has_future)
    if not len(local):
        raise PolicyLearningError("absolute label metrics have no train row+5 transitions")
    actual = targets_from_future_rows(rows, futures[train_rows[local]])
    ids = targets["candidate_ids"][local]
    candidates = targets["goals"][local, :CANDIDATES] * abs_std + abs_mean
    weights = targets["weights"][local, :CANDIDATES]
    valid = np.isfinite(targets["energy"][local, :CANDIDATES])
    best = np.argmax(np.where(valid, weights, -1.0), axis=1)
    chosen = candidates[np.arange(len(local)), best]
    position, rotation = absolute_pose_errors(chosen, actual[:, :3], actual[:, 3:9])
    best_record = {
        "count": int(len(local)),
        "position_error_mm": percentile_summary(position),
        "rotation_error_deg": percentile_summary(rotation),
    }
    other = nodes["trial"][ids] != targets["query_trial"][local, None]
    other_valid = valid & other
    has_other = np.any(other_valid, axis=1)
    other_local = np.flatnonzero(has_other)
    if len(other_local):
        other_weights = np.where(other_valid[other_local], weights[other_local], -1.0)
        other_best = np.argmax(other_weights, axis=1)
        other_goal = candidates[other_local, other_best]
        other_position, other_rotation = absolute_pose_errors(
            other_goal, actual[other_local, :3], actual[other_local, 3:9])
        other_record = {
            "count": int(len(other_local)),
            "position_error_mm": percentile_summary(other_position),
            "rotation_error_deg": percentile_summary(other_rotation),
        }
    else:
        other_record = {
            "count": 0, "position_error_mm": percentile_summary(np.empty(0)),
            "rotation_error_deg": percentile_summary(np.empty(0)),
        }
    return {"highest_weight_candidate": best_record,
            "highest_weight_other_trial_candidate": other_record}


def run_v2_labels_abs() -> dict:
    started = time.perf_counter()
    input_paths = [
        V2_ROWS, V2_NORM, V2_ROOT / "state.done.json", V1_ROOT / "split.json",
        V1_ROOT / "labels/summary.json", V1_ROOT / "data/rows.npz", V1_ROOT / "norm.npz",
        V1_ROOT / "graph_train/nodes.npz", V1_ROOT / "graph_train/features.npy",
        V1_ROOT / "graph_train/node_cost.npy", V1_ROOT / "graph_train/tau_kappa.json",
        V1_ROOT / "dual_nolw/align/features_rows.npy",
        V1_ROOT / "graph_train/nodes.npz",
        V1_ROOT / "dual_nolw/align/graph/features.npy",
        V1_ROOT / "dual_nolw/align/graph/D_raw.npy", V1_ROOT / "dual_nolw/align/graph/D.npy",
        V1_ROOT / "dual_nolw/align/graph/tau_kappa.json",
        V1_ROOT / "dual_nolw/pca/graph/features.npy",
        V1_ROOT / "dual_nolw/pca/graph/D_raw.npy", V1_ROOT / "dual_nolw/pca/graph/D.npy",
        V1_ROOT / "dual_nolw/a1.5/graph/done.json",
        V1_ROOT / "dual_nolw/a1.5/graph/node_cost.npy",
    ]
    input_hashes, input_sha = stage_hash(input_paths)
    with np.load(V1_ROOT / "graph_train/nodes.npz", allow_pickle=False) as saved:
        graph_node_count = len(saved["row"])
    config = {
        "graph": f"dual_nolw/a1.5/graph; {graph_node_count} nodes",
        "goal_representation": "absolute p(m), column-stacked R6, dex1 command(rad); node candidates and primal-dual MAP mixture normalized by abs_mean/abs_std",
        "candidate_rule": "aligned N64; aligned strict d<min(Dq,Dj); physical strict d<1.5*min(Dq,Dj); measured grip strict abs(delta)<0.24; finite row+5 C",
        "candidate_fallback": "nearest aligned valid-successor node satisfying grip; else nearest aligned valid-successor node",
        "candidate_slots": CANDIDATES, "map_slot": CANDIDATES,
        "query_tolerance": "mean nearest16 D_raw in each feature space; remove exact self node",
        "energy": "sum(lambda*c)+kappa_a*norm(weighted zprime-target)+m*kappa_z*norm(weighted Zbar-zhatbar)",
        "map_solver": "v1 v2.1pm primal-dual; 60 iterations; rho=0.01; sigma=0.1",
        "softmax": "node plus optional MAP energy; temperature=1",
    }
    config_sha = sha256_json(config)
    outputs = [LABEL_DIR / name for name in LABEL_OUTPUTS] + [LABEL_DIR / "summary.json"]
    done = validate_stage("labels_abs", input_sha, config_sha, outputs)
    if done is not None:
        return {"stage": "labels_abs", "skipped": True, **done["result"]}

    split = read_json(V1_ROOT / "split.json")
    v1_label_summary = read_json(V1_ROOT / "labels/summary.json")
    with np.load(V2_ROWS, allow_pickle=False) as saved:
        rows = {name: saved[name].copy() for name in (
            "states", "state_raw", "image_features", "actions", "hand_p", "hand_r6", "row_trial", "row_ids",
            "phase", "zhat_raw", "mprev", "trial_names", "train_mask", "node_z_raw", "node_z_valid",
            "node_hand_p", "node_hand_r6", "node_trial", "node_row",
        )}
    with np.load(V2_NORM, allow_pickle=False) as saved:
        norm = {name: saved[name].copy() for name in saved.files}
    if norm.get("abs_mean", np.empty(0)).shape != (10,) or norm.get("abs_std", np.empty(0)).shape != (10,):
        raise PolicyLearningError("policy_v2 norm.npz is missing ten-dimensional abs_mean/abs_std")
    with np.load(V1_ROOT / "graph_train/nodes.npz", allow_pickle=False) as saved:
        nodes = {name: saved[name].copy() for name in saved.files}
    graph_train_summary = read_json(V1_ROOT / "graph_train/tau_kappa.json")
    graph_train_node_count = int(graph_train_summary["result"]["node_count"])
    a_nodes = np.load(V1_ROOT / "dual_nolw/align/graph/features.npy", allow_pickle=False).astype(np.float32, copy=False)
    a_rows = np.load(V1_ROOT / "dual_nolw/align/features_rows.npy", mmap_mode="r", allow_pickle=False)
    a_raw = np.load(V1_ROOT / "dual_nolw/align/graph/D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
    a_tol = np.load(V1_ROOT / "dual_nolw/align/graph/D.npy", allow_pickle=False).astype(np.float32, copy=False)
    p_nodes = np.load(V1_ROOT / "dual_nolw/pca/graph/features.npy", allow_pickle=False).astype(np.float32, copy=False)
    p_raw = np.load(V1_ROOT / "dual_nolw/pca/graph/D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
    p_tol = np.load(V1_ROOT / "dual_nolw/pca/graph/D.npy", allow_pickle=False).astype(np.float32, copy=False)
    node_cost = np.load(V1_ROOT / "dual_nolw/a1.5/graph/node_cost.npy", allow_pickle=False).astype(np.float64)
    align_summary = read_json(V1_ROOT / "dual_nolw/align/graph/tau_kappa.json")
    kappa = float(align_summary["tau_kappa"]["kappa_median_5_over_f_delta_5"])
    kappa_z = float(v1_label_summary["kappa_z"])
    z_mean = np.asarray(norm["z_mean"], dtype=np.float64)
    z_std = np.asarray(norm["z_std"], dtype=np.float64)
    if len(split["train_trials"]) + len(split["held_out_trials"]) != EXPECTED_TRIAL_COUNT:
        raise PolicyLearningError("v2 labels split counts differ from EXPECTED_TRIAL_COUNT")
    names = rows["trial_names"].astype(str).tolist()
    train_names = nodes["trial_names"].astype(str).tolist()
    node_count = len(nodes["row"])
    if node_count != graph_train_node_count:
        raise PolicyLearningError(
            f"v2 labels graph node count differs from graph_train summary: "
            f"nodes.npz={node_count}, graph_train={graph_train_node_count}"
        )
    node_trial_ids = np.asarray(nodes["trial"], dtype=np.int64)
    if (node_trial_ids.shape != (node_count,) or np.any(node_trial_ids < 0)
            or np.any(node_trial_ids >= len(train_names))):
        raise PolicyLearningError("v2 labels node trial indices fall outside trial_names range")
    if set(train_names) != set(split["train_trials"]):
        raise PolicyLearningError("v2 labels node trial-name set differs from split train trials")
    train_local = {name: index for index, name in enumerate(train_names)}
    train_mask = rows["train_mask"].astype(bool)
    train_rows = np.flatnonzero(train_mask)
    query_names = np.asarray([names[int(tid)] for tid in rows["row_trial"]])
    if not np.array_equal(train_mask, np.isin(query_names, split["train_trials"])):
        raise PolicyLearningError("v2 data train mask differs from split")
    query_trial = np.asarray([train_local[query_names[idx]] for idx in train_rows], dtype=np.int32)
    query_grip = np.asarray(rows["state_raw"][train_rows, 145], dtype=np.float64)
    query_a = np.asarray(a_rows[train_rows], dtype=np.float32)
    query_p = np.asarray(rows["image_features"][train_rows], dtype=np.float32)
    query_zhat = rows["zhat_raw"][train_rows].astype(np.float32)
    query_mprev = rows["mprev"][train_rows].astype(np.uint8)
    source_global = nodes["source_global_node_id"].astype(np.int64)
    node_z = rows["node_z_raw"][source_global].astype(np.float32)
    node_z_valid = rows["node_z_valid"][source_global].astype(bool)
    node_absolute, absolute_hard_check = node_absolute_targets(rows, nodes)
    targets = _v2_targets(
        query_a, query_p, query_trial, rows["row_ids"][train_rows], query_grip,
        query_zhat, query_mprev,
        a_nodes, p_nodes, nodes, a_raw, a_tol, p_raw, p_tol, node_cost,
        node_z, node_z_valid, z_mean, z_std, kappa, kappa_z,
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    normalized_node_absolute = ((node_absolute - norm["abs_mean"]) / norm["abs_std"]).astype(np.float32)
    absolute_candidates = normalized_node_absolute[targets["candidate_ids"]]
    absolute_map = np.einsum("bi,bid->bd", targets["map_weights"], absolute_candidates).astype(np.float32)
    absolute_goals = np.zeros((len(train_rows), LABEL_SLOTS, 10), dtype=np.float32)
    absolute_goals[:, :CANDIDATES] = absolute_candidates
    absolute_goals[:, CANDIDATES] = absolute_map
    targets["goals"] = absolute_goals
    targets["map_target"] = absolute_map
    targets["query_trial"] = query_trial
    absolute_metrics = _absolute_candidate_error_summary(
        rows, targets, nodes, train_rows, norm["abs_mean"], norm["abs_std"])
    baseline = _v1_comparison(train_rows)
    source_dtype = np.dtype([("trial", "<U25"), ("row", "<i8")])
    source = np.empty(len(train_rows), dtype=source_dtype)
    source["trial"] = query_names[train_rows]
    source["row"] = rows["row_ids"][train_rows]
    counts_before = targets["candidate_count_before_fallback"]
    counts_after = targets["candidate_count"]
    summary = {
        "stage": "labels_abs", "row_count": len(train_rows),
        "state_shape": [len(train_rows), 156], "zhat_shape": [len(train_rows), 7],
        "goal_shape": list(targets["goals"].shape), "weight_shape": list(targets["weights"].shape),
        "graph": "dual_nolw/a1.5", "node_count": int(len(nodes["row"])),
        "goal_representation": "absolute p(m), column-stacked R6, dex1 command(rad)",
        "absolute_node_hard_check": absolute_hard_check,
        "absolute_error_summary": absolute_metrics,
        "alpha": ALPHA, "kappa_a_prime": kappa, "kappa_z": kappa_z,
        "candidate_count_before_fallback_p50_p90": [float(x) for x in np.percentile(counts_before, [50, 90])],
        "candidate_count_after_fallback_p50_p90": [float(x) for x in np.percentile(counts_after, [50, 90])],
        "candidate_empty_count": int(np.count_nonzero(counts_before == 0)),
        "fallback_nearest_with_grip_count": int(targets["fallback_grip_nearest_count"]),
        "fallback_nearest_any_count": int(targets["fallback_closest_count"]),
        "map_slot_fraction": targets["map_slot_fraction"],
        "candidate_other_trial_fraction": targets["other_candidate_fraction"],
        "other_trial_weight_mass_mean": targets["other_weight_mass_mean"],
        "max_weight_candidate_other_trial_fraction": targets["max_weight_other_trial_fraction"],
        "max_weight_slot_is_map_fraction": targets["max_weight_slot_is_map_fraction"],
        "solver_fallback_count": targets["solver_fallback_count"],
        "solver_not_converged_count": targets["solver_not_converged_count"],
        "workers": targets["workers"], "v1_comparison": baseline,
        "hard_checks": {
            "weights_sum_to_one_1e-6": bool(np.all(np.abs(targets["weights"].sum(axis=1) - 1.0) <= 1e-6)),
            "goals_finite": bool(np.all(np.isfinite(targets["goals"]))),
            "absolute_node_targets_match_future_rows": (
                absolute_hard_check["position_max_abs_error_m"] <= 1e-6
                and absolute_hard_check["rotation6_max_abs_error"] <= 1e-6
                and absolute_hard_check["grip_exact_match"]
            ),
            "goal_shape_65x10": targets["goals"].shape == (len(train_rows), 65, 10),
        },
        "seconds": time.perf_counter() - started,
    }
    if not all(summary["hard_checks"].values()):
        raise PolicyLearningError(f"v2 absolute labels hard checks failed: {summary['hard_checks']}")
    values = {
        "states.npy": rows["states"][train_rows].astype(np.float32),
        "zhat.npy": np.where(query_mprev[:, None] > 0,
                              (query_zhat - z_mean) / z_std, 0.0).astype(np.float32),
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
    return finish_stage("labels_abs", input_sha, config_sha, outputs, summary)
