from __future__ import annotations

import time
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from boost.perception.image_graph_theia_t.graph import _r6_to_matrix

from .common import (
    OUTPUT_ROOT, PolicyLearningError, finish_stage, load_manifest, read_json,
    sha256_file, sha256_json, validate_done,
)
from .dataset import ROWS_PATH
from .graph_train import GRAPH_TRAIN_DIR


LABEL_DIR = OUTPUT_ROOT / "labels"
LABEL_FILES = ("states.npy", "zhat.npy", "mprev.npy", "goals.npy", "weights.npy", "energy.npy", "source.npy")
LABEL_OUTPUTS = [LABEL_DIR / name for name in LABEL_FILES]
QUERY_BLOCK = 256
SOLVE_BLOCK = 256
RHO = 0.01
EPSILON = 1e-6
SOLVE_SIGMA = 0.1
SOLVE_ITERATIONS = 60


def _stage_hashes(manifest_sha: str) -> str:
    paths = [OUTPUT_ROOT / "split.json", ROWS_PATH,
             OUTPUT_ROOT / "norm.npz", GRAPH_TRAIN_DIR / "tau_kappa.json"]
    paths.extend(GRAPH_TRAIN_DIR / name for name in (
        "nodes.npz", "features.npy", "D.npy", "node_cost.npy", "cost_rows.npy"))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"label inputs are missing: {missing}")
    return sha256_json({
        "inputs_manifest_sha256": manifest_sha,
        "artifacts": {str(path): sha256_file(path) for path in paths},
    })


def _solve_pd(ga: np.ndarray, gz: np.ndarray, lin: np.ndarray, wz: np.ndarray,
              mask: np.ndarray, kappa_t: float, kappa_z: float,
              device: torch.device) -> tuple[np.ndarray, dict]:
    """Torch port of graphcritic v21pf_flow.solve_pd for one query batch."""
    mask_np = np.asarray(mask, dtype=bool)
    batch = len(mask_np)
    result = np.zeros((batch, 16), dtype=np.float64)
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
    scale = 1.0 + max_lin + kappa_t * torch.sqrt(torch.clamp(max_a, min=0.0)) + wz_t * kappa_z * torch.sqrt(torch.clamp(max_z, min=0.0))
    lin_s = lin_shift / scale[:, None]
    kt_s = kappa_t / scale
    kz_s = kappa_z / scale
    rho_s = RHO / scale
    eye = torch.eye(16, dtype=dtype, device=device)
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
        lin_e = lin_s.reshape((len(lin_s),) + expand + (16,))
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
        mask_e = mask_t.reshape((len(mask_t),) + expand + (16,))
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
    iterations = torch.zeros(len(lam), dtype=torch.int64, device=device)
    for step in range(SOLVE_ITERATIONS):
        _, ba, bz, ra, rz = value_grad(lam)
        hess_a = ga_t / ra[:, None, None] - (ba[:, :, None] * ba[:, None, :]) / ra[:, None, None] ** 3
        hess_z = gz_t / rz[:, None, None] - (bz[:, :, None] * bz[:, None, :]) / rz[:, None, None] ** 3
        hess = kt_s[:, None, None] * hess_a + (wz_t * kz_s)[:, None, None] * hess_z + rho_s[:, None, None] * eye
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
        step0 = torch.minimum(torch.ones_like(schur), 0.99 * torch.minimum(ratio_lam.min(dim=1).values, ratio_mu.min(dim=1).values))
        candidates = step0[:, None] * torch.pow(torch.full((20,), 0.5, dtype=dtype, device=device), torch.arange(20, dtype=dtype, device=device)[None, :])
        lam_try = lam[:, None, :] + candidates[:, :, None] * dlam[:, None, :]
        mu_try = mu[:, None, :] + candidates[:, :, None] * dmu[:, None, :]
        nu_try = nu[:, None] + candidates * dnu[:, None]
        _, rp_try, _, _, norm_try = residual(lam_try, mu_try, nu_try)
        acceptable = norm_try <= (1.0 - 0.01 * candidates) * norm0[:, None]
        any_ok = acceptable.any(dim=1)
        index = torch.where(any_ok, acceptable.to(torch.int64).argmax(dim=1), torch.full_like(step0, 19, dtype=torch.int64))
        step_size = candidates.gather(1, index[:, None])[:, 0]
        step_size = torch.where(converged, 0.0, step_size)
        next_lam = lam + step_size[:, None] * dlam
        next_mu = mu + step_size[:, None] * dmu
        next_nu = nu + step_size * dnu
        next_lam = torch.where(mask_t, next_lam, 0.0)
        next_mu = torch.where(mask_t, next_mu, 0.0)
        rd1, rp1, _, gap1, _ = residual(next_lam, next_mu, next_nu)
        done_now = ((gap1 <= 1e-12) & (rd1.abs().max(dim=1).values <= 1e-10) & (rp1.abs() <= 1e-12))
        newly_done = (~converged) & done_now
        iterations = torch.where(newly_done, torch.full_like(iterations, step + 1), iterations)
        lam, mu, nu = next_lam, next_mu, next_nu
        converged = converged | done_now

    lam_out = torch.where(mask_t & (lam > 1e-10), lam, 0.0)
    lam_out = lam_out / lam_out.sum(dim=1, keepdim=True).clamp_min(torch.finfo(dtype).tiny)
    diag_a = torch.diagonal(ga_t, dim1=1, dim2=2)
    diag_z = torch.diagonal(gz_t, dim1=1, dim2=2)
    vertices = lin_t + kappa_t * torch.sqrt(torch.clamp(diag_a, min=0.0) + EPSILON**2)
    vertices += wz_t[:, None] * kappa_z * torch.sqrt(torch.clamp(diag_z, min=0.0) + EPSILON**2) + 0.5 * RHO
    chosen = torch.where(mask_t, vertices, torch.inf).argmin(dim=1)
    vertex = torch.nn.functional.one_hot(chosen, 16).to(dtype)
    value_out = (lam_out * lin_t).sum(dim=1)
    value_out += kappa_t * torch.sqrt(torch.clamp(torch.einsum("bi,bij,bj->b", lam_out, ga_t, lam_out), min=0.0) + EPSILON**2)
    value_out += wz_t * kappa_z * torch.sqrt(torch.clamp(torch.einsum("bi,bij,bj->b", lam_out, gz_t, lam_out), min=0.0) + EPSILON**2)
    value_out += 0.5 * RHO * (lam_out * lam_out).sum(dim=1)
    row = torch.arange(len(lam_out), device=device)
    vertex_value = vertices[row, chosen]
    fallback = value_out > vertex_value
    lam_out = torch.where(fallback[:, None], vertex, lam_out)
    result[multi_indices] = lam_out.detach().cpu().numpy()
    return result, {
        "fallback_count": int(fallback.sum().item()),
        "not_converged_count": int((~converged).sum().item()),
    }


def _query_targets(query_features: np.ndarray, query_trial: np.ndarray,
                   query_zhat: np.ndarray, query_mprev: np.ndarray,
                   graph_features: np.ndarray, graph_trial: np.ndarray, graph_row: np.ndarray,
                   node_z: np.ndarray, node_z_valid: np.ndarray, node_cost: np.ndarray,
                   tau: float, kappa: float, kappa_z: float, z_mean: np.ndarray,
                   z_std: np.ndarray, device: torch.device) -> dict:
    n = len(query_features)
    goals = np.zeros((n, 17, 7), dtype=np.float32)
    map_targets = np.zeros((n, 7), dtype=np.float32)
    weights = np.zeros((n, 17), dtype=np.float32)
    energy = np.full((n, 17), np.inf, dtype=np.float32)
    candidate_counts = np.zeros(n, dtype=np.int16)
    map_slot = np.zeros(n, dtype=bool)
    coverage = np.zeros(n, dtype=bool)
    map_weight = np.zeros(n, dtype=np.float64)
    entropy_exp = np.zeros(n, dtype=np.float64)
    same_trial_num = 0
    candidate_total = 0
    fallback_count = 0
    nearest_replacement_count = 0
    solver_not_converged = 0
    map_max_weight_count = 0
    nearest_index = np.empty((n, 16), dtype=np.int64)
    nearest_distance = np.empty((n, 16), dtype=np.float32)
    for lo in range(0, n, QUERY_BLOCK):
        hi = min(n, lo + QUERY_BLOCK)
        distances = cdist(query_features[lo:hi].astype(np.float32), graph_features.astype(np.float32), metric="euclidean").astype(np.float32)
        picked = np.argpartition(distances, 15, axis=1)[:, :16]
        picked_distance = np.take_along_axis(distances, picked, axis=1)
        order = np.argsort(picked_distance, axis=1, kind="stable")
        nearest_index[lo:hi] = np.take_along_axis(picked, order, axis=1)
        nearest_distance[lo:hi] = np.take_along_axis(picked_distance, order, axis=1)

    # Candidate successors use the exact row r+5 in the same trial.
    successor_lookup = {(int(tid), int(row)): idx for idx, (tid, row) in enumerate(zip(graph_trial, graph_row))}
    successor = np.full(len(graph_row), -1, dtype=np.int64)
    for idx, (tid, row) in enumerate(zip(graph_trial, graph_row)):
        successor[idx] = successor_lookup.get((int(tid), int(row) + 5), -1)
    valid_node = (successor >= 0) & node_z_valid & np.isfinite(node_cost[np.maximum(successor, 0)])
    if not np.any(valid_node):
        raise PolicyLearningError("graph_train has no nodes with a finite row+5 target")

    for lo in range(0, n, SOLVE_BLOCK):
        hi = min(n, lo + SOLVE_BLOCK)
        b = hi - lo
        candidate_ids = nearest_index[lo:hi]
        candidate_d = nearest_distance[lo:hi].astype(np.float64)
        valid = (candidate_d <= tau) & (kappa * candidate_d <= 5.0)
        valid &= valid_node[candidate_ids]
        empty = ~np.any(valid, axis=1)
        coverage[lo:hi] = ~empty
        nearest_replacement_count += int(np.count_nonzero(empty))
        for local in np.flatnonzero(empty):
            eligible_positions = np.flatnonzero(valid_node[candidate_ids[local]])
            if not len(eligible_positions):
                # The closest eligible node in the train graph is the nearest1 fallback.
                eligible_ids = np.flatnonzero(valid_node)
                d = np.linalg.norm(graph_features[eligible_ids] - query_features[lo + local], axis=1)
                chosen = int(eligible_ids[int(np.argmin(d))])
                candidate_ids[local, 0] = chosen
                candidate_d[local, 0] = float(np.linalg.norm(graph_features[chosen] - query_features[lo + local]))
                valid[local] = False
                valid[local, 0] = True
            else:
                chosen_position = int(eligible_positions[0])
                keep_id, keep_d = candidate_ids[local, chosen_position], candidate_d[local, chosen_position]
                candidate_ids[local] = keep_id
                candidate_d[local] = keep_d
                valid[local] = False
                valid[local, 0] = True
        count = valid.sum(axis=1)
        candidate_counts[lo:hi] = count.astype(np.int16)
        candidate_total += int(count.sum())
        for local in range(b):
            active = np.flatnonzero(valid[local])
            node_ids = candidate_ids[local, active]
            same_trial_num += int(np.count_nonzero(graph_trial[node_ids] == query_trial[lo + local]))
        graph_successor = successor[candidate_ids]
        zbar = ((node_z[candidate_ids] - z_mean) / z_std).astype(np.float64)
        zbar[~valid] = 0.0
        candidate_cost = 5.0 + node_cost[np.maximum(graph_successor, 0)]
        candidate_cost[~valid] = 0.0
        delta_f = graph_features[candidate_ids].astype(np.float64) - query_features[lo:hi, None, :].astype(np.float64)
        delta_f[~valid] = 0.0
        delta_z = zbar - query_zhat[lo:hi, None, :].astype(np.float64)
        delta_z[~valid] = 0.0
        ga = np.einsum("bpd,bqd->bpq", delta_f, delta_f, optimize=True)
        gz = np.einsum("bpd,bqd->bpq", delta_z, delta_z, optimize=True)
        pair_mask = valid[:, :, None] & valid[:, None, :]
        ga[~pair_mask] = 0.0
        gz[~pair_mask] = 0.0
        lam, solver_stats = _solve_pd(ga, gz, candidate_cost, query_mprev[lo:hi].astype(np.float64), valid,
                                      kappa, kappa_z, device)
        fallback_count += solver_stats["fallback_count"]
        solver_not_converged += solver_stats["not_converged_count"]
        diag_a = np.maximum(np.diagonal(ga, axis1=1, axis2=2), 0.0)
        diag_z = np.maximum(np.diagonal(gz, axis1=1, axis2=2), 0.0)
        node_energy = candidate_cost + kappa * np.sqrt(diag_a)
        node_energy += query_mprev[lo:hi, None] * kappa_z * np.sqrt(diag_z)
        node_energy[~valid] = np.inf
        mix_a = np.maximum(np.einsum("bi,bij,bj->b", lam, ga, lam, optimize=True), 0.0)
        mix_z = np.maximum(np.einsum("bi,bij,bj->b", lam, gz, lam, optimize=True), 0.0)
        map_energy = np.einsum("bi,bi->b", lam, candidate_cost, optimize=True)
        map_energy += kappa * np.sqrt(mix_a) + query_mprev[lo:hi] * kappa_z * np.sqrt(mix_z)
        include_map = np.max(lam, axis=1) < 0.999
        map_targets[lo:hi] = np.einsum("bi,bid->bd", lam, zbar).astype(np.float32)
        logits = np.full((b, 17), -np.inf, dtype=np.float64)
        logits[:, :16] = -node_energy
        logits[include_map, 16] = -map_energy[include_map]
        max_logits = np.max(logits, axis=1, keepdims=True)
        row_weights = np.exp(logits - max_logits)
        row_weights[~np.isfinite(logits)] = 0.0
        row_weights /= row_weights.sum(axis=1, keepdims=True)
        goals[lo:hi, :16] = zbar.astype(np.float32)
        map_rows = lo + np.flatnonzero(include_map)
        goals[map_rows, 16] = np.einsum("bi,bid->bd", lam[include_map], zbar[include_map]).astype(np.float32)
        weights[lo:hi] = row_weights.astype(np.float32)
        energy[lo:hi, :16] = node_energy.astype(np.float32)
        energy[map_rows, 16] = map_energy[include_map].astype(np.float32)
        map_slot[lo:hi] = include_map
        map_weight[lo:hi] = row_weights[:, 16]
        entropy = -np.sum(np.where(row_weights > 0.0, row_weights * np.log(np.maximum(row_weights, 1e-300)), 0.0), axis=1)
        entropy_exp[lo:hi] = np.exp(entropy)
        map_max_weight_count += int(np.count_nonzero(np.argmax(row_weights, axis=1) == 16))
    return {
        "goals": goals, "weights": weights, "energy": energy,
        "map_target": map_targets, "coverage": coverage,
        "candidate_count": candidate_counts, "map_slot": map_slot,
        "map_weight": map_weight, "exp_entropy": entropy_exp,
        "same_trial_candidate_count": same_trial_num, "candidate_total": candidate_total,
        "fallback_count": fallback_count, "solver_not_converged_count": solver_not_converged,
        "nearest_replacement_count": nearest_replacement_count,
        "map_max_weight_count": map_max_weight_count,
        "successor": successor,
    }


def run_labels() -> dict:
    started = time.perf_counter()
    manifest, manifest_sha = load_manifest()
    input_sha = _stage_hashes(manifest_sha)
    config = {
        "query": "all_train_rows_unperturbed", "candidate_count": 16,
        "candidate_rule": "d<=tau and kappa*d<=5 and exact_row_plus_5_successor",
        "fallback": "nearest1", "objective": "v21pm node plus MAP energy",
        "rho": RHO, "epsilon": EPSILON, "sigma": SOLVE_SIGMA,
        "solve_iterations": SOLVE_ITERATIONS, "weights_temperature": 1.0,
        "goal_dim": 7, "label_slots": 17,
    }
    config_sha = sha256_json(config)
    if validate_done("labels", input_sha, config_sha, LABEL_OUTPUTS):
        done = read_json(OUTPUT_ROOT / "labels.done.json")
        return {"stage": "labels", "skipped": True, **done.get("result", {})}

    graph_payload = read_json(GRAPH_TRAIN_DIR / "tau_kappa.json")
    graph_stats = graph_payload["tau_kappa"]
    tau = float(graph_stats["tau_cross_trial_16th_neighbor_p90"])
    kappa = float(graph_stats["kappa_median_5_over_f_delta_5"])
    with np.load(ROWS_PATH, allow_pickle=False) as data, np.load(OUTPUT_ROOT / "norm.npz", allow_pickle=False) as norm:
        train_mask = data["train_mask"].astype(bool)
        train_rows = np.flatnonzero(train_mask)
        query_features = data["image_features"][train_mask].astype(np.float32)
        query_states = data["states"][train_mask].astype(np.float32)
        query_trial = data["row_trial"][train_mask].astype(np.int32)
        query_ids = data["row_ids"][train_mask].astype(np.int64)
        query_zhat_raw = data["zhat_raw"][train_mask].astype(np.float32)
        query_mprev = data["mprev"][train_mask].astype(np.uint8)
        z_mu = norm["z_mean"].astype(np.float32)
        z_std = norm["z_std"].astype(np.float32)
        query_zhat = np.where(query_mprev[:, None] > 0,
                              (query_zhat_raw - z_mu) / z_std, 0.0).astype(np.float32)
        row_trial_all = data["row_trial"].astype(np.int32)
        row_ids_all = data["row_ids"].astype(np.int64)
        p_all = data["hand_p"].astype(np.float32)
        r6_all = data["hand_r6"].astype(np.float32)
        actions_all = data["actions"].astype(np.float32)
        train_set = set(read_json(OUTPUT_ROOT / "split.json")["train_trials"])
        train_names = [str(name) for name in data["trial_names"] if str(name) in train_set]
        trial_lookup = {name: idx for idx, name in enumerate(train_names)}
        train_row_trial = np.asarray([trial_lookup[str(data["trial_names"][int(tid)])] for tid in query_trial], dtype=np.int32)
        with np.load(GRAPH_TRAIN_DIR / "nodes.npz", allow_pickle=False) as nodes_file:
            nodes = {key: nodes_file[key].copy() for key in nodes_file.files}
        features = np.load(GRAPH_TRAIN_DIR / "features.npy", allow_pickle=False)
        node_cost = np.load(GRAPH_TRAIN_DIR / "node_cost.npy", allow_pickle=False).astype(np.float64)
        node_trials = nodes["trial"].astype(np.int32)
        node_rows = nodes["row"].astype(np.int64)
        global_node_ids = nodes["source_global_node_id"].astype(np.int64)
        node_z_raw_all = data["node_z_raw"].astype(np.float32)
        node_z_valid_all = data["node_z_valid"].astype(bool)
        node_z_raw = node_z_raw_all[global_node_ids]
        node_z_valid = node_z_valid_all[global_node_ids]
        node_z = node_z_raw

        # κ_z uses train-row successor displacement against the same-row zero-motion target.
        row_lookup = {(int(tid), int(row)): idx for idx, (tid, row) in enumerate(zip(row_trial_all, row_ids_all))}
        z_kappa_values = []
        for local, source_index in enumerate(train_rows):
            next_index = row_lookup.get((int(row_trial_all[source_index]), int(row_ids_all[source_index]) + 5))
            if next_index is None:
                continue
            current_p, next_p = p_all[source_index], p_all[next_index]
            current_r = _r6_to_matrix(r6_all[source_index])
            next_r = _r6_to_matrix(r6_all[next_index])
            z_next = np.r_[current_r.T @ (next_p - current_p),
                           Rotation.from_matrix(current_r.T @ next_r).as_rotvec(),
                           actions_all[next_index, 7]]
            z_same = np.r_[np.zeros(6, dtype=np.float64), actions_all[source_index, 7]]
            distance = float(np.linalg.norm((z_next - z_same) / z_std))
            if distance > 1e-8:
                z_kappa_values.append(5.0 / distance)
        if not z_kappa_values:
            raise PolicyLearningError("cannot compute train-row kappa_z")
        kappa_z = float(np.median(z_kappa_values))
        result_targets = _query_targets(
            query_features, train_row_trial, query_zhat, query_mprev,
            features, node_trials, node_rows, node_z, node_z_valid, node_cost,
            tau, kappa, kappa_z, z_mu, z_std,
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )

    labels_states = query_states
    source_dtype = np.dtype([("trial", "<U25"), ("row", "<i8")])
    source = np.empty(len(train_rows), dtype=source_dtype)
    source["trial"] = np.asarray([train_names[int(tid)] for tid in train_row_trial])
    source["row"] = query_ids
    weights = result_targets["weights"]
    goals = result_targets["goals"]
    energy = result_targets["energy"]
    if not np.all(np.isfinite(goals)) or not np.all(np.abs(weights.sum(axis=1) - 1.0) <= 1e-6):
        raise PolicyLearningError("label hard check failed: goals must be finite and weights must sum to one")
    entropy = result_targets["exp_entropy"]
    map_slot = result_targets["map_slot"]
    active_map_weights = result_targets["map_weight"][map_slot]
    summary = {
        "stage": "labels", "row_count": int(len(labels_states)),
        "state_shape": list(labels_states.shape), "zhat_shape": list(query_zhat.shape),
        "goal_shape": list(goals.shape), "weight_shape": list(weights.shape),
        "tau": tau, "kappa": kappa, "kappa_z": kappa_z,
        "rho": RHO, "epsilon": EPSILON, "solve_sigma": SOLVE_SIGMA,
        "solve_iterations": SOLVE_ITERATIONS,
        "candidate_count_p50_p90": [float(x) for x in np.percentile(result_targets["candidate_count"], [50, 90])],
        "nearest_replacement_count": result_targets["nearest_replacement_count"],
        "map_slot_fraction": float(np.mean(map_slot)),
        "map_weight_p50_when_present": float(np.percentile(active_map_weights, 50)) if len(active_map_weights) else None,
        "exp_weight_entropy_p50": float(np.percentile(entropy, 50)),
        "max_weight_slot_is_map_fraction": float(result_targets["map_max_weight_count"] / len(weights)),
        "same_trial_candidate_fraction": float(result_targets["same_trial_candidate_count"] / max(1, result_targets["candidate_total"])),
        "solver_fallback_count": result_targets["fallback_count"],
        "solver_not_converged_count": result_targets["solver_not_converged_count"],
        "hard_checks": {
            "weights_sum_to_one_1e-6": True,
            "goals_finite": True,
        },
        "seconds": time.perf_counter() - started,
    }
    LABEL_DIR.mkdir(parents=True, exist_ok=False)
    values = {
        "states.npy": labels_states.astype(np.float32),
        "zhat.npy": query_zhat.astype(np.float32),
        "mprev.npy": query_mprev.astype(np.uint8),
        "goals.npy": goals.astype(np.float32),
        "weights.npy": weights.astype(np.float32),
        "energy.npy": energy.astype(np.float32),
        "source.npy": source,
    }
    for name, value in values.items():
        with (LABEL_DIR / name).open("xb") as stream:
            np.save(stream, value, allow_pickle=False)
    with (LABEL_DIR / "summary.json").open("x", encoding="utf-8") as stream:
        import json
        json.dump(summary, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    outputs = [*LABEL_OUTPUTS, LABEL_DIR / "summary.json"]
    return finish_stage("labels", input_sha, config_sha, outputs, summary)

