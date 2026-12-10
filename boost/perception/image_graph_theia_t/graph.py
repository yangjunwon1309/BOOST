from __future__ import annotations

import csv
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, save_npz
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from boost.perception.object_pose_graph.common import configure_worker_threads

from .common import (
    CAMERAS, DATA_ROOT, MAX_WORKERS, OUTPUT_ROOT, ImageGraphError, check_data_root,
    git_commit, load_inputs_manifest, load_json, percentiles, sha256_file, sha256_json, stage_signature,
    write_json_once, write_npz_once,
)
from .embedding import _read_image_index, _safe_image_path


BLOCK = 512
KNN = 16
EPS_GRIP = 0.24
EPS_HAND_POS = 0.003
EPS_HAND_ROT = math.radians(3.0)
COMPONENTS = ("grip_left", "grip_right", "head", "left_wrist", "right_wrist",
              "left_hand_pos", "left_hand_rot", "right_hand_pos", "right_hand_rot")
EARLY_ORDER = (5, 7, 4, 2, 3, 0, 1, 6, 8)

_BRIDGE = None


def _r6(rotation: np.ndarray) -> np.ndarray:
    first_two_columns = np.asarray(rotation, dtype=np.float64)[..., :, :2]
    return np.swapaxes(first_two_columns, -1, -2).reshape(rotation.shape[:-2] + (6,))


def _r6_to_matrix(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64).reshape(2, 3).T
    a = value[:, 0]
    b = value[:, 1]
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b - a * float(a @ b)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    c = np.cross(a, b)
    return np.column_stack((a, b, c))


def _rot_d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # a: (N, 6), b: (M, 6); return all-pairs geodesic distance.
    a = np.asarray(a, dtype=np.float64).reshape(-1, 3, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 3, 2)
    ar = np.empty((len(a), 3, 3), dtype=np.float64)
    br = np.empty((len(b), 3, 3), dtype=np.float64)
    for i, item in enumerate(a):
        ar[i] = _r6_to_matrix(item)
    for i, item in enumerate(b):
        br[i] = _r6_to_matrix(item)
    trace = np.einsum("iab,jab->ij", ar, br)
    return np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))


def _components_distance(a: list[np.ndarray], b: list[np.ndarray]) -> list[np.ndarray]:
    d = [None] * 9
    d[0] = np.abs(a[0][:, None, :] - b[0][None, :, :])[..., 0]
    d[1] = np.abs(a[1][:, None, :] - b[1][None, :, :])[..., 0]
    for k in (2, 3, 4):
        delta = a[k][:, None, :] - b[k][None, :, :]
        d[k] = np.linalg.norm(delta, axis=-1)
    for k in (5, 7):
        delta = a[k][:, None, :] - b[k][None, :, :]
        d[k] = np.linalg.norm(delta, axis=-1)
    d[6] = _rot_d(a[6], b[6])
    d[8] = _rot_d(a[8], b[8])
    return d


def _slope_ppm(capture_ns: np.ndarray, gap_ns: np.ndarray) -> float | None:
    if len(capture_ns) < 2:
        return None
    x = capture_ns.astype(np.float64)
    y = gap_ns.astype(np.float64)
    x -= np.mean(x)
    y -= np.mean(y)
    denom = float(x @ x)
    if denom <= 0:
        return None
    return float((x @ y) / denom * 1_000_000.0)


def _link_trial_cameras(source: Path, row_ns: np.ndarray, embeddings) -> dict:
    frame_index = _read_image_index(source / "images_index.csv")
    links, detail = {}, {"cameras": {}, "row_count": int(len(row_ns))}
    camera_valid = []
    for camera in CAMERAS:
        frames = frame_index[camera]
        if not frames:
            raise ImageGraphError(f"no image-index frames for {source.name}/{camera}")
        seq = np.asarray([item["frame_sequence"] for item in frames], dtype=np.int64)
        capture = np.asarray([item["capture_monotonic_time_ns"] for item in frames], dtype=np.int64)
        receive = np.asarray([item["receive_monotonic_time_ns"] for item in frames], dtype=np.int64)
        gap = receive - capture
        offset = 0 if camera == "head" else int(np.min(gap))
        host_capture = capture + offset
        jitter = gap - offset
        slope = _slope_ppm(capture, gap)

        stored_seq = embeddings[f"{camera}_frame_sequence"]
        lookup = {int(value): idx for idx, value in enumerate(stored_seq)}
        try:
            feature_indices = np.asarray([lookup[int(value)] for value in seq], dtype=np.int64)
        except KeyError as exc:
            raise ImageGraphError(f"images_index sequence missing from I1 embeddings: {source.name}/{camera}: {exc}") from exc
        pooled = embeddings[f"{camera}_pooled"]
        frame_feature_valid = np.all(np.isfinite(pooled[feature_indices]), axis=1)

        order = np.lexsort((seq, host_capture))
        host_sorted, seq_sorted, feature_valid_sorted = host_capture[order], seq[order], frame_feature_valid[order]
        selected = np.searchsorted(host_sorted, row_ns, side="right") - 1
        timed = selected >= 0
        selected_idx = np.maximum(selected, 0)
        age = row_ns - host_sorted[selected_idx]
        timed &= (age >= 0) & (age <= 100_000_000)
        has_features = np.zeros(len(row_ns), dtype=bool)
        has_features[timed] = feature_valid_sorted[selected_idx[timed]]
        valid = timed & has_features
        frame_sequence = np.full(len(row_ns), -1, dtype=np.int64)
        age_ns = np.full(len(row_ns), -1, dtype=np.int64)
        frame_sequence[valid] = seq_sorted[selected_idx[valid]]
        age_ns[valid] = age[valid]
        links[camera] = {
            "valid": valid,
            "frame_sequence": frame_sequence,
            "age_ns": age_ns,
            "feature_indices": feature_indices,
            "pooled": pooled,
        }
        camera_valid.append(valid)
        linked_ages = age_ns[age_ns >= 0]
        detail["cameras"][camera] = {
            "offset_ns": int(offset),
            "jitter_ns": jitter,
            "slope_ppm": slope,
            "linked_count": int(valid.sum()),
            "missing_count": int(len(row_ns) - valid.sum()),
            "age_ns": linked_ages,
            "frame_count": int(len(frames)),
        }
    all_linked = np.logical_and.reduce(camera_valid)
    detail["all_camera_linked_count"] = int(all_linked.sum())
    detail["all_camera_linked_mask"] = all_linked
    return {"links": links, "detail": detail}


def _load_trial(rel: str) -> dict:
    check_data_root()
    state_path = OUTPUT_ROOT / "hand_pose" / Path(rel).with_suffix(".npz")
    emb_path = OUTPUT_ROOT / "emb" / Path(rel).with_suffix(".npz")
    source = DATA_ROOT / rel
    table = pd.read_csv(source / "data.csv")
    with np.load(state_path) as state, np.load(emb_path) as emb:
        row_times = state["recorded_monotonic_ns"].copy()
        row_valid = state["row_valid"].astype(bool).copy()
        linked = _link_trial_cameras(source, row_times, emb)
        link_arrays, time_detail = linked["links"], linked["detail"]
        all_valid = row_valid & time_detail["all_camera_linked_mask"]
        time_detail["row_valid_all_camera_linked_count"] = int(all_valid.sum())
        eligible = np.flatnonzero(all_valid)
        link_stats = {camera: {"offset_ns": time_detail["cameras"][camera]["offset_ns"],
                               "linked_rows": time_detail["cameras"][camera]["linked_count"],
                               "missing_rows": time_detail["cameras"][camera]["missing_count"]}
                      for camera in CAMERAS}
        if not len(eligible):
            return {"trial": rel, "excluded": True,
                    "reason": "no row has valid state and all three linked cameras",
                    "row_count": len(table), "row_valid_count": int(row_valid.sum()),
                    "camera_link": link_stats, "time_alignment_detail": time_detail}
        picked = np.unique(np.r_[eligible[::5], eligible[-1]]).astype(np.int64)
        node_lookup = np.searchsorted(eligible, picked).astype(np.int64)
        seqs = {camera: link_arrays[camera]["frame_sequence"][eligible].copy() for camera in CAMERAS}
        ages = {camera: link_arrays[camera]["age_ns"][eligible].copy() for camera in CAMERAS}
        camera_emb = {}
        for camera in CAMERAS:
            pooled = link_arrays[camera]["pooled"]
            frame_indices = link_arrays[camera]["feature_indices"]
            seq_to_feature = {int(value): int(idx) for value, idx in zip(
                np.asarray(emb[f"{camera}_frame_sequence"]), np.arange(len(frame_indices), dtype=np.int64))}
            selected_indices = np.asarray([seq_to_feature[int(value)] for value in seqs[camera]], dtype=np.int64)
            camera_emb[camera] = pooled[selected_indices].astype(np.float32)
        phase = state["phase"][eligible].copy()
        phase_node = state["phase"][picked].copy()
        grips = np.column_stack([
            pd.to_numeric(table[f"dex1_{side}_q"], errors="coerce").to_numpy(dtype=np.float64)[eligible]
            for side in ("left", "right")
        ])
        hand_p = np.stack([state[f"{side}_p"][eligible] for side in ("left", "right")], axis=1)
        hand_R = np.stack([state[f"{side}_R"][eligible] for side in ("left", "right")], axis=1)
        hand_r6 = _r6(hand_R)
        return {
            "trial": rel, "excluded": False, "row_count": len(table),
            "row_valid_count": int(row_valid.sum()), "eligible_rows": eligible,
            "node_rows": picked, "node_lookup": node_lookup,
            "trial_start_ns": int(row_times[0]), "trial_end_ns": int(row_times[-1]),
            "camera_emb": camera_emb, "camera_seq": seqs, "camera_age": ages,
            "phase": phase, "phase_node": phase_node, "grips": grips,
            "hand_p": hand_p, "hand_R": hand_R, "hand_r6": hand_r6,
            "camera_link": link_stats, "time_alignment_detail": time_detail,
        }


def _normalize_fit_pca(node_x: np.ndarray, row_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    mean = np.mean(node_x, axis=0, dtype=np.float64)
    std = np.std(node_x, axis=0, dtype=np.float64)
    std[std < 1e-8] = 1.0
    node_z = ((node_x - mean) / std).astype(np.float32)
    row_z = ((row_x - mean) / std).astype(np.float32)
    pca = PCA(n_components=64, svd_solver="randomized", random_state=0, whiten=False)
    node_y = pca.fit_transform(node_z).astype(np.float32)
    row_y = pca.transform(row_z).astype(np.float32)
    stats = {"mean": mean, "std": std, "components": pca.components_.astype(np.float32),
             "explained_variance_ratio": pca.explained_variance_ratio_.astype(np.float64),
             "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_))}
    return node_y, row_y, stats


def _time_alignment_summary(records: list[dict]) -> dict:
    per_trial = {}
    totals = {camera: {"offset_ns": [], "jitter_ns": [], "slope_ppm": [],
                       "age_ns": [], "linked_rows": 0, "missing_rows": 0, "row_count": 0}
              for camera in CAMERAS}
    all_linked = row_valid_linked = row_total = 0
    for item in records:
        detail = item["time_alignment_detail"]
        row_total += int(detail["row_count"])
        all_linked += int(detail["all_camera_linked_count"])
        row_valid_linked += int(detail["row_valid_all_camera_linked_count"])
        trial_camera = {}
        for camera in CAMERAS:
            value = detail["cameras"][camera]
            jitter = np.asarray(value["jitter_ns"], dtype=np.float64)
            ages = np.asarray(value["age_ns"], dtype=np.int64)
            slope = value["slope_ppm"]
            trial_camera[camera] = {
                "offset_ns": int(value["offset_ns"]),
                "jitter_ns_p50_p90_max": percentiles(jitter, (50, 90, 100)),
                "slope_ppm": slope,
                "linked_rows": int(value["linked_count"]),
                "missing_rows": int(value["missing_count"]),
                "age_ms_p50_p90_max": [float(x) for x in np.percentile(ages, [50, 90, 100]) / 1e6] if len(ages) else [None] * 3,
            }
            total = totals[camera]
            total["offset_ns"].append(int(value["offset_ns"]))
            total["jitter_ns"].append(jitter)
            if slope is not None:
                total["slope_ppm"].append(float(slope))
            total["age_ns"].append(ages)
            total["linked_rows"] += int(value["linked_count"])
            total["missing_rows"] += int(value["missing_count"])
            total["row_count"] += int(detail["row_count"])
        per_trial[item["trial"]] = trial_camera
    camera_summary = {}
    for camera, values in totals.items():
        offsets = np.asarray(values["offset_ns"], dtype=np.float64)
        jitter = np.concatenate(values["jitter_ns"]) if values["jitter_ns"] else np.zeros(0)
        slopes = np.asarray(values["slope_ppm"], dtype=np.float64)
        ages = np.concatenate(values["age_ns"]) if values["age_ns"] else np.zeros(0, dtype=np.int64)
        camera_summary[camera] = {
            "trial_count": len(offsets),
            "offset_ns_min_p10_p50_p90_max": percentiles(offsets, (0, 10, 50, 90, 100)),
            "jitter_ns_p50_p90_max": percentiles(jitter, (50, 90, 100)),
            "slope_ppm_p50_max": [float(np.percentile(slopes, 50)), float(np.max(slopes))] if len(slopes) else [None, None],
            "linked_rows": int(values["linked_rows"]),
            "missing_rows": int(values["missing_rows"]),
            "age_ms_p50_p90_max": [float(x) for x in np.percentile(ages, [50, 90, 100]) / 1e6] if len(ages) else [None] * 3,
        }
    return {
        "rule": "head uses capture_monotonic_time_ns; wrist uses capture_monotonic_time_ns + min(receive_monotonic_ns - capture_monotonic_time_ns) per trial and camera; causal latest prior frame with age <= 100 ms",
        "row_count": row_total,
        "all_three_cameras_linked_rows": all_linked,
        "row_valid_and_all_three_cameras_linked_rows": row_valid_linked,
        "camera_summary": camera_summary,
        "per_trial": per_trial,
    }


def _collect_trials(manifest: dict) -> tuple[list[dict], list[dict], dict]:
    records = [_load_trial(rel) for rel in sorted(manifest["trials"])]
    included = [value for value in records if not value["excluded"]]
    trial_records = [{"trial": item["trial"], "excluded": item["excluded"],
                      "reason": item.get("reason"), "row_count": item["row_count"],
                      "row_valid_count": item.get("row_valid_count", 0),
                      "camera_link": item.get("camera_link", {}),
                      "eligible_row_count": len(item["eligible_rows"]) if not item["excluded"] else 0,
                      "node_count": len(item["node_rows"]) if not item["excluded"] else 0}
                     for item in records]
    if not included:
        raise ImageGraphError("I3 has no included trials")
    return included, trial_records, _time_alignment_summary(records)


def _assemble(included: list[dict]) -> tuple[dict, dict]:
    node_trial, node_row, node_order, eligible_trial, eligible_row, node_parts, row_parts = [], [], [], [], [], [], []
    trial_names = [item["trial"] for item in included]
    per_trial_index = []
    node_phase, row_phase, node_grips, row_grips = [], [], [], []
    node_hands, row_hands, node_camera, row_camera = [], [], {c: [] for c in CAMERAS}, {c: [] for c in CAMERAS}
    node_seqs, node_ages = {c: [] for c in CAMERAS}, {c: [] for c in CAMERAS}
    row_seqs, row_ages = {c: [] for c in CAMERAS}, {c: [] for c in CAMERAS}
    row_times, trial_sizes = [], []
    trial_phase = []
    trial_groups = []
    offset_n = offset_r = 0
    for tid, item in enumerate(included):
        eligible, picked, lookup = item["eligible_rows"], item["node_rows"], item["node_lookup"]
        n, nr = len(picked), len(eligible)
        per_trial_index.append((tid, offset_n, offset_n + n, offset_r, offset_r + nr))
        node_trial.extend([tid] * n); node_row.extend(picked.tolist())
        node_order.extend(range(n))
        eligible_trial.extend([tid] * nr); eligible_row.extend(eligible.tolist())
        node_phase.append(item["phase_node"]); row_phase.append(item["phase"])
        node_grips.append(item["grips"][lookup]); row_grips.append(item["grips"])
        node_hands.append((item["hand_p"][lookup], item["hand_r6"][lookup]))
        row_hands.append((item["hand_p"], item["hand_r6"]))
        for camera in CAMERAS:
            node_camera[camera].append(item["camera_emb"][camera][lookup])
            row_camera[camera].append(item["camera_emb"][camera])
            node_seqs[camera].append(item["camera_seq"][camera][lookup]); row_seqs[camera].append(item["camera_seq"][camera])
            node_ages[camera].append(item["camera_age"][camera][lookup]); row_ages[camera].append(item["camera_age"][camera])
        node_times = np.r_[item["trial_start_ns"], item["trial_end_ns"]]
        row_times.append(np.asarray(item["trial_start_ns"] + np.zeros(nr), dtype=np.int64))
        # Replace constant helper above with the stored row timestamps from I2.
        with np.load(OUTPUT_ROOT / "hand_pose" / Path(item["trial"]).with_suffix(".npz")) as state:
            row_times[-1] = state["recorded_monotonic_ns"][eligible].copy()
        trial_phase.append(item["phase"])
        trial_groups.append((lookup, nr, n))
        offset_n += n; offset_r += nr
    arrays = {
        "trial_names": np.asarray(trial_names), "node_trial": np.asarray(node_trial, dtype=np.int32),
        "node_row": np.asarray(node_row, dtype=np.int64), "node_order": np.asarray(node_order, dtype=np.int64),
        "row_trial": np.asarray(eligible_trial, dtype=np.int32),
        "row_ids": np.asarray(eligible_row, dtype=np.int64), "node_phase": np.concatenate(node_phase),
        "row_phase": np.concatenate(row_phase), "node_grips": np.concatenate(node_grips), "row_grips": np.concatenate(row_grips),
        "node_hand_p": np.concatenate([x[0] for x in node_hands]), "row_hand_p": np.concatenate([x[0] for x in row_hands]),
        "node_hand_r6": np.concatenate([x[1] for x in node_hands]), "row_hand_r6": np.concatenate([x[1] for x in row_hands]),
        "node_camera": {c: np.concatenate(node_camera[c]).astype(np.float32) for c in CAMERAS},
        "row_camera": {c: np.concatenate(row_camera[c]).astype(np.float32) for c in CAMERAS},
        "node_seqs": {c: np.concatenate(node_seqs[c]) for c in CAMERAS}, "row_seqs": {c: np.concatenate(row_seqs[c]) for c in CAMERAS},
        "node_ages": {c: np.concatenate(node_ages[c]) for c in CAMERAS}, "row_ages": {c: np.concatenate(row_ages[c]) for c in CAMERAS},
        "row_times": np.concatenate(row_times), "trial_sizes": np.asarray([x["row_count"] for x in included], dtype=np.int64),
        "per_trial_index": per_trial_index,
    }
    pca_info = {}
    for camera in CAMERAS:
        node_y, row_y, stats = _normalize_fit_pca(arrays["node_camera"][camera], arrays["row_camera"][camera])
        arrays["node_camera"][camera] = node_y
        arrays["row_camera"][camera] = row_y
        pca_info[camera] = stats
    return arrays, pca_info


def _component_lists(arrays: dict, nodes: bool) -> list[np.ndarray]:
    prefix = "node" if nodes else "row"
    grips = arrays[f"{prefix}_grips"]
    hands_p = arrays[f"{prefix}_hand_p"]
    hands_r = arrays[f"{prefix}_hand_r6"]
    return [grips[:, 0:1], grips[:, 1:2], arrays[f"{prefix}_camera"]["head"],
            arrays[f"{prefix}_camera"]["left_wrist"], arrays[f"{prefix}_camera"]["right_wrist"],
            hands_p[:, 0], hands_r[:, 0], hands_p[:, 1], hands_r[:, 1]]


def _o_standardize(node_components: list[np.ndarray], row_components: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    means, stds, dims = [], [], []
    norm_node, norm_row = [], []
    for a, b in zip(node_components, row_components):
        mu = np.mean(a, axis=0, dtype=np.float64)
        sd = np.std(a, axis=0, dtype=np.float64)
        sd[sd < 1e-8] = 1.0
        dim = a.shape[1]
        norm_node.append(((a - mu) / sd / math.sqrt(dim)).astype(np.float32))
        norm_row.append(((b - mu) / sd / math.sqrt(dim)).astype(np.float32))
        means.append(mu); stds.append(sd); dims.append(dim)
    return np.concatenate(norm_node, axis=1), np.concatenate(norm_row, axis=1), np.concatenate(means), np.concatenate(stds), np.asarray(dims, dtype=np.int32)


def _knn_indices(o: np.ndarray, workers: int) -> np.ndarray:
    n = len(o)
    result = np.empty((n, min(KNN, n - 1)), dtype=np.int64)
    for lo in range(0, n, BLOCK):
        hi = min(n, lo + BLOCK)
        distances = cdist(o[lo:hi].astype(np.float32), o.astype(np.float32), metric="euclidean").astype(np.float32)
        for k, row in enumerate(range(lo, hi)):
            distances[k, row] = np.inf
        result[lo:hi] = np.argpartition(distances, result.shape[1] - 1, axis=1)[:, :result.shape[1]]
    return result


def _node_deltas(components: list[np.ndarray], node_trial: np.ndarray, node_rows: np.ndarray) -> np.ndarray:
    n, count = len(node_trial), len(components)
    delta = np.zeros((n, count), dtype=np.float64)
    for tid in np.unique(node_trial):
        ids = np.flatnonzero(node_trial == tid)
        ids = ids[np.argsort(node_rows[ids])]
        for k, idx in enumerate(ids):
            j = ids[k + 1] if k + 1 < len(ids) else ids[k - 1]
            d = _components_distance([x[idx:idx+1] for x in components], [x[j:j+1] for x in components])
            delta[idx] = [item[0, 0] for item in d]
    return delta


def _bridge_worker_init(components, radii, node_trial, node_row):
    global _BRIDGE
    _BRIDGE = (components, radii, node_trial, node_row)
    configure_worker_threads()


def _bridge_block(task: tuple[int, int]) -> dict:
    components, radii, trial, rows = _BRIDGE
    lo, hi = task
    n = len(trial)
    all_bridges, reject, limit = [], np.zeros(9, dtype=np.int64), np.zeros(9, dtype=np.int64)
    phase_diff = 0
    for jl in range(0, n, BLOCK):
        jh = min(n, jl + BLOCK)
        if jl < lo:
            continue
        a = [x[lo:hi] for x in components]
        b = [x[jl:jh] for x in components]
        d = _components_distance(a, b)
        valid = np.ones((hi-lo, jh-jl), dtype=bool)
        upper = (np.arange(lo, hi)[:, None] < np.arange(jl, jh)[None, :])
        valid &= upper
        same = trial[lo:hi, None] == trial[None, jl:jh]
        adjacent = same & (np.abs(rows[lo:hi, None] - rows[None, jl:jh]) == 1)
        valid &= ~adjacent
        rho = np.zeros_like(valid, dtype=np.float32)
        for c in EARLY_ORDER:
            threshold = np.minimum(radii[lo:hi, c, None], radii[None, jl:jh, c])
            ratio = np.divide(d[c], threshold, out=np.full_like(d[c], np.inf), where=threshold > 0)
            ratio[(threshold == 0) & (d[c] == 0)] = 0.0
            now = valid & (ratio > 1.0)
            reject[c] += int(now.sum())
            rho = np.maximum(rho, ratio.astype(np.float32))
            valid &= ~now
            if not valid.any():
                break
        if not valid.any():
            continue
        ii, jj = np.nonzero(valid)
        for i_local, j_local in zip(ii.tolist(), jj.tolist()):
            vals = [d[c][i_local, j_local] / min(radii[lo+i_local, c], radii[jl+j_local, c]) for c in range(9)]
            limit[int(np.argmax(vals))] += 1
            all_bridges.append((lo+i_local, jl+j_local, float(max(vals))))
    return {"bridges": all_bridges, "rejected": reject, "limiting": limit}


def _bridge_graph(components: list[np.ndarray], radii: np.ndarray, node_trial: np.ndarray, node_row: np.ndarray) -> tuple[np.ndarray, dict]:
    n = len(node_trial)
    bounds = [(lo, min(n, lo + BLOCK)) for lo in range(0, n, BLOCK)]
    estimated = BLOCK * BLOCK * (4 * 64 * 3 + 8 * 9 + 4 * 8)
    if estimated > 1024**3:
        raise ImageGraphError(f"bridge block exceeds 1 GiB estimate: {estimated}")
    workers = min(MAX_WORKERS, len(bounds))
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_bridge_worker_init,
                             initargs=(components, radii, node_trial, node_row)) as pool:
        blocks = list(pool.map(_bridge_block, bounds, chunksize=1))
    pairs, rejected, limiting, rho = [], np.zeros(9, dtype=np.int64), np.zeros(9, dtype=np.int64), []
    for block in blocks:
        pairs.extend((i, j) for i, j, _ in block["bridges"])
        rho.extend(value for _, _, value in block["bridges"])
        rejected += block["rejected"]; limiting += block["limiting"]
    pairs.sort(key=lambda pair: (pair[0], pair[1]))
    if rho and max(rho) > 1.0:
        raise ImageGraphError(f"bridge ratio exceeded one: {max(rho)}")
    stats = {"bridge_count": len(pairs), "same_trial_bridge_count": int(sum(node_trial[i] == node_trial[j] for i, j in pairs)),
             "cross_trial_bridge_count": int(sum(node_trial[i] != node_trial[j] for i, j in pairs)),
             "cross_trial_bridge_node_fraction": float(len({i for i,j in pairs if node_trial[i] != node_trial[j]} | {j for i,j in pairs if node_trial[i] != node_trial[j]}) / max(n, 1)),
             "trial_pair_count": int(len({tuple(sorted((int(node_trial[i]), int(node_trial[j])))) for i,j in pairs if node_trial[i] != node_trial[j]})),
             "first_rejection_component_counts": rejected.tolist(), "limiting_component_counts": limiting.tolist(),
             "component_names": list(COMPONENTS), "rho_p50_p90_max": percentiles(rho, (50, 90, 100)),
             "phase_different_bridge_count": None, "worker_count": workers, "block_size": BLOCK,
             "block_memory_estimate_bytes": int(estimated)}
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2), stats


def _brute_bridge_check(components, radii, node_trial, node_row, bridges) -> dict:
    n = len(node_trial)
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(n, size=min(500, n), replace=False))
    exact = set()
    comp = [x[sample] for x in components]
    ds = _components_distance(comp, comp)
    for a in range(len(sample)):
        for b in range(a + 1, len(sample)):
            i, j = int(sample[a]), int(sample[b])
            if node_trial[i] == node_trial[j] and abs(int(node_row[i]) - int(node_row[j])) == 1:
                continue
            if all(ds[k][a, b] <= min(radii[i, k], radii[j, k]) for k in range(9)):
                exact.add((i, j))
    selected = set(sample.tolist())
    blocked = {tuple(map(int, pair)) for pair in bridges if int(pair[0]) in selected and int(pair[1]) in selected}
    info = {"sample_nodes": len(sample), "sample_pairs": len(sample)*(len(sample)-1)//2,
            "brute_force_bridge_count": len(exact), "blocked_bridge_count": len(blocked), "exact_match": exact == blocked}
    if not info["exact_match"]:
        raise ImageGraphError(f"500-node bridge check failed: {info}")
    return info


def _graph_costs(nodes: dict, bridges: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    n = len(nodes["node_row"])
    src, dst, weights, goals = [], [], [], []
    for tid in np.unique(nodes["node_trial"]):
        ids = np.flatnonzero(nodes["node_trial"] == tid)
        ids = ids[np.argsort(nodes["node_row"][ids])]
        goals.append(int(ids[-1]))
        for a, b in zip(ids[:-1], ids[1:]):
            src.append(int(b)); dst.append(int(a)); weights.append(5.0)
    for a, b in bridges:
        src.extend((int(a), int(b))); dst.extend((int(b), int(a))); weights.extend((5.0, 5.0))
    reverse = coo_matrix((weights, (src, dst)), shape=(n, n)).tocsr()
    distances = dijkstra(reverse, directed=True, indices=np.asarray(goals, dtype=np.int64), unweighted=False)
    costs = np.min(np.asarray(distances), axis=0)
    return reverse, costs, goals


def _cost_rows(arrays: dict, node_cost: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    recs, candidates_t, candidates_r = [], [], []
    own, cost, starts, lengths = [], [], {}, {}
    for tid in np.unique(arrays["row_trial"]):
        ridx = np.flatnonzero(arrays["row_trial"] == tid)
        nidx = np.flatnonzero(arrays["node_trial"] == tid)
        order = np.argsort(arrays["node_row"][nidx]); nidx = nidx[order]
        rows = arrays["row_ids"][ridx]
        goal_row = int(arrays["node_row"][nidx[-1]])
        by_row = {int(row): i for i, row in zip(nidx, arrays["node_row"][nidx])}
        row_cost = np.full(len(rows), np.inf, dtype=np.float64)
        for j, row in enumerate(rows):
            pos = int(np.searchsorted(arrays["node_row"][nidx], row, side="left"))
            if row > goal_row:
                value = 0.0
            elif pos >= len(nidx):
                value = 0.0
            else:
                node = int(nidx[pos])
                value = min(float(goal_row - row), float(node_cost[node] + arrays["node_row"][node] - row))
            row_cost[j] = value
            own.append(float(goal_row - row)); cost.append(float(value))
            recs.append((int(tid), int(row), float(value)))
        if not np.all(np.isfinite(row_cost)) or np.any(row_cost > goal_row - rows):
            raise ImageGraphError(f"row cost hard check failed for trial id {tid}")
        tid_name = str(arrays["trial_names"][int(tid)])
        lengths[tid_name] = int(arrays["trial_sizes"][int(tid)])
        if len(rows):
            starts[tid_name] = float(row_cost[0])
        rowset = set(map(int, rows))
        for row in rows:
            if int(row) + 5 in rowset:
                candidates_t.append(int(tid)); candidates_r.append(int(row))
    dtype = np.dtype([("trial_id", "<i4"), ("row", "<i8"), ("cost", "<f8")])
    cost_rows = np.asarray(recs, dtype=dtype)
    stats = {"valid_row_count": len(recs), "all_costs_finite": bool(np.all(np.isfinite(cost))),
             "all_costs_le_own": bool(np.all(np.asarray(cost) <= np.asarray(own))),
             "C_lt_C_own_fraction": float(np.mean(np.asarray(cost) < np.asarray(own))) if own else None,
             "shortening_p50_p90": percentiles(np.asarray(own)-np.asarray(cost), (50,90)),
             "C_start_by_trial": starts, "trial_length_by_trial": lengths,
             "C_start_over_trial_length_median": float(np.median([v/max(1,lengths[k]-1) for k,v in starts.items()])) if starts else None}
    return cost_rows, np.asarray(candidates_t, dtype=np.int32), np.asarray(candidates_r, dtype=np.int64), stats


def _quality_phase(phase: np.ndarray) -> np.ndarray:
    out = np.zeros(len(phase), dtype=np.uint8)
    active = np.any(phase == 1, axis=1)
    released = np.any(phase == 2, axis=1)
    out[released] = 2
    out[active] = 1
    return out


def _quality(nodes: dict, bridges: np.ndarray, radii: np.ndarray, component_deltas: np.ndarray,
             row_o: np.ndarray, row_arrays: dict, tau_kappa: dict, cost_stats: dict) -> dict:
    trial = nodes["node_trial"]
    cross = [(int(i), int(j)) for i,j in bridges if trial[i] != trial[j]]
    rng = np.random.default_rng(0)
    pairs, sampled_pairs = [], set()
    attempts = 0
    while len(pairs) < len(cross) and len(trial) > 1 and attempts < max(1000, len(cross) * 20):
        attempts += 1
        a = int(rng.integers(0, len(trial)))
        candidates = np.flatnonzero(trial != trial[a])
        if not len(candidates): continue
        b = int(rng.choice(candidates))
        key = tuple(sorted((a, b)))
        if key in sampled_pairs: continue
        sampled_pairs.add(key)
        pairs.append((a, b))
    if len(pairs) != len(cross):
        raise ImageGraphError(f"random-pair sample incomplete: {len(pairs)} != {len(cross)}")
    def measurements(pairs_in):
        if not pairs_in: return {"count":0,"phase_match_fraction":None,"progress_difference_p50_p90":None,"grip_q_difference_rad_p50_p90":None,"right_hand_position_difference_mm_p50_p90":None}
        a=np.asarray([x[0] for x in pairs_in]); b=np.asarray([x[1] for x in pairs_in])
        p=_quality_phase(nodes["node_phase"])
        starts=nodes["trial_start_ns"]; ends=nodes["trial_end_ns"]
        prog_a=(nodes["node_times"][a]-starts[trial[a]])/np.maximum(1,ends[trial[a]]-starts[trial[a]])
        prog_b=(nodes["node_times"][b]-starts[trial[b]])/np.maximum(1,ends[trial[b]]-starts[trial[b]])
        return {"count":len(a), "phase_match_fraction":float(np.mean(p[a]==p[b])),
                "progress_difference_p50_p90":percentiles(np.abs(prog_a-prog_b),(50,90)),
                "grip_q_difference_rad_p50_p90":percentiles(np.abs(nodes["node_grips"][a]-nodes["node_grips"][b]).reshape(-1),(50,90)),
                "right_hand_position_difference_mm_p50_p90":percentiles(np.linalg.norm(nodes["node_hand_p"][a,1]-nodes["node_hand_p"][b,1],axis=1)*1000,(50,90))}
    node_phase = _quality_phase(nodes["node_phase"])
    nodes["phase_aggregate"] = node_phase
    phase_diff = sum(node_phase[i] != node_phase[j] for i,j in cross)
    radii_stats = {COMPONENTS[c]:{"p10_p50_p90":percentiles(radii[:,c],(10,50,90)),"epsilon":float(nodes["eps"][c]),"epsilon_floor_fraction":float(np.mean(radii[:,c] <= nodes["eps"][c]+1e-12))} for c in range(9)}
    return {"cross_trial_bridges":measurements(cross),"random_other_trial_pairs":measurements(pairs),
            "phase_different_bridge_count":int(phase_diff),"radii":radii_stats,
            "node_count":len(trial),"included_trial_count":len(np.unique(trial)),
            "bridges":None,"row_cost":cost_stats,"tau_kappa":tau_kappa}


def _read_montage_image(trial: str, camera: str, seq: int) -> np.ndarray:
    check_data_root()
    source=DATA_ROOT/trial
    grouped=_read_image_index(source/"images_index.csv")[camera]
    match=next((x for x in grouped if x["frame_sequence"]==int(seq)),None)
    if match is None: raise ImageGraphError(f"montage frame sequence missing: {trial}/{camera}/{seq}")
    path=_safe_image_path(source,match["image_file"])
    image=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if image is None: raise ImageGraphError(f"montage image decode failed: {path}")
    if camera=="head": image=image[:,640:1280]
    return cv2.resize(image,(224,224),interpolation=cv2.INTER_AREA)


def _montages(nodes: dict, output_dir: Path) -> list[dict]:
    rng=np.random.default_rng(0)
    phases=_quality_phase(nodes["node_phase"])
    info=[]
    used_trials=set()
    for phase in (0,1,2):
        ids=np.flatnonzero(phases==phase)
        trial_order=np.unique(nodes["node_trial"][ids])
        rng.shuffle(trial_order)
        trial_order=np.asarray(sorted(trial_order,key=lambda tid:(int(tid) in used_trials,float(rng.random()))))
        chosen=[]
        for tid in trial_order:
            candidates=ids[nodes["node_trial"][ids]==tid]
            candidates=candidates[~np.isin(candidates,chosen)]
            if len(candidates):
                chosen.append(int(rng.choice(candidates)))
                used_trials.add(int(tid))
            if len(chosen)==2: break
        if len(chosen)<2:
            rest=[int(x) for x in ids if int(x) not in chosen]
            if rest:
                fallback=int(rng.choice(rest))
                chosen.append(fallback)
                used_trials.add(int(nodes["node_trial"][fallback]))
        for qi,query in enumerate(chosen):
            others=np.flatnonzero(nodes["node_trial"]!=nodes["node_trial"][query])
            distance=np.linalg.norm(nodes["o"][others]-nodes["o"][query],axis=1)
            order=np.argsort(distance,kind="stable")[:5]
            neighbors=others[order]
            trial_name=str(nodes["trial_names"][int(nodes["node_trial"][query])])
            k=len(info); path=output_dir/f"montage_{k}.jpg"
            if not path.exists():
                image_rows=[]
                for camera in ("head","right_wrist"):
                    imgs=[_read_montage_image(trial_name,camera,int(nodes["node_seqs"][camera][query]))]
                    for idx in neighbors:
                        tr=str(nodes["trial_names"][int(nodes["node_trial"][idx])])
                        imgs.append(_read_montage_image(tr,camera,int(nodes["node_seqs"][camera][idx])))
                    image_rows.append(np.concatenate(imgs,axis=1))
                canvas=np.concatenate(image_rows,axis=0)
                if not cv2.imwrite(str(path),canvas,[cv2.IMWRITE_JPEG_QUALITY,92]): raise ImageGraphError(f"failed to save {path}")
            info.append({"file":path.name,"phase":int(phase),"query":{"trial":trial_name,"row":int(nodes["node_row"][query])},
                         "neighbors":[{"trial":str(nodes["trial_names"][int(nodes["node_trial"][j])]),"row":int(nodes["node_row"][j]),
                                       "o_distance":float(distance[order[k]]),
                                       "right_hand_position_difference_mm":float(np.linalg.norm(nodes["node_hand_p"][query,1]-nodes["node_hand_p"][j,1])*1000)} for k,j in enumerate(neighbors)]})
    return info


def run_i3() -> dict:
    check_data_root()
    manifest, manifest_sha=load_inputs_manifest()
    graph_dir=OUTPUT_ROOT/"graph"
    expected=[graph_dir/name for name in ("nodes.npz","radii.npy","edges_csr.npz","cost_rows.npy","candidates.npz","tau_kappa.json","features_mu_sigma.npz","time_align.json")]
    expected.extend(graph_dir/f"pca_{camera}.npz" for camera in CAMERAS)
    graph_outputs=list(expected)
    done=OUTPUT_ROOT/"I3.done.json"
    i1_done=OUTPUT_ROOT/"I1.done.json"; i2_done=OUTPUT_ROOT/"I2.done.json"
    if not i1_done.is_file() or not i2_done.is_file(): raise ImageGraphError("I1 and I2 must be complete before I3")
    stage_sources={"I1.done.json":sha256_file(i1_done),"I2.done.json":sha256_file(i2_done)}
    cfg=sha256_json({"configuration_sha256":manifest["configuration_sha256"],"i3":"Theia-T+grip+measured-dex1"})
    signature=stage_signature(manifest_sha,cfg,{"node_stride_valid_rows":5,"knn":16,"block":512,"components":list(COMPONENTS),"epsilon_image":"node_delta_p10","wrist_time_alignment":"capture + min(receive - capture) per trial and wrist camera","head_time_alignment":"capture_monotonic_time_ns unchanged","source_stage_markers_sha256":stage_sources})
    expected.extend(OUTPUT_ROOT/"report"/f"montage_{i}.jpg" for i in range(6))
    if done.is_file():
        with done.open(encoding="utf-8") as stream: saved=json.load(stream)
        if saved.get("signature")!=signature or any(not p.is_file() for p in expected): raise ImageGraphError("I3 done marker invalid or output missing")
        return {**saved["result"],"skipped":True}
    if graph_dir.exists() and not graph_dir.is_dir():
        raise ImageGraphError(f"graph output path is not a directory: {graph_dir}")
    if graph_dir.is_dir() and not any(graph_dir.iterdir()):
        graph_dir.rmdir()
    if graph_dir.exists():
        missing=[str(path) for path in graph_outputs if not path.is_file()]
        # Existing output files are retained; only the missing montage/done work is resumed.
        if missing: raise ImageGraphError(f"partial graph artifact set cannot be resumed: {missing}")
        saved=load_json(graph_dir/"tau_kappa.json")
        if saved.get("signature")!=signature or "stage_result" not in saved:
            raise ImageGraphError("existing graph signature/result differs; refusing overwrite")
        included,_,_=_collect_trials(manifest)
        arrays,_=_assemble(included)
        with np.load(graph_dir/"nodes.npz") as stored:
            o=stored["o"].astype(np.float32)
        montage_nodes={**arrays,"o":o,"trial_names":arrays["trial_names"]}
        report_dir=OUTPUT_ROOT/"report"; report_dir.mkdir(parents=True,exist_ok=True)
        montages=_montages(montage_nodes,report_dir)
        result={**saved["stage_result"],"montages":montages}
        result["quality"]={**result["quality"],"montages":montages}
        write_json_once(done,{"signature":signature,"code_commit":git_commit(),"result":result})
        return result
    started=time.monotonic()
    included,trial_records,time_alignment=_collect_trials(manifest)
    arrays,pca_info=_assemble(included)
    node_components=_component_lists(arrays,True); row_components=_component_lists(arrays,False)
    o,row_o,means,stds,dims=_o_standardize(node_components,row_components)
    n=len(o)
    if n<=KNN: raise ImageGraphError(f"need more than {KNN} graph nodes, got {n}")
    arrays["trial_start_ns"]=np.asarray([x["trial_start_ns"] for x in included],dtype=np.int64)
    arrays["trial_end_ns"]=np.asarray([x["trial_end_ns"] for x in included],dtype=np.int64)
    # Gather node times using the recorded row timestamps saved by I2.
    node_times=[]
    for item in included:
        with np.load(OUTPUT_ROOT/"hand_pose"/Path(item["trial"]).with_suffix(".npz")) as st:
            node_times.append(st["recorded_monotonic_ns"][item["node_rows"]])
    arrays["node_times"]=np.concatenate(node_times)
    knn=_knn_indices(o,MAX_WORKERS)
    deltas=_node_deltas(node_components,arrays["node_trial"],arrays["node_row"])
    eps=np.asarray([EPS_GRIP,EPS_GRIP,*[0.0]*3,EPS_HAND_POS,EPS_HAND_ROT,EPS_HAND_POS,EPS_HAND_ROT],dtype=np.float64)
    for c in (2,3,4): eps[c]=float(np.percentile(deltas[:,c],10))
    radii=np.maximum(eps[None,:],np.mean(deltas[knn],axis=1))
    bridges,bridge_stats=_bridge_graph(node_components,radii,arrays["node_trial"],arrays["node_order"])
    sample_check=_brute_bridge_check(node_components,radii,arrays["node_trial"],arrays["node_order"],bridges)
    graph,costs,goals=_graph_costs({**arrays,"node_cost":None},bridges)
    arrays["o"]=o; arrays["eps"]=eps
    cost_rows,candidate_trial,candidate_row,cost_stats=_cost_rows(arrays,costs)
    if not cost_stats["all_costs_finite"] or not cost_stats["all_costs_le_own"]: raise ImageGraphError("row cost hard check failed")
    # Tau: 16th cross-trial neighbor distance for 5,000 seed-0 sampled eligible rows.
    sample_rng=np.random.default_rng(0); ns=min(5000,len(row_o)); sample=np.sort(sample_rng.choice(len(row_o),size=ns,replace=False))
    cross16=[]
    for lo in range(0,len(sample),64):
        ids=sample[lo:lo+64]
        dist=cdist(row_o[ids].astype(np.float32),row_o.astype(np.float32)).astype(np.float32)
        dist[arrays["row_trial"][ids,None]==arrays["row_trial"][None,:]]=np.inf
        kth=min(16, len(row_o)-1)
        cross16.extend(np.partition(dist,kth-1,axis=1)[:,kth-1].tolist())
    adjacent=[]; row_lookup={(int(t),int(r)):i for i,(t,r) in enumerate(zip(arrays["row_trial"],arrays["row_ids"]))}
    for tid,row in zip(candidate_trial,candidate_row):
        a=row_lookup.get((int(tid),int(row))); b=row_lookup.get((int(tid),int(row)+5))
        if a is not None and b is not None:
            d=float(np.linalg.norm(row_o[a]-row_o[b]))
            if d>0: adjacent.append(5.0/d)
    tau_kappa={"tau_cross_trial_16th_neighbor_p90":float(np.percentile(cross16,90)) if cross16 else None,
               "kappa_median_5_over_o_delta_5":float(np.median(adjacent)) if adjacent else None,
               "tau_sample_count":len(sample),"candidate_count":len(candidate_row)}
    bridge_stats["sample_validation"] = sample_check
    bridge_stats["phase_different_bridge_count"] = int(sum(_quality_phase(arrays["node_phase"])[i]!=_quality_phase(arrays["node_phase"])[j] for i,j in bridges))
    delta_stats={COMPONENTS[i]:{"p10_p50_p90":percentiles(deltas[:,i],(10,50,90)),"epsilon":float(eps[i]),"epsilon_floor_fraction":float(np.mean(radii[:,i]<=eps[i]+1e-12))} for i in range(9)}
    nodes={**arrays,"o":o,"trial_start_ns":arrays["trial_start_ns"],"trial_end_ns":arrays["trial_end_ns"]}
    quality=_quality(nodes,bridges,radii,deltas,row_o,arrays,tau_kappa,cost_stats)
    quality["bridges"]=bridge_stats; quality["radii"]=delta_stats
    quality["trial_inclusion"]=trial_records; quality["node_count"]=n
    base_result={"stage":"I3","node_count":n,"trial_count":len(included),"excluded_trial_count":len(trial_records)-len(included),
                "bridge_stats":bridge_stats,"row_cost":cost_stats,"tau_kappa":tau_kappa,
                "time_alignment":time_alignment,
                "pca_explained_variance_ratio_sum":{c:pca_info[c]["explained_variance_ratio_sum"] for c in CAMERAS},
                "component_delta_and_radii":delta_stats,"quality":quality,
                "knn_block_size":BLOCK,"bridge_block_size":BLOCK,"bridge_worker_count":bridge_stats["worker_count"],
                "wall_time_s":time.monotonic()-started,"goals":len(goals)}
    # All files are assembled before the graph directory becomes visible.
    temp=OUTPUT_ROOT/f".graph.tmp.{os.getpid()}"
    temp.mkdir(parents=False,exist_ok=False)
    try:
        np.savez_compressed(temp/"nodes.npz",trial=arrays["node_trial"],row=arrays["node_row"],o=o.astype(np.float32),phase=arrays["node_phase"],
                            trial_names=arrays["trial_names"],left_hand_p=arrays["node_hand_p"][:,0],right_hand_p=arrays["node_hand_p"][:,1],
                            left_hand_R6=arrays["node_hand_r6"][:,0],right_hand_R6=arrays["node_hand_r6"][:,1],grip_q=arrays["node_grips"],
                            head_sequence=arrays["node_seqs"]["head"],left_wrist_sequence=arrays["node_seqs"]["left_wrist"],right_wrist_sequence=arrays["node_seqs"]["right_wrist"],
                            head_age_ns=arrays["node_ages"]["head"],left_wrist_age_ns=arrays["node_ages"]["left_wrist"],right_wrist_age_ns=arrays["node_ages"]["right_wrist"])
        np.save(temp/"radii.npy",radii.astype(np.float32),allow_pickle=False)
        save_npz(temp/"edges_csr.npz",graph)
        np.save(temp/"cost_rows.npy",cost_rows,allow_pickle=False)
        np.savez_compressed(temp/"candidates.npz",trial=candidate_trial,row=candidate_row)
        np.savez_compressed(temp/"features_mu_sigma.npz",mu=means,sigma=stds,component_dims=dims)
        (temp/"time_align.json").write_text(json.dumps({"signature":signature,**time_alignment},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        for camera,stats in pca_info.items():
            np.savez_compressed(temp/f"pca_{camera}.npz",mean=stats["mean"],std=stats["std"],components=stats["components"],
                                explained_variance_ratio=stats["explained_variance_ratio"],explained_variance_ratio_sum=stats["explained_variance_ratio_sum"])
        (temp/"tau_kappa.json").write_text(json.dumps({"tau_kappa":tau_kappa,"quality":quality,"signature":signature,"stage_result":base_result},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        os.rename(temp,graph_dir)
    except Exception:
        # Keep the temporary directory as an execution artifact for diagnosis; never replace outputs.
        raise
    report_dir=OUTPUT_ROOT/"report"; report_dir.mkdir(parents=True,exist_ok=True)
    montages=_montages({**arrays,"o":o,"trial_names":arrays["trial_names"]},report_dir)
    quality["montages"]=montages
    result={**base_result,"quality":quality,"montages":montages,"wall_time_s":time.monotonic()-started}
    write_json_once(done,{"signature":signature,"code_commit":git_commit(),"result":result})
    return result
