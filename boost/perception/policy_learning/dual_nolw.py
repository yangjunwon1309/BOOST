from __future__ import annotations

import csv
import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import save_npz
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F

from boost.perception.image_graph_theia_t.common import CAMERAS, ImageGraphError, percentiles
from boost.perception.image_graph_theia_t.graph import (
    BLOCK, _cost_rows, _graph_costs, _r6_to_matrix,
)
from boost.perception.image_graph_theia_t.graph_gsr import (
    _bridge_graph, _brute_check, _independent_measurements,
    _inequality_check, _local_tolerances,
)
from boost.perception.object_pose_graph.common import configure_worker_threads
from boost.perception.policy_learning.candidate_diag import (
    PHASE_NAMES, QUERY_NEIGHBORS, TOLERANCE_NEIGHBORS, _nearest_indices,
    _percentiles, _summarize_rule,
)
from boost.perception.policy_learning.common import (
    EXPECTED_TRIAL_COUNT, GRAPH_ROOT, OUTPUT_ROOT, PolicyLearningError, read_json, sha256_file,
    sha256_json, write_json_once,
)
from boost.perception.policy_learning.dataset import ROWS_PATH
from boost.perception.policy_learning.graph_train import GRAPH_TRAIN_DIR, _knn, _row_tau_kappa
from boost.perception.policy_learning.tcn_head import (
    BATCH, CHECKPOINT_STEPS, LEARNING_RATE, LOG_INTERVAL, SEED, STEPS,
    TEMPERATURE, _effective_rank,
)
from boost.perception.policy_learning.tcn_variants import _align_metadata, _sample_aligned_batch
from boost.perception.policy_learning.dual import (
    ALPHAS, COMPONENTS, GRIP_EPSILON, _bridge_stats, _dual_bridges,
    _brute_check as _dual_brute_check, _graph_result as _dual_graph_result,
    _inequality_check as _dual_inequality_check, alpha_name, alpha_tag,
    _row_tolerances, _physical_candidate_distances,
)


DUAL_NOLW_ROOT = OUTPUT_ROOT / "dual_nolw"
ALIGN_ROOT = DUAL_NOLW_ROOT / "align"
PCA_ROOT = DUAL_NOLW_ROOT / "pca"
CAMERAS_NOLW = ("head", "right_wrist")
REFERENCE_ALPHAS = {"pca": 1.0, "align": 1.0}
_NOLW_BRIDGE_CONTEXT: tuple | None = None


class AlignNoLeftHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1536, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


def _hashes(paths: list[Path]) -> tuple[dict, str]:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"dual_nolw inputs are missing: {missing[:8]}")
    result = {str(path): sha256_file(path) for path in paths}
    return result, sha256_json(result)


def _read_rows() -> dict:
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in (
            "states", "image_features", "actions", "hand_p", "hand_r6",
            "row_trial", "row_ids", "phase", "zhat_raw", "mprev",
            "trial_names", "trial_sizes", "train_mask", "node_z_raw",
            "node_z_valid", "node_gripper_q",
        )}


def _save_log(path: Path, records: list[dict]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "step", "loss", "positive_beats_max_negative_fraction",
        ))
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def _head_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, str]:
    rows = _read_rows()
    split = read_json(OUTPUT_ROOT / "split.json")
    time_align = read_json(GRAPH_ROOT / "graph/time_align.json")
    all_names = rows["trial_names"].astype(str).tolist()
    row_trial = rows["row_trial"].astype(np.int32, copy=False)
    row_ids = rows["row_ids"].astype(np.int64, copy=False)
    row_times = rows.get("row_times_ns")
    if row_times is None:
        with np.load(ROWS_PATH, allow_pickle=False) as saved:
            row_times = saved["row_times_ns"].copy()
    row_times = np.asarray(row_times, dtype=np.int64)
    train_mask = rows["train_mask"].astype(bool, copy=False)
    if not np.array_equal(train_mask, np.isin(np.asarray(all_names)[row_trial], split["train_trials"])):
        raise PolicyLearningError("dual_nolw rows train mask differs from split")
    if len(split["train_trials"]) + len(split["held_out_trials"]) != EXPECTED_TRIAL_COUNT:
        raise PolicyLearningError("dual_nolw split counts differ from EXPECTED_TRIAL_COUNT")

    base_paths = [OUTPUT_ROOT / "split.json", ROWS_PATH, GRAPH_ROOT / "graph/time_align.json"]
    base_paths.extend(GRAPH_ROOT / "emb" / f"{name}.npz" for name in all_names)
    input_hashes, base_hash = _hashes(base_paths)
    raw = np.empty((len(row_ids), 1536), dtype=np.float32)
    row_cursor = {tid: np.flatnonzero(row_trial == tid) for tid in range(len(all_names))}
    for tid, name in enumerate(all_names):
        ids = row_cursor[tid]
        if not len(ids):
            continue
        with np.load(GRAPH_ROOT / "emb" / f"{name}.npz", allow_pickle=False) as emb:
            for block_index, camera in enumerate(CAMERAS_NOLW):
                sequence = emb[f"{camera}_frame_sequence"].astype(np.int64, copy=False)
                capture = emb[f"{camera}_capture_monotonic_time_ns"].astype(np.int64, copy=False)
                pooled = emb[f"{camera}_pooled"]
                offset = int(time_align["per_trial"][name][camera]["offset_ns"])
                host_time = capture + offset
                order = np.lexsort((sequence, host_time))
                sorted_time = host_time[order]
                selected = np.searchsorted(sorted_time, row_times[ids], side="right") - 1
                timed = selected >= 0
                safe = np.maximum(selected, 0)
                age = row_times[ids] - sorted_time[safe]
                timed &= (age >= 0) & (age <= 100_000_000)
                frame_ids = order[safe]
                valid = timed & np.all(np.isfinite(pooled[frame_ids]), axis=1)
                if not np.all(valid):
                    failed_rows = rows["row_ids"][ids[np.flatnonzero(~valid)[:5]]].tolist()
                    raise PolicyLearningError(
                        f"dual_nolw cached row link failed for {name}/{camera}: {failed_rows}"
                    )
                lo = block_index * 768
                raw[ids, lo:lo + 768] = pooled[frame_ids].astype(np.float32, copy=False)

    means = np.empty((2, 768), dtype=np.float32)
    scales = np.empty((2, 768), dtype=np.float32)
    for camera_index in range(2):
        selected = raw[train_mask, camera_index * 768:(camera_index + 1) * 768]
        mean = np.mean(selected, axis=0, dtype=np.float64)
        std = np.std(selected, axis=0, dtype=np.float64)
        std[std < 1e-6] = 1.0
        means[camera_index] = mean.astype(np.float32)
        scales[camera_index] = std.astype(np.float32)
        lo = camera_index * 768
        raw[:, lo:lo + 768] = (raw[:, lo:lo + 768] - means[camera_index]) / scales[camera_index]
    if raw.shape != (len(row_ids), 1536) or not np.all(np.isfinite(raw)):
        raise PolicyLearningError(f"dual_nolw input feature shape or values invalid: {raw.shape}")

    phase = rows["phase"].astype(np.uint8, copy=False)
    phase_meta = _align_metadata(row_trial, row_ids, list(split["train_trials"]), all_names, phase)
    input_hashes.update(phase_meta["phase_input_hashes"])
    input_sha = sha256_json({"base_sha256": base_hash, "phase_inputs": phase_meta["phase_input_hashes"]})
    metadata = {
        "split": split, "trial_names": all_names, "input_hashes": input_hashes,
        "phase": phase_meta, "mean": means, "std": scales,
    }
    return raw, row_trial, row_ids, train_mask, metadata, input_sha


def run_dual_nolw_head() -> dict:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise PolicyLearningError("dual_nolw alignment head requires the available CUDA device")
    features, row_trial, row_ids, train_mask, metadata, input_sha = _head_inputs()
    config = {
        "input_dim": 1536, "camera_order": list(CAMERAS_NOLW),
        "camera_feature_dim": 768, "standardization": "per-camera train-row mean/std; floor 1e-6",
        "hidden_dims": [512, 256], "output_dim": 128, "activation": "ReLU",
        "output_normalization": False, "progress_coordinate": "P4 full-row phase u, p=0,1,2",
        "positive": "nearest u row from another eligible train trial",
        "negative": "two A and two B rows with abs(delta_u)>=0.25",
        "similarity": "negative squared L2", "temperature": TEMPERATURE,
        "optimizer": "Adam beta=(0.9,0.999), eps=1e-8, weight_decay=0",
        "learning_rate": LEARNING_RATE, "batch": BATCH, "steps": STEPS,
        "seed": SEED, "checkpoint_steps": list(CHECKPOINT_STEPS),
        "log_interval": LOG_INTERVAL,
    }
    config_sha = sha256_json(config)
    output = ALIGN_ROOT
    output.mkdir(parents=True, exist_ok=True)
    done_path = output / "head.done.json"
    feature_path = output / "features_rows.npy"
    norm_path = output / "normalization.npz"
    log_path = output / "train_log.csv"
    summary_path = output / "head_summary.json"
    checkpoint_dir = output / "checkpoints"
    if done_path.is_file():
        done = read_json(done_path)
        if done.get("input_sha256") != input_sha or done.get("config_sha256") != config_sha:
            raise PolicyLearningError("dual_nolw completed head hashes differ; refusing overwrite")
        for name, digest in done["outputs"].items():
            path = output / name
            if not path.is_file() or sha256_file(path) != digest:
                raise PolicyLearningError(f"dual_nolw completed head output hash mismatch: {name}")
        return {"stage": "dual_nolw_head", "skipped": True, **done["result"]}

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_steps = [step for step in CHECKPOINT_STEPS if (checkpoint_dir / f"step_{step:05d}.pt").is_file()]
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda:0")
    model = AlignNoLeftHead().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999),
                                 eps=1e-8, weight_decay=0.0)
    rng = np.random.default_rng(SEED)
    start_step = 0
    records: list[dict] = []
    if checkpoint_steps:
        resume = max(checkpoint_steps)
        checkpoint = torch.load(checkpoint_dir / f"step_{resume:05d}.pt", map_location=device, weights_only=False)
        if checkpoint.get("input_sha256") != input_sha or checkpoint.get("config_sha256") != config_sha:
            raise PolicyLearningError("dual_nolw resume checkpoint hashes differ")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        rng.bit_generator.state = checkpoint["numpy_rng_state"]
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        if log_path.is_file():
            with log_path.open(newline="", encoding="utf-8") as stream:
                records = [dict(row) for row in csv.DictReader(stream) if int(row["step"]) <= start_step]
        _save_log(log_path, records)
    else:
        _save_log(log_path, [])

    train_names = list(metadata["split"]["train_trials"])
    all_names = metadata["trial_names"]
    name_to_train = {name: index for index, name in enumerate(train_names)}
    row_train_trial = np.full(len(row_trial), -1, dtype=np.int32)
    for global_id, name in enumerate(all_names):
        if name in name_to_train:
            row_train_trial[row_trial == global_id] = name_to_train[name]
    eligible = np.asarray([name_to_train[name] for name in metadata["phase"]["eligible_train_trials"]], dtype=np.int64)
    rows_by_tid = {
        int(tid): np.flatnonzero((row_train_trial == tid) & train_mask)
        for tid in eligible
    }
    if len(eligible) < 2 or any(not len(value) for value in rows_by_tid.values()):
        raise PolicyLearningError("dual_nolw has fewer than two eligible train trials or an empty trial")
    feature_tensor = torch.from_numpy(features).to(device=device, dtype=torch.float32)
    model.train()
    loss_sum = align_sum = 0.0
    interval = 0
    resampled_count = 0
    for step in range(start_step + 1, STEPS + 1):
        i_rows, j_rows, negative_rows, resampled = _sample_aligned_batch(
            rng, rows_by_tid, metadata["phase"]["u_rows"], eligible,
        )
        resampled_count += int(resampled)
        selected = np.concatenate((i_rows, j_rows, negative_rows.reshape(-1)))
        z = model(feature_tensor[torch.as_tensor(selected, device=device)])
        z_i, z_j = z[:BATCH], z[BATCH:2 * BATCH]
        z_negative = z[2 * BATCH:].reshape(BATCH, 4, 128)
        sim_positive = -torch.sum((z_i - z_j) ** 2, dim=1)
        sim_negative = -torch.sum((z_i[:, None, :] - z_negative) ** 2, dim=2)
        logits = torch.cat((sim_positive[:, None], sim_negative), dim=1) / TEMPERATURE
        loss = F.cross_entropy(logits, torch.zeros(BATCH, device=device, dtype=torch.long))
        alignment = float(torch.mean((sim_positive > torch.max(sim_negative, dim=1).values).float()).detach().item())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.detach().item())
        align_sum += alignment
        interval += 1
        if step % LOG_INTERVAL == 0:
            records.append({"step": step, "loss": loss_sum / interval,
                            "positive_beats_max_negative_fraction": align_sum / interval})
            _save_log(log_path, records)
            loss_sum = align_sum = 0.0
            interval = 0
        if step in CHECKPOINT_STEPS:
            path = checkpoint_dir / f"step_{step:05d}.pt"
            if path.exists():
                raise PolicyLearningError(f"refusing to overwrite dual_nolw checkpoint {path}")
            with path.open("xb") as stream:
                torch.save({
                    "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "numpy_rng_state": rng.bit_generator.state,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state_all(),
                    "input_sha256": input_sha, "config_sha256": config_sha,
                }, stream)

    model.eval()
    temp_features = output / "features_rows.tmp.npy"
    if temp_features.exists():
        temp_features.unlink()
    memmap = np.lib.format.open_memmap(temp_features, mode="w+", dtype=np.float32,
                                       shape=(len(features), 128))
    with torch.no_grad():
        for lo in range(0, len(features), 2048):
            hi = min(len(features), lo + 2048)
            memmap[lo:hi] = model(feature_tensor[lo:hi]).cpu().numpy().astype(np.float32)
    memmap.flush()
    del memmap
    if feature_path.exists():
        raise PolicyLearningError(f"refusing to overwrite dual_nolw row features: {feature_path}")
    os.replace(temp_features, feature_path)
    z_rows = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    train_z = np.asarray(z_rows[train_mask], dtype=np.float32)
    dimension_std = np.std(train_z, axis=0, dtype=np.float64)
    low_std = int(np.count_nonzero(dimension_std < 1e-4))
    effective_rank = _effective_rank(train_z)
    collapse_pass = low_std < 64 and effective_rank >= 8.0
    summary = {
        "stage": "dual_nolw_head", "row_count": int(len(z_rows)),
        "train_row_count": int(train_mask.sum()), "feature_shape": list(z_rows.shape),
        "config": config, "loss_alignment_log": records,
        "collapse": {
            "low_std_dimension_count_below_1e-4": low_std,
            "effective_rank_exp_entropy_normalized_singular_values": effective_rank,
            "train_feature_std_p10_p50_p90": [float(v) for v in np.percentile(dimension_std, [10, 50, 90])],
            "hard_check": "pass" if collapse_pass else "fail",
        },
        "phase_coordinate": {
            "eligible_train_trial_count": len(metadata["phase"]["eligible_train_trials"]),
            "excluded_train_trial_count": len(metadata["phase"]["excluded_train_trials"]),
            "excluded_train_trials": metadata["phase"]["excluded_train_trials"],
            "resampled_sample_count": int(resampled_count),
            "phase_rows_by_trial": metadata["phase"]["trial_phase_info"],
        },
        "device": torch.cuda.get_device_name(0),
        "gpu_memory_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "gpu_memory_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        "wall_time_s": float(time.perf_counter() - started),
    }
    if not collapse_pass:
        raise PolicyLearningError(f"dual_nolw head collapse hard check failed: {summary['collapse']}")
    with norm_path.open("xb") as stream:
        np.savez_compressed(stream, mean=metadata["mean"], std=metadata["std"],
                            cameras=np.asarray(CAMERAS_NOLW))
    with summary_path.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    output_files = [feature_path, norm_path, log_path, summary_path,
                    *[checkpoint_dir / f"step_{step:05d}.pt" for step in CHECKPOINT_STEPS]]
    result = {
        "stage": "dual_nolw_head", "row_count": len(z_rows), "train_row_count": int(train_mask.sum()),
        "workers": 1, "wall_time_s": summary["wall_time_s"], "collapse": summary["collapse"],
        "gpu_memory_peak_allocated_bytes": summary["gpu_memory_peak_allocated_bytes"],
        "gpu_memory_peak_reserved_bytes": summary["gpu_memory_peak_reserved_bytes"],
    }
    write_json_once(done_path, {
        "stage": "dual_nolw_head", "input_sha256": input_sha,
        "config_sha256": config_sha, "inputs": metadata["input_hashes"],
        "outputs": {str(path.relative_to(output)): sha256_file(path) for path in output_files},
        "result": result,
    })
    return result


def _shared_inputs(require_align: bool = False) -> dict:
    rows = _read_rows()
    with np.load(GRAPH_TRAIN_DIR / "nodes.npz", allow_pickle=False) as saved:
        nodes = {key: saved[key].copy() for key in saved.files}
    with np.load(OUTPUT_ROOT / "norm.npz", allow_pickle=False) as saved:
        norm = {key: saved[key].copy() for key in saved.files}
    split = read_json(OUTPUT_ROOT / "split.json")
    labels = read_json(OUTPUT_ROOT / "labels/summary.json")
    p192_nodes = np.load(GRAPH_TRAIN_DIR / "features.npy", allow_pickle=False).astype(np.float32, copy=False)
    p192_rows = rows["image_features"].astype(np.float32, copy=False)
    p_rows = np.concatenate((p192_rows[:, :64], p192_rows[:, 128:192]), axis=1).astype(np.float32)
    p_nodes = np.concatenate((p192_nodes[:, :64], p192_nodes[:, 128:192]), axis=1).astype(np.float32)

    all_names = rows["trial_names"].astype(str).tolist()
    train_names = nodes["trial_names"].astype(str).tolist()
    global_name = {name: idx for idx, name in enumerate(all_names)}
    train_local = {name: idx for idx, name in enumerate(train_names)}
    if set(train_names) != set(split["train_trials"]) or len(train_names) != len(split["train_trials"]):
        raise PolicyLearningError("dual_nolw train graph differs from split.json")
    row_lookup = {(int(tid), int(row)): idx for idx, (tid, row) in enumerate(
        zip(rows["row_trial"], rows["row_ids"]))}
    query_names = np.asarray([all_names[int(tid)] for tid in rows["row_trial"]])
    query_trial = np.asarray([train_local.get(name, -1) for name in query_names], dtype=np.int32)
    train_mask = np.asarray([name in train_local for name in query_names], dtype=bool)
    if not np.array_equal(train_mask, rows["train_mask"].astype(bool)):
        raise PolicyLearningError("dual_nolw row train mask differs from split")
    node_rows = np.empty(len(nodes["row"]), dtype=np.int64)
    for idx, (tid, row) in enumerate(zip(nodes["trial"], nodes["row"])):
        name = str(train_names[int(tid)])
        linked = row_lookup.get((global_name[name], int(row)))
        if linked is None:
            raise PolicyLearningError(f"dual_nolw node has no policy row: {name}/{row}")
        node_rows[idx] = linked
    p_diff = float(np.max(np.abs(p_rows[node_rows] - p_nodes)))
    if p_diff > 1e-5:
        raise PolicyLearningError(f"P' row/node mapping max difference exceeds 1e-5: {p_diff}")

    state_mean = norm["state_mean"].astype(np.float64)
    state_std = norm["state_std"].astype(np.float64)
    q_rows = rows["states"][:, 209].astype(np.float64) * state_std[209] + state_mean[209]
    q_nodes = nodes["right_gripper_q"].astype(np.float64, copy=False)
    q_diff = float(np.max(np.abs(q_rows[node_rows] - q_nodes)))
    if q_diff > 1e-5:
        raise PolicyLearningError(f"dual_nolw measured grip reconstruction differs by {q_diff} rad")

    phase_metadata = _align_metadata(
        rows["row_trial"], rows["row_ids"], train_names, all_names, rows["phase"],
    )
    # The alignment helper above is reused from the previous tcn_align stage.
    row_u = phase_metadata["u_rows"]
    row_lookup_index = row_lookup
    node_u = np.asarray([row_u[node_rows[idx]] for idx in range(len(node_rows))], dtype=np.float64)
    start_ns, end_ns = [], []
    for name in train_names:
        with np.load(GRAPH_ROOT / "hand_pose" / f"{name}.npz", allow_pickle=False) as saved:
            times = saved["recorded_monotonic_ns"]
        start_ns.append(int(times[0]))
        end_ns.append(int(times[-1]))

    source = nodes["source_global_node_id"].astype(np.int64, copy=False)
    z_raw = rows["node_z_raw"][source].astype(np.float64)
    z_valid = rows["node_z_valid"][source].astype(bool)
    z_mean = norm["z_mean"].astype(np.float64)
    z_std = norm["z_std"].astype(np.float64)
    if z_mean.shape != (7,) or z_std.shape != (7,) or np.any(z_std <= 0.0):
        raise PolicyLearningError("dual_nolw z normalization is invalid")
    base_paths = [
        ROWS_PATH, OUTPUT_ROOT / "split.json", OUTPUT_ROOT / "norm.npz",
        OUTPUT_ROOT / "labels/summary.json", GRAPH_TRAIN_DIR / "nodes.npz",
        GRAPH_TRAIN_DIR / "features.npy",
    ]
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        row_names = saved["trial_names"].astype(str).tolist()
    base_paths.extend(GRAPH_ROOT / "hand_pose" / f"{name}.npz" for name in row_names)
    base_hashes, base_sha = _hashes(base_paths)
    arrays = {
        "rows": rows, "nodes": nodes, "norm": norm, "split": split, "labels": labels,
        "p_rows": p_rows, "p_nodes": p_nodes, "node_rows": node_rows,
        "query_trial": query_trial, "train_mask": train_mask, "query_grip": q_rows,
        "node_grip": q_nodes, "row_lookup": row_lookup_index, "row_u": row_u,
        "node_u": node_u, "start_ns": np.asarray(start_ns, dtype=np.int64),
        "end_ns": np.asarray(end_ns, dtype=np.int64), "z_raw": z_raw,
        "z_valid": z_valid, "z_mean": z_mean, "z_std": z_std,
        "z_bar": (z_raw - z_mean) / z_std,
        "train_rows": np.flatnonzero(train_mask),
        "local_row_trial": query_trial[train_mask],
        "local_row_ids": rows["row_ids"][train_mask].astype(np.int64),
        "trial_sizes": np.asarray([rows["trial_sizes"][global_name[name]] for name in train_names], dtype=np.int64),
        "train_names": train_names, "global_names": all_names,
        "global_name": global_name, "train_local": train_local,
        "input_hashes": base_hashes, "input_sha256": base_sha,
        "input_paths": [Path(path) for path in base_hashes],
        "p_node_max_abs_diff": p_diff, "q_node_max_abs_diff": q_diff,
    }
    if require_align:
        align_feature_path = ALIGN_ROOT / "features_rows.npy"
        align_done_path = ALIGN_ROOT / "head.done.json"
        if not align_feature_path.is_file() or not align_done_path.is_file():
            raise PolicyLearningError("dual_nolw aligned head must finish before this stage")
        arrays["a_rows"] = np.load(align_feature_path, mmap_mode="r", allow_pickle=False)
        align_summary = read_json(ALIGN_ROOT / "head_summary.json")
        arrays["align_head_summary"] = align_summary
        arrays["align_head_done"] = read_json(align_done_path)
        if arrays["a_rows"].shape != (len(rows["row_ids"]), 128):
            raise PolicyLearningError("dual_nolw aligned row feature shape is invalid")
        a_nodes = np.asarray(arrays["a_rows"][node_rows], dtype=np.float32)
        arrays["a_nodes"] = a_nodes
        arrays["a_node_max_abs_diff"] = 0.0
        arrays["input_hashes"].update({
            str(align_feature_path): sha256_file(align_feature_path),
            str(align_done_path): sha256_file(align_done_path),
            str(ALIGN_ROOT / "head_summary.json"): sha256_file(ALIGN_ROOT / "head_summary.json"),
        })
        arrays["input_paths"].extend([align_feature_path, align_done_path,
                                       ALIGN_ROOT / "head_summary.json"])
        arrays["input_sha256"] = sha256_json(arrays["input_hashes"])
    return arrays


def _write_npy(path: Path, values: np.ndarray) -> None:
    with path.open("xb") as stream:
        np.save(stream, values, allow_pickle=False)


def _write_npz(path: Path, **values) -> None:
    with path.open("xb") as stream:
        np.savez_compressed(stream, **values)


def _quality_phase_2d(phase: np.ndarray) -> np.ndarray:
    value = np.asarray(phase, dtype=np.uint8)
    result = np.zeros((len(value), 2), dtype=np.uint8)
    result[value == 1, 0] = 1
    result[value == 2, 1] = 1
    return result


def _cross_delta_u(nodes: dict, pairs: np.ndarray, node_u: np.ndarray) -> list[float | None]:
    if not len(pairs):
        return [None, None]
    cross = pairs[nodes["trial"][pairs[:, 0]] != nodes["trial"][pairs[:, 1]]]
    if not len(cross):
        return [None, None]
    values = np.abs(node_u[cross[:, 0]] - node_u[cross[:, 1]])
    return [float(value) for value in np.percentile(values, [50, 90])]


def _reference_graph_config(label: str) -> dict:
    return {
        "reference": label, "alpha": 1.0, "rule": "gsr",
        "feature_dim": 128, "knn": 16,
        "D_raw": "max distance to same-trial adjacent graph node",
        "D": "mean D_raw over 16 nearest nodes",
        "bridge_weight": 5.0, "workers_max": 4,
    }


def _run_reference_graph(label: str, row_features: np.ndarray,
                         output_dir: Path, output_name: str,
                         arrays: dict, input_extra: list[Path]) -> dict:
    started = time.perf_counter()
    output = output_dir / "graph"
    config = _reference_graph_config(label)
    config_sha = sha256_json(config)
    input_paths = [*arrays["input_paths"], *input_extra]
    for path in input_paths:
        if not path.is_file():
            raise PolicyLearningError(f"reference graph input missing: {path}")
    input_hashes = {str(path): sha256_file(path) for path in input_paths}
    input_sha = sha256_json(input_hashes)
    done = _validate_stage(output, input_sha, config_sha)
    if done is not None:
        return {"stage": f"dual_nolw_{output_name}_graph", "skipped": True, **done["result"]}

    node_features = np.asarray(row_features[arrays["node_rows"]], dtype=np.float32)
    if node_features.shape != (len(arrays["nodes"]["row"]), 128) or not np.all(np.isfinite(node_features)):
        raise PolicyLearningError(f"{label} reference graph node feature shape/values invalid")
    neighbors, neighbor_distances = _knn(node_features)
    raw, tolerance = _local_tolerances(node_features, neighbors, {
        "trial": arrays["nodes"]["trial"], "node_order": arrays["nodes"]["node_order"],
    })
    pairs, ratios, workers = _bridge_graph(
        node_features, tolerance, arrays["nodes"]["trial"],
        arrays["nodes"]["node_order"], "gsr", 1.0,
    )
    brute = _brute_check(node_features, tolerance, arrays["nodes"]["trial"],
                         arrays["nodes"]["node_order"], pairs, "gsr", 1.0)
    inequality = _inequality_check(node_features, tolerance, pairs, "gsr", 1.0)
    graph, node_cost, _ = _graph_costs({
        "node_row": arrays["nodes"]["row"], "node_trial": arrays["nodes"]["trial"],
    }, pairs)
    try:
        costs, candidate_trial, candidate_row, cost_stats = _cost_rows({
            "row_trial": arrays["local_row_trial"], "row_ids": arrays["local_row_ids"],
            "node_trial": arrays["nodes"]["trial"], "node_row": arrays["nodes"]["row"],
            "trial_names": arrays["nodes"]["trial_names"].astype(str),
            "trial_sizes": arrays["trial_sizes"],
        }, node_cost)
    except ImageGraphError as exc:
        costs = np.zeros(0, dtype=np.dtype([("trial_id", "<i4"), ("row", "<i8"), ("cost", "<f8")]))
        candidate_trial, candidate_row = np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64)
        cost_stats = {"valid_row_count": int(len(arrays["train_rows"])),
                      "all_costs_finite": False, "all_costs_le_own": False,
                      "C_lt_C_own_fraction": None, "shortening_p50_p90": [None, None],
                      "C_start_over_trial_length_median": None, "error": str(exc)}
    tau_kappa = _row_tau_kappa(
        np.asarray(row_features[arrays["train_rows"]], dtype=np.float32),
        arrays["local_row_trial"], arrays["local_row_ids"],
    )
    phase = arrays["nodes"]["phase"].astype(np.uint8, copy=False)
    trial = arrays["nodes"]["trial"].astype(np.int32, copy=False)
    cross = pairs[trial[pairs[:, 0]] != trial[pairs[:, 1]]] if len(pairs) else pairs
    phase_cross = int(np.count_nonzero(phase[cross[:, 0]] != phase[cross[:, 1]])) if len(cross) else 0
    before_after = int(np.count_nonzero(
        ((phase[cross[:, 0]] == 0) & (phase[cross[:, 1]] == 2))
        | ((phase[cross[:, 0]] == 2) & (phase[cross[:, 1]] == 0)))) if len(cross) else 0
    stats = _bridge_stats(pairs, ratios, trial, brute, workers, 1.0)
    quality_nodes = dict(arrays["nodes"])
    quality_nodes["phase"] = _quality_phase_2d(phase)
    independent = _independent_measurements(
        quality_nodes, pairs, arrays["start_ns"], arrays["end_ns"], random_count=10_000,
    )
    hard = {
        "block_matches_double_loop_500": bool(brute["exact_match"]),
        "all_bridges_satisfy_rule": bool(inequality),
        "all_row_costs_finite": bool(cost_stats.get("all_costs_finite", False)),
        "all_row_costs_le_own": bool(cost_stats.get("all_costs_le_own", False)),
    }
    result = {
        "stage": f"dual_nolw_{output_name}_graph", "feature": label,
        "status": "pass" if all(hard.values()) else "failed",
        "node_count": int(len(node_features)), "row_count": int(cost_stats.get("valid_row_count", len(costs))),
        "train_trial_count": int(len(arrays["nodes"]["trial_names"])),
        "tau_kappa": tau_kappa,
        "bridge_stats": {
            **stats, "phase_cross_trial_bridge_count": phase_cross,
            "before_to_after_cross_trial_bridge_count": before_after,
            "component_names": [label],
            "first_rejection_component_counts": [int(len(pairs))],
            "rho_limiting_component_counts": [int(len(pairs))],
            "rho_p50_p90_max": [float(value) for value in np.percentile(ratios, [50, 90, 100])] if len(ratios) else [None, None, None],
        },
        "row_cost": cost_stats, "independent_validation": independent,
        "cross_trial_abs_delta_u_p50_p90": _cross_delta_u(arrays["nodes"], pairs, arrays["node_u"]),
        "hard_checks": hard, "workers": workers,
        "seconds": float(time.perf_counter() - started),
    }
    temp = output.with_name("graph.tmp")
    if temp.exists():
        shutil.rmtree(temp)
    temp.parent.mkdir(parents=True, exist_ok=True)
    temp.mkdir(parents=True, exist_ok=False)
    _write_npy(temp / "features.npy", node_features)
    _write_npz(temp / "knn_M16.npz", indices=neighbors, distances=neighbor_distances)
    _write_npy(temp / "D_raw.npy", raw)
    _write_npy(temp / "D.npy", tolerance)
    with (temp / "edges_csr.npz").open("xb") as stream:
        save_npz(stream, graph)
    _write_npy(temp / "node_cost.npy", node_cost)
    _write_npy(temp / "cost_rows.npy", costs)
    _write_npz(temp / "candidates.npz", trial=candidate_trial, row=candidate_row)
    write_json_once(temp / "tau_kappa.json", {
        "rule": "gsr", "alpha": 1.0, "M": 16, "bridge_weight": 5.0,
        "tau_kappa": tau_kappa, "hard_checks": hard, "result": result,
    })
    write_json_once(temp / "summary.json", result)
    outputs = {path.name: sha256_file(path) for path in sorted(temp.iterdir()) if path.is_file()}
    write_json_once(temp / "done.json", {
        "stage": result["stage"], "input_sha256": input_sha,
        "config_sha256": config_sha, "inputs": input_hashes,
        "outputs": outputs, "result": result,
    })
    if output.exists():
        raise PolicyLearningError(f"refusing to overwrite completed reference graph: {output}")
    os.replace(temp, output)
    return result


def _validate_stage(output: Path, input_sha: str, config_sha: str) -> dict | None:
    done_path = output / "done.json"
    if not done_path.is_file():
        if output.exists():
            raise PolicyLearningError(f"output exists without done marker; refusing overwrite: {output}")
        return None
    done = read_json(done_path)
    if done.get("input_sha256") != input_sha or done.get("config_sha256") != config_sha:
        raise PolicyLearningError(f"completed output hash mismatch; refusing overwrite: {output}")
    for name, digest in done.get("outputs", {}).items():
        path = output / name
        if not path.is_file() or sha256_file(path) != digest:
            raise PolicyLearningError(f"completed output hash mismatch: {path}")
    return done


def run_dual_nolw_pca_graph() -> dict:
    arrays = _shared_inputs()
    extras = [GRAPH_TRAIN_DIR / name for name in ("D_raw.npy", "D.npy", "tau_kappa.json")]
    return _run_reference_graph("PCA'", arrays["p_rows"], PCA_ROOT, "pca", arrays, extras)


def run_dual_nolw_align_graph() -> dict:
    arrays = _shared_inputs(require_align=True)
    extras = [ALIGN_ROOT / name for name in ("features_rows.npy", "head.done.json", "head_summary.json")]
    return _run_reference_graph("align'", arrays["a_rows"], ALIGN_ROOT, "align", arrays, extras)


def _dual_nolw_graph_arrays(arrays: dict) -> tuple[dict, list[Path]]:
    pca_graph = PCA_ROOT / "graph"
    align_graph = ALIGN_ROOT / "graph"
    pca_done = read_json(pca_graph / "done.json")
    align_done = read_json(align_graph / "done.json")
    graph_arrays = dict(arrays)
    graph_arrays.update({
        "physical_features": np.load(pca_graph / "features.npy", allow_pickle=False).astype(np.float32, copy=False),
        "physical_raw": np.load(pca_graph / "D_raw.npy", allow_pickle=False).astype(np.float32, copy=False),
        "physical_tolerance": np.load(pca_graph / "D.npy", allow_pickle=False).astype(np.float32, copy=False),
        "align_features": np.load(align_graph / "features.npy", allow_pickle=False).astype(np.float32, copy=False),
        "align_raw": np.load(align_graph / "D_raw.npy", allow_pickle=False).astype(np.float32, copy=False),
        "align_tolerance": np.load(align_graph / "D.npy", allow_pickle=False).astype(np.float32, copy=False),
    })
    expected_shape = (len(arrays["nodes"]["row"]), 128)
    if graph_arrays["physical_features"].shape != expected_shape:
        raise PolicyLearningError(f"dual_nolw P' graph feature shape differs from graph_train nodes: {expected_shape}")
    if graph_arrays["align_features"].shape != expected_shape:
        raise PolicyLearningError(f"dual_nolw a' graph feature shape differs from graph_train nodes: {expected_shape}")
    graph_arrays["node_feature_max_abs_diff_physical"] = arrays["p_node_max_abs_diff"]
    graph_arrays["node_feature_max_abs_diff_aligned"] = float(np.max(np.abs(
        np.asarray(arrays["a_rows"][arrays["node_rows"]], dtype=np.float32)
        - graph_arrays["align_features"]
    )))
    graph_arrays["measured_grip_max_abs_diff_at_nodes"] = arrays["q_node_max_abs_diff"]
    required = [
        pca_graph / "done.json", pca_graph / "features.npy", pca_graph / "D_raw.npy", pca_graph / "D.npy",
        align_graph / "done.json", align_graph / "features.npy", align_graph / "D_raw.npy", align_graph / "D.npy",
    ]
    return graph_arrays, required


def run_dual_nolw_graph(alpha: float) -> dict:
    if alpha not in ALPHAS:
        raise PolicyLearningError(f"unsupported dual_nolw alpha: {alpha}")
    started = time.perf_counter()
    arrays = _shared_inputs(require_align=True)
    graph_arrays, reference_paths = _dual_nolw_graph_arrays(arrays)
    config = {
        "aligned_feature": "dual_nolw/align/features_rows.npy",
        "physical_feature": "PCA head+right_wrist 128; left_wrist removed",
        "rule": "d_a'<min(Da'_i,Da'_j) AND d_P'<alpha*min(Dp'_i,Dp'_j) AND abs(delta_dex1_right_q)<0.24",
        "alpha_physical": alpha, "first_rejection_order": list(COMPONENTS),
        "same_trial_consecutive_excluded": True, "bidirectional": True,
        "bridge_weight": 5.0, "workers_max": 4, "block_size": BLOCK,
    }
    config_sha = sha256_json(config)
    output = DUAL_NOLW_ROOT / alpha_name(alpha) / "graph"
    input_paths = [*arrays["input_paths"], *reference_paths]
    input_hashes = {str(path): sha256_file(path) for path in input_paths}
    input_sha = sha256_json(input_hashes)
    done = _validate_stage(output, input_sha, config_sha)
    if done is not None:
        return {"stage": "dual_nolw_graph", "skipped": True, **done["result"]}

    temp = output.with_name("graph.tmp")
    if temp.exists():
        shutil.rmtree(temp)
    temp.parent.mkdir(parents=True, exist_ok=True)
    pairs, rho, first_rejections, limiting, workers, eligible_count = _dual_bridges(graph_arrays, alpha)
    brute = _dual_brute_check(graph_arrays, pairs, alpha)
    inequalities = _dual_inequality_check(graph_arrays, pairs, alpha)
    nodes = graph_arrays["nodes"]
    graph, node_cost, _ = _graph_costs({
        "node_row": nodes["row"].astype(np.int64, copy=False),
        "node_trial": nodes["trial"].astype(np.int32, copy=False),
    }, pairs)
    try:
        costs, candidate_trial, candidate_row, cost_stats = _cost_rows({
            "row_trial": graph_arrays["local_row_trial"], "row_ids": graph_arrays["local_row_ids"],
            "node_trial": nodes["trial"].astype(np.int32, copy=False),
            "node_row": nodes["row"].astype(np.int64, copy=False),
            "trial_names": nodes["trial_names"].astype(str),
            "trial_sizes": graph_arrays["trial_sizes"],
        }, node_cost)
    except ImageGraphError as exc:
        costs = np.zeros(0, dtype=np.dtype([("trial_id", "<i4"), ("row", "<i8"), ("cost", "<f8")]))
        candidate_trial, candidate_row = np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64)
        cost_stats = {"valid_row_count": int(len(graph_arrays["train_rows"])),
                      "all_costs_finite": False, "all_costs_le_own": False,
                      "C_lt_C_own_fraction": None, "shortening_p50_p90": [None, None],
                      "C_start_over_trial_length_median": None, "error": str(exc)}
    result = _dual_graph_result(
        graph_arrays, alpha, pairs, rho, first_rejections, limiting, workers,
        eligible_count, brute, inequalities, graph, node_cost, costs,
        candidate_trial, candidate_row, cost_stats, time.perf_counter() - started,
    )
    result["stage"] = "dual_nolw_graph"
    temp.mkdir(parents=True, exist_ok=False)
    with (temp / "edges_csr.npz").open("xb") as stream:
        save_npz(stream, graph)
    _write_npy(temp / "bridge_pairs.npy", pairs)
    _write_npy(temp / "bridge_rho.npy", rho)
    _write_npy(temp / "node_cost.npy", node_cost)
    _write_npy(temp / "cost_rows.npy", costs)
    _write_npz(temp / "candidates.npz", trial=candidate_trial, row=candidate_row)
    write_json_once(temp / "summary.json", result)
    output_hashes = {path.name: sha256_file(path) for path in sorted(temp.iterdir()) if path.is_file()}
    write_json_once(temp / "done.json", {
        "stage": "dual_nolw_graph", "alpha": alpha, "input_sha256": input_sha,
        "config_sha256": config_sha, "inputs": input_hashes,
        "outputs": output_hashes, "result": result,
    })
    if output.exists():
        raise PolicyLearningError(f"refusing to overwrite dual_nolw graph: {output}")
    os.replace(temp, output)
    return result


def _candidate_successors(arrays: dict, node_cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nodes = arrays["nodes"]
    trial = nodes["trial"].astype(np.int32, copy=False)
    row = nodes["row"].astype(np.int64, copy=False)
    lookup = {(int(tid), int(value)): idx for idx, (tid, value) in enumerate(zip(trial, row))}
    successor = np.asarray([lookup.get((int(tid), int(value) + 5), -1)
                            for tid, value in zip(trial, row)], dtype=np.int64)
    successor_cost = np.full(len(successor), np.inf, dtype=np.float64)
    has_successor = successor >= 0
    successor_cost[has_successor] = node_cost[successor[has_successor]]
    candidate_cost = np.full(len(successor), np.inf, dtype=np.float64)
    candidate_cost[has_successor] = 5.0 + successor_cost[has_successor]
    valid = has_successor & arrays["z_valid"] & np.isfinite(successor_cost)
    return valid, candidate_cost


def _write_candidate_diag(output: Path, label: str, alpha: float | None,
                          arrays: dict, feature_mode: str,
                          graph_dirs: dict[str, Path], input_paths: list[Path]) -> dict:
    started = time.perf_counter()
    graph_dir = graph_dirs["primary"]
    graph_summary = read_json(graph_dir / "summary.json")
    if graph_summary.get("status") != "pass":
        summary = {"stage": "dual_nolw_diag", "label": label, "alpha": alpha,
                   "status": "skipped_graph_failed", "graph_status": graph_summary.get("status")}
        output.mkdir(parents=True, exist_ok=False)
        write_json_once(output / "summary.json", summary)
        return summary
    paths = [*arrays["input_paths"], *input_paths]
    input_hashes = {str(path): sha256_file(path) for path in paths}
    input_sha = sha256_json(input_hashes)
    config = {
        "label": label, "alpha": alpha, "feature_mode": feature_mode,
        "query_neighbors": 64, "tolerance_neighbors": 16,
        "tolerance_query": "per-feature nearest 16 D_raw average; exact self removed",
        "successor": "j+ exists; C(j+) finite", "fallback": False,
        "candidate_rule": ("single GSR feature d<min(D(q),D(j))" if feature_mode != "dual"
                           else "aligned and physical GSR and measured grip all pass"),
        "candidate_energy": "5+C(j+)+kappa*d_a'+m*kappa_z*norm(Zbar_j-zhatbar_t)",
        "candidate_weight": "softmax(-energy)", "workers_max": 4,
    }
    config_sha = sha256_json(config)
    done = _validate_stage(output, input_sha, config_sha)
    if done is not None:
        return {"stage": "dual_nolw_diag", "skipped": True, **done["result"]}

    nodes = arrays["nodes"]
    node_trial = nodes["trial"].astype(np.int32, copy=False)
    if feature_mode == "pca":
        row_features = arrays["p_rows"]
        node_features = np.load(graph_dir / "features.npy", allow_pickle=False).astype(np.float32, copy=False)
        raw = np.load(graph_dir / "D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
        tolerance = np.load(graph_dir / "D.npy", allow_pickle=False).astype(np.float32, copy=False)
        neighbors, distances, _, _, workers = _nearest_indices(
            row_features, arrays["query_trial"], node_features, node_trial,
        )
        candidate_ids = neighbors[:, :QUERY_NEIGHBORS].astype(np.int64, copy=False)
        candidate_d = distances[:, :QUERY_NEIGHBORS].astype(np.float64)
        self_lookup = {(int(tid), int(row)): i for i, (tid, row) in enumerate(
            zip(node_trial, nodes["row"]))}
        self_node = np.asarray([self_lookup.get((int(tid), int(row)), -1)
                                for tid, row in zip(arrays["query_trial"], arrays["rows"]["row_ids"])], dtype=np.int64)
        query_tolerance = _row_tolerances(neighbors, raw, self_node)
        mask = (arrays["z_valid"][candidate_ids]
                & (candidate_d < np.minimum(query_tolerance[:, None], tolerance[candidate_ids])))
        kappa = float(graph_summary["tau_kappa"]["kappa_median_5_over_f_delta_5"])
        candidate_grip = arrays["node_grip"][candidate_ids]
    elif feature_mode == "align":
        row_features = np.asarray(arrays["a_rows"], dtype=np.float32)
        node_features = np.load(graph_dir / "features.npy", allow_pickle=False).astype(np.float32, copy=False)
        raw = np.load(graph_dir / "D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
        tolerance = np.load(graph_dir / "D.npy", allow_pickle=False).astype(np.float32, copy=False)
        neighbors, distances, _, _, workers = _nearest_indices(
            row_features, arrays["query_trial"], node_features, node_trial,
        )
        candidate_ids = neighbors[:, :QUERY_NEIGHBORS].astype(np.int64, copy=False)
        candidate_d = distances[:, :QUERY_NEIGHBORS].astype(np.float64)
        self_lookup = {(int(tid), int(row)): i for i, (tid, row) in enumerate(
            zip(node_trial, nodes["row"]))}
        self_node = np.asarray([self_lookup.get((int(tid), int(row)), -1)
                                for tid, row in zip(arrays["query_trial"], arrays["rows"]["row_ids"])], dtype=np.int64)
        query_tolerance = _row_tolerances(neighbors, raw, self_node)
        mask = (arrays["z_valid"][candidate_ids]
                & (candidate_d < np.minimum(query_tolerance[:, None], tolerance[candidate_ids])))
        kappa = float(graph_summary["tau_kappa"]["kappa_median_5_over_f_delta_5"])
        candidate_grip = arrays["node_grip"][candidate_ids]
    else:
        if feature_mode != "dual":
            raise PolicyLearningError(f"unsupported dual_nolw diagnostic feature mode: {feature_mode}")
        aligned_graph = np.load(graph_dirs["align"] / "features.npy", allow_pickle=False).astype(np.float32, copy=False)
        physical_graph = np.load(graph_dirs["pca"] / "features.npy", allow_pickle=False).astype(np.float32, copy=False)
        aligned_raw = np.load(graph_dirs["align"] / "D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
        aligned_tol = np.load(graph_dirs["align"] / "D.npy", allow_pickle=False).astype(np.float32, copy=False)
        physical_raw = np.load(graph_dirs["pca"] / "D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
        physical_tol = np.load(graph_dirs["pca"] / "D.npy", allow_pickle=False).astype(np.float32, copy=False)
        align_neighbors, align_distances, _, _, workers_a = _nearest_indices(
            np.asarray(arrays["a_rows"], dtype=np.float32), arrays["query_trial"], aligned_graph, node_trial,
        )
        physical_neighbors, _, _, _, workers_p = _nearest_indices(
            arrays["p_rows"], arrays["query_trial"], physical_graph, node_trial,
        )
        candidate_ids = align_neighbors[:, :QUERY_NEIGHBORS].astype(np.int64, copy=False)
        candidate_da = align_distances[:, :QUERY_NEIGHBORS].astype(np.float64)
        candidate_dp = _physical_candidate_distances(arrays["p_rows"], physical_graph, candidate_ids).astype(np.float64)
        self_lookup = {(int(tid), int(row)): i for i, (tid, row) in enumerate(
            zip(node_trial, nodes["row"]))}
        self_node = np.asarray([self_lookup.get((int(tid), int(row)), -1)
                                for tid, row in zip(arrays["query_trial"], arrays["rows"]["row_ids"])], dtype=np.int64)
        query_da = _row_tolerances(align_neighbors, aligned_raw, self_node)
        query_dp = _row_tolerances(physical_neighbors, physical_raw, self_node)
        grip_diff = np.abs(arrays["query_grip"][:, None] - arrays["node_grip"][candidate_ids])
        mask = (
            arrays["z_valid"][candidate_ids]
            & (candidate_da < np.minimum(query_da[:, None], aligned_tol[candidate_ids]))
            & (candidate_dp < float(alpha) * np.minimum(query_dp[:, None], physical_tol[candidate_ids]))
            & (grip_diff < GRIP_EPSILON)
        )
        candidate_d = candidate_da
        kappa = float(read_json(graph_dirs["align"] / "tau_kappa.json")["tau_kappa"]["kappa_median_5_over_f_delta_5"])
        workers = max(workers_a, workers_p)
        candidate_grip = arrays["node_grip"][candidate_ids]

    node_cost = np.load(graph_dir / "node_cost.npy", allow_pickle=False).astype(np.float64, copy=False)
    valid_node, candidate_cost_node = _candidate_successors(arrays, node_cost)
    mask &= valid_node[candidate_ids]
    candidate_count = mask.sum(axis=1).astype(np.int16)
    full64 = candidate_count == QUERY_NEIGHBORS
    candidate_z_bar = arrays["z_bar"][candidate_ids]
    zhat_bar = np.where(
        arrays["rows"]["mprev"].astype(bool)[:, None],
        (arrays["rows"]["zhat_raw"].astype(np.float64) - arrays["z_mean"]) / arrays["z_std"],
        0.0,
    )
    candidate_cost = candidate_cost_node[candidate_ids]
    energy = candidate_cost + kappa * candidate_d
    energy += arrays["rows"]["mprev"].astype(np.float64)[:, None] * float(arrays["labels"]["kappa_z"]) * np.linalg.norm(
        candidate_z_bar - zhat_bar[:, None, :], axis=2,
    )
    energy[~mask] = np.inf
    minimum = np.min(energy, axis=1)
    shifted = np.full_like(energy, np.inf)
    np.subtract(energy, minimum[:, None], out=shifted, where=mask)
    weights = np.exp(-shifted)
    weight_sum = np.sum(weights, axis=1, keepdims=True)
    np.divide(weights, weight_sum, out=weights, where=weight_sum > 0.0)
    weights[~np.isfinite(weights)] = 0.0

    row_trial_global = arrays["rows"]["row_trial"].astype(np.int32, copy=False)
    row_id_values = arrays["rows"]["row_ids"].astype(np.int64, copy=False)
    row_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(zip(row_trial_global, row_id_values))}
    future_index = np.asarray([row_lookup.get((int(tid), int(row) + 5), -1)
                               for tid, row in zip(row_trial_global, row_id_values)], dtype=np.int64)
    candidate_trial = node_trial[candidate_ids]
    candidate_phase = nodes["phase"].astype(np.uint8, copy=False)[candidate_ids]
    candidate_position = nodes["right_hand_p"].astype(np.float64, copy=False)[candidate_ids]
    summary_rule = _summarize_rule(
        "R2", mask, weights, candidate_count, candidate_ids, candidate_cost,
        candidate_z_bar, candidate_trial, candidate_phase, candidate_position,
        candidate_grip, arrays["query_trial"], arrays["rows"]["phase"].astype(np.uint8, copy=False),
        arrays["rows"]["hand_p"].astype(np.float64, copy=False),
        arrays["rows"]["hand_r6"].astype(np.float64, copy=False),
        arrays["rows"]["actions"].astype(np.float64, copy=False), future_index,
        arrays["train_mask"], full64, arrays["z_mean"], arrays["z_std"],
    )
    phase_order = ("pre-grasp", "grasping", "post-release")
    full64_summary = {
        split: {phase: int(summary_rule[split][phase]["R2_full_64_candidate_rows"])
                for phase in phase_order}
        for split in ("train", "held-out")
    }
    rule_name = "AND" if feature_mode == "dual" else "GSR"
    result = {
        "stage": "dual_nolw_diag", "label": label, "alpha": alpha, "status": "pass",
        "feature_mode": feature_mode, "row_count": int(len(row_trial_global)),
        "node_count": int(len(node_trial)),
        "train_row_count": int(np.count_nonzero(arrays["train_mask"])),
        "held_out_row_count": int(np.count_nonzero(~arrays["train_mask"])),
        "candidate_count_full64_by_split_phase": full64_summary,
        "energy": {"kappa": kappa, "kappa_z": float(arrays["labels"]["kappa_z"])},
        "workers": int(workers), "seconds": float(time.perf_counter() - started),
        "rules": {rule_name: {"train": summary_rule["train"], "held-out": summary_rule["held-out"]}},
    }
    temp = output.with_name(output.name + ".tmp")
    if temp.exists():
        shutil.rmtree(temp)
    temp.parent.mkdir(parents=True, exist_ok=True)
    temp.mkdir(parents=True, exist_ok=False)
    write_json_once(temp / "summary.json", result)
    output_hashes = {"summary.json": sha256_file(temp / "summary.json")}
    stage_result = {
        "stage": "dual_nolw_diag", "label": label, "alpha": alpha,
        "status": "pass", "row_count": result["row_count"],
        "node_count": result["node_count"], "workers": workers,
        "seconds": result["seconds"],
    }
    write_json_once(temp / "done.json", {
        "stage": "dual_nolw_diag", "label": label, "alpha": alpha,
        "input_sha256": input_sha, "config_sha256": config_sha,
        "inputs": input_hashes, "outputs": output_hashes, "result": stage_result,
    })
    if output.exists():
        raise PolicyLearningError(f"refusing to overwrite dual_nolw diagnostic: {output}")
    os.replace(temp, output)
    return stage_result


def run_dual_nolw_pca_diag() -> dict:
    arrays = _shared_inputs()
    graph = PCA_ROOT / "graph"
    paths = [graph / name for name in ("done.json", "summary.json", "features.npy", "D_raw.npy", "D.npy", "node_cost.npy", "tau_kappa.json")]
    output = PCA_ROOT / "diag"
    output.parent.mkdir(parents=True, exist_ok=True)
    return _write_candidate_diag(output, "PCA' α=1", 1.0, arrays, "pca", {"primary": graph}, paths)


def run_dual_nolw_align_diag() -> dict:
    arrays = _shared_inputs(require_align=True)
    graph = ALIGN_ROOT / "graph"
    paths = [graph / name for name in ("done.json", "summary.json", "features.npy", "D_raw.npy", "D.npy", "node_cost.npy", "tau_kappa.json")]
    output = ALIGN_ROOT / "diag"
    return _write_candidate_diag(output, "align' α=1", 1.0, arrays, "align", {"primary": graph}, paths)


def run_dual_nolw_diag(alpha: float) -> dict:
    if alpha not in ALPHAS:
        raise PolicyLearningError(f"unsupported dual_nolw alpha: {alpha}")
    arrays = _shared_inputs(require_align=True)
    graph = DUAL_NOLW_ROOT / alpha_name(alpha) / "graph"
    pca_graph, align_graph = PCA_ROOT / "graph", ALIGN_ROOT / "graph"
    paths = [
        graph / name for name in ("done.json", "summary.json", "node_cost.npy", "edges_csr.npz")
    ] + [
        pca_graph / name for name in ("done.json", "features.npy", "D_raw.npy", "D.npy")
    ] + [
        align_graph / name for name in ("done.json", "features.npy", "D_raw.npy", "D.npy", "tau_kappa.json")
    ]
    output = DUAL_NOLW_ROOT / alpha_name(alpha) / "diag"
    return _write_candidate_diag(
        output, f"dual' α={alpha:g}", alpha, arrays, "dual",
        {"primary": graph, "pca": pca_graph, "align": align_graph}, paths,
    )
