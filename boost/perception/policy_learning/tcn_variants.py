from __future__ import annotations

import csv
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from boost.perception.policy_learning.common import (
    OUTPUT_ROOT, PolicyLearningError, read_json, sha256_file, sha256_json,
    write_json_once,
)
from boost.perception.policy_learning.tcn_head import (
    BATCH, CHECKPOINT_STEPS, LEARNING_RATE, LOG_INTERVAL, SEED, STEPS,
    TEMPERATURE, ProjectionHead, _effective_rank, _load_inputs,
    _negative_indices, _sample_ordered_rows,
)


VARIANT_DIRS = {
    "tcn_same": OUTPUT_ROOT / "tcn_same",
    "tcn_align": OUTPUT_ROOT / "tcn_align",
}


def _write_checkpoint(path: Path, payload: dict) -> None:
    if path.exists():
        raise PolicyLearningError(f"refusing to overwrite checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(payload, stream)


def _save_log(path: Path, records: list[dict], columns: tuple[str, ...]) -> None:
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    os.replace(temp, path)


def _head_config(variant: str) -> dict:
    shared = {
        "input_dim": 2304, "output_dim": 128, "hidden_dims": [512, 256],
        "activation": "ReLU", "output_normalization": False,
        "camera_order": ["head", "left_wrist", "right_wrist"],
        "camera_feature_dim": 768, "batch": BATCH, "temperature": TEMPERATURE,
        "similarity": "negative squared L2", "optimizer": "Adam beta=(0.9,0.999), eps=1e-8, weight_decay=0",
        "learning_rate": LEARNING_RATE, "steps": STEPS, "seed": SEED,
        "checkpoint_steps": list(CHECKPOINT_STEPS), "log_interval": LOG_INTERVAL,
        "image_augmentation": False,
    }
    if variant == "tcn_same":
        return {
            **shared,
            "trial_sampling": "uniform among train trials",
            "ordered_row_sampling": "i~U[0,T-3], j~U[i+1,T-2], k~U[j+1,T-1]",
            "loss": "InfoNCE positive (i,j), one same-trial negative (i,k)",
        }
    if variant == "tcn_align":
        return {
            **shared,
            "progress_coordinate": "u=p+(row-s_p)/max(1,e_p-s_p), using full-row P4 phase intervals",
            "trial_sampling": "uniform among train trials with all three phases present",
            "anchor_sampling": "uniform valid policy row in trial A",
            "positive_sampling": "nearest u row in uniformly selected other train trial B",
            "negative_sampling": "two rows from A and two from B with abs(delta_u)>=0.25, without replacement",
            "loss": "InfoNCE positive j* and four negatives k1..k4",
        }
    raise PolicyLearningError(f"unknown TCN head variant: {variant}")


def _align_metadata(row_trial: np.ndarray, row_ids: np.ndarray, train_names: list[str],
                    all_names: list[str], row_phase: np.ndarray) -> dict:
    from boost.perception.policy_learning.dataset import ROWS_PATH

    global_tid = {name: idx for idx, name in enumerate(all_names)}
    linked_by_tid = {tid: np.flatnonzero(row_trial == tid) for tid in range(len(all_names))}
    u_rows = np.full(len(row_ids), np.nan, dtype=np.float64)
    trial_phase_info = {}
    missing_phase = {}
    input_hashes = {}
    for name in all_names:
        tid = global_tid[name]
        path = OUTPUT_ROOT.parent / "img_graph_theia_t" / "hand_pose" / f"{name}.npz"
        if not path.is_file():
            raise PolicyLearningError(f"P4 phase artifact is missing: {path}")
        input_hashes[str(path)] = sha256_file(path)
        with np.load(path, allow_pickle=False) as saved:
            full_phase = saved["phase"][:, 1].astype(np.uint8, copy=True)
        linked = linked_by_tid[tid]
        if len(linked) and (np.max(row_ids[linked]) >= len(full_phase)
                            or not np.array_equal(full_phase[row_ids[linked]], row_phase[linked])):
            raise PolicyLearningError(f"policy row phase differs from P4 artifact: {name}")
        counts = [int(np.count_nonzero(full_phase == phase)) for phase in range(3)]
        linked_counts = [int(np.count_nonzero(row_phase[linked] == phase)) for phase in range(3)]
        phase_u = []
        boundaries = {}
        for phase in range(3):
            full_rows = np.flatnonzero(full_phase == phase)
            if not len(full_rows):
                phase_u.append(None)
                continue
            start, end = int(full_rows[0]), int(full_rows[-1])
            boundaries[phase] = (start, end)
            full_u = phase + (full_rows.astype(np.float64) - start) / max(1, end - start)
            phase_u.append([float(np.percentile(full_u, q)) for q in (10, 50, 90)])
            local = linked[row_phase[linked] == phase]
            if len(local):
                u_rows[local] = phase + (row_ids[local] - start) / max(1, end - start)
        trial_phase_info[name] = {
            "full_phase_row_counts": counts,
            "linked_policy_row_counts": linked_counts,
            "u_p10_p50_p90_by_phase": phase_u,
        }
        if any(count == 0 for count in counts):
            missing_phase[name] = [phase for phase, count in enumerate(counts) if count == 0]
    if not np.all(np.isfinite(u_rows)):
        raise PolicyLearningError("P4 progress coordinate is missing on a policy row")
    eligible_names = [name for name in train_names if all(
        trial_phase_info[name]["full_phase_row_counts"][phase] > 0 for phase in range(3)
    )]
    excluded_names = [name for name in train_names if name not in set(eligible_names)]
    if len(eligible_names) < 2:
        raise PolicyLearningError("fewer than two train trials have all three P4 phases")
    return {
        "u_rows": u_rows, "trial_phase_info": trial_phase_info,
        "missing_phase_by_trial": missing_phase,
        "eligible_train_trials": eligible_names,
        "excluded_train_trials": excluded_names,
        "phase_input_hashes": input_hashes,
    }


def _sample_aligned_batch(rng: np.random.Generator, rows_by_tid: dict[int, np.ndarray],
                          u_rows: np.ndarray, eligible_tids: np.ndarray) -> tuple[
                              np.ndarray, np.ndarray, np.ndarray, int]:
    batch_i = np.empty(BATCH, dtype=np.int64)
    batch_j = np.empty(BATCH, dtype=np.int64)
    batch_negatives = np.empty((BATCH, 4), dtype=np.int64)
    total_resamples = 0
    for b in range(BATCH):
        for _ in range(10_000):
            a_position = int(rng.integers(0, len(eligible_tids)))
            tid_a = int(eligible_tids[a_position])
            rows_a = rows_by_tid[tid_a]
            anchor = int(rng.choice(rows_a))
            other_positions = np.delete(np.arange(len(eligible_tids)), a_position)
            tid_b = int(eligible_tids[int(rng.choice(other_positions))])
            rows_b = rows_by_tid[tid_b]
            u_anchor = float(u_rows[anchor])
            diffs_b = np.abs(u_rows[rows_b] - u_anchor)
            positive = int(rows_b[int(np.argmin(diffs_b))])
            negatives_a = rows_a[np.abs(u_rows[rows_a] - u_anchor) >= 0.25]
            negatives_b = rows_b[np.abs(u_rows[rows_b] - u_anchor) >= 0.25]
            if len(negatives_a) < 2 or len(negatives_b) < 2:
                total_resamples += 1
                continue
            batch_i[b] = anchor
            batch_j[b] = positive
            batch_negatives[b, :2] = rng.choice(negatives_a, size=2, replace=False)
            batch_negatives[b, 2:] = rng.choice(negatives_b, size=2, replace=False)
            break
        else:
            raise PolicyLearningError("aligned sample could not find two negatives in each trial")
    return batch_i, batch_j, batch_negatives, total_resamples


def run_variant_head(variant: str) -> dict:
    if variant not in VARIANT_DIRS:
        raise PolicyLearningError(f"unknown TCN variant: {variant}")
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise PolicyLearningError("TCN variant training requires the available single CUDA device")
    output_dir = VARIANT_DIRS[variant]
    output_dir.mkdir(parents=True, exist_ok=True)
    features, row_trial, row_ids, train_mask, metadata, base_input_sha = _load_inputs()
    train_names = list(metadata["split"]["train_trials"])
    all_names = metadata["trial_names"].tolist()
    phase_metadata = None
    input_sha = base_input_sha
    if variant == "tcn_align":
        from boost.perception.policy_learning.dataset import ROWS_PATH
        with np.load(ROWS_PATH, allow_pickle=False) as saved:
            row_phase = saved["phase"].astype(np.uint8, copy=True)
        phase_metadata = _align_metadata(row_trial, row_ids, train_names, all_names, row_phase)
        metadata["input_hashes"].update(phase_metadata["phase_input_hashes"])
        input_sha = sha256_json({"base_inputs": base_input_sha,
                                 "phase_inputs": phase_metadata["phase_input_hashes"]})
    config = _head_config(variant)
    config_sha = sha256_json(config)
    done_path = output_dir / "head.done.json"
    feature_path = output_dir / "features_rows.npy"
    norm_path = output_dir / "normalization.npz"
    log_path = output_dir / "train_log.csv"
    summary_path = output_dir / "head_summary.json"
    checkpoints = output_dir / "checkpoints"
    if done_path.is_file():
        done = read_json(done_path)
        if done.get("input_sha256") != input_sha or done.get("config_sha256") != config_sha:
            raise PolicyLearningError(f"completed {variant} hashes differ; refusing rerun")
        for rel, digest in done["outputs"].items():
            path = output_dir / rel
            if not path.is_file() or sha256_file(path) != digest:
                raise PolicyLearningError(f"completed {variant} output hash mismatch: {rel}")
        return {"stage": f"{variant}_head", "skipped": True, **done["result"]}

    checkpoint_dir = checkpoints
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    resume_steps = [step for step in CHECKPOINT_STEPS if (checkpoint_dir / f"step_{step:05d}.pt").is_file()]
    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = ProjectionHead().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999),
                                 eps=1e-8, weight_decay=0.0)
    rng = np.random.default_rng(SEED)
    start_step = 0
    records: list[dict] = []
    columns = (("step", "loss", "positive_ij_beats_ik_fraction") if variant == "tcn_same" else
               ("step", "loss", "positive_beats_max_negative_fraction"))
    if resume_steps:
        resume_step = max(resume_steps)
        checkpoint = torch.load(checkpoint_dir / f"step_{resume_step:05d}.pt",
                                map_location=device, weights_only=False)
        if checkpoint.get("input_sha256") != input_sha or checkpoint.get("config_sha256") != config_sha:
            raise PolicyLearningError(f"{variant} resume checkpoint hashes differ")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        rng.bit_generator.state = checkpoint["numpy_rng_state"]
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        if log_path.is_file():
            with log_path.open(newline="", encoding="utf-8") as stream:
                records = [row for row in csv.DictReader(stream) if int(row["step"]) <= start_step]
        _save_log(log_path, records, columns)
    else:
        _save_log(log_path, [], columns)

    train_id = {name: idx for idx, name in enumerate(train_names)}
    row_train_trial = np.full(len(row_trial), -1, dtype=np.int32)
    for tid, name in enumerate(all_names):
        if name in train_id:
            row_train_trial[row_trial == tid] = train_id[name]
    trial_rows = [np.flatnonzero((row_train_trial == tid) & train_mask)
                  for tid in range(len(train_names))]
    if any(len(value) < 3 for value in trial_rows):
        raise PolicyLearningError(f"{variant} has a train trial with fewer than three rows")
    eligible_tids = np.arange(len(train_names), dtype=np.int64)
    rows_by_tid = {tid: trial_rows[tid] for tid in range(len(trial_rows))}
    resample_count = 0
    if variant == "tcn_align":
        eligible_tids = np.asarray([
            train_id[name] for name in phase_metadata["eligible_train_trials"]
        ], dtype=np.int64)
        rows_by_tid = {
            tid: np.flatnonzero((row_train_trial == tid) & train_mask)
            for tid in eligible_tids
        }
        if any(not len(value) for value in rows_by_tid.values()):
            raise PolicyLearningError("eligible aligned train trial has no linked policy rows")
    features_tensor = torch.from_numpy(features).to(device=device, dtype=torch.float32)
    model.train()
    loss_sum = align_sum = 0.0
    interval_count = 0
    for step in range(start_step + 1, STEPS + 1):
        if variant == "tcn_same":
            i_rows, j_rows, k_rows, sample_trial = _sample_ordered_rows(
                rng, trial_rows, row_train_trial,
            )
            selected = np.concatenate((i_rows, j_rows, k_rows))
            z = model(features_tensor[torch.as_tensor(selected, device=device)])
            z_i, z_j, z_k = z.split(BATCH, dim=0)
            sim_ij = -torch.sum((z_i - z_j) ** 2, dim=1)
            sim_ik = -torch.sum((z_i - z_k) ** 2, dim=1)
            logits = torch.stack((sim_ij, sim_ik), dim=1) / TEMPERATURE
            loss = F.cross_entropy(logits, torch.zeros(BATCH, device=device, dtype=torch.long))
            alignment = float(torch.mean((sim_ij > sim_ik).float()).detach().item())
        else:
            i_rows, j_rows, negative_rows, resampled = _sample_aligned_batch(
                rng, rows_by_tid, phase_metadata["u_rows"], eligible_tids,
            )
            resample_count += resampled
            selected = np.concatenate((i_rows, j_rows, negative_rows.reshape(-1)))
            z = model(features_tensor[torch.as_tensor(selected, device=device)])
            z_i, z_j = z[:BATCH], z[BATCH:2 * BATCH]
            z_neg = z[2 * BATCH:].reshape(BATCH, 4, 128)
            sim_ij = -torch.sum((z_i - z_j) ** 2, dim=1)
            sim_neg = -torch.sum((z_i[:, None, :] - z_neg) ** 2, dim=2)
            logits = torch.cat((sim_ij[:, None], sim_neg), dim=1) / TEMPERATURE
            loss = F.cross_entropy(logits, torch.zeros(BATCH, device=device, dtype=torch.long))
            alignment = float(torch.mean((sim_ij > torch.max(sim_neg, dim=1).values).float()).detach().item())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.detach().item())
        align_sum += alignment
        interval_count += 1
        if step % LOG_INTERVAL == 0:
            records.append({
                "step": step, "loss": loss_sum / interval_count,
                columns[2]: align_sum / interval_count,
            })
            _save_log(log_path, records, columns)
            loss_sum = align_sum = 0.0
            interval_count = 0
        if step in CHECKPOINT_STEPS:
            _write_checkpoint(checkpoint_dir / f"step_{step:05d}.pt", {
                "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "numpy_rng_state": rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all(),
                "input_sha256": input_sha, "config_sha256": config_sha,
            })

    model.eval()
    temp_features = output_dir / "features_rows.tmp.npy"
    if temp_features.exists():
        temp_features.unlink()
    output = np.lib.format.open_memmap(temp_features, mode="w+", dtype=np.float32,
                                       shape=(len(features), 128))
    with torch.no_grad():
        for lo in range(0, len(features), 2048):
            hi = min(len(features), lo + 2048)
            output[lo:hi] = model(features_tensor[lo:hi]).cpu().numpy().astype(np.float32)
    output.flush()
    del output
    os.replace(temp_features, feature_path)
    z_rows = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    train_z = np.asarray(z_rows[train_mask], dtype=np.float32)
    std = np.std(train_z, axis=0, dtype=np.float64)
    low_std = int(np.count_nonzero(std < 1e-4))
    effective_rank = _effective_rank(train_z)
    if low_std >= 64 or effective_rank < 8.0:
        raise PolicyLearningError(
            f"{variant} feature collapse: low_std_dims={low_std}, effective_rank={effective_rank}"
        )
    summary = {
        "stage": f"{variant}_head", "row_count": int(len(z_rows)),
        "train_row_count": int(train_mask.sum()), "feature_shape": list(z_rows.shape),
        "input_sha256": input_sha, "config": config, "loss_alignment_log": records,
        "collapse": {
            "low_std_dimension_count_below_1e-4": low_std,
            "effective_rank_exp_entropy_normalized_singular_values": effective_rank,
            "train_feature_std_p10_p50_p90": [float(v) for v in np.percentile(std, [10, 50, 90])],
            "hard_check": "pass",
        },
        "device": torch.cuda.get_device_name(0),
        "gpu_memory_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "gpu_memory_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        "wall_time_s": float(time.perf_counter() - started),
    }
    if phase_metadata is not None:
        summary["phase_coordinate"] = {
            "formula": "u=p+(row-s_p)/max(1,e_p-s_p), p=0,1,2",
            "phase_rows_by_trial": phase_metadata["trial_phase_info"],
            "missing_phase_by_trial": phase_metadata["missing_phase_by_trial"],
            "eligible_train_trial_count": len(phase_metadata["eligible_train_trials"]),
            "excluded_train_trial_count": len(phase_metadata["excluded_train_trials"]),
            "excluded_train_trials": phase_metadata["excluded_train_trials"],
            "resampled_sample_count": int(resample_count),
        }
    with norm_path.open("xb") as stream:
        np.savez_compressed(stream, mean=metadata["mean"], std=metadata["std"],
                            cameras=np.asarray(["head", "left_wrist", "right_wrist"]))
    with summary_path.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    outputs = [feature_path, norm_path, log_path, summary_path,
               *[checkpoint_dir / f"step_{step:05d}.pt" for step in CHECKPOINT_STEPS]]
    output_hashes = {str(path.relative_to(output_dir)): sha256_file(path) for path in outputs}
    result = {
        "stage": f"{variant}_head", "row_count": summary["row_count"],
        "train_row_count": summary["train_row_count"], "worker_count": 1,
        "wall_time_s": summary["wall_time_s"], "collapse": summary["collapse"],
        "gpu_memory_peak_allocated_bytes": summary["gpu_memory_peak_allocated_bytes"],
        "gpu_memory_peak_reserved_bytes": summary["gpu_memory_peak_reserved_bytes"],
    }
    write_json_once(output_dir / "head.done.json", {
        "stage": f"{variant}_head", "input_sha256": input_sha,
        "config_sha256": config_sha, "inputs": metadata["input_hashes"],
        "outputs": output_hashes, "result": result,
    })
    return result


def _patch_graph_paths(variant: str) -> None:
    module = importlib.import_module("boost.perception.policy_learning.tcn_graph")
    root = VARIANT_DIRS[variant]
    module.TCN_DIR = root
    module.FEATURES_PATH = root / "features_rows.npy"
    module.GRAPH_DIR = root / "graph_train_z"
    module.TEMP_DIR = root / "graph_train_z.tmp"


def _patch_diag_paths(variant: str) -> None:
    module = importlib.import_module("boost.perception.policy_learning.tcn_candidate_diag")
    root = VARIANT_DIRS[variant]
    module.TCN_DIR = root
    module.DIAG_DIR = root / "diag_candidates_z"
    module.TEMP_DIR = root / "diag_candidates_z.tmp"
    module.GRAPH_DIR = root / "graph_train_z"


def run_variant_graph(variant: str) -> dict:
    if variant not in VARIANT_DIRS:
        raise PolicyLearningError(f"unknown TCN variant: {variant}")
    _patch_graph_paths(variant)
    from boost.perception.policy_learning.tcn_graph import run_tcn_graph
    result = run_tcn_graph()
    result["stage"] = f"{variant}_graph"
    return result


def run_variant_diag(variant: str) -> dict:
    if variant not in VARIANT_DIRS:
        raise PolicyLearningError(f"unknown TCN variant: {variant}")
    _patch_diag_paths(variant)
    from boost.perception.policy_learning.tcn_candidate_diag import run_tcn_candidate_diagnostic
    result = run_tcn_candidate_diagnostic()
    result["stage"] = f"{variant}_diag"
    result["worker_count"] = result.get("workers", 1)
    return result
