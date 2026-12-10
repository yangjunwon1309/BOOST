from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from boost.perception.image_graph_theia_t.common import CAMERAS
from boost.perception.policy_learning.common import (
    EXPECTED_TRIAL_COUNT, GRAPH_ROOT, OUTPUT_ROOT, PolicyLearningError, read_json, sha256_file,
    sha256_json, write_json_once,
)
from boost.perception.policy_learning.dataset import ROWS_PATH


TCN_DIR = OUTPUT_ROOT / "tcn"
FEATURES_PATH = TCN_DIR / "features_rows.npy"
NORM_PATH = TCN_DIR / "normalization.npz"
LOG_PATH = TCN_DIR / "train_log.csv"
SUMMARY_PATH = TCN_DIR / "head_summary.json"
CHECKPOINT_DIR = TCN_DIR / "checkpoints"
DONE_PATH = TCN_DIR / "head.done.json"
STEPS = 20_000
BATCH = 128
CHECKPOINT_STEPS = (5_000, 10_000, 15_000, 20_000)
LOG_INTERVAL = 1_000
LEARNING_RATE = 3e-4
TEMPERATURE = 0.1
SEED = 0


class ProjectionHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(2304, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


def _sha_inputs() -> tuple[dict, str]:
    paths = [
        OUTPUT_ROOT / "split.json", ROWS_PATH,
        GRAPH_ROOT / "graph/time_align.json",
    ]
    names = np.load(ROWS_PATH, allow_pickle=False)["trial_names"].astype(str).tolist()
    paths.extend(GRAPH_ROOT / "emb" / f"{name}.npz" for name in names)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"TCN inputs are missing: {missing[:5]}")
    hashes = {str(path): sha256_file(path) for path in paths}
    return hashes, sha256_json(hashes)


def _load_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, str]:
    input_hashes, input_sha = _sha_inputs()
    split = read_json(OUTPUT_ROOT / "split.json")
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        row_trial = saved["row_trial"].astype(np.int32, copy=True)
        row_ids = saved["row_ids"].astype(np.int64, copy=True)
        row_times = saved["row_times_ns"].astype(np.int64, copy=True)
        trial_names = saved["trial_names"].astype(str)
        train_mask = saved["train_mask"].astype(bool, copy=True)
    if not np.array_equal(train_mask, np.isin(trial_names[row_trial], split["train_trials"])):
        raise PolicyLearningError("rows.npz train mask differs from split.json")
    if (len(split.get("train_trials", ())) + len(split.get("held_out_trials", ()))
            != EXPECTED_TRIAL_COUNT):
        raise PolicyLearningError("split.json trial counts do not match EXPECTED_TRIAL_COUNT")
    if row_trial.shape != row_ids.shape or row_ids.shape != row_times.shape:
        raise PolicyLearningError("row metadata shapes disagree")

    time_align = read_json(GRAPH_ROOT / "graph/time_align.json")
    features = np.empty((len(row_ids), 2304), dtype=np.float32)
    row_cursor = {int(tid): np.flatnonzero(row_trial == tid) for tid in range(len(trial_names))}
    expected_camera_counts = {camera: 0 for camera in CAMERAS}
    for tid, trial in enumerate(trial_names.tolist()):
        ids = row_cursor[tid]
        if not len(ids):
            continue
        trial_times = row_times[ids]
        emb_path = GRAPH_ROOT / "emb" / f"{trial}.npz"
        with np.load(emb_path, allow_pickle=False) as emb:
            for camera_index, camera in enumerate(CAMERAS):
                sequence = emb[f"{camera}_frame_sequence"].astype(np.int64, copy=False)
                capture = emb[f"{camera}_capture_monotonic_time_ns"].astype(np.int64, copy=False)
                pooled = emb[f"{camera}_pooled"]
                offset = int(time_align["per_trial"][trial][camera]["offset_ns"])
                host = capture + offset
                order = np.lexsort((sequence, host))
                sorted_host = host[order]
                selected = np.searchsorted(sorted_host, trial_times, side="right") - 1
                timed = selected >= 0
                safe = np.maximum(selected, 0)
                age = trial_times - sorted_host[safe]
                timed &= (age >= 0) & (age <= 100_000_000)
                sorted_frame = order[safe]
                valid = timed & np.all(np.isfinite(pooled[sorted_frame]), axis=1)
                if not np.all(valid):
                    missing_rows = ids[np.flatnonzero(~valid)[:5]].tolist()
                    raise PolicyLearningError(
                        f"cached row link failed for {trial}/{camera}: rows {missing_rows}"
                    )
                features[ids, camera_index * 768:(camera_index + 1) * 768] = pooled[
                    sorted_frame
                ].astype(np.float32, copy=False)
                expected_camera_counts[camera] += len(ids)
    if features.shape != (35_082, 2304) or not np.all(np.isfinite(features)):
        raise PolicyLearningError(f"TCN raw feature array shape or values invalid: {features.shape}")

    means = np.empty((3, 768), dtype=np.float32)
    scales = np.empty((3, 768), dtype=np.float32)
    for camera_index, camera in enumerate(CAMERAS):
        block = features[train_mask, camera_index * 768:(camera_index + 1) * 768]
        mu = np.mean(block, axis=0, dtype=np.float64)
        sigma = np.std(block, axis=0, dtype=np.float64)
        sigma[sigma < 1e-6] = 1.0
        means[camera_index] = mu.astype(np.float32)
        scales[camera_index] = sigma.astype(np.float32)
        lo = camera_index * 768
        features[:, lo:lo + 768] = (features[:, lo:lo + 768] - means[camera_index]) / scales[camera_index]
    if expected_camera_counts != {camera: int(len(row_ids)) for camera in CAMERAS}:
        raise PolicyLearningError("not every cached policy row was linked to all three pooled cameras")
    return features, row_trial, row_ids, train_mask, {
        "trial_names": trial_names, "split": split, "mean": means, "std": scales,
        "input_hashes": input_hashes, "input_sha": input_sha,
    }, input_sha


def _sample_ordered_rows(rng: np.random.Generator, trial_rows: list[np.ndarray],
                         trial_for_row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    selected_trials = rng.integers(0, len(trial_rows), size=BATCH, dtype=np.int64)
    i_rows = np.empty(BATCH, dtype=np.int64)
    j_rows = np.empty(BATCH, dtype=np.int64)
    k_rows = np.empty(BATCH, dtype=np.int64)
    sample_trial = np.empty(BATCH, dtype=np.int32)
    for b, tid_value in enumerate(selected_trials):
        tid = int(tid_value)
        rows = trial_rows[tid]
        count = len(rows)
        if count < 3:
            raise PolicyLearningError(f"train trial id {tid} has fewer than three valid rows")
        i = int(rng.integers(0, count - 2))
        j = int(rng.integers(i + 1, count - 1))
        k = int(rng.integers(j + 1, count))
        i_rows[b], j_rows[b], k_rows[b] = rows[i], rows[j], rows[k]
        sample_trial[b] = int(trial_for_row[rows[i]])
    return i_rows, j_rows, k_rows, sample_trial


def _negative_indices(rng: np.random.Generator, sample_trial: np.ndarray) -> np.ndarray:
    negatives = np.empty((BATCH, 3), dtype=np.int64)
    batch_ids = np.arange(BATCH, dtype=np.int64)
    for row in range(BATCH):
        eligible = batch_ids[sample_trial != sample_trial[row]]
        if len(eligible) < 3:
            raise PolicyLearningError("batch has fewer than three other-trial in-batch negatives")
        negatives[row] = rng.choice(eligible, size=3, replace=False)
    return negatives


def _checkpoint_path(step: int) -> Path:
    return CHECKPOINT_DIR / f"step_{step:05d}.pt"


def _write_checkpoint(path: Path, payload: dict) -> None:
    if path.exists():
        raise PolicyLearningError(f"refusing to overwrite checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(payload, stream)


def _save_training_log(records: list[dict]) -> None:
    temp = LOG_PATH.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "step", "loss", "positive_ij_beats_ik_fraction", "positive_beats_max_negative_fraction",
        ))
        writer.writeheader()
        writer.writerows(records)
    os.replace(temp, LOG_PATH)


def _effective_rank(values: np.ndarray) -> float:
    centered = values.astype(np.float64) - np.mean(values, axis=0, dtype=np.float64)
    gram = centered.T @ centered
    eigenvalues = np.linalg.eigvalsh(gram)
    singular = np.sqrt(np.maximum(eigenvalues, 0.0))[::-1]
    total = float(np.sum(singular))
    if total <= 0.0:
        return 0.0
    probability = singular[singular > 0.0] / total
    entropy = -float(np.sum(probability * np.log(probability)))
    return float(np.exp(entropy))


def run_tcn_head() -> dict:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise PolicyLearningError("TCN head training requires the available single CUDA device")
    TCN_DIR.mkdir(parents=True, exist_ok=True)
    features, row_trial, row_ids, train_mask, metadata, input_sha = _load_inputs()
    config = {
        "input_dim": 2304, "output_dim": 128, "hidden_dims": [512, 256],
        "activation": "ReLU", "output_normalization": False,
        "camera_order": list(CAMERAS), "camera_feature_dim": 768,
        "standardization": "per-camera train-row mean and std; std below 1e-6 set to 1",
        "batch": BATCH, "trial_sampling": f"uniform among {len(split['train_trials'])} train trials",
        "ordered_row_sampling": "i~U[0,T-3], j~U[i+1,T-2], k~U[j+1,T-1]",
        "negative_sampling": "three distinct in-batch i embeddings from other trials, sampled without replacement",
        "similarity": "negative squared L2", "temperature": TEMPERATURE,
        "optimizer": "Adam beta=(0.9,0.999), eps=1e-8, no weight decay",
        "learning_rate": LEARNING_RATE, "steps": STEPS, "seed": SEED,
        "checkpoint_steps": list(CHECKPOINT_STEPS), "log_interval": LOG_INTERVAL,
    }
    config_sha = sha256_json(config)
    if DONE_PATH.is_file():
        done = read_json(DONE_PATH)
        if done.get("input_sha256") != input_sha or done.get("config_sha256") != config_sha:
            raise PolicyLearningError("completed TCN head hashes differ; refusing rerun")
        for rel, digest in done["outputs"].items():
            path = TCN_DIR / rel
            if not path.is_file() or sha256_file(path) != digest:
                raise PolicyLearningError(f"completed TCN head output hash mismatch: {rel}")
        return {"stage": "tcn_head", "skipped": True, **done["result"]}

    # An unfinished TCN head can resume from its latest 5k checkpoint.
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_steps = [step for step in CHECKPOINT_STEPS if _checkpoint_path(step).is_file()]
    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = ProjectionHead().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999),
                                 eps=1e-8, weight_decay=0.0)
    rng = np.random.default_rng(SEED)
    start_step = 0
    records: list[dict] = []
    if checkpoint_steps:
        resume_step = max(checkpoint_steps)
        checkpoint = torch.load(_checkpoint_path(resume_step), map_location=device, weights_only=False)
        if checkpoint.get("input_sha256") != input_sha or checkpoint.get("config_sha256") != config_sha:
            raise PolicyLearningError("TCN resume checkpoint hashes differ from current inputs/config")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        rng.bit_generator.state = checkpoint["numpy_rng_state"]
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        if LOG_PATH.is_file():
            with LOG_PATH.open(newline="", encoding="utf-8") as stream:
                records = [row for row in csv.DictReader(stream) if int(row["step"]) <= start_step]
        _save_training_log(records)
    else:
        for path in CHECKPOINT_DIR.glob("step_*.pt"):
            path.unlink()
        _save_training_log([])

    train_trial_names = list(metadata["split"]["train_trials"])
    trial_names = metadata["trial_names"].tolist()
    train_id_by_name = {name: index for index, name in enumerate(train_trial_names)}
    row_train_trial = np.full(len(row_trial), -1, dtype=np.int32)
    for tid, name in enumerate(trial_names):
        if name in train_id_by_name:
            row_train_trial[row_trial == tid] = train_id_by_name[name]
    trial_rows = [np.flatnonzero((row_train_trial == tid) & train_mask) for tid in range(len(train_trial_names))]
    if any(len(rows) < 3 for rows in trial_rows):
        raise PolicyLearningError("at least one train trial has fewer than three valid rows")
    features_tensor = torch.from_numpy(features).to(device=device, dtype=torch.float32)
    model.train()
    loss_sum = ij_sum = ineg_sum = 0.0
    interval_count = 0
    for step in range(start_step + 1, STEPS + 1):
        i_rows, j_rows, k_rows, sample_trial = _sample_ordered_rows(rng, trial_rows, row_train_trial)
        neg_ids = _negative_indices(rng, sample_trial)
        selected = np.concatenate((i_rows, j_rows, k_rows))
        z = model(features_tensor[torch.as_tensor(selected, device=device)])
        z_i, z_j, z_k = z.split(BATCH, dim=0)
        neg_t = torch.as_tensor(neg_ids, device=device, dtype=torch.long)
        z_neg = z_i[neg_t]
        sim_ij = -torch.sum((z_i - z_j) ** 2, dim=1)
        sim_ik = -torch.sum((z_i - z_k) ** 2, dim=1)
        sim_neg = -torch.sum((z_i[:, None, :] - z_neg) ** 2, dim=2)
        logits = torch.cat((sim_ij[:, None], sim_ik[:, None], sim_neg), dim=1) / TEMPERATURE
        loss = F.cross_entropy(logits, torch.zeros(BATCH, device=device, dtype=torch.long))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.detach().item())
        ij_sum += float(torch.mean((sim_ij > sim_ik).float()).detach().item())
        ineg_sum += float(torch.mean((sim_ij > torch.max(sim_neg, dim=1).values).float()).detach().item())
        interval_count += 1
        if step % LOG_INTERVAL == 0:
            records.append({
                "step": step,
                "loss": loss_sum / interval_count,
                "positive_ij_beats_ik_fraction": ij_sum / interval_count,
                "positive_beats_max_negative_fraction": ineg_sum / interval_count,
            })
            _save_training_log(records)
            loss_sum = ij_sum = ineg_sum = 0.0
            interval_count = 0
        if step in CHECKPOINT_STEPS:
            _write_checkpoint(_checkpoint_path(step), {
                "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "numpy_rng_state": rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all(),
                "input_sha256": input_sha, "config_sha256": config_sha,
            })

    model.eval()
    tmp_features = TCN_DIR / "features_rows.tmp.npy"
    if tmp_features.exists():
        tmp_features.unlink()
    output = np.lib.format.open_memmap(tmp_features, mode="w+", dtype=np.float32,
                                       shape=(len(features), 128))
    with torch.no_grad():
        for lo in range(0, len(features), 2048):
            hi = min(len(features), lo + 2048)
            output[lo:hi] = model(features_tensor[lo:hi]).cpu().numpy().astype(np.float32)
    output.flush()
    del output
    os.replace(tmp_features, FEATURES_PATH)
    z_rows = np.load(FEATURES_PATH, mmap_mode="r", allow_pickle=False)
    train_z = np.asarray(z_rows[train_mask], dtype=np.float32)
    std = np.std(train_z, axis=0, dtype=np.float64)
    low_variance_dims = int(np.count_nonzero(std < 1e-4))
    effective_rank = _effective_rank(train_z)
    if low_variance_dims >= 64 or effective_rank < 8.0:
        raise PolicyLearningError(
            f"TCN feature collapse hard check failed: low_std_dims={low_variance_dims}, "
            f"effective_rank={effective_rank}"
        )
    summary = {
        "stage": "tcn_head", "row_count": int(len(z_rows)), "train_row_count": int(train_mask.sum()),
        "feature_shape": list(z_rows.shape), "input_sha256": input_sha, "config": config,
        "loss_alignment_log": records,
        "collapse": {
            "low_std_dimension_count_below_1e-4": low_variance_dims,
            "effective_rank_exp_entropy_normalized_singular_values": effective_rank,
            "train_feature_std_p10_p50_p90": [float(v) for v in np.percentile(std, [10, 50, 90])],
            "hard_check": "pass",
        },
        "device": torch.cuda.get_device_name(0),
        "gpu_memory_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "gpu_memory_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        "wall_time_s": float(time.perf_counter() - started),
    }
    with NORM_PATH.open("xb") as stream:
        np.savez_compressed(stream, mean=metadata["mean"], std=metadata["std"], cameras=np.asarray(CAMERAS))
    with SUMMARY_PATH.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    outputs = [FEATURES_PATH, NORM_PATH, LOG_PATH, SUMMARY_PATH,
               *[_checkpoint_path(step) for step in CHECKPOINT_STEPS]]
    output_hashes = {str(path.relative_to(TCN_DIR)): sha256_file(path) for path in outputs}
    write_json_once(DONE_PATH, {
        "stage": "tcn_head", "input_sha256": input_sha, "config_sha256": config_sha,
        "inputs": metadata["input_hashes"], "outputs": output_hashes, "result": summary,
    })
    return summary
