from __future__ import annotations

import csv
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from boost.perception.image_graph_theia_t.common import DATA_ROOT as TRIAL_ROOT
from boost.perception.image_graph_theia_t.embedding import pool_spatial_tokens

from .common import GRAPH_ROOT, PolicyLearningError, sha256_file, sha256_json
from .v2_common import SIM_ROOT, V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import ROWS_PATH


SIM_INPUTS = ("pairs.json", "theia_tokens.npz", "metrics.json", "adapter_candidates_fit_all.npz")
CAMERAS = ("head", "right_wrist")
TOKEN_CAMERA_INDICES = {"head": 0, "right_wrist": 2}
PAIR_PHASE_TO_POLICY = {"early_open": 0, "late_open": 0, "gripped": 1}
EXPECTED_PHASE_COUNTS = {"early_open": 32, "late_open": 26, "gripped": 32}
MEAN_SHIFT_TOLERANCE = 1e-4

SIM_DATA_DIR = V2_ROOT / "sim_data"
POOLED_PATH = SIM_DATA_DIR / "pooled.npz"
PAIR_MAP_PATH = SIM_DATA_DIR / "pair_map.npz"
SIM_DATA_SUMMARY = SIM_DATA_DIR / "summary.json"


def _required_inputs() -> dict[str, Path]:
    paths = {name: SIM_ROOT / name for name in SIM_INPUTS}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"v2 sim §1 input check failed; missing files: {missing}")
    return paths


def pool_token_grid(tokens: np.ndarray) -> np.ndarray:
    """Pool 14×14 Theia tokens into the I1 row-major 2×2×192 layout."""
    values = np.asarray(tokens, dtype=np.float32)
    if values.ndim == 4 and values.shape[1:3] == (14, 14):
        values = values.reshape(len(values), 196, values.shape[-1])
    if values.ndim != 3 or values.shape[1:] != (196, 192):
        raise PolicyLearningError(f"Theia token array must be (N,196,192) or (N,14,14,192), got {values.shape}")
    pooled = pool_spatial_tokens(values, grid_size=2).astype(np.float32)
    if pooled.shape != (len(values), 768) or not np.all(np.isfinite(pooled)):
        raise PolicyLearningError("pooled Theia features are non-finite or have an invalid shape")
    return pooled


def fit_pooled_calibration(real_pooled: np.ndarray, sim_pooled: np.ndarray) -> dict[str, np.ndarray]:
    """Fit the specified per-camera pooled mean and population standard deviations."""
    real = np.asarray(real_pooled, dtype=np.float32)
    sim = np.asarray(sim_pooled, dtype=np.float32)
    if real.ndim != 2 or real.shape[1] != 768 or sim.shape != real.shape or not len(real):
        raise PolicyLearningError(f"paired pooled arrays must have matching (N,768) shapes, got {real.shape}, {sim.shape}")
    if not (np.all(np.isfinite(real)) and np.all(np.isfinite(sim))):
        raise PolicyLearningError("paired pooled arrays contain non-finite values")
    mu_real = np.mean(real, axis=0, dtype=np.float64).astype(np.float32)
    mu_sim = np.mean(sim, axis=0, dtype=np.float64).astype(np.float32)
    sigma_real = np.std(real, axis=0, dtype=np.float64).astype(np.float32)
    sigma_sim = np.std(sim, axis=0, dtype=np.float64).astype(np.float32)
    e = np.asarray([max(1e-5, 0.1 * float(np.median(np.r_[sigma_real, sigma_sim])))], dtype=np.float32)
    return {"mu_real": mu_real, "mu_sim": mu_sim, "sigma_real": sigma_real,
            "sigma_sim": sigma_sim, "e": e, "mean_shift": (mu_real - mu_sim).astype(np.float32)}


def check_mean_shift_match(fitted: dict[str, np.ndarray], desktop_mean_shift: np.ndarray) -> float:
    expected = np.asarray(desktop_mean_shift, dtype=np.float32)
    actual = np.asarray(fitted["mean_shift"], dtype=np.float32)
    if expected.shape != actual.shape:
        raise PolicyLearningError(f"desktop mean_shift shape {expected.shape} differs from fitted shape {actual.shape}")
    maximum = float(np.max(np.abs(actual - expected)))
    if maximum > MEAN_SHIFT_TOLERANCE:
        raise PolicyLearningError(
            f"desktop mean_shift vector max difference {maximum} exceeds {MEAN_SHIFT_TOLERANCE}"
        )
    return maximum


def _read_json(path: Path):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyLearningError(f"cannot read sim JSON {path}: {exc}") from exc


def _pair_input_paths(pairs: list[dict]) -> list[Path]:
    trials = sorted({str(item.get("trial", "")) for item in pairs})
    paths = [_required_inputs()[name] for name in SIM_INPUTS]
    paths.extend((GRAPH_ROOT / "I1.done.json", ROWS_PATH))
    paths.extend(TRIAL_ROOT / trial / "data.csv" for trial in trials)
    return paths


def _trial_number(name: str) -> int:
    match = re.search(r"_(\d+)$", name)
    if match is None:
        raise PolicyLearningError(f"sim pair trial name has no numeric suffix: {name}")
    return int(match.group(1))


def _map_pairs_to_rows(pairs: list[dict]) -> dict[str, np.ndarray]:
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        trial_names = saved["trial_names"].astype(str)
        row_trial = saved["row_trial"].astype(np.int32, copy=False)
        row_ids = saved["row_ids"].astype(np.int64, copy=False)
        policy_phase = saved["phase"].astype(np.uint8, copy=False)
    row_lookup = {(trial_names[int(tid)], int(row)): index
                  for index, (tid, row) in enumerate(zip(row_trial, row_ids))}
    trial_csv: dict[str, list[dict[str, str]]] = {}
    row_global = np.empty(len(pairs), dtype=np.int64)
    source_row = np.empty(len(pairs), dtype=np.int64)
    policy_phase_by_pair = np.empty(len(pairs), dtype=np.uint8)
    for pair_index, item in enumerate(pairs):
        trial = str(item["trial"])
        if trial not in trial_csv:
            path = TRIAL_ROOT / trial / "data.csv"
            try:
                with path.open(newline="", encoding="utf-8") as stream:
                    trial_csv[trial] = list(csv.DictReader(stream))
            except OSError as exc:
                raise PolicyLearningError(f"cannot read pair trial data.csv {path}: {exc}") from exc
        elapsed = float(item["elapsed_s"])
        try:
            times = np.asarray([float(row["elapsed_s"]) for row in trial_csv[trial]], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise PolicyLearningError(f"invalid elapsed_s column in {trial}/data.csv") from exc
        exact = np.flatnonzero(times == elapsed)
        if len(exact) != 1:
            nearest = int(np.argmin(np.abs(times - elapsed))) if len(times) else -1
            if nearest < 0 or abs(float(times[nearest]) - elapsed) > 1e-9:
                raise PolicyLearningError(f"pair time does not map uniquely to {trial}/data.csv: {elapsed}")
            exact = np.asarray([nearest], dtype=np.int64)
        source_index = int(exact[0])
        mapped = row_lookup.get((trial, source_index))
        if mapped is None:
            raise PolicyLearningError(f"pair row is absent from cached v2 rows: {trial}/{source_index}")
        phase_name = str(item["phase"])
        if phase_name not in PAIR_PHASE_TO_POLICY:
            raise PolicyLearningError(f"unsupported pair phase: {phase_name}")
        expected_phase = PAIR_PHASE_TO_POLICY[phase_name]
        if int(policy_phase[mapped]) != expected_phase:
            raise PolicyLearningError(
                f"pair/P4 phase mismatch at {trial}/{source_index}: {phase_name} vs {int(policy_phase[mapped])}"
            )
        row_global[pair_index] = mapped
        source_row[pair_index] = source_index
        policy_phase_by_pair[pair_index] = policy_phase[mapped]
    return {
        "row_global": row_global, "source_row": source_row,
        "policy_phase": policy_phase_by_pair,
        "trial_names": np.asarray([str(item["trial"]) for item in pairs]),
        "pair_ids": np.asarray([int(item["id"]) for item in pairs], dtype=np.int32),
        "pair_phases": np.asarray([str(item["phase"]) for item in pairs]),
        "trial_numbers": np.asarray([_trial_number(str(item["trial"])) for item in pairs], dtype=np.int32),
        "elapsed_s": np.asarray([float(item["elapsed_s"]) for item in pairs], dtype=np.float64),
    }


def run_sim_data_validation() -> dict:
    started = time.perf_counter()
    paths = _required_inputs()
    pairs = _read_json(paths["pairs.json"])
    metrics = _read_json(paths["metrics.json"])
    if not isinstance(pairs, list) or len(pairs) != 90:
        raise PolicyLearningError(f"pairs.json must contain 90 pair records, got {type(pairs).__name__}/{len(pairs) if isinstance(pairs, list) else 'n/a'}")
    required_pair_keys = {"trial", "phase", "elapsed_s", "files", "sequences", "id"}
    if any(not isinstance(item, dict) or not required_pair_keys.issubset(item) for item in pairs):
        raise PolicyLearningError("pairs.json records do not match the expected paired-frame schema")
    phase_counts = dict(Counter(str(item["phase"]) for item in pairs))
    trials = sorted({str(item["trial"]) for item in pairs})
    if phase_counts != EXPECTED_PHASE_COUNTS or len(trials) != 16:
        raise PolicyLearningError(f"pair counts differ: phases={phase_counts}, trials={len(trials)}")
    if [int(item["id"]) for item in pairs] != list(range(90)):
        raise PolicyLearningError("pair records must be ordered by id and cover 0..89")
    if int(metrics.get("pair_count", -1)) != 90 or int(metrics.get("trial_count", -1)) != 16:
        raise PolicyLearningError("metrics.json pair/trial counts differ from the required 90/16")
    if {str(key): int(value) for key, value in metrics.get("phase_counts", {}).items()} != EXPECTED_PHASE_COUNTS:
        raise PolicyLearningError("metrics.json phase counts differ from the required 32/26/32")
    fold_values = metrics.get("folds")
    if (not isinstance(fold_values, list) or len(fold_values) != 4
            or any(not isinstance(fold, list) or len(fold) != 4 for fold in fold_values)):
        raise PolicyLearningError("metrics.json must contain four 4-trajectory folds")
    fold_trials = sorted(int(value) for fold in fold_values for value in fold)
    pair_trial_numbers = sorted(_trial_number(trial) for trial in trials)
    if fold_trials != pair_trial_numbers or len(set(fold_trials)) != 16:
        raise PolicyLearningError("metrics.json folds do not partition the 16 paired trajectories")

    with np.load(paths["theia_tokens.npz"], allow_pickle=False) as archive:
        if "raw_paired" not in archive.files:
            raise PolicyLearningError("theia_tokens.npz is missing raw_paired tokens")
        raw = archive["raw_paired"]
        if raw.shape != (90, 2, 3, 196, 192) or raw.dtype != np.float16:
            raise PolicyLearningError(f"raw_paired must be float16 (90,2,3,196,192), got {raw.dtype} {raw.shape}")
        if not np.all(np.isfinite(raw)):
            raise PolicyLearningError("raw_paired tokens contain non-finite values")
        # Desktop analysis pools the float32 tokens and stores pooled values as float16.
        # Keep the pooled payload in float32 after that same storage-rounding step.
        pooled = np.empty((90, 2, len(CAMERAS), 768), dtype=np.float32)
        for camera_index, camera in enumerate(CAMERAS):
            token_index = TOKEN_CAMERA_INDICES[camera]
            selected = raw[:, :, token_index].astype(np.float32).reshape(-1, 196, 192)
            pooled[:, :, camera_index] = pool_token_grid(selected).reshape(90, 2, 768).astype(np.float16).astype(np.float32)

    for item in pairs:
        files = item.get("files")
        if not isinstance(files, list) or len(files) != 3:
            raise PolicyLearningError(f"pair {item.get('id')} must list head/left_wrist/right_wrist files")
        file_cameras = [str(value).split("/", 2)[1] if len(str(value).split("/", 2)) >= 2 else ""
                        for value in files]
        if file_cameras != ["head", "left_wrist", "right_wrist"]:
            raise PolicyLearningError(f"pair {item.get('id')} camera token order differs: {file_cameras}")

    i1_done = _read_json(GRAPH_ROOT / "I1.done.json")
    i1_revision = i1_done.get("result", {}).get("model_revision")
    if not i1_revision or str(metrics.get("theia_revision")) != str(i1_revision):
        raise PolicyLearningError(
            f"paired token Theia revision {metrics.get('theia_revision')} differs from I1 {i1_revision}"
        )
    with np.load(paths["adapter_candidates_fit_all.npz"], allow_pickle=False) as adapter:
        desktop_mean_shift = {
            camera: (adapter[f"{camera}__mean_shift__mu_real"] - adapter[f"{camera}__mean_shift__mu_sim"]).astype(np.float32)
            for camera in CAMERAS
        }
    match_diffs = {}
    for camera_index, camera in enumerate(CAMERAS):
        fitted = fit_pooled_calibration(pooled[:, 0, camera_index], pooled[:, 1, camera_index])
        match_diffs[camera] = check_mean_shift_match(fitted, desktop_mean_shift[camera])

    pair_map = _map_pairs_to_rows(pairs)
    input_paths = _pair_input_paths(pairs)
    input_hashes, input_sha = stage_hash(input_paths)
    config = {
        "pair_count": 90, "trajectory_count": 16, "phase_counts": EXPECTED_PHASE_COUNTS,
        "pooling": "2x2 quadrant means; desktop float16 pooled storage rounding, stored as float32",
        "camera_order": list(CAMERAS), "token_camera_indices": TOKEN_CAMERA_INDICES,
        "theia_revision": str(i1_revision), "pair_phase_to_policy": PAIR_PHASE_TO_POLICY,
        "desktop_mean_shift_tolerance": MEAN_SHIFT_TOLERANCE,
    }
    config_sha = sha256_json(config)
    outputs = [POOLED_PATH, PAIR_MAP_PATH, SIM_DATA_SUMMARY]
    done = validate_stage("sim_data", input_sha, config_sha, outputs)
    if done is not None:
        return {"stage": "sim_data", "skipped": True, **done["result"]}

    SIM_DATA_DIR.mkdir(parents=True, exist_ok=False)
    with POOLED_PATH.open("xb") as stream:
        np.savez_compressed(stream, pooled_real=pooled[:, 0], pooled_sim=pooled[:, 1])
    with PAIR_MAP_PATH.open("xb") as stream:
        np.savez_compressed(stream, **pair_map)
    with np.load(ROWS_PATH, allow_pickle=False) as row_source:
        pair_train_count = int(row_source["train_mask"][pair_map["row_global"]].sum())
    result = {
        "stage": "sim_data", "pair_count": 90, "trajectory_count": 16,
        "phase_counts": phase_counts, "camera_order": list(CAMERAS),
        "theia_revision": str(i1_revision), "input_hashes": input_hashes,
        "desktop_mean_shift_max_abs_difference": match_diffs,
        "desktop_mean_shift_tolerance": MEAN_SHIFT_TOLERANCE,
        "all_pair_rows_mapped": True,
        "pair_row_train_count": pair_train_count,
        "pool_shape": list(pooled.shape), "seconds": time.perf_counter() - started,
    }
    with SIM_DATA_SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return finish_stage("sim_data", input_sha, config_sha, outputs, result)
