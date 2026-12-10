from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from boost.perception.dataset_config import BOOST_DATASET

from .common import PolicyLearningError, read_json, sha256_file, sha256_json, write_json_once
from .v2_common import SIM_ROOT, V1_ROOT, V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_sim_data import (
    CAMERAS, MEAN_SHIFT_TOLERANCE, POOLED_PATH, SIM_DATA_DIR,
    SIM_DATA_SUMMARY, SIM_INPUTS, _pair_input_paths, _read_json,
    _pool_token_archive, _required_inputs, check_mean_shift_match, fit_pooled_calibration,
)


CALIB_DIR = V2_ROOT / "sim_calib"
PARAMS_PATH = CALIB_DIR / "params.npz"
CALIB_SUMMARY_PATH = CALIB_DIR / "summary.json"


def _assert_sim_data_current() -> dict:
    paths = _required_inputs()
    pairs = _read_json(paths["pairs.json"])
    input_paths = _pair_input_paths(pairs)
    marker_path = V2_ROOT / "sim_data.done.json"
    if not marker_path.is_file():
        raise PolicyLearningError("sim calibration requires completed sim_data validation")
    marker = read_json(marker_path)
    for source, digest in marker.get("result", {}).get("input_hashes", {}).items():
        path = Path(source)
        if not path.is_file() or sha256_file(path) != digest:
            raise PolicyLearningError(f"sim_data input changed after validation: {source}")
    outputs = marker.get("outputs", {})
    for path in (POOLED_PATH, SIM_DATA_SUMMARY, V2_ROOT / "sim_data/pair_map.npz"):
        relative = str(path.relative_to(V2_ROOT))
        if not path.is_file() or outputs.get(relative) != sha256_file(path):
            raise PolicyLearningError(f"sim_data output is missing or changed: {relative}")
    return {"paths": paths, "pairs": pairs, "input_paths": input_paths,
            "data_marker": marker_path}


def run_sim_calibration() -> dict:
    if BOOST_DATASET == "gray":
        return _run_gray_sim_calibration()
    started = time.perf_counter()
    context = _assert_sim_data_current()
    input_paths = [
        *context["input_paths"], context["data_marker"],
        POOLED_PATH, SIM_DATA_SUMMARY, V2_ROOT / "sim_data/pair_map.npz",
    ]
    input_hashes, input_sha = stage_hash(input_paths)
    config = {
        "fit_rows": "all 90 paired trajectories",
        "cameras": list(CAMERAS),
        "fit": "per-camera population mu/sigma on pooled float32 features",
        "sigma_floor_e": "max(1e-5, 0.1*median(concat(sigma_real,sigma_sim)))",
        "desktop_mean_shift_tolerance": MEAN_SHIFT_TOLERANCE,
    }
    config_sha = sha256_json(config)
    outputs = [PARAMS_PATH, CALIB_SUMMARY_PATH]
    done = validate_stage("sim_calib", input_sha, config_sha, outputs)
    if done is not None:
        return {"stage": "sim_calib", "skipped": True, **done["result"]}

    with np.load(POOLED_PATH, allow_pickle=False) as saved:
        pooled_real = saved["pooled_real"].astype(np.float32, copy=True)
        pooled_sim = saved["pooled_sim"].astype(np.float32, copy=True)
    if pooled_real.shape != (90, 2, 768) or pooled_sim.shape != pooled_real.shape:
        raise PolicyLearningError(f"sim pooled feature shape mismatch: {pooled_real.shape}, {pooled_sim.shape}")
    with np.load(context["paths"]["adapter_candidates_fit_all.npz"], allow_pickle=False) as desktop:
        desktop_shift = {
            camera: (desktop[f"{camera}__mean_shift__mu_real"]
                     - desktop[f"{camera}__mean_shift__mu_sim"]).astype(np.float32)
            for camera in CAMERAS
        }

    payload: dict[str, np.ndarray] = {
        "input_sha256": np.asarray(input_sha),
        "input_hashes_json": np.asarray(json.dumps(input_hashes, sort_keys=True)),
    }
    camera_summary = {}
    match_diff = {}
    for index, camera in enumerate(CAMERAS):
        fitted = fit_pooled_calibration(pooled_real[:, index], pooled_sim[:, index])
        match_diff[camera] = check_mean_shift_match(fitted, desktop_shift[camera])
        for name in ("mu_real", "mu_sim", "sigma_real", "sigma_sim", "e"):
            payload[f"{camera}_{name}"] = fitted[name]
        e = float(fitted["e"][0])
        sigma_ratio = np.maximum(fitted["sigma_real"], e) / np.maximum(fitted["sigma_sim"], e)
        camera_summary[camera] = {
            "pair_count": 90,
            "mean_shift_l2": float(np.linalg.norm(fitted["mean_shift"].astype(np.float64))),
            "sigma_ratio_clamped_p10_p50_p90": [float(value) for value in np.percentile(sigma_ratio, [10, 50, 90])],
            "e": e,
            "mean_shift_max_abs_difference_vs_desktop": match_diff[camera],
        }

    CALIB_DIR.mkdir(parents=True, exist_ok=False)
    with PARAMS_PATH.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    result = {
        "stage": "sim_calib", "fit_pair_count": 90, "camera_summary": camera_summary,
        "desktop_mean_shift_max_abs_difference": match_diff,
        "desktop_mean_shift_tolerance": MEAN_SHIFT_TOLERANCE,
        "hard_check_mean_shift_match": all(value <= MEAN_SHIFT_TOLERANCE for value in match_diff.values()),
        "input_hashes": input_hashes, "seconds": time.perf_counter() - started,
    }
    write_json_once(CALIB_SUMMARY_PATH, result)
    return finish_stage("sim_calib", input_sha, config_sha, outputs, result)


def _cosine_distance_rows(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    if np.any(denominator <= 0.0) or not np.all(np.isfinite(denominator)):
        raise PolicyLearningError("sim-real cosine distance received a zero or non-finite vector")
    return 1.0 - np.sum(left * right, axis=1) / denominator


def _apply_calibration_values(value: np.ndarray, camera: str, mode: str,
                              params: dict[str, np.ndarray]) -> np.ndarray:
    x = np.asarray(value, dtype=np.float32)
    if mode == "raw":
        return x.copy()
    shift = params["mu_real"] - params["mu_sim"]
    if mode == "mean_shift" or camera == "head":
        return (x + shift).astype(np.float32)
    e = float(params["e"][0])
    ratio = np.clip(np.maximum(params["sigma_real"], e) /
                    np.maximum(params["sigma_sim"], e), 0.5, 2.0)
    matched = params["mu_real"] + ratio * (x - params["mu_sim"])
    return (x + 0.5 * (matched - x)).astype(np.float32)


def _run_gray_sim_calibration() -> dict:
    started = time.perf_counter()
    context = _assert_sim_data_current()
    input_paths = [
        *context["input_paths"], context["data_marker"], POOLED_PATH,
        SIM_DATA_SUMMARY, V2_ROOT / "sim_data/pair_map.npz",
        V1_ROOT / "split.json",
    ]
    input_hashes, input_sha = stage_hash(input_paths)
    pairs = context["pairs"]
    split = read_json(V1_ROOT / "split.json")
    train_trials = set(map(str, split["train_trials"]))
    with np.load(POOLED_PATH, allow_pickle=False) as saved:
        pooled_real = saved["pooled_real"].astype(np.float32, copy=True)
        pooled_sim = saved["pooled_sim"].astype(np.float32, copy=True)
        static_real = saved["pooled_static_real"].astype(np.float32, copy=True)
        static_sim = saved["pooled_static_sim"].astype(np.float32, copy=True)
    with np.load(V2_ROOT / "sim_data/pair_map.npz", allow_pickle=False) as saved:
        pair_trials = saved["trial_names"].astype(str)
        calibration_eligible = saved["calibration_eligible"].astype(bool)
        exclusion_reason = saved["calibration_exclusion_reason"].astype(str)
    if pooled_real.ndim != 3 or pooled_real.shape[1:] != (len(CAMERAS), 768) or pooled_sim.shape != pooled_real.shape:
        raise PolicyLearningError(f"gray pair pooled feature shape mismatch: {pooled_real.shape}, {pooled_sim.shape}")
    if static_real.ndim != 3 or static_real.shape[1:] != (len(CAMERAS), 768) or static_sim.shape != static_real.shape:
        raise PolicyLearningError(f"gray static pooled feature shape mismatch: {static_real.shape}, {static_sim.shape}")
    if (len(pair_trials) != len(pairs) or len(pair_trials) != len(pooled_real)
            or calibration_eligible.shape != (len(pairs),)
            or exclusion_reason.shape != (len(pairs),)):
        raise PolicyLearningError("gray sim_data pair maps and pooled arrays have different counts")
    train_trial_mask = np.isin(pair_trials, np.asarray(sorted(train_trials)))
    train_mask = train_trial_mask & calibration_eligible
    held_out_mask = (~train_trial_mask) & calibration_eligible
    excluded_mask = ~calibration_eligible
    if not np.any(train_mask) or not np.any(held_out_mask):
        raise PolicyLearningError("gray sim calibration requires both train and held-out paired frames")

    analysis_pooled = _pool_token_archive(context["paths"]["theia_tokens.npz"],
                                           "raw_paired", len(pairs))
    with np.load(context["paths"]["fit_only_adapter_candidates.npz"], allow_pickle=False) as desktop:
        desktop_mean_shift = {
            camera: (desktop[f"{camera}__mean_shift__mu_real"]
                     - desktop[f"{camera}__mean_shift__mu_sim"]).astype(np.float32)
            for camera in CAMERAS
        }
    mean_shift_reproduction = {}
    for index, camera in enumerate(CAMERAS):
        policy_fit = fit_pooled_calibration(
            pooled_real[train_mask, index], pooled_sim[train_mask, index])
        same_train_analysis_fit = fit_pooled_calibration(
            analysis_pooled[train_mask, 0, index], analysis_pooled[train_mask, 1, index])
        maximum = float(np.max(np.abs(policy_fit["mean_shift"] - desktop_mean_shift[camera])))
        mean_shift_reproduction[camera] = {
            "max_abs_difference_vs_thor_fit_only_candidate": maximum,
            "same_train_policy_vs_analysis_real_path_max_abs_difference": float(np.max(np.abs(
                policy_fit["mean_shift"] - same_train_analysis_fit["mean_shift"]))),
            "same_train_analysis_vs_thor_candidate_max_abs_difference": float(np.max(np.abs(
                same_train_analysis_fit["mean_shift"] - desktop_mean_shift[camera]))),
            "desktop_mean_shift_tolerance_reference": MEAN_SHIFT_TOLERANCE,
            "is_gate": False,
        }
    config = {
        "fit_rows": "eligible paired trials present in policy_v1 split train_trials only",
        "fit_pair_count": int(train_mask.sum()), "held_out_pair_count": int(held_out_mask.sum()),
        "cameras": list(CAMERAS), "calibration_modes": ["raw", "mean_shift", "hybrid"],
        "fit": "per-camera population mu/sigma; real=I1 pooled frames, sim=gray analysis sim tokens; train eligible pairs only",
        "sigma_floor_e": "max(1e-5, 0.1*median(concat(sigma_real,sigma_sim)))",
        "cosine_distance": "1 - dot(real, transformed_sim)/(norm(real)*norm(transformed_sim)); report median",
        "alignment_excluded_pair_count": int(excluded_mask.sum()),
    }
    config_sha = sha256_json(config)
    outputs = [PARAMS_PATH, CALIB_SUMMARY_PATH]
    done = validate_stage("sim_calib", input_sha, config_sha, outputs)
    if done is not None:
        return {"stage": "sim_calib", "skipped": True, **done["result"]}

    payload: dict[str, np.ndarray] = {
        "input_sha256": np.asarray(input_sha),
        "input_hashes_json": np.asarray(json.dumps(input_hashes, sort_keys=True)),
        "fit_pair_count": np.asarray(int(train_mask.sum()), dtype=np.int32),
        "fit_trial_names_json": np.asarray(json.dumps(sorted(train_trials), ensure_ascii=False)),
        "fit_pair_indices_json": np.asarray(json.dumps(np.flatnonzero(train_mask).astype(int).tolist())),
    }
    camera_summary = {}
    for index, camera in enumerate(CAMERAS):
        fitted = fit_pooled_calibration(pooled_real[train_mask, index], pooled_sim[train_mask, index])
        for name in ("mu_real", "mu_sim", "sigma_real", "sigma_sim", "e"):
            payload[f"{camera}_{name}"] = fitted[name]
        group_masks = {
            "train_pairs": train_mask,
            "held_out_pairs": held_out_mask,
        }
        cosine = {}
        for group, mask in group_masks.items():
            cosine[group] = {}
            for mode in ("raw", "mean_shift", "hybrid"):
                transformed = _apply_calibration_values(pooled_sim[mask, index], camera, mode, fitted)
                distances = _cosine_distance_rows(pooled_real[mask, index], transformed)
                cosine[group][mode] = float(np.median(distances))
        cosine["static_pairs"] = {}
        for mode in ("raw", "mean_shift", "hybrid"):
            transformed = _apply_calibration_values(static_sim[:, index], camera, mode, fitted)
            distances = _cosine_distance_rows(static_real[:, index], transformed)
            cosine["static_pairs"][mode] = float(np.median(distances))
        e = float(fitted["e"][0])
        sigma_ratio = np.maximum(fitted["sigma_real"], e) / np.maximum(fitted["sigma_sim"], e)
        camera_summary[camera] = {
            "fit_pair_count": int(train_mask.sum()),
            "held_out_pair_count": int(held_out_mask.sum()),
            "mean_shift_l2": float(np.linalg.norm(fitted["mean_shift"].astype(np.float64))),
            "sigma_ratio_clamped_p10_p50_p90": [float(value) for value in np.percentile(sigma_ratio, [10, 50, 90])],
            "e": e,
            "sim_real_cosine_distance_median": cosine,
        }

    CALIB_DIR.mkdir(parents=True, exist_ok=False)
    with PARAMS_PATH.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    result = {
        "stage": "sim_calib", "fit_pair_count": int(train_mask.sum()),
        "held_out_pair_count": int(held_out_mask.sum()),
        "excluded_alignment_pair_count": int(excluded_mask.sum()),
        "excluded_alignment_pairs": [
            {"pair_id": int(index), "trial": str(pair_trials[index]),
             "reason": str(exclusion_reason[index])}
            for index in np.flatnonzero(excluded_mask)
        ],
        "static_pair_count": int(len(static_real)), "camera_summary": camera_summary,
        "fit_trial_names": sorted(train_trials), "input_hashes": input_hashes,
        "desktop_mean_shift_reproduction_diagnostic": {
            "camera_summary": mean_shift_reproduction,
            "cause": (
                "Thor candidates use analysis-folder real tokens across all 73 pairs; policy calibration uses "
                "notebook I1 real pooled frames and train-trial pairs only. The same-train comparison isolates "
                "the real-input-path contribution; the full Thor delta also reflects the train-only fit scope."
            ),
            "is_gate": False,
        },
        "seconds": time.perf_counter() - started,
    }
    write_json_once(CALIB_SUMMARY_PATH, result)
    return finish_stage("sim_calib", input_sha, config_sha, outputs, result)
