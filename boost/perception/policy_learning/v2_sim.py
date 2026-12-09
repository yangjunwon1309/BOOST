from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .common import PolicyLearningError, read_json, sha256_file, sha256_json, write_json_once
from .v2_common import SIM_ROOT, V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_sim_data import (
    CAMERAS, MEAN_SHIFT_TOLERANCE, POOLED_PATH, SIM_DATA_DIR,
    SIM_DATA_SUMMARY, SIM_INPUTS, _pair_input_paths, _read_json,
    _required_inputs, check_mean_shift_match, fit_pooled_calibration,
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
