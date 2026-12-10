from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from boost.perception.dataset_config import BOOST_DATASET
from .common import EXPECTED_TRIAL_COUNT, OUTPUT_ROOT as V1_ROOT, PolicyLearningError, read_json, sha256_file, sha256_json
from .dataset import ACTION_COLUMNS, STATE_COLUMNS, _stats
from .v2_absolute import training_absolute_stats
from .v2_common import V2_ROOT, finish_stage, stage_hash, validate_stage


V1_ROWS = V1_ROOT / "data/rows.npz"
V1_NORM = V1_ROOT / "norm.npz"
V1_SPLIT = V1_ROOT / "split.json"
V1_DATA_DONE = V1_ROOT / "data.done.json"
DATA_DIR = V2_ROOT / "data"
ROWS_PATH = DATA_DIR / "rows.npz"
NORM_PATH = V2_ROOT / "norm.npz"
SUMMARY_PATH = DATA_DIR / "summary.json"
IMAGE_COLUMNS = tuple([f"head_pca_{i}" for i in range(64)] +
                      [f"right_wrist_pca_{i}" for i in range(64)])
V2_STATE_COLUMNS = IMAGE_COLUMNS + STATE_COLUMNS


def _input_paths() -> list[Path]:
    return [V1_ROWS, V1_NORM, V1_SPLIT, V1_DATA_DONE]


def run_v2_state() -> dict:
    started = time.perf_counter()
    paths = _input_paths()
    input_hashes, input_sha = stage_hash(paths)
    config = {
        "state_dim": 156, "image_layout": "head PCA64 then right_wrist PCA64",
        "excluded_image_columns": [64, 127], "proprio_source": "reconstruct policy_v1 standardized state columns 192:220",
        "standardization": "train rows only; per-dimension population mean/std; std below 1e-6 set to 1",
        "action_dim": 8, "z_dim": 7, "state_columns": list(V2_STATE_COLUMNS),
        "action_columns": list(ACTION_COLUMNS),
    }
    if BOOST_DATASET == "gray":
        config["absolute_target_normalization"] = (
            "train linked rows with exact same-trial row+5; p, column-stacked R6, dex1 command; "
            "population mean/std; std below 1e-6 set to 1"
        )
    config_sha = sha256_json(config)
    outputs = [ROWS_PATH, NORM_PATH, SUMMARY_PATH]
    done = validate_stage("state", input_sha, config_sha, outputs)
    if done is not None:
        return {"stage": "state", "skipped": True, **done["result"]}

    split = read_json(V1_SPLIT)
    with np.load(V1_ROWS, allow_pickle=False) as saved:
        v1 = {key: saved[key].copy() for key in saved.files}
    with np.load(V1_NORM, allow_pickle=False) as saved:
        v1_norm = {key: saved[key].copy() for key in saved.files}
    image = np.asarray(v1["image_features"], dtype=np.float32)
    states_v1 = np.asarray(v1["states"], dtype=np.float32)
    if image.shape != (len(states_v1), 192) or states_v1.shape[1] != 220:
        raise PolicyLearningError(f"v1 row feature shapes are invalid: {image.shape}, {states_v1.shape}")
    train_mask = np.asarray(v1["train_mask"], dtype=bool)
    names = np.asarray(v1["trial_names"]).astype(str)
    row_trial = np.asarray(v1["row_trial"], dtype=np.int32)
    expected_train = np.isin(names[row_trial], split["train_trials"])
    if train_mask.shape != expected_train.shape or not np.array_equal(train_mask, expected_train):
        raise PolicyLearningError("policy_v1 train mask differs from the saved split")
    if len(split.get("train_trials", ())) + len(split.get("held_out_trials", ())) != EXPECTED_TRIAL_COUNT:
        raise PolicyLearningError("policy_v2 split counts differ from EXPECTED_TRIAL_COUNT")

    v1_mean = np.asarray(v1_norm["state_mean"], dtype=np.float32)
    v1_std = np.asarray(v1_norm["state_std"], dtype=np.float32)
    if v1_mean.shape != (220,) or v1_std.shape != (220,) or np.any(v1_std <= 0.0):
        raise PolicyLearningError("policy_v1 state normalization shape/value is invalid")
    proprio = states_v1[:, 192:] * v1_std[192:] + v1_mean[192:]
    state_raw = np.concatenate((image[:, :64], image[:, 128:192], proprio), axis=1).astype(np.float32)
    if state_raw.shape != (len(states_v1), 156) or not np.all(np.isfinite(state_raw)):
        raise PolicyLearningError(f"v2 raw state shape or values are invalid: {state_raw.shape}")
    state_mean, state_std = _stats(state_raw[train_mask])
    states = ((state_raw - state_mean) / state_std).astype(np.float32)

    actions = np.asarray(v1["actions"], dtype=np.float32)
    if actions.shape != (len(states), 8) or not np.all(np.isfinite(actions)):
        raise PolicyLearningError(f"v2 action data shape or values are invalid: {actions.shape}")
    action_mean, action_std = _stats(actions[train_mask])
    actions_normalized = ((actions - action_mean) / action_std).astype(np.float32)
    for key in ("z_mean", "z_std"):
        if v1_norm[key].shape != (7,):
            raise PolicyLearningError(f"policy_v1 {key} shape differs from 7")

    keep = (
        "q29", "arm_command", "hand_p", "hand_r6", "row_trial", "row_ids",
        "row_times_ns", "phase", "zhat_raw", "mprev", "trial_names", "trial_sizes",
        "train_mask", "node_trial", "node_row", "node_order", "node_phase",
        "node_times_ns", "node_hand_p", "node_hand_r6", "node_gripper_q",
        "node_z_raw", "node_z_valid", "node_train_mask",
    )
    absent = [key for key in keep if key not in v1]
    if absent:
        raise PolicyLearningError(f"policy_v1 rows are missing state/label inputs: {absent}")
    payload = {key: v1[key] for key in keep}
    payload.update({
        "states": states, "state_raw": state_raw,
        "image_features": np.concatenate((image[:, :64], image[:, 128:192]), axis=1).astype(np.float32),
        "actions": actions, "actions_normalized": actions_normalized,
    })
    abs_mean = abs_std = None
    absolute_stats = None
    if BOOST_DATASET == "gray":
        abs_mean, abs_std, absolute_stats = training_absolute_stats(payload)

    DATA_DIR.mkdir(parents=True, exist_ok=False)
    with ROWS_PATH.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    with NORM_PATH.open("xb") as stream:
        np.savez_compressed(
            stream, state_mean=state_mean, state_std=state_std,
            action_mean=action_mean, action_std=action_std,
            z_mean=v1_norm["z_mean"], z_std=v1_norm["z_std"],
            **({"abs_mean": abs_mean, "abs_std": abs_std} if absolute_stats is not None else {}),
        )
    result = {
        "stage": "state", "row_count": int(len(states)),
        "train_row_count": int(train_mask.sum()), "held_out_row_count": int((~train_mask).sum()),
        "state_dim": 156, "action_dim": 8, "state_columns": list(V2_STATE_COLUMNS),
        "action_columns": list(ACTION_COLUMNS),
        "state_raw_shape": list(state_raw.shape), "state_mean_shape": list(state_mean.shape),
        "state_std_shape": list(state_std.shape),
        "actions_reused": True, "z_normalization_reused": True,
        "absolute_target_normalization": absolute_stats,
        "input_hashes": input_hashes, "seconds": time.perf_counter() - started,
    }
    with SUMMARY_PATH.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return finish_stage("state", input_sha, config_sha, outputs, result)
