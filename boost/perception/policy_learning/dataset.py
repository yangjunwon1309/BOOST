from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from boost.perception.image_graph_theia_t.common import CAMERAS
from boost.perception.image_graph_theia_t.graph import _r6_to_matrix
from boost.perception.image_graph_theia_t.graph_right import _assemble_reused_inputs, _load_pca

from .common import (
    EXPECTED_TRIAL_COUNT, GRAPH_ROOT, OUTPUT_ROOT, PolicyLearningError, finish_stage, load_manifest,
    read_json, sha256_file, sha256_json, validate_done,
)
from .ik import JOINT_NAMES_29, RIGHT_ARM_JOINT_NAMES


DATA_DIR = OUTPUT_ROOT / "data"
ROWS_PATH = DATA_DIR / "rows.npz"
NORM_PATH = OUTPUT_ROOT / "norm.npz"
WAIST_JOINT_NAMES = tuple((
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"))
ACTION_COLUMNS = tuple(f"cmd_q_{name}" for name in RIGHT_ARM_JOINT_NAMES) + (
    "dex1_right_cmd_q",)
STATE_COLUMNS = (
    *(f"q_{name}" for name in RIGHT_ARM_JOINT_NAMES),
    *(f"dq_{name}" for name in RIGHT_ARM_JOINT_NAMES),
    *(f"q_{name}" for name in WAIST_JOINT_NAMES),
    "dex1_right_q", "dex1_right_dq",
    *(f"right_hand_p_{axis}" for axis in "xyz"),
    *(f"right_hand_R6_{index}" for index in range(6)),
)


def _stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(values, axis=0, dtype=np.float64)
    sigma = np.std(values, axis=0, dtype=np.float64)
    sigma[sigma < 1e-6] = 1.0
    return mu.astype(np.float32), sigma.astype(np.float32)


def _input_signature(manifest_sha: str, split_path: Path) -> str:
    paths = (
        split_path,
        GRAPH_ROOT / "graph/nodes.npz",
        GRAPH_ROOT / "graph/time_align.json",
        GRAPH_ROOT / "graph_gsr/features.npy",
        GRAPH_ROOT / "I1.done.json",
        GRAPH_ROOT / "I2.done.json",
        GRAPH_ROOT / "I3.done.json",
        *(GRAPH_ROOT / "graph" / f"pca_{camera}.npz" for camera in CAMERAS),
    )
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"reused policy inputs are missing: {missing}")
    manifest, _ = load_manifest()
    trial_artifacts = {}
    for trial in sorted(manifest["trials"]):
        for category in ("emb", "hand_pose"):
            path = GRAPH_ROOT / category / f"{trial}.npz"
            if not path.is_file():
                raise PolicyLearningError(f"reused {category} artifact is missing: {path}")
            trial_artifacts[str(path)] = sha256_file(path)
    return sha256_json({
        "inputs_manifest_sha256": manifest_sha,
        "artifacts": {str(path): sha256_file(path) for path in paths},
        "trial_artifacts": trial_artifacts,
    })


def _node_targets(old_nodes: dict, trial_tables: list[pd.DataFrame],
                  hand_states: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    node_trial = old_nodes["trial"].astype(np.int32, copy=False)
    node_row = old_nodes["row"].astype(np.int64, copy=False)
    targets = np.zeros((len(node_row), 7), dtype=np.float32)
    valid = np.zeros(len(node_row), dtype=bool)
    for tid, (table, state) in enumerate(zip(trial_tables, hand_states)):
        ids = np.flatnonzero(node_trial == tid)
        if not len(ids):
            continue
        p = np.asarray(state["right_p"], dtype=np.float64)
        r = np.asarray(state["right_R"], dtype=np.float64)
        row_valid = np.asarray(state["row_valid"], dtype=bool)
        command = pd.to_numeric(table["dex1_right_cmd_q"], errors="coerce").to_numpy(dtype=np.float64)
        for node in ids:
            row = int(node_row[node])
            next_row = row + 5
            if next_row >= len(table) or not (row_valid[row] and row_valid[next_row]):
                continue
            values = np.r_[p[row], p[next_row], r[row].reshape(-1), r[next_row].reshape(-1), command[next_row]]
            if not np.all(np.isfinite(values)):
                continue
            local_dp = r[row].T @ (p[next_row] - p[row])
            local_rot = Rotation.from_matrix(r[row].T @ r[next_row]).as_rotvec()
            targets[node] = np.r_[local_dp, local_rot, command[next_row]].astype(np.float32)
            valid[node] = True
    return targets, valid


def run_data() -> dict:
    started = time.perf_counter()
    manifest, manifest_sha = load_manifest()
    split_path = OUTPUT_ROOT / "split.json"
    split_done = OUTPUT_ROOT / "split.done.json"
    if not split_path.is_file() or not split_done.is_file():
        raise PolicyLearningError("the existing split stage must be complete before policy data")
    split = read_json(split_path)
    train_trials = list(split.get("train_trials", []))
    held_out_trials = list(split.get("held_out_trials", []))
    trial_names = sorted(manifest["trials"])
    if (len(train_trials) + len(held_out_trials) != EXPECTED_TRIAL_COUNT
            or len(set(train_trials)) != len(train_trials)
            or len(set(held_out_trials)) != len(held_out_trials)
            or set(train_trials) & set(held_out_trials)
            or set(train_trials) | set(held_out_trials) != set(trial_names)):
        raise PolicyLearningError("existing split does not match its trial manifest")
    input_sha = _input_signature(manifest_sha, split_path)
    config = {
        "state_dim": 220, "action_dim": 8, "z_dim": 7,
        "cameras": list(CAMERAS), "state_columns": list(STATE_COLUMNS),
        "action_columns": list(ACTION_COLUMNS), "node_successor_row_delta": 5,
        "row_validity": "P0 manifest time_align all-three-camera linked rows",
    }
    config_sha = sha256_json(config)
    outputs = [ROWS_PATH, NORM_PATH]
    if validate_done("data", input_sha, config_sha, outputs):
        done = read_json(OUTPUT_ROOT / "data.done.json")
        return {"stage": "data", "skipped": True, **done.get("result", {})}

    with np.load(GRAPH_ROOT / "graph/nodes.npz", allow_pickle=False) as saved:
        old_nodes = {name: saved[name].copy() for name in saved.files}
    pca = _load_pca()
    time_align = read_json(GRAPH_ROOT / "graph/time_align.json")
    arrays = _assemble_reused_inputs(old_nodes, pca, time_align, manifest)
    centers = {
        camera: np.mean(arrays["node_camera"][camera], axis=0, dtype=np.float64).astype(np.float32)
        for camera in CAMERAS
    }
    recomputed_node_features = np.concatenate([
        arrays["node_camera"][camera] - centers[camera] for camera in CAMERAS
    ], axis=1).astype(np.float32)
    reference_node_features = np.load(GRAPH_ROOT / "graph_gsr/features.npy", allow_pickle=False)
    if reference_node_features.shape != recomputed_node_features.shape:
        raise PolicyLearningError(
            f"recomputed node image feature shape {recomputed_node_features.shape} differs from "
            f"graph_gsr/features.npy {reference_node_features.shape}"
        )
    node_feature_max_abs_diff = float(np.max(np.abs(recomputed_node_features - reference_node_features)))
    if node_feature_max_abs_diff > 1e-5:
        raise PolicyLearningError(
            f"recomputed node image feature max abs diff {node_feature_max_abs_diff} exceeds 1e-5"
        )
    image_rows = np.concatenate([
        arrays["row_camera"][camera] - np.asarray(centers[camera], dtype=np.float32)
        for camera in CAMERAS
    ], axis=1).astype(np.float32)
    if image_rows.shape != (len(arrays["row_ids"]), 192):
        raise PolicyLearningError(f"row image feature shape differs: {image_rows.shape}")

    row_parts, action_parts, q29_parts, arm_command_parts = [], [], [], []
    hand_p_parts, hand_r6_parts, row_trial_parts = [], [], []
    zhat_parts, mprev_parts = [], []
    node_states = []
    trial_tables, hand_states = [], []
    node_times = np.empty(len(old_nodes["row"]), dtype=np.int64)
    node_order = np.empty(len(old_nodes["row"]), dtype=np.int64)
    for tid, trial in enumerate(trial_names):
        table = pd.read_csv(Path(manifest["data_root"]) / trial / "data.csv")
        state_path = GRAPH_ROOT / "hand_pose" / f"{trial}.npz"
        with np.load(state_path, allow_pickle=False) as saved:
            state = {key: saved[key].copy() for key in saved.files}
        trial_tables.append(table)
        hand_states.append(state)
        node_ids = np.flatnonzero(old_nodes["trial"] == tid)
        node_times[node_ids] = state["recorded_monotonic_ns"][old_nodes["row"][node_ids]]
        sorted_node_ids = node_ids[np.argsort(old_nodes["row"][node_ids], kind="stable")]
        node_order[sorted_node_ids] = np.arange(len(sorted_node_ids), dtype=np.int64)
        rows = arrays["row_ids"][arrays["row_trial"] == tid]
        if not len(rows):
            raise PolicyLearningError(f"no linked rows for trial {trial}")
        q29_columns = [f"q_{name}" for name in JOINT_NAMES_29]
        q29 = table[q29_columns].to_numpy(dtype=np.float64)[rows]
        state_table = table[list(STATE_COLUMNS[:19])].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        right_p = state["right_p"].astype(np.float64, copy=False)
        right_r6 = np.asarray([np.swapaxes(rotation[:, :2], 0, 1).reshape(6)
                               for rotation in state["right_R"]], dtype=np.float64)
        measured = np.column_stack((state_table, right_p, right_r6))[rows]
        actions = table[list(ACTION_COLUMNS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)[rows]
        arm_cmd = actions[:, :7]
        if not (np.all(np.isfinite(q29)) and np.all(np.isfinite(measured)) and np.all(np.isfinite(actions))):
            raise PolicyLearningError(f"non-finite values on a connected policy row: {trial}")
        row_parts.append(measured)
        action_parts.append(actions)
        q29_parts.append(q29)
        arm_command_parts.append(arm_cmd)
        hand_p_parts.append(right_p[rows])
        hand_r6_parts.append(right_r6[rows])
        row_trial_parts.append(np.full(len(rows), tid, dtype=np.int32))
        zhat = np.zeros((len(rows), 7), dtype=np.float32)
        mprev = rows >= 5
        for local, row in enumerate(rows):
            if row < 5:
                continue
            before, after = int(row - 5), int(row)
            zhat[local] = np.r_[
                state["right_R"][before].T @ (right_p[after] - right_p[before]),
                Rotation.from_matrix(state["right_R"][before].T @ state["right_R"][after]).as_rotvec(),
                float(actions[local, 7]),
            ].astype(np.float32)
        if not np.all(np.isfinite(zhat)):
            raise PolicyLearningError(f"non-finite previous-motion target: {trial}")
        zhat_parts.append(zhat)
        mprev_parts.append(mprev.astype(np.uint8))

    measured_state = np.concatenate(row_parts).astype(np.float32)
    action_values = np.concatenate(action_parts).astype(np.float32)
    q29_values = np.concatenate(q29_parts).astype(np.float32)
    hand_p = np.concatenate(hand_p_parts).astype(np.float32)
    hand_r6 = np.concatenate(hand_r6_parts).astype(np.float32)
    row_trial = np.concatenate(row_trial_parts)
    row_ids = arrays["row_ids"].astype(np.int64, copy=True)
    row_times = arrays["row_times"].astype(np.int64, copy=True)
    phase = arrays["row_phase"][:, 1].astype(np.uint8, copy=True)
    row_features = np.concatenate((image_rows, measured_state), axis=1).astype(np.float32)
    if row_features.shape[1] != 220:
        raise PolicyLearningError(f"expected 220 state features, got {row_features.shape}")
    train_set = set(train_trials)
    train_ids = np.asarray([trial_names[int(tid)] in train_set for tid in row_trial], dtype=bool)
    state_mu, state_std = _stats(row_features[train_ids])
    action_mu, action_std = _stats(action_values[train_ids])
    states = ((row_features - state_mu) / state_std).astype(np.float32)
    actions_normalized = ((action_values - action_mu) / action_std).astype(np.float32)

    node_z, node_z_valid = _node_targets(old_nodes, trial_tables, hand_states)
    node_train = np.asarray([trial_names[int(tid)] in train_set for tid in old_nodes["trial"]], dtype=bool)
    usable_node_z = node_z[node_train & node_z_valid]
    if not len(usable_node_z):
        raise PolicyLearningError("no train graph nodes have a valid row+5 target")
    z_mu, z_std = _stats(usable_node_z)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    row_payload = {
        "states": states,
        "image_features": image_rows.astype(np.float32),
        "actions": action_values,
        "actions_normalized": actions_normalized,
        "q29": q29_values,
        "arm_command": np.concatenate(arm_command_parts).astype(np.float32),
        "hand_p": hand_p,
        "hand_r6": hand_r6,
        "row_trial": row_trial,
        "row_ids": row_ids,
        "row_times_ns": row_times,
        "phase": phase,
        "zhat_raw": np.concatenate(zhat_parts).astype(np.float32),
        "mprev": np.concatenate(mprev_parts).astype(np.uint8),
        "trial_names": np.asarray(trial_names),
        "trial_sizes": np.asarray([len(table) for table in trial_tables], dtype=np.int64),
        "train_mask": train_ids,
        "node_trial": old_nodes["trial"].astype(np.int32, copy=True),
        "node_row": old_nodes["row"].astype(np.int64, copy=True),
        "node_order": node_order,
        "node_phase": old_nodes["phase"][:, 1].astype(np.uint8, copy=True),
        "node_times_ns": node_times,
        "node_hand_p": old_nodes["right_hand_p"].astype(np.float64, copy=True),
        "node_hand_r6": old_nodes["right_hand_R6"].astype(np.float64, copy=True),
        "node_gripper_q": old_nodes["grip_q"][:, 1].astype(np.float64, copy=True),
        "node_z_raw": node_z,
        "node_z_valid": node_z_valid,
        "node_train_mask": node_train,
    }
    temporary = ROWS_PATH.with_suffix(".npz.tmp")
    if temporary.exists():
        raise PolicyLearningError(f"stale temporary dataset output exists: {temporary}")
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, **row_payload)
    try:
        temporary.rename(ROWS_PATH)
    except FileExistsError as exc:
        raise PolicyLearningError(f"refusing to overwrite dataset output: {ROWS_PATH}") from exc
    with NORM_PATH.open("xb") as stream:
        np.savez_compressed(
            stream, state_mean=state_mu, state_std=state_std,
            action_mean=action_mu, action_std=action_std,
            z_mean=z_mu, z_std=z_std,
        )
    result = {
        "stage": "data", "skipped": False,
        "row_count": int(len(states)), "train_row_count": int(train_ids.sum()),
        "held_out_row_count": int((~train_ids).sum()), "state_dim": 220, "action_dim": 8,
        "train_node_target_count": int((node_train & node_z_valid).sum()),
        "node_image_feature_max_abs_diff": node_feature_max_abs_diff,
        "state_columns": list(STATE_COLUMNS), "action_columns": list(ACTION_COLUMNS),
        "row_interval_ms_p50": float(np.median(np.concatenate([
            np.diff(row_times[row_trial == tid]) for tid in np.unique(row_trial)
            if np.count_nonzero(row_trial == tid) > 1
        ]))) / 1e6,
        "seconds": time.perf_counter() - started,
    }
    return finish_stage("data", input_sha, config_sha, outputs, result)

