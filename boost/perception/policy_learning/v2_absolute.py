from __future__ import annotations

import numpy as np

from .common import PolicyLearningError


def rotation6_to_matrix(value: np.ndarray) -> np.ndarray:
    """Decode the repository's column-stacked first-two-columns R6 layout."""
    values = np.asarray(value, dtype=np.float64)
    if values.shape[-1:] != (6,) or not np.all(np.isfinite(values)):
        raise PolicyLearningError(f"R6 values must be finite six-vectors, got {values.shape}")
    columns = values.reshape(values.shape[:-1] + (2, 3)).swapaxes(-1, -2)
    first = columns[..., :, 0]
    second = columns[..., :, 1]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm < 1e-12):
        raise PolicyLearningError("R6 first column has near-zero length")
    first = first / first_norm
    second = second - first * np.sum(first * second, axis=-1, keepdims=True)
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm < 1e-12):
        raise PolicyLearningError("R6 columns are linearly dependent")
    second = second / second_norm
    third = np.cross(first, second)
    return np.stack((first, second, third), axis=-1)


def matrix_to_rotation6(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape[-2:] != (3, 3):
        raise PolicyLearningError(f"rotation matrices must end in 3x3, got {values.shape}")
    return values[..., :, :2].swapaxes(-1, -2).reshape(values.shape[:-2] + (6,))


def row_plus_five_indices(rows: dict) -> np.ndarray:
    row_trial = np.asarray(rows["row_trial"], dtype=np.int32)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(zip(row_trial, row_ids))}
    return np.asarray([lookup.get((int(tid), int(row) + 5), -1)
                       for tid, row in zip(row_trial, row_ids)], dtype=np.int64)


def targets_from_future_rows(rows: dict, future_indices: np.ndarray) -> np.ndarray:
    future = np.asarray(future_indices, dtype=np.int64)
    if np.any(future < 0):
        raise PolicyLearningError("absolute targets require a same-trial row+5 for every selected row")
    position = np.asarray(rows["hand_p"], dtype=np.float64)[future]
    rotation = np.asarray(rows["hand_r6"], dtype=np.float64)[future]
    grip = np.asarray(rows["actions"], dtype=np.float64)[future, 7:8]
    result = np.concatenate((position, rotation, grip), axis=1).astype(np.float32)
    if result.shape != (len(future), 10) or not np.all(np.isfinite(result)):
        raise PolicyLearningError("future absolute action targets are invalid")
    return result


def training_absolute_stats(rows: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    future = row_plus_five_indices(rows)
    train = np.asarray(rows["train_mask"], dtype=bool)
    valid = (future >= 0) & train
    if not np.any(valid):
        raise PolicyLearningError("no train rows have an in-trial row+5 absolute target")
    targets = targets_from_future_rows(rows, future[valid])
    mean = np.mean(targets, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(targets, axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std, {
        "train_transition_count": int(valid.sum()),
        "row_plus_five_delta": 5,
        "std_floor": 1e-6,
        "std_dimensions_set_to_one": np.flatnonzero(std == 1.0).astype(int).tolist(),
    }


def node_absolute_targets(rows: dict, nodes: dict) -> tuple[np.ndarray, dict]:
    """Compute and hard-check node pose+grip targets from relative graph labels."""
    source_global = np.asarray(nodes["source_global_node_id"], dtype=np.int64)
    node_trial_local = np.asarray(nodes["trial"], dtype=np.int32)
    node_row = np.asarray(nodes["row"], dtype=np.int64)
    if (source_global.shape != node_row.shape or node_trial_local.shape != node_row.shape
            or np.any(source_global < 0) or np.any(source_global >= len(rows["node_row"]))):
        raise PolicyLearningError("graph node source IDs or trial/row arrays have invalid shapes or ranges")
    graph_trial_names = np.asarray(nodes["trial_names"]).astype(str)
    data_trial_names = np.asarray(rows["trial_names"]).astype(str)
    if np.any(node_trial_local < 0) or np.any(node_trial_local >= len(graph_trial_names)):
        raise PolicyLearningError("graph node trial index falls outside graph trial_names")
    data_trial_lookup = {name: index for index, name in enumerate(data_trial_names)}
    node_names = graph_trial_names[node_trial_local]
    missing_names = sorted(set(node_names.tolist()) - set(data_trial_lookup))
    if missing_names:
        raise PolicyLearningError(f"graph node trial names are absent from policy data: {missing_names}")
    node_trial = np.asarray([data_trial_lookup[name] for name in node_names], dtype=np.int32)
    source_node_trial = np.asarray(rows["node_trial"], dtype=np.int32)[source_global]
    source_node_row = np.asarray(rows["node_row"], dtype=np.int64)[source_global]
    if not np.array_equal(node_trial, source_node_trial) or not np.array_equal(node_row, source_node_row):
        raise PolicyLearningError("graph node trial/row mapping differs from policy data source nodes")
    node_p = np.asarray(rows["node_hand_p"], dtype=np.float64)[source_global]
    node_r6 = np.asarray(rows["node_hand_r6"], dtype=np.float64)[source_global]
    node_z = np.asarray(rows["node_z_raw"], dtype=np.float64)[source_global]
    node_valid = np.asarray(rows["node_z_valid"], dtype=bool)[source_global]
    if node_p.shape != (len(node_row), 3) or node_r6.shape != (len(node_row), 6) or node_z.shape != (len(node_row), 7):
        raise PolicyLearningError("graph node pose or relative-target arrays have invalid shapes")
    from scipy.spatial.transform import Rotation

    current_rotation = rotation6_to_matrix(node_r6)
    future_rotation = current_rotation @ Rotation.from_rotvec(node_z[:, 3:6]).as_matrix()
    future_position = node_p + np.einsum("nij,nj->ni", current_rotation, node_z[:, :3])
    result = np.concatenate((future_position, matrix_to_rotation6(future_rotation), node_z[:, 6:7]), axis=1).astype(np.float32)
    if not np.all(np.isfinite(result)):
        raise PolicyLearningError("computed graph node absolute targets contain non-finite values")

    row_trial = np.asarray(rows["row_trial"], dtype=np.int32)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    row_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(zip(row_trial, row_ids))}
    checked = np.flatnonzero(node_valid)
    future_ids = np.empty(len(checked), dtype=np.int64)
    for local, node_id in enumerate(checked):
        key = (int(node_trial[node_id]), int(node_row[node_id]) + 5)
        if key not in row_lookup:
            raise PolicyLearningError(f"valid graph node has no row+5 data row: {key}")
        future_ids[local] = row_lookup[key]
    actual_p = np.asarray(rows["hand_p"], dtype=np.float64)[future_ids]
    actual_r6 = np.asarray(rows["hand_r6"], dtype=np.float64)[future_ids]
    actual_grip = np.asarray(rows["actions"], dtype=np.float32)[future_ids, 7]
    position_diff = np.abs(result[checked, :3].astype(np.float64) - actual_p)
    rotation_diff = np.abs(result[checked, 3:9].astype(np.float64) - actual_r6)
    grip_equal = np.array_equal(result[checked, 9], actual_grip)
    max_position = float(np.max(position_diff)) if position_diff.size else 0.0
    max_rotation = float(np.max(rotation_diff)) if rotation_diff.size else 0.0
    if max_position > 1e-6 or max_rotation > 1e-6 or not grip_equal:
        raise PolicyLearningError(
            "absolute node target hard check failed: "
            f"position={max_position:.9g} m, R6={max_rotation:.9g}, grip_exact={grip_equal}"
        )
    return result, {
        "node_count": int(len(node_row)), "node_z_valid_count": int(len(checked)),
        "position_max_abs_error_m": max_position,
        "rotation6_max_abs_error": max_rotation,
        "grip_exact_match": bool(grip_equal),
        "tolerance": 1e-6,
    }


def transform_from_absolute(goal: np.ndarray) -> np.ndarray:
    values = np.asarray(goal, dtype=np.float64)
    if values.shape[-1:] != (10,) or not np.all(np.isfinite(values)):
        raise PolicyLearningError(f"absolute goals must be finite ten-vectors, got {values.shape}")
    result = np.zeros(values.shape[:-1] + (4, 4), dtype=np.float64)
    result[..., :3, :3] = rotation6_to_matrix(values[..., 3:9])
    result[..., :3, 3] = values[..., :3]
    result[..., 3, 3] = 1.0
    return result


def absolute_pose_errors(goal: np.ndarray, actual_position: np.ndarray,
                         actual_r6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(goal, dtype=np.float64)
    from scipy.spatial.transform import Rotation

    target_rotation = rotation6_to_matrix(values[..., 3:9])
    actual_rotation = rotation6_to_matrix(np.asarray(actual_r6, dtype=np.float64))
    position_mm = np.linalg.norm(values[..., :3] - np.asarray(actual_position, dtype=np.float64), axis=-1) * 1000.0
    relative = np.swapaxes(target_rotation, -1, -2) @ actual_rotation
    rotation_deg = np.degrees(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()).reshape(position_mm.shape)
    return position_mm, rotation_deg


def percentile_summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"p50": None, "p90": None}
    return {"p50": float(np.percentile(values, 50)), "p90": float(np.percentile(values, 90))}
