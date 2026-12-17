from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from boost.perception.dataset_config import BOOST_DATASET, DERIVED_ROOT, GC_OBJ_ONLY

from .common import PolicyLearningError, read_json
from .v3_common import V1_ROOT, V2_ROOT, V3_ROOT, finish_stage, json_once, stage_hash, stage_start


NODES = V1_ROOT / "graph_train/nodes.npz"
ALIGN_GRAPH = V1_ROOT / "dual_nolw/align/graph"
ALIGN_FEATURES = ALIGN_GRAPH / "features.npy"
ALIGN_TOLERANCE = ALIGN_GRAPH / "D.npy"
ALIGN_DONE = ALIGN_GRAPH / "done.json"
NODE_COST_GRAPH = V1_ROOT / "dual_nolw/a1.5/graph"
NODE_COST = NODE_COST_GRAPH / "node_cost.npy"
NODE_COST_DONE = NODE_COST_GRAPH / "done.json"
SPLIT = V1_ROOT / "split.json"
ROWS = V2_ROOT / "data/rows.npz"
CMD_TARGETS = V3_ROOT / "cmd_targets.npz"
LABELS_GSR = V3_ROOT / "labels_gsr"
OUTPUT_DIR = V3_ROOT / "gsr"
LABEL_STAGE = "labels_gsr"
TRAIN_STAGE = "gsr_v3"
K = 16
BETA1 = 1.0
BETA2 = 0.25
ALLOCATION = 0.5


def _quantile_extended(values: np.ndarray, percentile: float) -> float | str | None:
    """Linear quantile that preserves negative infinity as an extended value."""
    if not len(values):
        return None
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    position = (len(ordered) - 1) * (float(percentile) / 100.0)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    left, right = float(ordered[low]), float(ordered[high])
    if math.isinf(left) or math.isinf(right):
        return "-inf" if left < 0 or right < 0 else "+inf"
    return left + (right - left) * (position - low)


def _distribution(values: np.ndarray) -> dict[str, float | str | None]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": _quantile_extended(values, 0.0),
        "p5": _quantile_extended(values, 5.0),
        "p50": _quantile_extended(values, 50.0),
        "p90": _quantile_extended(values, 90.0),
        "p95": _quantile_extended(values, 95.0),
        "max": _quantile_extended(values, 100.0),
        "count": int(len(values)),
    }


def _compute_qtilde(trial_ids: np.ndarray, node_rows: np.ndarray,
                    node_cost: np.ndarray) -> tuple[np.ndarray, int]:
    trial_ids = np.asarray(trial_ids, dtype=np.int64)
    node_rows = np.asarray(node_rows, dtype=np.int64)
    node_cost = np.asarray(node_cost, dtype=np.float64)
    count = len(trial_ids)
    if node_rows.shape != (count,) or node_cost.shape != (count,):
        raise PolicyLearningError("node trial/row/cost arrays have inconsistent lengths")
    if np.isnan(node_cost).any():
        raise PolicyLearningError("node_cost contains NaN")
    result = np.full(count, -1.0, dtype=np.float64)
    infinite_successor_costs = 0
    for trial in np.unique(trial_ids):
        indices = np.flatnonzero(trial_ids == trial)
        order = indices[np.argsort(node_rows[indices], kind="stable")]
        if np.any(np.diff(node_rows[order]) == 0):
            raise PolicyLearningError(f"duplicate node rows in graph trial {trial}")
        for current, successor in zip(order[:-1], order[1:], strict=True):
            cost = float(node_cost[successor])
            if math.isinf(cost):
                result[current] = -math.inf
                infinite_successor_costs += 1
            else:
                result[current] = -1.0 - cost / 5.0
    return result, infinite_successor_costs


def _nearest_neighbors(features: np.ndarray, k: int = K) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    count = len(features)
    if features.ndim != 2 or count < k + 1:
        raise PolicyLearningError(f"need at least K+1={k + 1} feature rows, got {features.shape}")
    if not np.isfinite(features).all():
        raise PolicyLearningError("node features contain non-finite values")
    _, indices = cKDTree(features).query(features, k=k + 1, workers=1)
    neighbors = np.empty((count, k + 1), dtype=np.int64)
    neighbors[:, 0] = np.arange(count, dtype=np.int64)
    for node in range(count):
        candidates = np.asarray(indices[node], dtype=np.int64)
        candidates = candidates[candidates != node]
        if len(candidates) < k:
            raise PolicyLearningError(f"cKDTree returned too few non-self neighbors for node {node}")
        neighbors[node, 1:] = candidates[:k]
    return neighbors


def _compute_node_weights(features: np.ndarray, tolerance: np.ndarray,
                          qtilde: np.ndarray, neighbors: np.ndarray, *,
                          beta1: float = BETA1, beta2: float = BETA2,
                          allocation: float = ALLOCATION) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(features, dtype=np.float64)
    tolerance = np.asarray(tolerance, dtype=np.float64)
    qtilde = np.asarray(qtilde, dtype=np.float64)
    neighbors = np.asarray(neighbors, dtype=np.int64)
    count = len(features)
    if tolerance.shape != (count,) or qtilde.shape != (count,):
        raise PolicyLearningError("feature/tolerance/Q arrays have inconsistent lengths")
    if neighbors.ndim != 2 or neighbors.shape[0] != count or neighbors.shape[1] < 2:
        raise PolicyLearningError("neighbor index array has an invalid shape")
    if not np.isfinite(tolerance).all() or np.any(tolerance < 0):
        raise PolicyLearningError("tolerance must be finite and nonnegative")
    if np.isnan(qtilde).any() or np.isposinf(qtilde).any():
        raise PolicyLearningError("Qtilde contains NaN or positive infinity")
    weights = np.zeros(count, dtype=np.float64)
    self_probability = np.zeros(count, dtype=np.float64)
    for v in range(count):
        candidates = neighbors[v]
        distances = np.linalg.norm(features[candidates] - features[v], axis=1)
        scores = np.full(len(candidates), -np.inf, dtype=np.float64)
        if tolerance[v] > 0:
            candidate_tolerance = tolerance[candidates]
            eligible = candidate_tolerance > 0
            inverse_sum = np.zeros(len(candidates), dtype=np.float64)
            inverse_sum[eligible] = 1.0 / tolerance[v] + 1.0 / candidate_tolerance[eligible]
            similarity = np.full(len(candidates), -np.inf, dtype=np.float64)
            similarity[eligible & (distances == 0)] = 0.0
            nonzero = eligible & (distances > 0)
            similarity[nonzero] = -0.5 * inverse_sum[nonzero] * distances[nonzero]
            if beta1 == 0:
                scores = np.where(eligible, 0.0, -np.inf)
            else:
                scores = beta1 * similarity
            if beta2 != 0:
                scores = scores + beta2 * qtilde[candidates]
        finite = np.isfinite(scores)
        if not finite.any():
            weights[v] += allocation
            self_probability[v] = 1.0
            continue
        selected_scores = scores[finite]
        probability = np.exp(selected_scores - np.max(selected_scores))
        probability /= probability.sum()
        finite_nodes = candidates[finite]
        weights[finite_nodes] += allocation * probability
        own = np.flatnonzero(finite_nodes == v)
        self_probability[v] = float(probability[own[0]]) if len(own) else 0.0
    return weights, self_probability


def _map_rows_to_weights(rows: dict[str, np.ndarray], nodes: dict[str, np.ndarray],
                         node_weights: np.ndarray, future_indices: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray, dict]:
    train_mask = np.asarray(rows["train_mask"], dtype=bool)
    future_indices = np.asarray(future_indices, dtype=np.int64)
    if future_indices.shape != train_mask.shape:
        raise PolicyLearningError("future_indices and train_mask have inconsistent lengths")
    row_index = np.flatnonzero(train_mask & (future_indices >= 0)).astype(np.int64)
    if not len(row_index):
        raise PolicyLearningError("GSR row mapping has no train rows with valid future indices")
    data_trial_names = np.asarray(rows["trial_names"]).astype(str)
    data_row_trial = np.asarray(rows["row_trial"], dtype=np.int64)
    data_row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    node_trial_ids = np.asarray(nodes["trial"], dtype=np.int64)
    node_rows = np.asarray(nodes["row"], dtype=np.int64)
    node_trial_names = np.asarray(nodes["trial_names"]).astype(str)
    if np.any(data_row_trial < 0) or np.any(data_row_trial >= len(data_trial_names)):
        raise PolicyLearningError("rows.row_trial contains an invalid trial index")
    if np.any(node_trial_ids < 0) or np.any(node_trial_ids >= len(node_trial_names)):
        raise PolicyLearningError("nodes.trial contains an invalid trial index")
    node_names_by_index = node_trial_names[node_trial_ids]
    node_lookup: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in np.unique(node_names_by_index):
        indices = np.flatnonzero(node_names_by_index == name)
        order = indices[np.argsort(node_rows[indices], kind="stable")]
        if np.any(np.diff(node_rows[order]) == 0):
            raise PolicyLearningError(f"duplicate node rows in trial {name}")
        node_lookup[str(name)] = (node_rows[order], order)
    query_names = data_trial_names[data_row_trial[row_index]]
    mapped_nodes = np.empty(len(row_index), dtype=np.int64)
    offsets = np.empty(len(row_index), dtype=np.int64)
    first_node_before_count = 0
    for pos, global_row in enumerate(row_index):
        name = str(query_names[pos])
        if name not in node_lookup:
            raise PolicyLearningError(f"train trial {name!r} is absent from graph node trials")
        trial_node_rows, trial_node_indices = node_lookup[name]
        row = int(data_row_ids[global_row])
        slot = int(np.searchsorted(trial_node_rows, row, side="right") - 1)
        if slot < 0:
            slot = 0
            first_node_before_count += 1
        node = int(trial_node_indices[slot])
        mapped_nodes[pos] = node
        offsets[pos] = row - int(node_rows[node])
    row_weights = np.asarray(node_weights[mapped_nodes], dtype=np.float32)
    if not np.isfinite(row_weights).all() or np.any(row_weights < 0):
        raise PolicyLearningError("mapped row_weights are non-finite or negative")
    mapping_summary = {
        "row_minus_node_row": _distribution(offsets),
        "row_offset_at_least_5_count": int(np.count_nonzero(offsets >= 5)),
        "first_node_before_row_count": int(first_node_before_count),
        "mapped_node_count": int(len(mapped_nodes)),
    }
    return row_index, row_weights, mapping_summary


def _grade_summary(split: dict, rows: dict[str, np.ndarray], row_index: np.ndarray,
                   row_weights: np.ndarray) -> dict:
    grade_counts = split.get("grade_counts")
    if not isinstance(grade_counts, dict) or not {"Best", "Okay", "Worse"}.issubset(grade_counts):
        raise PolicyLearningError("split.json has no Best/Okay/Worse train trial groups")
    names = np.asarray(rows["trial_names"]).astype(str)
    row_trial = np.asarray(rows["row_trial"], dtype=np.int64)
    row_names = names[row_trial[row_index]]
    total_weight = float(np.sum(row_weights, dtype=np.float64))
    seen: set[str] = set()
    summary = {}
    for grade in ("Best", "Okay", "Worse"):
        trials = grade_counts[grade].get("train_trials")
        if not isinstance(trials, list):
            raise PolicyLearningError(f"split.json grade {grade} has no train_trials list")
        trial_set = {str(name) for name in trials}
        if seen.intersection(trial_set):
            raise PolicyLearningError("split.json train grade trial groups overlap")
        seen.update(trial_set)
        mask = np.isin(row_names, list(trial_set))
        weight_sum = float(np.sum(row_weights[mask], dtype=np.float64))
        count = int(mask.sum())
        summary[grade] = {
            "train_trial_count": len(trial_set), "row_count": count,
            "row_fraction": count / len(row_index), "weight_sum": weight_sum,
            "weight_sum_fraction": weight_sum / total_weight if total_weight > 0 else None,
        }
    if set(row_names) != seen:
        missing = sorted(set(row_names) - seen)
        extra = sorted(seen - set(row_names))
        raise PolicyLearningError(f"split grade groups do not match GSR row trials; missing={missing[:8]} extra={extra[:8]}")
    return summary


def _guard_output_directory(directory: Path, marker: Path) -> None:
    if directory.exists() and not marker.is_file():
        contents = sorted(str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file())
        raise PolicyLearningError(
            f"incomplete {directory.name} output exists without done marker {marker}; files={contents[:100]}"
        )


def _resolve_inputs() -> tuple[list[Path], dict[str, Path]]:
    root = DERIVED_ROOT.resolve()
    data_root = Path("/home/yjw/data").resolve()
    if not root.is_relative_to(data_root):
        raise PolicyLearningError(f"DERIVED_ROOT must resolve below /home/yjw/data, got {root}")
    paths = {
        "nodes": NODES, "features": ALIGN_FEATURES, "D": ALIGN_TOLERANCE,
        "align_done": ALIGN_DONE, "node_cost": NODE_COST, "node_cost_done": NODE_COST_DONE,
        "rows": ROWS, "cmd_targets": CMD_TARGETS, "split": SPLIT,
    }
    return list(paths.values()), paths


def _preflight_required_assets() -> None:
    root = DERIVED_ROOT.resolve()
    data_root = Path("/home/yjw/data").resolve()
    if not root.is_relative_to(data_root):
        raise PolicyLearningError(f"DERIVED_ROOT must resolve below /home/yjw/data, got {root}")
    from . import v3_stages

    token_path = v3_stages._head_tokens_path()
    required = [
        NODES, ALIGN_FEATURES, ALIGN_TOLERANCE, ALIGN_DONE, NODE_COST, NODE_COST_DONE,
        SPLIT, ROWS, V2_ROOT / "norm.npz", CMD_TARGETS, V3_ROOT / "norm_cmd.npz",
        V3_ROOT / "cmd_targets.done.json", V3_ROOT / "head_cache.done.json",
        V3_ROOT / "head_tokens.done.json", V3_ROOT / "head_cache/views.npy",
        V3_ROOT / "head_cache/frames.npz", V3_ROOT / "head_cache/row_frame.npy",
        V3_ROOT / "head_cache/summary.json", V3_ROOT / "head_tokens/summary.json", token_path,
        V3_ROOT / "bc_v3.done.json", V3_ROOT / "bc/summary.json",
        *(V3_ROOT / "bc" / f"ema_{step}.pt" for step in (25_000, 50_000, 75_000, 100_000)),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"GSR v3 required read-only inputs are missing: {missing}")
    resolved_token = token_path.resolve()
    if not resolved_token.is_relative_to(root):
        raise PolicyLearningError(f"head token cache must be on the internal derived disk, got {resolved_token}")


def run_labels_gsr() -> dict:
    if BOOST_DATASET != "gray" or not GC_OBJ_ONLY:
        raise PolicyLearningError("labels_gsr requires BOOST_DATASET=gray BOOST_GRAY_VARIANT=combined")
    _preflight_required_assets()
    inputs, _ = _resolve_inputs()
    marker = V3_ROOT / f"{LABEL_STAGE}.done.json"
    _guard_output_directory(LABELS_GSR, marker)
    config = {
        "rule": "GSR Algorithm 1 retrieval", "beta1": BETA1, "beta2": BETA2,
        "K": K, "allocation": ALLOCATION,
        "feature": "dual_nolw/align/graph/features.npy",
        "tolerance": "dual_nolw/align/graph/D.npy",
        "node_cost": "dual_nolw/a1.5/graph/node_cost.npy",
    }
    outputs = [LABELS_GSR / name for name in (
        "row_index.npy", "row_weights.npy", "node_weights.npy", "qtilde.npy",
        "neighbors.npy", "summary.json",
    )]
    if marker.is_file():
        missing_outputs = [str(path) for path in outputs if not path.is_file()]
        if missing_outputs:
            raise PolicyLearningError(f"{LABEL_STAGE} done marker exists but outputs are missing: {missing_outputs}")
    input_sha_manifest, input_sha = stage_hash(inputs)
    started, stage_input_sha, config_sha, done = stage_start(
        LABEL_STAGE, inputs, config, outputs, marker_root=V3_ROOT)
    if input_sha != stage_input_sha:
        raise PolicyLearningError("labels_gsr input hash changed during stage preflight")
    if done is not None:
        return {"stage": LABEL_STAGE, "skipped": True, **done["result"]}

    nodes_saved = np.load(NODES, allow_pickle=False)
    nodes = {key: nodes_saved[key].copy() for key in nodes_saved.files}
    features32 = np.load(ALIGN_FEATURES, mmap_mode="r", allow_pickle=False)
    tolerance = np.asarray(np.load(ALIGN_TOLERANCE, mmap_mode="r", allow_pickle=False), dtype=np.float64)
    node_cost = np.asarray(np.load(NODE_COST, mmap_mode="r", allow_pickle=False), dtype=np.float64)
    node_count = len(nodes["trial"])
    if features32.ndim != 2 or features32.shape != (node_count, 128):
        raise PolicyLearningError(f"GSR feature shape must be ({node_count}, 128), got {features32.shape}")
    if tolerance.shape != (node_count,) or node_cost.shape != (node_count,):
        raise PolicyLearningError(
            f"GSR graph vector lengths differ from node count {node_count}: D={tolerance.shape}, C={node_cost.shape}"
        )
    if not np.isfinite(features32).all():
        raise PolicyLearningError("GSR align features contain non-finite values")
    if not np.isfinite(tolerance).all() or np.any(tolerance < 0):
        raise PolicyLearningError("GSR tolerance contains non-finite or negative values")
    if np.isnan(node_cost).any() or np.any(node_cost[np.isfinite(node_cost)] < 0):
        raise PolicyLearningError("GSR node_cost contains NaN or negative values")
    features = np.asarray(features32, dtype=np.float64)
    trial_ids = np.asarray(nodes["trial"], dtype=np.int64)
    node_rows = np.asarray(nodes["row"], dtype=np.int64)
    qtilde, infinite_successor_cost_count = _compute_qtilde(trial_ids, node_rows, node_cost)
    neighbors = _nearest_neighbors(features, K)
    node_weights, self_probability = _compute_node_weights(
        features, tolerance, qtilde, neighbors,
        beta1=BETA1, beta2=BETA2, allocation=ALLOCATION,
    )
    expected_weight_sum = ALLOCATION * node_count
    relative_weight_sum_error = abs(float(np.sum(node_weights, dtype=np.float64)) - expected_weight_sum) / expected_weight_sum
    if (not np.isfinite(node_weights).all() or np.any(node_weights < 0)
            or relative_weight_sum_error > 1e-9):
        raise PolicyLearningError(
            f"GSR K1 failed: sum={np.sum(node_weights):.16g}, expected={expected_weight_sum}, "
            f"relative_error={relative_weight_sum_error:.3g}"
        )
    rows_saved = np.load(ROWS, allow_pickle=False)
    rows = {key: rows_saved[key] for key in rows_saved.files}
    cmd = np.load(CMD_TARGETS, allow_pickle=False)
    row_index, row_weights, mapping_summary = _map_rows_to_weights(
        rows, nodes, node_weights, cmd["future_indices"])
    if (len(row_weights) != len(row_index) or not np.isfinite(row_weights).all()
            or np.any(row_weights < 0)):
        raise PolicyLearningError("GSR K2 failed: row_weights are invalid")
    if not np.array_equal(row_index, np.flatnonzero(rows["train_mask"] & (cmd["future_indices"] >= 0))):
        raise PolicyLearningError("GSR row_index differs from BC valid_rows")
    split = read_json(SPLIT)
    by_grade = _grade_summary(split, rows, row_index, row_weights)
    phases = np.asarray(rows["phase"], dtype=np.int64)[row_index]
    phase_weight_means = {}
    for phase in (0, 1, 2):
        selected = row_weights[phases == phase]
        phase_weight_means[str(phase)] = {
            "row_count": int(len(selected)),
            "mean_row_weight": float(np.mean(selected, dtype=np.float64)) if len(selected) else None,
        }
    summary = {
        "stage": LABEL_STAGE, "settings": config,
        "inputs": {"sha256": input_sha_manifest, "aggregate_sha256": input_sha},
        "node_count": int(node_count), "row_count": int(len(row_index)), "K1_pass": True, "K2_pass": True,
        "node_weights": _distribution(node_weights),
        "node_weights_below_0_01_fraction": float(np.mean(node_weights < 0.01)),
        "self_assignment_probability_mean": float(np.mean(self_probability)),
        "qtilde": {
            "p5": _quantile_extended(qtilde, 5.0),
            "p50": _quantile_extended(qtilde, 50.0),
            "p95": _quantile_extended(qtilde, 95.0),
            "infinite_successor_cost_count": int(infinite_successor_cost_count),
        },
        "zero_tolerance_node_count": int(np.count_nonzero(tolerance == 0)),
        "grade_rows_and_weight_mass": by_grade,
        "phase_mean_row_weights": phase_weight_means,
        "row_mapping": mapping_summary,
        "node_weight_sum": float(np.sum(node_weights, dtype=np.float64)),
        "node_weight_sum_expected": float(expected_weight_sum),
        "node_weight_sum_relative_error": float(relative_weight_sum_error),
        "seconds": time.perf_counter() - started,
    }
    LABELS_GSR.mkdir(parents=True, exist_ok=False)
    values = {
        "row_index.npy": row_index.astype(np.int64, copy=False),
        "row_weights.npy": row_weights.astype(np.float32, copy=False),
        "node_weights.npy": node_weights.astype(np.float64, copy=False),
        "qtilde.npy": qtilde.astype(np.float64, copy=False),
        "neighbors.npy": neighbors.astype(np.int64, copy=False),
    }
    for name, value in values.items():
        with (LABELS_GSR / name).open("xb") as stream:
            np.save(stream, value, allow_pickle=False)
    json_once(LABELS_GSR / "summary.json", summary)
    return finish_stage(LABEL_STAGE, stage_input_sha, config_sha, outputs, summary, marker_root=V3_ROOT)


def run_gsr_v3() -> dict:
    if BOOST_DATASET != "gray" or not GC_OBJ_ONLY:
        raise PolicyLearningError("gsr_v3 requires BOOST_DATASET=gray BOOST_GRAY_VARIANT=combined")
    _preflight_required_assets()
    root = DERIVED_ROOT.resolve()
    if not root.is_relative_to(Path("/home/yjw/data").resolve()):
        raise PolicyLearningError(f"DERIVED_ROOT must resolve below /home/yjw/data, got {root}")
    marker = V3_ROOT / f"{TRAIN_STAGE}.done.json"
    _guard_output_directory(OUTPUT_DIR, marker)
    if marker.is_file():
        expected_outputs = [OUTPUT_DIR / f"ema_{step}.pt" for step in (25_000, 50_000, 75_000, 100_000)]
        expected_outputs.append(OUTPUT_DIR / "summary.json")
        missing_outputs = [str(path) for path in expected_outputs if not path.is_file()]
        if missing_outputs:
            raise PolicyLearningError(f"{TRAIN_STAGE} done marker exists but outputs are missing: {missing_outputs}")
    return _train_gsr()


def _train_gsr() -> dict:
    from . import v3_stages

    return v3_stages._train_v3(
        "bc", row_weights_dir=LABELS_GSR, output_dir=OUTPUT_DIR,
        stage_name=TRAIN_STAGE, marker_root=V3_ROOT,
    )
