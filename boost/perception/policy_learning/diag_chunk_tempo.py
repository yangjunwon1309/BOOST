from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from boost.perception.dataset_config import ANALYSIS_ROOT, GC_OBJ_ONLY, report_path
from . import readout_pack, v3_gc_obj, v3_stages
from .common import PolicyLearningError, read_json
from .flow_model import ConditionalFlowVectorField, flow_sample
from .v2_absolute import transform_from_absolute
from .v3_common import V1_ROOT, V2_ROOT, V3_ROOT, finish_stage, stage_start
from .v3_head import HeadTokenPool


ROWS = V2_ROOT / "data/rows.npz"
NORM = V2_ROOT / "norm.npz"
CMD = V3_ROOT / "cmd_targets.npz"
CMD_NORM = V3_ROOT / "norm_cmd.npz"
NODES = V1_ROOT / "graph_train/nodes.npz"
NODE_COST = V1_ROOT / "dual_nolw/a1.5/graph/node_cost.npy"
SPLIT = V1_ROOT / "split.json"
LABELS = V3_ROOT / "labels_cmd"
LABEL_OBJ = v3_gc_obj.LABEL_OBJ_DIR
READOUT = readout_pack.READOUT_DIR
BC_CHECKPOINT = V3_ROOT / "bc/ema_100000.pt"
GC_OBJ_CHECKPOINT = v3_gc_obj.GC_OBJ_DIR / "ema_100000.pt"
OUTPUT_DIR = V3_ROOT / "diag_chunk_tempo"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"
FIGURE_DIR = ANALYSIS_ROOT / "chunk_tempo"
REPORT_PATH = report_path("boost_gray_chunk_tempo.md")

LABEL_FILES = ("row_index.npy", "goals.npy", "weights.npy", "energy.npy",
               "candidate_ids.npy", "map_weights.npy", "map_slot.npy")
TEMPERATURES = (1.0, 5.0, 25.0, float("inf"))
NOISE_SCALES = (0.5, 1.0)
NOISE_SAMPLES = 16
SAMPLE_COUNT = 1 + len(NOISE_SCALES) * NOISE_SAMPLES
ROW_SECONDS = 0.04
WAYPOINT_ROWS = 5
CHUNK_WAYPOINTS = 5


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _phase_stats(values: np.ndarray, phases: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    phases = np.asarray(phases, dtype=np.int64).reshape(-1)
    if len(values) != len(phases):
        raise ValueError(f"phase summary shape mismatch: {len(values)} vs {len(phases)}")
    result = {}
    for phase in (0, 1, 2):
        selected = values[(phases == phase) & np.isfinite(values)]
        result[str(phase)] = {
            "count": int(len(selected)),
            "p50": float(np.percentile(selected, 50)) if len(selected) else None,
            "p90": float(np.percentile(selected, 90)) if len(selected) else None,
        }
    return result


def _phase_fraction(flags: np.ndarray, phases: np.ndarray,
                    excluded: np.ndarray | None = None) -> dict:
    flags = np.asarray(flags, dtype=bool).reshape(-1)
    phases = np.asarray(phases, dtype=np.int64).reshape(-1)
    excluded = np.zeros(len(flags), dtype=bool) if excluded is None else np.asarray(excluded, dtype=bool).reshape(-1)
    if len(flags) != len(phases) or len(flags) != len(excluded):
        raise ValueError("phase fraction input lengths differ")
    output = {}
    for phase in (0, 1, 2):
        select = phases == phase
        valid = select & ~excluded
        output[str(phase)] = {
            "pair_count": int(np.count_nonzero(select)),
            "valid_count": int(np.count_nonzero(valid)),
            "excluded_count": int(np.count_nonzero(select & excluded)),
            "reversed_count": int(np.count_nonzero(flags & valid)),
            "fraction": float(np.mean(flags[valid])) if np.any(valid) else None,
        }
    return output


def _summary_stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    return {"count": int(len(values)),
            "p50": float(np.percentile(values, 50)) if len(values) else None,
            "p90": float(np.percentile(values, 90)) if len(values) else None}


def _temperature_weights(energy: np.ndarray, temperature: float) -> np.ndarray:
    values = np.asarray(energy, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"energy must have shape (N,S), got {values.shape}")
    finite = np.isfinite(values)
    if np.any(~finite.all(axis=1) & ~finite.any(axis=1)):
        raise ValueError("each row must have at least one finite energy")
    result = np.zeros_like(values, dtype=np.float64)
    if np.isinf(temperature):
        result[finite] = 1.0
        result /= result.sum(axis=1, keepdims=True)
    elif not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be positive or infinity, got {temperature}")
    else:
        logits = np.where(finite, -values / temperature, -np.inf)
        maxima = np.max(logits, axis=1, keepdims=True)
        exponents = np.where(finite, np.exp(logits - maxima), 0.0)
        result = exponents / exponents.sum(axis=1, keepdims=True)
    return result


def _validate_initial(initial: np.ndarray | torch.Tensor, row_count: int,
                      sample_count: int, action_dim: int = 50) -> None:
    shape = tuple(initial.shape)
    expected = (int(row_count), int(sample_count), int(action_dim))
    if shape != expected:
        raise ValueError(f"initial must have shape {expected}, got {shape}")
    if isinstance(initial, torch.Tensor):
        finite = bool(torch.isfinite(initial).all())
    else:
        finite = bool(np.isfinite(np.asarray(initial)).all())
    if not finite:
        raise ValueError("initial contains non-finite values")


def _pad_positions(poses: np.ndarray, offset_m: np.ndarray) -> np.ndarray:
    values = np.asarray(poses, dtype=np.float64)
    transforms = transform_from_absolute(values)
    points_m = transforms[..., :3, 3] + np.einsum(
        "...ij,j->...i", transforms[..., :3, :3], np.asarray(offset_m, dtype=np.float64))
    return points_m * 1000.0


def _lengths_from_pads(pads_mm: np.ndarray) -> np.ndarray:
    values = np.asarray(pads_mm, dtype=np.float64)
    if values.shape[-2:] != (CHUNK_WAYPOINTS, 3):
        raise ValueError(f"pad chunks must end in (5,3), got {values.shape}")
    return np.linalg.norm(np.diff(values, axis=-2), axis=-1).sum(axis=-1)


def _metrics_from_pads(pads_mm: np.ndarray, measured_mm: np.ndarray,
                       demo_length_mm: np.ndarray) -> dict[str, np.ndarray | int]:
    pads = np.asarray(pads_mm, dtype=np.float64)
    measured = np.asarray(measured_mm, dtype=np.float64)
    demo_length = np.asarray(demo_length_mm, dtype=np.float64).reshape(-1)
    lengths = _lengths_from_pads(pads)
    lead = np.linalg.norm(pads[..., 0, :] - measured, axis=-1)
    valid = np.isfinite(demo_length) & (demo_length >= 10.0)
    ratio = np.full(lengths.shape, np.nan, dtype=np.float64)
    ratio[valid] = lengths[valid] / demo_length[valid]
    return {"length_mm": lengths, "lead_mm": lead, "speed_ratio": ratio,
            "demo_below_10mm_count": int(np.count_nonzero(np.isfinite(demo_length) & (demo_length < 10.0)))}


def _chunk_metrics(chunks: np.ndarray, measured_mm: np.ndarray,
                   demo_length_mm: np.ndarray, offset_m: np.ndarray) -> tuple[dict, np.ndarray]:
    pads = _pad_positions(chunks, offset_m)
    return _metrics_from_pads(pads, measured_mm, demo_length_mm), pads


def _linear_pad_at(pads: np.ndarray, row_offsets: np.ndarray, query_offset: float) -> np.ndarray:
    points = np.asarray(pads, dtype=np.float64)
    offsets = np.asarray(row_offsets, dtype=np.float64)
    if query_offset < offsets[0] - 1e-9 or query_offset > offsets[-1] + 1e-9:
        raise ValueError("query offset lies outside the predicted chunk")
    return np.asarray([np.interp(query_offset, offsets, points[:, axis]) for axis in range(3)])


def _jump_values(pad_a: np.ndarray, pad_b: np.ndarray, delta: int,
                 start_offset: int) -> np.ndarray:
    """Compare replanned waypoints at the same absolute row offsets."""
    a = np.asarray(pad_a, dtype=np.float64)
    b = np.asarray(pad_b, dtype=np.float64)
    if a.shape != b.shape or a.shape[-2:] != (CHUNK_WAYPOINTS, 3):
        raise ValueError(f"jump chunks must have equal (...,5,3) shape, got {a.shape}, {b.shape}")
    offsets = start_offset + WAYPOINT_ROWS * np.arange(CHUNK_WAYPOINTS)
    rows = int(delta) + offsets
    valid = (rows >= offsets[0]) & (rows <= offsets[-1])
    if not np.any(valid):
        return np.full(a.shape[:-2], np.nan, dtype=np.float64)
    flat_a = a.reshape(-1, CHUNK_WAYPOINTS, 3)
    flat_b = b.reshape(-1, CHUNK_WAYPOINTS, 3)
    output = np.empty(len(flat_a), dtype=np.float64)
    for index, (chunk_a, chunk_b) in enumerate(zip(flat_a, flat_b, strict=True)):
        expected = np.stack([_linear_pad_at(chunk_a, offsets, float(row)) for row in rows[valid]])
        output[index] = np.linalg.norm(chunk_b[valid] - expected, axis=-1).mean()
    return output.reshape(a.shape[:-2])


def _reversal_flags(pad_a: np.ndarray, pad_b: np.ndarray,
                    measured_a: np.ndarray, measured_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(pad_a, dtype=np.float64)
    b = np.asarray(pad_b, dtype=np.float64)
    ma = np.asarray(measured_a, dtype=np.float64)
    mb = np.asarray(measured_b, dtype=np.float64)
    nearest_a = np.argmin(np.linalg.norm(a - ma[..., None, :], axis=-1), axis=-1)
    nearest_b = np.argmin(np.linalg.norm(b - mb[..., None, :], axis=-1), axis=-1)
    selected_a = np.minimum(nearest_a + 1, CHUNK_WAYPOINTS - 1)
    selected_b = np.minimum(nearest_b + 1, CHUNK_WAYPOINTS - 1)
    vector_a = a[np.arange(len(a)), selected_a] - ma
    vector_b = b[np.arange(len(b)), selected_b] - mb
    norm_a = np.linalg.norm(vector_a, axis=-1)
    norm_b = np.linalg.norm(vector_b, axis=-1)
    valid = (norm_a >= 5.0) & (norm_b >= 5.0)
    cosine = np.zeros(len(a), dtype=np.float64)
    cosine[valid] = np.sum(vector_a[valid] * vector_b[valid], axis=-1) / (norm_a[valid] * norm_b[valid])
    reversed_direction = valid & (cosine < np.cos(np.deg2rad(120.0)))
    return reversed_direction, ~valid


def _sample_noise(row_count: int, *, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((row_count, len(NOISE_SCALES), NOISE_SAMPLES, 50), dtype=np.float32)
    result = np.zeros((row_count, SAMPLE_COUNT, 50), dtype=np.float32)
    for scale_index, scale in enumerate(NOISE_SCALES):
        lo = 1 + scale_index * NOISE_SAMPLES
        result[:, lo:lo + NOISE_SAMPLES] = eps[:, scale_index] * np.float32(scale)
    return result


def _load_labels(label_dir: Path) -> dict[str, np.ndarray]:
    missing = [str(label_dir / name) for name in LABEL_FILES if not (label_dir / name).is_file()]
    if missing:
        raise PolicyLearningError(f"diagnostic label inputs are missing: {missing}")
    return {name.removesuffix(".npy"): np.load(label_dir / name, mmap_mode="r", allow_pickle=False)
            for name in LABEL_FILES}


def _label_temperature_metrics(labels: dict[str, np.ndarray], rows: dict[str, np.ndarray],
                               cmd: dict[str, np.ndarray], cmd_norm: dict[str, np.ndarray],
                               offset_m: np.ndarray, label_name: str) -> dict:
    row_index = np.asarray(labels["row_index"], dtype=np.int64)
    phases = np.asarray(rows["phase"][row_index], dtype=np.int64)
    demo_chunks = cmd["chunks"][row_index]
    demo_pads = _pad_positions(demo_chunks, offset_m)
    demo_lengths = _lengths_from_pads(demo_pads)
    measured_pose = np.concatenate((rows["hand_p"][row_index], rows["hand_r6"][row_index],
                                    np.zeros((len(row_index), 1))), axis=1)
    measured = _pad_positions(measured_pose, offset_m)
    goals = labels["goals"]
    energy = labels["energy"]
    saved_weights = labels["weights"]
    temperatures = {}
    max_t1_difference = 0.0
    row_block = 512
    for temperature in TEMPERATURES:
        fields = {key: [] for key in ("expected_length_mm", "expected_speed_ratio", "expected_lead_mm",
                                      "n_eff", "label_width_mm")}
        for lo in range(0, len(row_index), row_block):
            hi = min(len(row_index), lo + row_block)
            e = np.asarray(energy[lo:hi], dtype=np.float64)
            weight = _temperature_weights(e, temperature)
            if temperature == 1.0:
                max_t1_difference = max(max_t1_difference,
                                        float(np.max(np.abs(weight - np.asarray(saved_weights[lo:hi], dtype=np.float64)))))
            normalized_goals = np.asarray(goals[lo:hi], dtype=np.float64).reshape(hi - lo, 65, 5, 10)
            active_slots = np.isfinite(e)
            for local in range(hi - lo):
                first_active = int(np.flatnonzero(active_slots[local])[0])
                normalized_goals[local, ~active_slots[local]] = normalized_goals[local, first_active]
            physical_goals = normalized_goals * cmd_norm["cmd_std"][None, None, None, :] + cmd_norm["cmd_mean"][None, None, None, :]
            goal_pads = _pad_positions(physical_goals, offset_m)
            slot_lengths = _lengths_from_pads(goal_pads)
            expected_length = np.sum(weight * slot_lengths, axis=1)
            valid_demo = demo_lengths[lo:hi] >= 10.0
            slot_ratios = np.full(slot_lengths.shape, np.nan, dtype=np.float64)
            slot_ratios[valid_demo] = slot_lengths[valid_demo] / demo_lengths[lo:hi][valid_demo, None]
            expected_ratio = np.sum(np.where(np.isfinite(slot_ratios), weight * slot_ratios, 0.0), axis=1)
            expected_ratio[~valid_demo] = np.nan
            slot_lead = np.linalg.norm(goal_pads[:, :, 0] - measured[lo:hi, None, :], axis=-1)
            expected_lead = np.sum(weight * slot_lead, axis=1)
            expected_normalized = np.einsum("bs,bswd->bwd", weight, normalized_goals, optimize=True)
            expected_physical = expected_normalized * cmd_norm["cmd_std"][None, None, :] + cmd_norm["cmd_mean"][None, None, :]
            expected_pads = _pad_positions(expected_physical, offset_m)
            per_slot_width = np.linalg.norm(goal_pads - expected_pads[:, None], axis=-1).mean(axis=-1)
            width = np.sum(weight * per_slot_width, axis=1)
            n_eff = 1.0 / np.maximum(np.sum(weight * weight, axis=1), 1e-300)
            for key, value in (("expected_length_mm", expected_length),
                               ("expected_speed_ratio", expected_ratio),
                               ("expected_lead_mm", expected_lead),
                               ("n_eff", n_eff), ("label_width_mm", width)):
                fields[key].append(np.asarray(value, dtype=np.float64))
        packed = {key: np.concatenate(parts) for key, parts in fields.items()}
        temperatures["inf" if np.isinf(temperature) else str(int(temperature))] = {
            key: _phase_stats(value, phases) for key, value in packed.items()
        }
    if max_t1_difference > 1e-5:
        raise PolicyLearningError(
            f"{label_name} T=1 weights differ from saved weights: max abs {max_t1_difference:.9g} > 1e-5")
    return {"temperatures": temperatures, "t1_max_abs_weight_difference": max_t1_difference,
            "row_count": int(len(row_index)), "phase_counts": {str(p): int(np.count_nonzero(phases == p)) for p in (0, 1, 2)}}


def _assert_shared_label_structure(labels: dict[str, np.ndarray], labels_obj: dict[str, np.ndarray]) -> None:
    shared = ("row_index", "weights", "energy", "candidate_ids", "map_weights", "map_slot")
    for key in shared:
        left, right = np.asarray(labels[key]), np.asarray(labels_obj[key])
        if left.shape != right.shape:
            raise PolicyLearningError(f"GC and GC-obj {key} shapes differ: {left.shape} vs {right.shape}")
        for lo in range(0, len(left), 4096):
            hi = min(len(left), lo + 4096)
            if not np.array_equal(left[lo:hi], right[lo:hi]):
                raise PolicyLearningError(f"GC and GC-obj shared {key} differs in rows {lo}:{hi}")
    if np.asarray(labels["goals"]).shape != np.asarray(labels_obj["goals"]).shape:
        raise PolicyLearningError("GC and GC-obj goal tensor shapes differ")


def _label_l1_metrics(labels: dict[str, np.ndarray], rows: dict[str, np.ndarray],
                      cmd: dict[str, np.ndarray], cmd_norm: dict[str, np.ndarray],
                      offset_m: np.ndarray) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    row_index = np.asarray(labels["row_index"], dtype=np.int64)
    count = len(row_index)
    phases = np.asarray(rows["phase"][row_index], dtype=np.int64)
    demo_chunks = cmd["chunks"][row_index]
    demo_pads = _pad_positions(demo_chunks, offset_m)
    demo_length = _lengths_from_pads(demo_pads)
    measured_pose = np.concatenate((rows["hand_p"][row_index], rows["hand_r6"][row_index],
                                    np.zeros((count, 1))), axis=1)
    measured = _pad_positions(measured_pose, offset_m)
    result: dict[str, dict[str, np.ndarray]] = {
        "gc_label_map": {key: np.full(count, np.nan) for key in ("length_mm", "lead_mm", "speed_ratio")},
        "gc_label_expected": {key: np.full(count, np.nan) for key in ("length_mm", "lead_mm", "speed_ratio")},
    }
    for lo in range(0, count, 512):
        hi = min(count, lo + 512)
        normalized = np.asarray(labels["goals"][lo:hi], dtype=np.float64).reshape(hi - lo, 65, 5, 10)
        physical = normalized * cmd_norm["cmd_std"][None, None, None, :] + cmd_norm["cmd_mean"][None, None, None, :]
        weights = np.asarray(labels["weights"][lo:hi], dtype=np.float64)
        best_slot = np.argmax(weights, axis=1)
        row_pos = np.arange(hi - lo)
        map_pose = physical[row_pos, best_slot]
        expected_pose = np.einsum("bs,bswd->bwd", weights, physical, optimize=True)
        for name, poses in (("gc_label_map", map_pose), ("gc_label_expected", expected_pose)):
            metrics, _ = _chunk_metrics(poses, measured[lo:hi], demo_length[lo:hi], offset_m)
            for key in result[name]:
                result[name][key][lo:hi] = metrics[key]
    packed = {
        "self_demo": _metrics_from_pads(demo_pads, measured, demo_length),
        "gc_label_map": result["gc_label_map"],
        "gc_label_expected": result["gc_label_expected"],
    }
    future = np.asarray(cmd["future_indices"], dtype=np.int64)[row_index]
    valid_future = future >= 0
    target_chunks = cmd["chunks"][future[valid_future]]
    target_pads = _pad_positions(target_chunks, offset_m)
    target_lengths = _lengths_from_pads(target_pads)
    target_result = _metrics_from_pads(target_pads, measured[valid_future], target_lengths)
    packed["bc_goal"] = target_result
    phase_result = {}
    for source, metrics in packed.items():
        selected_phases = phases[valid_future] if source == "bc_goal" else phases
        phase_result[source] = {key: _phase_stats(np.asarray(value), selected_phases)
                                for key, value in metrics.items() if key != "demo_below_10mm_count"}
        if "demo_below_10mm_count" in metrics:
            excluded_count = int(metrics["demo_below_10mm_count"])
        else:
            excluded_count = int(np.count_nonzero(np.isfinite(demo_length) & (demo_length < 10.0)))
        phase_result[source]["demo_below_10mm_count"] = excluded_count
    plot_lengths = {source: {"length_mm": np.asarray(metrics["length_mm"], dtype=np.float64),
                             "phase": (phases[valid_future] if source == "bc_goal" else phases)}
                    for source, metrics in packed.items()}
    return phase_result, plot_lengths


def _candidate_l2_metrics(labels: dict[str, np.ndarray], rows: dict[str, np.ndarray],
                          nodes: dict[str, np.ndarray], node_cost: np.ndarray) -> dict:
    row_index = np.asarray(labels["row_index"], dtype=np.int64)
    phases = np.asarray(rows["phase"][row_index], dtype=np.int64)
    count = len(row_index)
    candidate_ids = labels["candidate_ids"]
    energy = labels["energy"]
    weights = labels["weights"]
    map_weights = labels["map_weights"]
    map_slot = labels["map_slot"]
    node_rows = np.asarray(nodes["row"], dtype=np.int64)
    node_names = np.asarray(nodes["trial_names"]).astype(str)[np.asarray(nodes["trial"], dtype=np.int64)]
    data_names = np.asarray(rows["trial_names"]).astype(str)
    data_trial_by_name = {str(name): index for index, name in enumerate(data_names)}
    query_trials = np.asarray(rows["row_trial"][row_index], dtype=np.int64)
    query_names = data_names[query_trials]
    query_row_ids = np.asarray(rows["row_ids"][row_index], dtype=np.int64)
    trial_sizes = np.asarray(rows["trial_sizes"], dtype=np.int64)
    denominator = trial_sizes[query_trials] - query_row_ids

    row_values = {name: np.full(count, np.nan, dtype=np.float64) for name in (
        "energy_gap", "node_cost_range", "max_weight", "n_eff", "map_weight",
        "top_remaining_ratio", "top_trial_length_ratio")}
    row_values.update({name: np.zeros(count, dtype=np.float64) for name in (
        "map_heavy", "top_is_map", "top_same_trial", "top_other_trial")})
    same_offsets: list[list[float]] = [[], [], []]
    same_seconds: list[list[float]] = [[], [], []]
    for lo in range(0, count, 4096):
        hi = min(count, lo + 4096)
        e = np.asarray(energy[lo:hi], dtype=np.float64)
        w = np.asarray(weights[lo:hi], dtype=np.float64)
        ids = np.asarray(candidate_ids[lo:hi], dtype=np.int64)
        lam = np.asarray(map_weights[lo:hi], dtype=np.float64)
        active = np.isfinite(e[:, :64])
        finite_all = np.isfinite(e)
        for local in range(hi - lo):
            global_label = lo + local
            finite_energy = e[local, finite_all[local]]
            if len(finite_energy) >= 2:
                row_values["energy_gap"][global_label] = np.partition(finite_energy, 1)[1] - np.min(finite_energy)
            active_ids = ids[local, active[local]]
            active_cost = np.asarray(node_cost[active_ids], dtype=np.float64)
            if len(active_cost):
                row_values["node_cost_range"][global_label] = np.max(active_cost) - np.min(active_cost)
            row_w = w[local]
            row_values["max_weight"][global_label] = np.max(row_w)
            row_values["n_eff"][global_label] = 1.0 / max(float(np.sum(row_w * row_w)), 1e-300)
            if bool(map_slot[global_label]):
                row_values["map_weight"][global_label] = row_w[64]
            row_values["map_heavy"][global_label] = float(bool(map_slot[global_label]) and row_w[64] >= 0.5)
            winner = int(np.argmax(row_w))
            if winner == 64:
                row_values["top_is_map"][global_label] = 1.0
                ratio_values = []
                for slot, node in enumerate(ids[local]):
                    if not active[local, slot]:
                        continue
                    den = denominator[global_label]
                    if den > 0:
                        trial_id = data_trial_by_name[str(node_names[node])]
                        ratio_values.append((float(lam[local, slot]),
                                             (int(trial_sizes[trial_id]) - int(node_rows[node])) / float(den)))
                if ratio_values:
                    total = sum(max(0.0, weight) for weight, _ in ratio_values)
                    if total > 0:
                        row_values["top_remaining_ratio"][global_label] = sum(
                            max(0.0, weight) * value for weight, value in ratio_values) / total
                valid_lam = np.asarray([max(0.0, float(lam[local, slot])) if active[local, slot] else 0.0
                                        for slot in range(64)], dtype=np.float64)
                lengths = np.asarray([trial_sizes[data_trial_by_name[str(node_names[node])]]
                                      for node, is_active in zip(ids[local], active[local], strict=True) if is_active],
                                     dtype=np.float64)
                if valid_lam.sum() > 0 and len(lengths) == np.count_nonzero(active[local]):
                    row_values["top_trial_length_ratio"][global_label] = float(
                        np.dot(valid_lam[active[local]], lengths) / valid_lam.sum() / trial_sizes[query_trials[global_label]])
            else:
                node = int(ids[local, winner])
                node_name = node_names[node]
                same = node_name == query_names[global_label]
                row_values["top_same_trial"][global_label] = float(same)
                row_values["top_other_trial"][global_label] = float(not same)
                den = denominator[global_label]
                trial_id = data_trial_by_name[str(node_name)]
                if den > 0:
                    row_values["top_remaining_ratio"][global_label] = (
                        int(trial_sizes[trial_id]) - int(node_rows[node])) / float(den)
                row_values["top_trial_length_ratio"][global_label] = (
                    float(trial_sizes[trial_id]) / float(trial_sizes[query_trials[global_label]]))
            for slot, node in enumerate(ids[local]):
                if active[local, slot] and node_names[node] == query_names[global_label]:
                    offset = float(node_rows[node] - query_row_ids[global_label])
                    phase = int(phases[global_label])
                    same_offsets[phase].append(offset)
                    same_seconds[phase].append(offset * ROW_SECONDS)
    summaries = {key: _phase_stats(values, phases) for key, values in row_values.items()
                 if key not in ("map_heavy", "top_is_map", "top_same_trial", "top_other_trial")}
    summaries["map_weight_ge_0_5_fraction"] = _phase_fraction(row_values["map_heavy"].astype(bool), phases)
    summaries["top_slot_type_fraction"] = {
        kind: _phase_fraction(row_values[key].astype(bool), phases)
        for kind, key in (("MAP", "top_is_map"), ("same_trial", "top_same_trial"), ("other_trial", "top_other_trial"))
    }
    summaries["same_trial_candidate_row_offset"] = {
        str(phase): {"rows": _summary_stats(np.asarray(same_offsets[phase])),
                     "seconds": _summary_stats(np.asarray(same_seconds[phase]))}
        for phase in (0, 1, 2)
    }
    summaries["map_slot_fraction"] = _phase_fraction(np.asarray(map_slot, dtype=bool), phases)
    summaries["finite_candidate_count"] = _phase_stats(np.asarray(np.isfinite(energy[:, :64]).sum(axis=1)), phases)
    return {"row_count": count, "by_metric": summaries}


def _part_l(rows: dict[str, np.ndarray], cmd: dict[str, np.ndarray], cmd_norm: dict[str, np.ndarray],
            nodes: dict[str, np.ndarray], node_cost: np.ndarray, offset_m: np.ndarray) -> dict:
    labels = _load_labels(LABELS)
    labels_obj = _load_labels(LABEL_OBJ)
    _assert_shared_label_structure(labels, labels_obj)
    print("diag_chunk_tempo Part L: verified GC-obj rows/weights/energy/candidates match labels_cmd", flush=True)
    gc_l1, gc_lengths = _label_l1_metrics(labels, rows, cmd, cmd_norm, offset_m)
    gc_obj_l1, gc_obj_lengths = _label_l1_metrics(labels_obj, rows, cmd, cmd_norm, offset_m)
    l1 = {"GC": gc_l1, "GC_obj": gc_obj_l1}
    l2 = _candidate_l2_metrics(labels, rows, nodes, node_cost)
    l3 = {
        "GC": _label_temperature_metrics(labels, rows, cmd, cmd_norm, offset_m, "GC"),
        "GC_obj": _label_temperature_metrics(labels_obj, rows, cmd, cmd_norm, offset_m, "GC-obj"),
    }
    plot_lengths = {
        "self_demo": gc_lengths["self_demo"], "bc_goal": gc_lengths["bc_goal"],
        "gc_label_map": gc_lengths["gc_label_map"],
        "gc_obj_label_map": gc_obj_lengths["gc_label_map"],
    }
    return {"L1_chunk_metrics": l1, "L2_weight_structure": l2, "L3_temperature": l3}, plot_lengths


def _make_condition(rows: dict[str, np.ndarray], selected: np.ndarray,
                    pooled_head: torch.Tensor, norm: dict[str, np.ndarray], policy: str,
                    device: torch.device) -> torch.Tensor:
    rest = torch.as_tensor(rows["states"][selected, 64:156], dtype=torch.float32, device=device)
    condition = torch.cat((pooled_head, rest), dim=1)
    if policy == "gc":
        z = np.asarray(rows["zhat_raw"][selected], dtype=np.float32)
        valid = np.asarray(rows["mprev"][selected], dtype=np.float32)
        zbar = np.where(valid[:, None] > 0,
                        (z - norm["z_mean"]) / norm["z_std"], 0.0).astype(np.float32)
        ztensor = torch.as_tensor(zbar, dtype=torch.float32, device=device)
        m = torch.as_tensor(valid[:, None], dtype=torch.float32, device=device)
        condition = torch.cat((condition, ztensor * m, m), dim=1)
    expected_dim = 220 if policy == "bc" else 228
    if condition.shape[1] != expected_dim:
        raise PolicyLearningError(f"{policy} condition has {condition.shape[1]} values; expected {expected_dim}")
    return condition


def _model_policy_key(policy_name: str) -> str:
    mapping = {"BC": "bc", "GC_obj": "gc"}
    try:
        return mapping[policy_name]
    except KeyError as exc:
        raise ValueError(f"unknown diagnostic policy name: {policy_name!r}") from exc


def _policy_chunks(policy: str, checkpoint: Path, rows: dict[str, np.ndarray],
                   indices: np.ndarray, initial: np.ndarray | torch.Tensor,
                   *, row_frame: np.ndarray | None = None, token_cache: np.ndarray | None = None,
                   device: torch.device | None = None, batch_rows: int = 64,
                   progress_prefix: str | None = None) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if policy not in ("bc", "gc"):
        raise ValueError(f"policy must be 'bc' or 'gc', got {policy!r}")
    if batch_rows < 1:
        raise ValueError("batch_rows must be positive")
    initial_array = np.asarray(initial.detach().cpu() if isinstance(initial, torch.Tensor) else initial,
                               dtype=np.float32)
    if initial_array.ndim != 3 or initial_array.shape[0] != len(indices) or initial_array.shape[2] != 50:
        raise ValueError(f"initial must have shape (len(indices),M,50), got {initial_array.shape}")
    _validate_initial(initial_array, len(indices), initial_array.shape[1])
    device = torch.device("cuda") if device is None else device
    if device.type == "cuda" and not torch.cuda.is_available():
        raise PolicyLearningError("diag_chunk_tempo inference requires CUDA")
    checkpoint = Path(checkpoint)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    pool = HeadTokenPool().to(device).eval()
    flow = ConditionalFlowVectorField(220 if policy == "bc" else 228, 50).to(device).eval()
    pool.load_state_dict(state["pool"], strict=True)
    flow.load_state_dict(state["flow"], strict=True)
    norm = v3_stages._load_npz(NORM)
    cmd_norm = v3_stages._load_npz(CMD_NORM)
    row_frame = np.load(v3_stages.HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False) if row_frame is None else row_frame
    token_cache = np.load(v3_stages._head_tokens_path(), mmap_mode="r", allow_pickle=False) if token_cache is None else token_cache
    if len(row_frame) != len(rows["states"]) or np.any(indices < 0) or np.any(indices >= len(row_frame)):
        raise PolicyLearningError("row_frame or selected inference rows have invalid indices")
    result = np.empty((len(indices), initial_array.shape[1], 5, 10), dtype=np.float32)
    with torch.no_grad():
        for lo in range(0, len(indices), batch_rows):
            hi = min(len(indices), lo + batch_rows)
            selected = indices[lo:hi]
            frame_indices = np.asarray(row_frame[selected], dtype=np.int64)
            token_batch = torch.from_numpy(v3_stages._read_cached_tokens_sorted(token_cache, frame_indices)).to(
                device=device, dtype=torch.float32)
            pooled = pool(token_batch)
            condition = _make_condition(rows, selected, pooled, norm, policy, device)
            sample_count = initial_array.shape[1]
            repeated_condition = condition[:, None, :].expand(-1, sample_count, -1).reshape(
                (hi - lo) * sample_count, -1)
            initial_block = torch.as_tensor(initial_array[lo:hi], dtype=torch.float32, device=device).reshape(
                (hi - lo) * sample_count, 50)
            normalized = flow_sample(flow, repeated_condition, steps=10, initial=initial_block)
            decoded = (normalized.cpu().numpy() * np.tile(cmd_norm["cmd_std"], 5) +
                       np.tile(cmd_norm["cmd_mean"], 5)).reshape(hi - lo, sample_count, 5, 10)
            result[lo:hi] = decoded.astype(np.float32)
            if progress_prefix and (hi == len(indices) or hi % 640 == 0):
                print(f"{progress_prefix} rows={hi}/{len(indices)}", flush=True)
    del state, token_cache, pool, flow
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _heldout_indices(rows: dict[str, np.ndarray], split: dict) -> np.ndarray:
    names = np.asarray(rows["trial_names"]).astype(str)
    row_trials = np.asarray(rows["row_trial"], dtype=np.int64)
    row_names = names[row_trials]
    held = np.isin(row_names, np.asarray(split["held_out_trials"]).astype(str))
    indices = np.flatnonzero(held)
    order = np.lexsort((np.asarray(rows["row_ids"])[indices], row_names[indices]))
    indices = indices[order]
    actual_names = set(row_names[indices].tolist())
    expected_names = set(np.asarray(split["held_out_trials"]).astype(str).tolist())
    if actual_names != expected_names:
        raise PolicyLearningError(
            f"held-out row trials differ from split: missing={sorted(expected_names-actual_names)}, "
            f"extra={sorted(actual_names-expected_names)}")
    return indices


def _pair_rows(indices: np.ndarray, rows: dict[str, np.ndarray], delta: int) -> tuple[np.ndarray, np.ndarray]:
    indices = np.asarray(indices, dtype=np.int64)
    row_to_local = {(int(rows["row_trial"][global_row]), int(rows["row_ids"][global_row])): local
                    for local, global_row in enumerate(indices)}
    left, right = [], []
    for local, global_row in enumerate(indices):
        key = (int(rows["row_trial"][global_row]), int(rows["row_ids"][global_row]) + int(delta))
        other = row_to_local.get(key)
        if other is not None:
            left.append(local)
            right.append(other)
    return np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)


def _pair_jump_report(pads: np.ndarray, measured: np.ndarray, phases: np.ndarray,
                      pairs: tuple[np.ndarray, np.ndarray], delta: int, start_offset: int) -> dict:
    left, right = pairs
    if not len(left):
        return {"J_mm": _phase_stats(np.empty(0), np.empty(0, dtype=np.int64)),
                "J_mm_overall": _summary_stats(np.empty(0)),
                "reversal_fraction": _phase_fraction(np.empty(0, dtype=bool), np.empty(0, dtype=np.int64)),
                "reversal_fraction_overall": None,
                "reversal_valid_count": 0, "reversal_excluded_short_vector_count": 0,
                "pair_count": 0}
    jump = _jump_values(pads[left], pads[right], delta, start_offset)
    reversed_direction, excluded = _reversal_flags(pads[left], pads[right], measured[left], measured[right])
    phase_pairs = np.asarray(phases, dtype=np.int64)[left]
    return {
        "J_mm": _phase_stats(jump, phase_pairs),
        "J_mm_overall": _summary_stats(jump),
        "reversal_fraction": _phase_fraction(reversed_direction, phase_pairs, excluded),
        "reversal_fraction_overall": (float(np.mean(reversed_direction[~excluded]))
                                       if np.any(~excluded) else None),
        "reversal_valid_count": int(np.count_nonzero(~excluded)),
        "reversal_excluded_short_vector_count": int(np.count_nonzero(excluded)),
        "reversal_count": int(np.count_nonzero(reversed_direction)),
        "pair_count": int(len(left)),
    }


def _prediction_row_metrics(chunks: np.ndarray, indices: np.ndarray,
                            rows: dict[str, np.ndarray], cmd: dict[str, np.ndarray],
                            offset_m: np.ndarray, start_offset: int) -> tuple[dict, dict[str, np.ndarray]]:
    indices = np.asarray(indices, dtype=np.int64)
    phases = np.asarray(rows["phase"][indices], dtype=np.int64)
    measured_pose = np.concatenate((rows["hand_p"][indices], rows["hand_r6"][indices],
                                    np.zeros((len(indices), 1))), axis=1)
    measured = _pad_positions(measured_pose, offset_m)
    future = np.asarray(cmd["future_indices"], dtype=np.int64)[indices]
    reference_index = np.where(start_offset == 5, future, indices)
    valid_reference = reference_index >= 0
    demo_pads = np.full((len(indices), 5, 3), np.nan, dtype=np.float64)
    demo_pads[valid_reference] = _pad_positions(cmd["chunks"][reference_index[valid_reference]], offset_m)
    demo_lengths = np.full(len(indices), np.nan, dtype=np.float64)
    demo_lengths[valid_reference] = _lengths_from_pads(demo_pads[valid_reference])
    prediction_metrics, prediction_pads = _chunk_metrics(
        chunks, measured, demo_lengths, offset_m)
    target_row = np.where(start_offset == 5, future, indices)
    wp_error = np.full(len(indices), np.nan, dtype=np.float64)
    valid_target = target_row >= 0
    wp_error[valid_target] = np.linalg.norm(
        chunks[valid_target, 0, :3] - cmd["y_cmd"][target_row[valid_target], :3], axis=-1) * 1000.0
    result = {key: _phase_stats(np.asarray(value), phases)
              for key, value in prediction_metrics.items() if key != "demo_below_10mm_count"}
    result.update({f"{key}_overall": _summary_stats(np.asarray(value))
                   for key, value in prediction_metrics.items() if key != "demo_below_10mm_count"})
    result["demo_below_10mm_count"] = int(prediction_metrics["demo_below_10mm_count"])
    result["waypoint0_position_error_mm"] = _phase_stats(wp_error, phases)
    result["waypoint0_position_error_mm_overall"] = _summary_stats(wp_error)
    result["waypoint0_valid_count"] = int(np.count_nonzero(valid_target))
    return result, {"pads": prediction_pads, "measured": measured, "phases": phases,
                    "demo_length_mm": demo_lengths, "future": future}


def _continuity_select(predictions: np.ndarray, prediction_pads: np.ndarray,
                       indices: np.ndarray, rows: dict[str, np.ndarray],
                       sample_start: int, delta: int, start_offset: int) -> dict:
    row_ids = np.asarray(rows["row_ids"][indices], dtype=np.int64)
    trial_ids = np.asarray(rows["row_trial"][indices], dtype=np.int64)
    selected_column = np.full(len(indices), -1, dtype=np.int64)
    decision_rows: list[int] = []
    transition_left: list[int] = []
    transition_right: list[int] = []
    transition_jump: list[float] = []
    for trial_id in np.unique(trial_ids):
        members = np.flatnonzero(trial_ids == trial_id)
        by_row = {int(row_ids[local]): int(local) for local in members}
        cursor = min(by_row)
        previous = None
        while cursor in by_row:
            local = by_row[cursor]
            candidate_cols = np.arange(sample_start, sample_start + NOISE_SAMPLES, dtype=np.int64)
            if previous is None:
                distances = np.linalg.norm(
                    prediction_pads[local, candidate_cols] - prediction_pads[local, 0][None, None, :], axis=-1
                ).mean(axis=-1)
                chosen_col = int(candidate_cols[int(np.argmin(distances))])
            else:
                previous_pad = prediction_pads[previous, selected_column[previous]]
                current_pads = prediction_pads[local, candidate_cols]
                expanded_previous = np.broadcast_to(previous_pad, current_pads.shape)
                jump_values = _jump_values(expanded_previous, current_pads, delta, start_offset)
                selected_index = int(np.argmin(jump_values))
                chosen_col = int(candidate_cols[selected_index])
                transition_left.append(previous)
                transition_right.append(local)
                transition_jump.append(float(jump_values[selected_index]))
            selected_column[local] = chosen_col
            decision_rows.append(local)
            previous = local
            cursor += int(delta)
            if cursor not in by_row:
                previous = None
                if by_row:
                    next_rows = [r for r in by_row if r > cursor - delta]
                    if not next_rows:
                        break
                    cursor = min(next_rows)
    return {
        "columns": selected_column,
        "decision_rows": np.asarray(decision_rows, dtype=np.int64),
        "left": np.asarray(transition_left, dtype=np.int64),
        "right": np.asarray(transition_right, dtype=np.int64),
        "jump_mm": np.asarray(transition_jump, dtype=np.float64),
    }


def _selected_policy_metrics(predictions: np.ndarray, pads: np.ndarray, selection: dict,
                             indices: np.ndarray, rows: dict[str, np.ndarray], cmd: dict[str, np.ndarray],
                             offset_m: np.ndarray, start_offset: int, delta: int) -> dict:
    decision_rows = selection["decision_rows"]
    selected_columns = selection["columns"][decision_rows]
    selected_chunks = predictions[decision_rows, selected_columns]
    selected_indices = np.asarray(indices)[decision_rows]
    row_metrics, extra = _prediction_row_metrics(
        selected_chunks, selected_indices, rows, cmd, offset_m, start_offset)
    left, right = selection["left"], selection["right"]
    if len(left):
        jump = selection["jump_mm"]
        phases = np.asarray(rows["phase"][np.asarray(indices)[left]], dtype=np.int64)
        measured_pose = np.concatenate((rows["hand_p"][np.asarray(indices)], rows["hand_r6"][np.asarray(indices)],
                                        np.zeros((len(indices), 1))), axis=1)
        measured = _pad_positions(measured_pose, offset_m)
        rev, excluded = _reversal_flags(pads[left, selection["columns"][left]],
                                        pads[right, selection["columns"][right]],
                                        measured[left], measured[right])
        jump_summary = {
            "J_mm": _phase_stats(jump, phases),
            "J_mm_overall": _summary_stats(jump),
            "reversal_fraction": _phase_fraction(rev, phases, excluded),
            "reversal_fraction_overall": (float(np.mean(rev[~excluded])) if np.any(~excluded) else None),
            "reversal_valid_count": int(np.count_nonzero(~excluded)),
            "reversal_excluded_short_vector_count": int(np.count_nonzero(excluded)),
            "reversal_count": int(np.count_nonzero(rev)), "pair_count": int(len(left)),
        }
    else:
        jump_summary = {"J_mm": _phase_stats(np.empty(0), np.empty(0, dtype=np.int64)),
                        "J_mm_overall": _summary_stats(np.empty(0)),
                        "reversal_fraction": _phase_fraction(np.empty(0, dtype=bool), np.empty(0, dtype=np.int64)),
                        "reversal_fraction_overall": None,
                        "reversal_valid_count": 0, "reversal_excluded_short_vector_count": 0,
                        "reversal_count": 0, "pair_count": 0}
    return {"row_metrics": row_metrics, "transition_metrics": jump_summary,
            "decision_count": int(len(decision_rows)), "offset": int(start_offset), "delta": int(delta)}


class _PssSampler:
    def __init__(self, interval_s: float = 5.0):
        self.interval_s = float(interval_s)
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _read_pss() -> int:
        try:
            for line in Path(f"/proc/{os.getpid()}/smaps_rollup").read_text(encoding="ascii").splitlines():
                if line.startswith("Pss:"):
                    return int(line.split()[1]) * 1024
        except OSError:
            return 0
        return 0

    def _sample(self) -> None:
        while not self._stop.is_set():
            self.peak_bytes = max(self.peak_bytes, self._read_pss())
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._thread = threading.Thread(target=self._sample, name="diag-pss", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_s + 0.5))
        self.peak_bytes = max(self.peak_bytes, self._read_pss())


def _inference_policy(policy_name: str, checkpoint: Path, rows: dict[str, np.ndarray],
                      indices: np.ndarray, noise: np.ndarray, cmd: dict[str, np.ndarray],
                      cmd_norm: dict[str, np.ndarray], offset_m: np.ndarray) -> tuple[np.ndarray, dict]:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if not torch.cuda.is_available():
        raise PolicyLearningError("diag_chunk_tempo policy inference requires CUDA")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    policy = _model_policy_key(policy_name)
    baseline_started = time.perf_counter()
    baseline = v3_stages._predict_training_rows(
        policy, rows, indices, checkpoint_path=checkpoint)
    baseline_seconds = time.perf_counter() - baseline_started
    samples_started = time.perf_counter()
    output = _policy_chunks(
        policy, checkpoint, rows, indices, noise, device=device,
        progress_prefix=f"diag_chunk_tempo {policy_name}")
    sample_seconds = time.perf_counter() - samples_started
    max_difference = float(np.max(np.abs(output[:, 0] - baseline))) if len(indices) else 0.0
    if max_difference > 1e-5:
        raise PolicyLearningError(
            f"{policy_name} _policy_chunks M=33 zero sample differs from _predict_training_rows: "
            f"{max_difference:.9g} > 1e-5")
    print(f"diag_chunk_tempo {policy_name} zero-noise identity max_abs={max_difference:.9g} pass",
          flush=True)
    pads = _pad_positions(output, offset_m)
    phases = np.asarray(rows["phase"][indices], dtype=np.int64)
    measured_pose = np.concatenate((rows["hand_p"][indices], rows["hand_r6"][indices],
                                    np.zeros((len(indices), 1))), axis=1)
    measured = _pad_positions(measured_pose, offset_m)
    future = np.asarray(cmd["future_indices"][indices], dtype=np.int64)
    offset = 5 if policy == "bc" else 0
    reference = np.where(offset == 5, future, indices)
    demo_lengths = np.full(len(indices), np.nan, dtype=np.float64)
    valid_reference = reference >= 0
    demo_lengths[valid_reference] = _lengths_from_pads(
        _pad_positions(cmd["chunks"][reference[valid_reference]], offset_m))
    base_metrics = _metrics_from_pads(pads[:, 0], measured, demo_lengths)
    p1_jumps = {}
    pairs = {}
    for delta in (1, 4):
        pairs[delta] = _pair_rows(indices, rows, delta)
        p1_jumps[str(delta)] = _pair_jump_report(pads[:, 0], measured, phases,
                                                 pairs[delta], delta, offset)
    p1_rows, _ = _prediction_row_metrics(output[:, 0], indices, rows, cmd, offset_m, offset)

    noise_groups = {}
    temperature_ranges = {}
    for scale_index, scale in enumerate(NOISE_SCALES):
        sample_start = 1 + scale_index * NOISE_SAMPLES
        sample_end = sample_start + NOISE_SAMPLES
        group_pads = pads[:, sample_start:sample_end]
        spread = np.linalg.norm(group_pads - pads[:, 0, None], axis=-1).mean(axis=-1).mean(axis=-1)
        group_phase = np.repeat(phases, NOISE_SAMPLES)
        flattened_pads = group_pads.reshape(-1, CHUNK_WAYPOINTS, 3)
        flattened_measure = np.repeat(measured, NOISE_SAMPLES, axis=0)
        flattened_demo = np.repeat(demo_lengths, NOISE_SAMPLES)
        sample_metrics = _metrics_from_pads(flattened_pads, flattened_measure, flattened_demo)
        temperature_ranges[str(scale)] = (sample_start, sample_end)
        fresh_jumps = {}
        for delta in (1, 4):
            fresh_jumps[str(delta)] = _pair_jump_report(
                group_pads[:, 0], measured, phases, pairs[delta], delta, offset)
        noise_groups[str(scale)] = {
            "same_state_spread_mm": _phase_stats(spread, phases),
            "same_state_spread_mm_overall": _summary_stats(spread),
            "sample_chunk_length_mm": _phase_stats(sample_metrics["length_mm"], group_phase),
            "sample_chunk_length_mm_overall": _summary_stats(sample_metrics["length_mm"]),
            "sample_speed_ratio": _phase_stats(sample_metrics["speed_ratio"], group_phase),
            "sample_speed_ratio_overall": _summary_stats(sample_metrics["speed_ratio"]),
            "demo_below_10mm_count": int(sample_metrics["demo_below_10mm_count"]),
            "fresh_noise_jump_by_delta": fresh_jumps,
        }

    continuity = {}
    for scale in NOISE_SCALES:
        sample_start, _ = temperature_ranges[str(scale)]
        continuity[str(scale)] = {}
        for delta in (1, 4):
            selection = _continuity_select(output, pads, indices, rows, sample_start, delta, offset)
            continuity[str(scale)][str(delta)] = _selected_policy_metrics(
                output, pads, selection, indices, rows, cmd, offset_m, offset, delta)

    numpy_metrics = {
        "P1_current_inference": {"rows": p1_rows, "chunk_lengths_mm": _phase_stats(base_metrics["length_mm"], phases),
                                 "lead_mm": _phase_stats(base_metrics["lead_mm"], phases),
                                 "speed_ratio": _phase_stats(base_metrics["speed_ratio"], phases),
                                 "demo_below_10mm_count": int(base_metrics["demo_below_10mm_count"]),
                                 "jump_by_delta": p1_jumps},
        "P2_noise": noise_groups,
        "P3_continuity_selection": continuity,
        "heldout_row_count": int(len(indices)),
        "heldout_phase_counts": {str(p): int(np.count_nonzero(phases == p)) for p in (0, 1, 2)},
        "zero_noise_identity_max_abs": max_difference,
    }
    memory = {
        "cuda_max_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "cuda_max_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
    del baseline
    torch.cuda.empty_cache()
    return output, {"metrics": numpy_metrics, "seconds": {
        "predict_training_rows_identity": baseline_seconds,
        "policy_chunks_33_samples_and_metrics": sample_seconds,
    }, "gpu_memory": memory}


def _write_figures(build_dir: Path, part_l: dict, plot_data: dict,
                   inference: dict, policy_outputs: dict[str, np.ndarray],
                   heldout_indices: np.ndarray, rows: dict[str, np.ndarray],
                   offset_m: np.ndarray, split: dict) -> list[Path]:
    build_dir.mkdir(parents=True, exist_ok=False)
    colors = [(210, 80, 35), (30, 130, 210), (50, 160, 80), (185, 90, 180),
              (40, 170, 180), (220, 160, 25), (110, 80, 210), (100, 100, 100)]

    def canvas(width: int, height: int, title: str):
        image = np.full((height, width, 3), 255, dtype=np.uint8)
        cv2.putText(image, title, (30, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
        return image

    def text(image, value: str, x: int, y: int, scale: float = 0.45, color=(30, 30, 30), thickness: int = 1):
        cv2.putText(image, str(value), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)

    def axes(image, x0: int, y0: int, width: int, height: int, ymin: float, ymax: float,
             ylabel: str = ""):
        cv2.rectangle(image, (x0, y0), (x0 + width, y0 + height), (40, 40, 40), 1)
        span = max(1e-9, ymax - ymin)
        for tick in range(5):
            y = y0 + height - int(height * tick / 4)
            value = ymin + span * tick / 4
            cv2.line(image, (x0, y), (x0 + width, y), (225, 225, 225), 1)
            text(image, f"{value:.0f}", x0 - 48, y + 5, 0.38)
        if ylabel:
            text(image, ylabel, x0 - 58, y0 - 8, 0.42)

    def y_pixel(value: float, y0: int, height: int, ymin: float, ymax: float) -> int:
        fraction = (float(value) - ymin) / max(1e-9, ymax - ymin)
        return int(y0 + height - np.clip(fraction, 0.0, 1.0) * height)

    # Figure 1: phase-specific box plots (10th–90th whiskers, IQR box, median).
    source_specs = (("self_demo", "self"), ("bc_goal", "BC goal"),
                    ("gc_label_map", "GC MAP"), ("gc_obj_label_map", "GC-obj MAP"),
                    ("bc_output", "BC output"), ("gc_obj_output", "GC-obj output"))
    phases_held = np.asarray(rows["phase"][heldout_indices], dtype=np.int64)
    plot_values = {}
    for source, _ in source_specs:
        if source in plot_data:
            entry = plot_data[source]
            plot_values[source] = (entry["length_mm"], np.asarray(entry["phase"], dtype=np.int64))
        else:
            policy_name = "BC" if source == "bc_output" else "GC_obj"
            length = _lengths_from_pads(_pad_positions(policy_outputs[policy_name][:, 0], offset_m))
            plot_values[source] = (length, phases_held)
    image = canvas(2200, 780, "Chunk length by source and phase (p10-p90 whiskers)")
    all_lengths = np.concatenate([v[np.isfinite(v)] for v, _ in plot_values.values() if np.isfinite(v).any()])
    ymax = max(10.0, float(np.percentile(all_lengths, 97)) * 1.1)
    panel_left, panel_width, panel_top, panel_height = 95, 665, 105, 530
    for phase in (0, 1, 2):
        x0 = panel_left + phase * 700
        axes(image, x0, panel_top, panel_width, panel_height, 0.0, ymax, "L (mm)")
        text(image, f"phase {phase}", x0 + panel_width // 2 - 38, 85, 0.55)
        for source_index, (source, label) in enumerate(source_specs):
            values, value_phases = plot_values[source]
            selected = np.asarray(values)[(value_phases == phase) & np.isfinite(values)]
            if not len(selected):
                continue
            q10, q25, q50, q75, q90 = np.percentile(selected, [10, 25, 50, 75, 90])
            x = x0 + 55 + source_index * 100
            y10, y25 = y_pixel(q10, panel_top, panel_height, 0.0, ymax), y_pixel(q25, panel_top, panel_height, 0.0, ymax)
            y50, y75 = y_pixel(q50, panel_top, panel_height, 0.0, ymax), y_pixel(q75, panel_top, panel_height, 0.0, ymax)
            y90 = y_pixel(q90, panel_top, panel_height, 0.0, ymax)
            color = colors[source_index]
            cv2.line(image, (x, y10), (x, y90), color, 2)
            cv2.line(image, (x - 10, y10), (x + 10, y10), color, 2)
            cv2.line(image, (x - 10, y90), (x + 10, y90), color, 2)
            cv2.rectangle(image, (x - 22, y75), (x + 22, y25), color, 2)
            cv2.line(image, (x - 22, y50), (x + 22, y50), (15, 15, 15), 2)
            text(image, label, x - 42, panel_top + panel_height + 28, 0.35)
            text(image, f"n={len(selected)}", x - 28, panel_top + panel_height + 50, 0.32, color)
    cv2.imwrite(str(build_dir / "length_by_source.png"), image)

    # Figure 2: label temperature curves, one panel per requested quantity.
    temperature_keys = ["1", "5", "25", "inf"]
    metric_specs = (("expected_length_mm", "expected L (mm)"), ("n_eff", "n_eff"),
                    ("label_width_mm", "label width (mm)"))
    image = canvas(2100, 780, "Label temperature sweep (phase median)")
    for panel, (metric, title) in enumerate(metric_specs):
        x0 = 90 + panel * 690
        y0, width, height = 120, 570, 510
        values_all = []
        for policy_name in ("GC", "GC_obj"):
            for phase in (0, 1, 2):
                values_all.extend([part_l["L3_temperature"][policy_name]["temperatures"][temp][metric][str(phase)]["p50"]
                                   for temp in temperature_keys])
        values_all = np.asarray([v for v in values_all if v is not None and np.isfinite(v)])
        ymin = min(0.0, float(values_all.min()) * 0.95) if len(values_all) else 0.0
        ymax_panel = max(1.0, float(values_all.max()) * 1.1) if len(values_all) else 1.0
        axes(image, x0, y0, width, height, ymin, ymax_panel, title)
        text(image, title, x0 + 100, 90, 0.55)
        line_index = 0
        for policy_index, policy_name in enumerate(("GC", "GC_obj")):
            for phase in (0, 1, 2):
                values = [part_l["L3_temperature"][policy_name]["temperatures"][temp][metric][str(phase)]["p50"]
                          for temp in temperature_keys]
                color = colors[policy_index * 3 + phase]
                points = []
                for index, value in enumerate(values):
                    px = x0 + int(width * index / (len(values) - 1))
                    py = y_pixel(value if value is not None else ymin, y0, height, ymin, ymax_panel)
                    points.append((px, py))
                for first, second in zip(points[:-1], points[1:], strict=True):
                    cv2.line(image, first, second, color, 2, cv2.LINE_AA)
                for point in points:
                    cv2.circle(image, point, 4, color, -1)
                text(image, f"{policy_name} p{phase}", x0 + 12 + (line_index % 3) * 180,
                     y0 + height + 38 + (line_index // 3) * 22, 0.38, color)
                line_index += 1
        for index, label in enumerate(("1", "5", "25", "inf")):
            text(image, label, x0 + int(width * index / 3) - 10, y0 + height + 18, 0.4)
    cv2.imwrite(str(build_dir / "label_temperature.png"), image)

    # Figure 3: p50/p90 jump bars for P1, fresh-noise P2, and selected P3.
    image = canvas(2300, 900, "Replanning jump J by policy / method (overall p50 and p90)")
    contexts = [("P1", None, None)]
    contexts += [(f"P2 s={scale}", scale, "P2") for scale in NOISE_SCALES]
    contexts += [(f"P3 s={scale}", scale, "P3") for scale in NOISE_SCALES]
    for panel, delta in enumerate((1, 4)):
        x0, y0, width, height = 110 + panel * 1110, 125, 970, 600
        bars = []
        for policy_name in ("BC", "GC_obj"):
            for context, scale, source in contexts:
                if source is None:
                    stats = inference[policy_name]["metrics"]["P1_current_inference"]["jump_by_delta"][str(delta)]["J_mm_overall"]
                elif source == "P2":
                    stats = inference[policy_name]["metrics"]["P2_noise"][str(scale)]["fresh_noise_jump_by_delta"][str(delta)]["J_mm_overall"]
                else:
                    stats = inference[policy_name]["metrics"]["P3_continuity_selection"][str(scale)][str(delta)]["transition_metrics"]["J_mm_overall"]
                bars.append((f"{policy_name} {context}", stats["p50"], stats["p90"]))
        ymax_panel = max([float(v) for _, p50, p90 in bars for v in (p50, p90) if v is not None] + [1.0]) * 1.15
        axes(image, x0, y0, width, height, 0.0, ymax_panel, "J (mm)")
        text(image, f"delta={delta} rows", x0 + 380, 90, 0.55)
        group_width = width / len(bars)
        for index, (label, p50, p90) in enumerate(bars):
            center = x0 + int((index + 0.5) * group_width)
            bar_w = 18
            for dx, value, color in ((-10, p50, (50, 125, 210)), (10, p90, (220, 120, 40))):
                if value is None:
                    continue
                y = y_pixel(value, y0, height, 0.0, ymax_panel)
                cv2.rectangle(image, (center + dx - bar_w // 2, y),
                              (center + dx + bar_w // 2, y0 + height), color, -1)
            text(image, label, center - 40, y0 + height + 26, 0.31)
        text(image, "blue=p50  orange=p90", x0 + 10, y0 - 12, 0.38)
    cv2.imwrite(str(build_dir / "replan_jump.png"), image)

    # Figure 4: first name-sorted held-out trial, ten consecutive decisions.
    held_names = np.asarray(rows["trial_names"]).astype(str)[np.asarray(rows["row_trial"][heldout_indices], dtype=np.int64)]
    first_trial = sorted(np.asarray(split["held_out_trials"]).astype(str).tolist())[0]
    local_trial = np.flatnonzero(held_names == first_trial)
    local_trial = local_trial[np.argsort(rows["row_ids"][heldout_indices[local_trial]], kind="stable")][:10]
    if not len(local_trial):
        raise PolicyLearningError(f"first held-out trial {first_trial!r} has no inference rows")
    image = canvas(1900, 1150, f"{first_trial}: first 10 delta=1 decisions, zero-noise chunk pad XYZ")
    row_times = np.asarray(rows["row_ids"][heldout_indices[local_trial]], dtype=np.float64)
    series = {}
    for policy_name, policy_offset in (("BC", 5), ("GC_obj", 0)):
        series[policy_name] = (_pad_positions(policy_outputs[policy_name][local_trial, 0], offset_m), policy_offset)
    all_time = np.concatenate([(row_times + policy_offset + waypoint * WAYPOINT_ROWS) * ROW_SECONDS
                               for _, policy_offset in series.values()
                               for waypoint in range(CHUNK_WAYPOINTS)])
    time_min, time_max = float(all_time.min()), float(all_time.max())
    for axis_index, axis_name in enumerate(("x", "y", "z")):
        x0, y0, width, height = 110, 115 + axis_index * 330, 1660, 250
        selected_values = np.concatenate([value[:, :, axis_index].reshape(-1) for value, _ in series.values()])
        ymin, ymax_panel = float(np.min(selected_values)), float(np.max(selected_values))
        padding = max(1.0, (ymax_panel - ymin) * 0.1)
        ymin, ymax_panel = ymin - padding, ymax_panel + padding
        axes(image, x0, y0, width, height, ymin, ymax_panel, f"pad {axis_name} (mm)")
        text(image, f"pad {axis_name}", x0 + 5, y0 - 10, 0.5)
        for policy_index, policy_name in enumerate(("BC", "GC_obj")):
            value, policy_offset = series[policy_name]
            for waypoint in range(CHUNK_WAYPOINTS):
                x_values = (row_times + policy_offset + waypoint * WAYPOINT_ROWS) * ROW_SECONDS
                points = []
                for x_value, y_value in zip(x_values, value[:, waypoint, axis_index], strict=True):
                    px = x0 + int((x_value - time_min) / max(1e-9, time_max - time_min) * width)
                    py = y_pixel(y_value, y0, height, ymin, ymax_panel)
                    points.append((px, py))
                color = colors[policy_index]
                for first, second in zip(points[:-1], points[1:], strict=True):
                    cv2.line(image, first, second, color, 2, cv2.LINE_AA)
                for point in points:
                    cv2.circle(image, point, 3, color, -1)
                text(image, f"{policy_name} wp{waypoint}", x0 + 1050 + policy_index * 210,
                     y0 + 25 + waypoint * 22, 0.34, color)
    cv2.imwrite(str(build_dir / "example_trial.png"), image)
    return [build_dir / name for name in ("length_by_source.png", "label_temperature.png",
                                           "replan_jump.png", "example_trial.png")]


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _render_report(summary: dict) -> str:
    lines = ["# BOOST gray combined 진단 — chunk 길이·라벨 온도·추론 샘플링", "",
             "## 실행 정보", "",
             f"- branch: `{summary['git_branch']}` @ `{summary['git_head']}`",
             f"- variant: `{summary['variant']}`; training runs: 0; label regeneration runs: 0",
             f"- Part L: {summary['resources']['part_l_seconds']:.2f} s",
             f"- Part P: {summary['resources']['part_p_seconds']:.2f} s",
             f"- held-out inference rows: {summary['policy_inference']['BC']['metrics']['heldout_row_count']} across {len(summary['constants']['held_out_trials'])} trials; samples/state/policy: {summary['constants']['samples_per_row']}",
             f"- 전체 stage: {summary['resources']['stage_seconds']:.2f} s; max PSS: {summary['resources']['max_pss_bytes'] / (1024**3):.3f} GiB",
             f"- GPU peak: BC {summary['policy_inference']['BC']['gpu_memory']['cuda_max_allocated_bytes'] / (1024**3):.3f} GiB allocated, "
             f"GC-obj {summary['policy_inference']['GC_obj']['gpu_memory']['cuda_max_allocated_bytes'] / (1024**3):.3f} GiB allocated",
             "", "### 입력 경로", ""]
    lines += [f"- `{name}`: `{path}`" for name, path in summary["input_paths"].items()
              if not name.startswith("git_")]
    lines += ["", "## Part L — labels (CPU)", "", "### L1 — chunk length, lead, speed ratio", "",
              "단위: 길이·선행 mm, ρ 무차원. 각 셀은 p50 / p90 / N입니다.", "",
              "| policy | source | phase | L p50 / p90 / N | A p50 / p90 / N | ρ p50 / p90 / N |",
              "|---|---|---:|---:|---:|---:|"]
    l1 = summary["part_l"]["L1_chunk_metrics"]
    shared_sources = {"self_demo": "자기 시연 Y(r)", "bc_goal": "BC 목표 Y(r+5)"}
    label_sources = {"gc_label_map": "label max-weight",
                     "gc_label_expected": "label weighted expected"}
    for source, display in shared_sources.items():
        metrics = l1["GC"][source]
        for phase in (0, 1, 2):
            fields = []
            for metric in ("length_mm", "lead_mm", "speed_ratio"):
                item = metrics[metric][str(phase)]
                fields.append(f"{_fmt(item['p50'])} / {_fmt(item['p90'])} / {item['count']}")
            lines.append(f"| 공통 | {display} | {phase} | " + " | ".join(fields) + " |")
    for label_name, policy_name in (("GC", "GC"), ("GC_obj", "GC-obj")):
        for source, display in label_sources.items():
            metrics = l1[label_name][source]
            for phase in (0, 1, 2):
                fields = []
                for metric in ("length_mm", "lead_mm", "speed_ratio"):
                    item = metrics[metric][str(phase)]
                    fields.append(f"{_fmt(item['p50'])} / {_fmt(item['p90'])} / {item['count']}")
                lines.append(f"| {policy_name} | {display} | {phase} | " + " | ".join(fields) + " |")
    source_labels = shared_sources | {
        "gc_label_map": "label max-weight", "gc_label_expected": "label weighted expected"}
    lines += ["", "ρ 제외 행 수 (같은 시작의 시연 chunk L < 10 mm):", "",
              "| policy | source | excluded rows |", "|---|---|---:|"]
    for policy_name in ("GC", "GC_obj"):
        for source, display in source_labels.items():
            source_display = display if source in shared_sources else f"{policy_name} {display}"
            lines.append(f"| {policy_name} | {source_display} | {l1[policy_name][source]['demo_below_10mm_count']} |")
    lines += ["", "MAP/expected labels use physical (unnormalized) cmd goals. The BC target uses `chunks[future_indices]`.",
              "", "### L2 — energy, candidate, and source-speed structure", "",
              "| metric | phase | N | p50 | p90 |", "|---|---:|---:|---:|---:|"]
    l2 = summary["part_l"]["L2_weight_structure"]["by_metric"]
    for metric, phases in l2.items():
        if metric in ("top_slot_type_fraction", "same_trial_candidate_row_offset",
                      "map_weight_ge_0_5_fraction", "map_slot_fraction"):
            continue
        for phase in (0, 1, 2):
            item = phases[str(phase)]
            lines.append(f"| {metric} | {phase} | {item['count']} | {_fmt(item['p50'])} | {_fmt(item['p90'])} |")
    lines += ["", "MAP and top-weight slot fractions:", "",
              "| metric | phase | rows | value |", "|---|---:|---:|---:|"]
    for metric in ("map_weight_ge_0_5_fraction", "map_slot_fraction"):
        for phase in (0, 1, 2):
            item = l2[metric][str(phase)]
            lines.append(f"| {metric} | {phase} | {item['pair_count']} | {_fmt(item['fraction'])} |")
    lines += ["", "Top-weight slot type fractions:", "", "| type | phase | rows | fraction |", "|---|---:|---:|---:|"]
    for kind, phases in l2["top_slot_type_fraction"].items():
        for phase in (0, 1, 2):
            item = phases[str(phase)]
            lines.append(f"| {kind} | {phase} | {item['pair_count']} | {_fmt(item['fraction'])} |")
    lines += ["", "Same-trial candidate row offsets:", "", "| phase | rows N/p50/p90 | seconds N/p50/p90 |", "|---:|---:|---:|"]
    for phase, item in l2["same_trial_candidate_row_offset"].items():
        a, b = item["rows"], item["seconds"]
        lines.append(f"| {phase} | {a['count']} / {_fmt(a['p50'])} / {_fmt(a['p90'])} | {b['count']} / {_fmt(b['p50'])} / {_fmt(b['p90'])} |")
    lines += ["", "### L3 — temperature sweep", "", "T=1 hard-check maximum weight difference: "
              f"GC {_fmt(summary['part_l']['L3_temperature']['GC']['t1_max_abs_weight_difference'], 8)}, "
              f"GC-obj {_fmt(summary['part_l']['L3_temperature']['GC_obj']['t1_max_abs_weight_difference'], 8)}.",
              "", "| policy | T (rows) | phase | metric | N | p50 | p90 |", "|---|---:|---:|---|---:|---:|---:|"]
    for policy_name, item in summary["part_l"]["L3_temperature"].items():
        for temperature, metrics in item["temperatures"].items():
            for metric, phases in metrics.items():
                for phase in (0, 1, 2):
                    stats = phases[str(phase)]
                    lines.append(f"| {policy_name} | {temperature} | {phase} | {metric} | {stats['count']} | {_fmt(stats['p50'])} | {_fmt(stats['p90'])} |")
    lines += ["", "## Part P — held-out policy inference (GPU)", "",
              "| policy | mode | s | Δ | phase | metric | N | p50 | p90 / value |", "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    policy_metrics = summary["policy_inference"]
    for policy_name, policy in policy_metrics.items():
        metrics = policy["metrics"]
        p1 = metrics["P1_current_inference"]
        for metric in ("length_mm", "lead_mm", "speed_ratio", "waypoint0_position_error_mm"):
            data = p1["rows"].get(metric)
            if data is None:
                continue
            for phase in (0, 1, 2):
                item = data[str(phase)]
                lines.append(f"| {policy_name} | P1 | — | — | {phase} | {metric} | {item['count']} | {_fmt(item['p50'])} | {_fmt(item['p90'])} |")
        for delta, item in p1["jump_by_delta"].items():
            for phase in (0, 1, 2):
                stat = item["J_mm"][str(phase)]
                rev = item["reversal_fraction"][str(phase)]
                lines.append(f"| {policy_name} | P1 | — | {delta} | {phase} | J_mm | {stat['count']} | {_fmt(stat['p50'])} | {_fmt(stat['p90'])} |")
                lines.append(f"| {policy_name} | P1 | — | {delta} | {phase} | reversal_fraction (valid={rev['valid_count']}, excluded={rev['excluded_count']}) | {rev['pair_count']} | {_fmt(rev['fraction'])} | — |")
        for scale, group in metrics["P2_noise"].items():
            for metric in ("same_state_spread_mm", "sample_chunk_length_mm", "sample_speed_ratio"):
                for phase, stat in group[metric].items():
                    lines.append(f"| {policy_name} | P2 | {scale} | — | {phase} | {metric} | {stat['count']} | {_fmt(stat['p50'])} | {_fmt(stat['p90'])} |")
            for delta, item in group["fresh_noise_jump_by_delta"].items():
                for phase in (0, 1, 2):
                    stat = item["J_mm"][str(phase)]
                    lines.append(f"| {policy_name} | P2 fresh ε | {scale} | {delta} | {phase} | J_mm | {stat['count']} | {_fmt(stat['p50'])} | {_fmt(stat['p90'])} |")
        for scale, by_delta in metrics["P3_continuity_selection"].items():
            for delta, item in by_delta.items():
                for metric, phases in item["row_metrics"].items():
                    if not isinstance(phases, dict) or not all(str(p) in phases for p in (0, 1, 2)):
                        continue
                    for phase in (0, 1, 2):
                        stat = phases[str(phase)]
                        lines.append(f"| {policy_name} | P3 selected | {scale} | {delta} | {phase} | {metric} | {stat['count']} | {_fmt(stat['p50'])} | {_fmt(stat['p90'])} |")
                for phase in (0, 1, 2):
                    stat = item["transition_metrics"]["J_mm"][str(phase)]
                    rev = item["transition_metrics"]["reversal_fraction"][str(phase)]
                    lines.append(f"| {policy_name} | P3 selected | {scale} | {delta} | {phase} | J_mm | {stat['count']} | {_fmt(stat['p50'])} | {_fmt(stat['p90'])} |")
                    lines.append(f"| {policy_name} | P3 selected | {scale} | {delta} | {phase} | reversal_fraction (valid={rev['valid_count']}, excluded={rev['excluded_count']}) | {rev['pair_count']} | {_fmt(rev['fraction'])} | — |")
    lines += ["", "ρ 제외 행/표본 수 (시연 chunk L < 10 mm):", "",
              "| policy | mode | s | excluded count |", "|---|---|---:|---:|"]
    for policy_name, policy in policy_metrics.items():
        metrics = policy["metrics"]
        lines.append(f"| {policy_name} | P1 | — | {metrics['P1_current_inference']['demo_below_10mm_count']} |")
        for scale, group in metrics["P2_noise"].items():
            lines.append(f"| {policy_name} | P2 | {scale} | {group['demo_below_10mm_count']} |")
        for scale, by_delta in metrics["P3_continuity_selection"].items():
            for delta, selected in by_delta.items():
                lines.append(f"| {policy_name} | P3 Δ={delta} | {scale} | {selected['row_metrics']['demo_below_10mm_count']} |")
    lines += ["", "### Figures", ""]
    for name in ("length_by_source.png", "label_temperature.png", "replan_jump.png", "example_trial.png"):
        lines.append(f"![{name}](</{(FIGURE_DIR / name).as_posix().lstrip('/')}>)")
    lines += ["", "### Interpretation table (not a gate)", "",
              "| policy | s | S p50 | P1 J p50 (Δ=1) | single-modal rule | P1 J p50 | P3 J p50 | J reduction | P1 wp0 p50 | P3 wp0 p50 | useful-selection rule |",
              "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|"]
    for policy_name, policy in policy_metrics.items():
        metrics = policy["metrics"]
        p1_jump = metrics["P1_current_inference"]["jump_by_delta"]["1"]["J_mm_overall"]["p50"]
        p1_wp0 = metrics["P1_current_inference"]["rows"]["waypoint0_position_error_mm_overall"]["p50"]
        for scale in map(str, NOISE_SCALES):
            spread = metrics["P2_noise"][scale]["same_state_spread_mm_overall"]["p50"]
            p3 = metrics["P3_continuity_selection"][scale]["1"]
            p3_jump = p3["transition_metrics"]["J_mm_overall"]["p50"]
            p3_wp0 = p3["row_metrics"]["waypoint0_position_error_mm_overall"]["p50"]
            single = (spread is not None and p1_jump is not None and spread < p1_jump / 2.0)
            reduction = None if p1_jump in (None, 0.0) or p3_jump is None else 1.0 - p3_jump / p1_jump
            wp_rise = None if p1_wp0 in (None, 0.0) or p3_wp0 is None else p3_wp0 / p1_wp0 - 1.0
            useful = reduction is not None and wp_rise is not None and reduction >= 0.30 and wp_rise <= 0.10
            lines.append(f"| {policy_name} | {scale} | {_fmt(spread)} | {_fmt(p1_jump)} | {'yes' if single else 'no'} | {_fmt(p1_jump)} | {_fmt(p3_jump)} | {_fmt(reduction)} | {_fmt(p1_wp0)} | {_fmt(p3_wp0)} | {'yes' if useful else 'no'} |")
    lines += ["", "기준 문구:", "",
              "- S p50 < P1 J p50의 절반이면: 정책이 상태마다 거의 단봉입니다. 튐은 상태에 따라 모드가 바뀌어서 생기고, N개 선택으로는 줄이기 어렵습니다. 해결 수단은 라벨(L3)입니다.",
              "- P3이 J를 30% 이상 줄이면서 wp0 오차 증가가 10% 이하이면: 학습 없는 N개 선택이 쓸 만한 후보입니다."]
    lines += ["", "## Stage resources", "", "| part | seconds | max PSS GiB | GPU allocated GiB |", "|---|---:|---:|---:|"]
    for name, seconds, gpu in (("Part L", summary["resources"]["part_l_seconds"], None),
                               ("BC v3 inference", policy_metrics["BC"]["seconds"]["policy_chunks_33_samples_and_metrics"], policy_metrics["BC"]["gpu_memory"]["cuda_max_allocated_bytes"]),
                               ("GC-obj inference", policy_metrics["GC_obj"]["seconds"]["policy_chunks_33_samples_and_metrics"], policy_metrics["GC_obj"]["gpu_memory"]["cuda_max_allocated_bytes"]),
                               ("Stage total", summary["resources"]["stage_seconds"], None)):
        lines.append(f"| {name} | {_fmt(seconds, 2)} | {_fmt(summary['resources']['max_pss_bytes'] / (1024**3), 3)} | {_fmt(None if gpu is None else gpu / (1024**3), 3)} |")
    lines += ["", "### Appendix — implementation notes", "",
              "- Label arrays were read as NumPy memmaps and processed in bounded row blocks; no labels were regenerated.",
              "- The Δ-aligned jump compares a replanned waypoint to interpolation of the prior chunk at the same absolute row time.",
              "- Noise draws used one shared seed-0 ε tensor for BC and GC-obj.", ""]
    for item in summary.get("implementation_fixes", []):
        lines.insert(len(lines) - 1, f"- {item}")
    lines.insert(len(lines) - 1,
                 "- The first report-render pass indexed phase keys with integers instead of strings; the lookup was corrected and the report was rendered from the saved stage summary without rerunning analysis.")
    return "\n".join(lines)


def _preflight() -> tuple[list[Path], list[Path], dict[str, str]]:
    if not GC_OBJ_ONLY:
        raise PolicyLearningError("diag_chunk_tempo is only available with BOOST_GRAY_VARIANT=combined")
    if not Path("/media/yjw/Extreme SSD").is_mount():
        raise PolicyLearningError("the Extreme SSD must be mounted for diagnostic figures and GC-obj labels")
    repo_root = Path(__file__).resolve().parents[3]
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=repo_root, text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root, text=True).strip()
    if branch != "gray-abs-v1" or dirty:
        raise PolicyLearningError(f"diagnostic requires clean gray-abs-v1; branch={branch!r}, dirty={bool(dirty)}")
    token_path = v3_stages._head_tokens_path()
    required = [ROWS, NORM, CMD, CMD_NORM, NODES, NODE_COST, SPLIT,
                READOUT / "common.npz", v3_stages.HEAD_ROW_FRAME, token_path,
                BC_CHECKPOINT, GC_OBJ_CHECKPOINT,
                *(LABELS / name for name in LABEL_FILES),
                *(LABEL_OBJ / name for name in LABEL_FILES),
                V3_ROOT / "cmd_targets.done.json", V3_ROOT / "head_cache.done.json",
                V3_ROOT / "head_tokens.done.json", V3_ROOT / "labels_cmd.done.json",
                v3_gc_obj.OUTPUT_ROOT / "labels_cmd_obj.done.json",
                v3_gc_obj.OUTPUT_ROOT / "gc_obj.done.json"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"diag_chunk_tempo input gate failed; missing files: {missing}")
    paths = {
        "V1_ROOT": str(V1_ROOT), "V2_ROOT": str(V2_ROOT), "V3_ROOT": str(V3_ROOT),
        "LABEL_OBJ_DIR": str(LABEL_OBJ), "READOUT_DIR": str(READOUT),
        "BC_checkpoint": str(BC_CHECKPOINT), "GC_obj_checkpoint": str(GC_OBJ_CHECKPOINT),
        "head_token_cache": str(token_path), "figures": str(FIGURE_DIR),
        "summary": str(SUMMARY_PATH),
        "git_branch": branch, "git_head": head,
    }
    print("diag_chunk_tempo resolved input/output paths:", flush=True)
    for name, path in paths.items():
        print(f"  {name}={path}", flush=True)
    output_paths = [SUMMARY_PATH, *(FIGURE_DIR / name for name in (
        "length_by_source.png", "label_temperature.png", "replan_jump.png", "example_trial.png"))]
    inputs = required + [v3_stages.HEAD_TOKENS_SUMMARY, v3_gc_obj.OUTPUT_ROOT / "gc_obj.done.json"]
    return inputs, output_paths, paths


def run_diag_chunk_tempo() -> dict:
    global_started = time.perf_counter()
    inputs, outputs, path_manifest = _preflight()
    if REPORT_PATH.exists() and not (V3_ROOT / "diag_chunk_tempo.done.json").is_file():
        raise PolicyLearningError(f"refusing to overwrite existing report: {REPORT_PATH}")
    config = {
        "stage": "diag_chunk_tempo", "variant": "gray_combined",
        "part_l": "L1 chunk L/A/rho; L2 saved energy/weights/node costs/source speed; "
                   "L3 softmax(-energy/T), T=1,5,25,infinity; 4096-row label blocks",
        "part_p": "BC v3 and GC-obj 100k; all held-out rows; full-view tokens; no augmentation",
        "noise": {"seed": 0, "scales": list(NOISE_SCALES), "samples_per_scale": NOISE_SAMPLES,
                  "total_per_row": SAMPLE_COUNT},
        "flow": {"integration_steps": 10, "action_size": 50, "batch_rows": 64},
        "jump": "match replanned waypoints at the same absolute row time; delta 1,4",
        "outputs": [str(SUMMARY_PATH), *(str(path) for path in outputs[1:])],
    }
    stage_started, input_sha, config_sha, done = stage_start(
        "diag_chunk_tempo", inputs, config, outputs, marker_root=V3_ROOT)
    if done is not None:
        saved = read_json(SUMMARY_PATH)
        if not REPORT_PATH.is_file():
            REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
            REPORT_PATH.write_text(_render_report(saved), encoding="utf-8")
        print(f"diag_chunk_tempo already complete: {SUMMARY_PATH}", flush=True)
        return {"stage": "diag_chunk_tempo", "skipped": True, **done["result"]}
    if torch.cuda.is_available():
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.cuda.reset_peak_memory_stats(torch.device("cuda"))
    build_dir = FIGURE_DIR.with_name(f".{FIGURE_DIR.name}.building.{os.getpid()}")
    if build_dir.exists():
        raise PolicyLearningError(f"temporary figure directory already exists: {build_dir}")
    if FIGURE_DIR.exists() and any(FIGURE_DIR.iterdir()):
        raise PolicyLearningError(f"refusing to replace existing figure outputs in {FIGURE_DIR}")
    part_l_seconds = 0.0
    part_p_seconds = 0.0
    policy_outputs = {}
    policy_results = {}
    plot_data = {}
    try:
        with _PssSampler() as pss:
            rows = _load_npz(ROWS)
            cmd = _load_npz(CMD)
            cmd_norm = _load_npz(CMD_NORM)
            nodes = _load_npz(NODES)
            node_cost = np.load(NODE_COST, mmap_mode="r", allow_pickle=False)
            split = read_json(SPLIT)
            with np.load(READOUT / "common.npz", allow_pickle=False) as common:
                offset_m = np.asarray(common["o_f_tip"], dtype=np.float64)
            l_started = time.perf_counter()
            part_l, plot_data = _part_l(rows, cmd, cmd_norm, nodes, node_cost, offset_m)
            part_l_seconds = time.perf_counter() - l_started
            heldout = _heldout_indices(rows, split)
            noise = _sample_noise(len(heldout), seed=0)
            p_started = time.perf_counter()
            for policy_name, checkpoint in (("BC", BC_CHECKPOINT), ("GC_obj", GC_OBJ_CHECKPOINT)):
                output, details = _inference_policy(policy_name, checkpoint, rows, heldout,
                                                    noise, cmd, cmd_norm, offset_m)
                policy_outputs[policy_name] = output
                policy_results[policy_name] = details
            part_p_seconds = time.perf_counter() - p_started
            train_rows = np.asarray(_load_labels(LABELS)["row_index"], dtype=np.int64)
            phases = np.asarray(rows["phase"][train_rows], dtype=np.int64)
            plot_data["self_demo"]["phase"] = phases
            plot_data["bc_goal"]["phase"] = phases[np.asarray(cmd["future_indices"][train_rows]) >= 0]
            plot_data["gc_label_map"]["phase"] = phases
            plot_data["gc_obj_label_map"]["phase"] = phases
            figure_paths = _write_figures(build_dir, part_l, plot_data, policy_results,
                                          policy_outputs, heldout, rows, offset_m, split)
            pss.peak_bytes = max(pss.peak_bytes, pss._read_pss())
            stage_seconds = time.perf_counter() - global_started
            resources = {
                "part_l_seconds": float(part_l_seconds), "part_p_seconds": float(part_p_seconds),
                "stage_seconds": float(stage_seconds), "max_pss_bytes": int(pss.peak_bytes),
            }
            summary = {
                "stage": "diag_chunk_tempo", "variant": "gray_combined",
                "git_branch": path_manifest["git_branch"], "git_head": path_manifest["git_head"],
                "input_sha256": input_sha, "config_sha256": config_sha,
                "input_paths": path_manifest,
                "constants": {"row_seconds": ROW_SECONDS, "waypoint_row_gap": WAYPOINT_ROWS,
                              "temperature_rows": [1, 5, 25, "inf"], "noise_scales": list(NOISE_SCALES),
                              "samples_per_scale": NOISE_SAMPLES, "samples_per_row": SAMPLE_COUNT,
                              "replan_deltas_rows": [1, 4], "reverse_angle_deg": 120.0,
                              "held_out_trials": list(split["held_out_trials"])},
                "part_l": part_l, "policy_inference": policy_results,
                "resources": resources,
                "implementation_fixes": [
                    "The first GPU-free unit run exposed an axis-indexing error in the interpolated jump helper; it was corrected to select valid waypoints within each chunk. The hand-computed regression test passes.",
                    "The runner environment has no pytest or matplotlib; tests use Python unittest and figures use the existing OpenCV runtime, without adding dependencies.",
                    "The first Part L attempt incorrectly required GC-obj translated goal tensors to equal the source GC goals. The check now requires only shared row/weight/energy/candidate arrays to match; a regression test covers translated goals.",
                    "The second Part L attempt expected the same per-row metrics dictionary shape for label sources and computed labels. Label-source excluded-row counts now derive from the corresponding demo-chunk lengths.",
                    "The first policy checkpoint load mapped the display name `BC` to the GC model. The explicit name-to-model mapping now selects the 220-D BC flow and 228-D GC-obj flow; both saved checkpoint dimensions match their summaries.",
                ],
                "figures": [str(FIGURE_DIR / path.name) for path in figure_paths],
                "hard_checks": {
                    "gc_t1_weight_reproduction_max_abs": part_l["L3_temperature"]["GC"]["t1_max_abs_weight_difference"],
                    "gc_obj_t1_weight_reproduction_max_abs": part_l["L3_temperature"]["GC_obj"]["t1_max_abs_weight_difference"],
                    "bc_zero_noise_identity_max_abs": policy_results["BC"]["metrics"]["zero_noise_identity_max_abs"],
                    "gc_obj_zero_noise_identity_max_abs": policy_results["GC_obj"]["metrics"]["zero_noise_identity_max_abs"],
                },
            }
            summary = _json_safe(summary)
            if FIGURE_DIR.exists() and not any(FIGURE_DIR.iterdir()):
                FIGURE_DIR.rmdir()
            os.replace(build_dir, FIGURE_DIR)
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            with SUMMARY_PATH.open("x", encoding="utf-8") as stream:
                json.dump(summary, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
            result = {"stage": "diag_chunk_tempo", "input_sha256": input_sha,
                      "config_sha256": config_sha, "resources": resources,
                      "heldout_rows": int(len(heldout)), "summary": str(SUMMARY_PATH),
                      "figures": [str(FIGURE_DIR / path.name) for path in figure_paths]}
            finish_stage("diag_chunk_tempo", input_sha, config_sha, outputs, result, marker_root=V3_ROOT)
        if REPORT_PATH.exists():
            raise PolicyLearningError(f"refusing to overwrite existing report: {REPORT_PATH}")
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(_render_report(summary), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
        return result
    except Exception:
        # Keep completed study inputs intact; only remove this attempt's temporary figure staging directory.
        if build_dir.exists():
            import shutil
            shutil.rmtree(build_dir)
        raise
