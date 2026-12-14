from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from boost.perception.dataset_config import ANALYSIS_ROOT, GC_OBJ_ONLY, report_path
from . import parcel_follow, v3_stages as stages
from .common import PolicyLearningError, read_json, sha256_file
from .ik import G1Dex1Model
from .training import FLOW_CHECKPOINTS
from .v2_absolute import absolute_pose_errors, transform_from_absolute
from .v3_common import (BUNDLE_ROOT, HF_HUB_CACHE, HF_MODULES_CACHE, MODEL_ROOT,
                        V1_ROOT, V2_ROOT, V3_ROOT, finish_stage, json_once, stage_hash,
                        stage_start, validate_stage)
from .v3_head import HeadTokenPool


ROWS = stages.ROWS
CMD_FILE = stages.CMD_FILE
CMD_NORM = stages.CMD_MEAN_STD
NODES = stages.NODES
SPLIT = stages.SPLIT
ALIGN_REF = V3_ROOT / "align_ref_v2.json"
LABEL_DIR = V3_ROOT / "labels_cmd"
THETA_SUMMARY = ANALYSIS_ROOT / "grasp_rule/summary.json"
SSD_ROOT = Path("/media/yjw/Extreme SSD")
OUTPUT_ROOT = ANALYSIS_ROOT / "policy_v3_gc_obj"
LABEL_OBJ_DIR = OUTPUT_ROOT / "labels_cmd_obj"
GC_OBJ_DIR = V3_ROOT / "gc_obj" if GC_OBJ_ONLY else OUTPUT_ROOT / "gc_obj"
CHECK_DIR = OUTPUT_ROOT / "check_gc_obj"
DIAG_REAL_REF = V3_ROOT / "diag/real_ref.npz"
FIGURE_DIR = ANALYSIS_ROOT / "parcel_follow_obj"
REPORT_PATH = report_path("boost_gray_v3_gc_obj.md")

_LABEL_NAMES = ("row_index.npy", "zhat.npy", "mprev.npy", "goals.npy", "weights.npy",
                "energy.npy", "candidate_ids.npy", "map_weights.npy", "map_slot.npy")


def _require_ssd_output() -> None:
    if not SSD_ROOT.is_mount():
        raise PolicyLearningError(f"SSD is not mounted; refusing to write gc_obj outputs: {SSD_ROOT}")
    try:
        ANALYSIS_ROOT.resolve().relative_to(SSD_ROOT.resolve())
    except ValueError as exc:
        raise PolicyLearningError(
            f"gray analysis output must be on the SSD under {SSD_ROOT}: {ANALYSIS_ROOT}") from exc
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def _save_npy_once(path: Path, value: np.ndarray) -> None:
    with path.open("xb") as stream:
        np.save(stream, value, allow_pickle=False)


def _percentiles(values: np.ndarray, quantiles=(50, 90)) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {f"p{q}": None for q in quantiles} | {"count": 0}
    return {**{f"p{q}": float(np.percentile(values, q)) for q in quantiles},
            "count": int(len(values))}


def _pad_position(pose: np.ndarray, offset: np.ndarray) -> np.ndarray:
    transform = transform_from_absolute(pose)
    return transform[..., :3, 3] + np.einsum("...ij,j->...i", transform[..., :3, :3], offset)


def _event_points(rows: dict, cmd: dict, align: dict, offset: np.ndarray) -> dict:
    names = rows["trial_names"].astype(str)
    result = {}
    for trial_id, name_value in enumerate(names):
        name = str(name_value)
        grasp_row, _ = parcel_follow._trial_window_rows(rows, trial_id, 1)
        release_row, _ = parcel_follow._trial_window_rows(rows, trial_id, 2)
        align_item = align.get(name)
        measured_g = (np.asarray(align_item["g_tip"], dtype=np.float64)
                      if grasp_row is not None and align_item is not None and align_item.get("g_tip") is not None else None)
        measured_b = (np.asarray(align_item["b_tip"], dtype=np.float64)
                      if release_row is not None and align_item is not None and align_item.get("b_tip") is not None else None)
        command_g = (_pad_position(cmd["y_cmd"][grasp_row], offset).astype(np.float64)
                     if grasp_row is not None else None)
        command_b = (_pad_position(cmd["y_cmd"][release_row], offset).astype(np.float64)
                     if release_row is not None else None)
        def pack(value):
            return None if value is None else [float(x) for x in value]
        result[name] = {
            "r_g": None if grasp_row is None else int(grasp_row),
            "r_b": None if release_row is None else int(release_row),
            "meas": {"G": pack(measured_g), "B": pack(measured_b)},
            "cmd": {"G": pack(command_g), "B": pack(command_b)},
        }
    return result


def _variant_deltas(rows: dict, labels: dict, nodes: dict, event_points: dict,
                    variant: str) -> tuple[np.ndarray, dict]:
    row_index = np.asarray(labels["row_index"], dtype=np.int64)
    candidate_ids = np.asarray(labels["candidate_ids"], dtype=np.int64)
    map_weights = np.asarray(labels["map_weights"], dtype=np.float64)
    map_slot = np.asarray(labels["map_slot"], dtype=bool)
    row_trial = np.asarray(rows["row_trial"], dtype=np.int64)
    row_phase = np.asarray(rows["phase"], dtype=np.int64)
    row_time = np.asarray(rows["row_times_ns"], dtype=np.int64)
    trial_names = rows["trial_names"].astype(str)
    node_trial_names = nodes["trial_names"].astype(str)[np.asarray(nodes["trial"], dtype=np.int64)]
    deltas = np.zeros((len(row_index), 65, 3), dtype=np.float32)
    missing_required = 0
    same_trial_slots = 0
    phase_zero_slots = 0
    missing_event_slots = 0
    for local, query_row in enumerate(row_index):
        query_name = str(trial_names[row_trial[query_row]])
        phase = int(row_phase[query_row])
        if phase == 2:
            phase_zero_slots += 64
            continue
        current = event_points.get(query_name)
        current_points = None if current is None else current[variant]
        current_grasp = None if current_points is None else current_points["G"]
        current_release = None if current_points is None else current_points["B"]
        grasp_row = None if current is None else current["r_g"]
        release_row = None if current is None else current["r_b"]
        if phase == 1:
            if grasp_row is None or release_row is None:
                alpha = None
            else:
                denominator = int(row_time[release_row]) - int(row_time[grasp_row])
                alpha = (None if denominator <= 0 else float(np.clip(
                    (int(row_time[query_row]) - int(row_time[grasp_row])) / denominator, 0.0, 1.0)))
        else:
            alpha = 0.0
        for slot, candidate_id in enumerate(candidate_ids[local]):
            candidate_name = str(node_trial_names[int(candidate_id)])
            if candidate_name == query_name:
                same_trial_slots += 1
                continue
            candidate = event_points.get(candidate_name)
            candidate_points = None if candidate is None else candidate[variant]
            if phase == 0:
                here = current_grasp
                there = None if candidate_points is None else candidate_points["G"]
                if here is None or there is None:
                    missing_required += 1
                    missing_event_slots += 1
                    continue
                deltas[local, slot] = np.asarray(here, dtype=np.float64) - np.asarray(there, dtype=np.float64)
            elif phase == 1:
                cg = current_grasp
                cb = current_release
                jg = None if candidate_points is None else candidate_points["G"]
                jb = None if candidate_points is None else candidate_points["B"]
                if alpha is None or cg is None or cb is None or jg is None or jb is None:
                    missing_required += 1
                    missing_event_slots += 1
                    continue
                d_g = np.asarray(cg, dtype=np.float64) - np.asarray(jg, dtype=np.float64)
                d_b = np.asarray(cb, dtype=np.float64) - np.asarray(jb, dtype=np.float64)
                deltas[local, slot] = ((1.0 - alpha) * d_g + alpha * d_b).astype(np.float32)
            else:
                deltas[local, slot] = 0.0
        if map_slot[local]:
            deltas[local, 64] = np.einsum("s,sd->d", map_weights[local], deltas[local, :64], optimize=True)
    norms = np.linalg.norm(deltas.astype(np.float64), axis=2)
    weighted_norm = np.einsum("ns,ns->n", np.asarray(labels["weights"], dtype=np.float64), norms)
    phases = row_phase[row_index]
    zero_slots = int(np.count_nonzero(np.all(deltas == 0.0, axis=2)))
    summary = {
        "zero_delta_slot_count": zero_slots,
        "missing_required_position_slot_count": int(missing_required),
        "same_trial_zero_slot_count": int(same_trial_slots),
        "phase_2_rule_zero_slot_count": int(phase_zero_slots),
        "missing_event_zero_slot_count": int(missing_event_slots),
        "weighted_norm_mm_by_phase_p50_p90": {
            str(phase): [float(x) for x in np.percentile(weighted_norm[phases == phase] * 1000.0, [50, 90])]
            if np.any(phases == phase) else [None, None]
            for phase in (0, 1, 2)
        },
    }
    return deltas, summary


def _apply_deltas(goals: np.ndarray, deltas: np.ndarray,
                  mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    source = np.asarray(goals)
    result = np.array(source, dtype=np.float32, copy=True)
    if not np.any(deltas):
        return result
    tiled_mean = np.tile(np.asarray(mean, dtype=np.float64), 5)
    tiled_std = np.tile(np.asarray(std, dtype=np.float64), 5)
    for lo in range(0, len(source), 256):
        hi = min(len(source), lo + 256)
        active = np.any(deltas[lo:hi] != 0.0, axis=2)
        if not np.any(active):
            continue
        selected = source[lo:hi][active].astype(np.float64)
        physical = (selected * tiled_std + tiled_mean).reshape(-1, 5, 10)
        displacement = np.asarray(deltas[lo:hi][active], dtype=np.float64)
        physical[..., :3] += displacement[:, None, :]
        norm_mean = np.asarray(mean, dtype=np.float64)
        norm_std = np.asarray(std, dtype=np.float64)
        normalized_positions = ((physical[..., :3] - norm_mean[:3]) / norm_std[:3]).astype(np.float32)
        selected_result = np.array(source[lo:hi][active], dtype=np.float32, copy=True).reshape(-1, 5, 10)
        selected_result[..., :3] = normalized_positions
        result_chunk = result[lo:hi]
        result_chunk[active] = selected_result.reshape(-1, 50)
    return result


def _goal_pads(goals: np.ndarray, weights: np.ndarray, waypoints: np.ndarray,
               mean: np.ndarray, std: np.ndarray, offset: np.ndarray) -> np.ndarray:
    count = len(goals)
    physical = goals.astype(np.float64).reshape(count, 65, 5, 10) * np.asarray(std)[None, None, None, :]
    physical += np.asarray(mean)[None, None, None, :]
    poses = physical[np.arange(count)[:, None], np.arange(65)[None, :], waypoints[:, None], :]
    pads = _pad_position(poses.reshape(-1, 10), offset).reshape(count, 65, 3)
    return np.einsum("ns,nsd->nd", np.asarray(weights, dtype=np.float64), pads, optimize=True)


def _label_window_metrics(rows: dict, cmd: dict, goals: np.ndarray, weights: np.ndarray,
                          row_index: np.ndarray, event_points: dict, align: dict,
                          mean: np.ndarray, std: np.ndarray, offset: np.ndarray) -> dict:
    label_local = {int(row): local for local, row in enumerate(np.asarray(row_index, dtype=np.int64))}
    names = rows["trial_names"].astype(str)
    result = {}
    for window, phase in (("grasp", 1), ("release", 2)):
        queries, ways, trial_names, measured, demo = [], [], [], [], []
        for trial_id, name_value in enumerate(names):
            name = str(name_value)
            event_row, selected = parcel_follow._trial_window_rows(rows, trial_id, phase)
            item = event_points.get(name)
            if event_row is None or not len(selected) or name not in align or item is None:
                continue
            ref_key = "g_tip" if window == "grasp" else "b_tip"
            point = align[name].get(ref_key)
            if point is None:
                continue
            selected = selected[np.asarray(rows["train_mask"], dtype=bool)[selected]]
            if not len(selected):
                continue
            event_time = int(rows["row_times_ns"][event_row])
            for row in selected:
                if int(row) not in label_local:
                    raise PolicyLearningError(f"train window row missing in labels_cmd row_index: {row}")
                delta_ns = event_time - int(rows["row_times_ns"][row])
                waypoint = int(np.clip(np.rint(delta_ns / 200_000_000.0), 0, 4))
                queries.append(int(row))
                ways.append(waypoint)
                trial_names.append(name)
                measured.append(np.asarray(point, dtype=np.float64))
                demo.append(_pad_position(cmd["chunks"][row, waypoint], offset))
        if not queries:
            raise PolicyLearningError(f"no train rows available for {window} label comparison")
        local_ids = np.asarray([label_local[row] for row in queries], dtype=np.int64)
        way = np.asarray(ways, dtype=np.int64)
        predicted = _goal_pads(goals[local_ids], weights[local_ids], way, mean, std, offset)
        demo_arr = np.asarray(demo, dtype=np.float64)
        measured_arr = np.asarray(measured, dtype=np.float64)
        errors = np.linalg.norm(predicted - demo_arr, axis=1) * 1000.0
        by_trial = {}
        trial_names_arr = np.asarray(trial_names, dtype=str)
        for name in dict.fromkeys(trial_names):
            mask = trial_names_arr == name
            by_trial[name] = {
                "label": np.mean(predicted[mask], axis=0),
                "demo": np.mean(demo_arr[mask], axis=0),
                "measured": measured_arr[np.flatnonzero(mask)[0]],
            }
        axes = {}
        for dim, axis_name in enumerate(("x", "y", "z")):
            axes[axis_name] = {
                "measured_event": parcel_follow._axis_fit(
                    np.asarray([v["measured"][dim] for v in by_trial.values()]),
                    np.asarray([v["label"][dim] for v in by_trial.values()])),
                "demo": parcel_follow._axis_fit(
                    np.asarray([v["demo"][dim] for v in by_trial.values()]),
                    np.asarray([v["label"][dim] for v in by_trial.values()])),
            }
        result[window] = {"row_count": len(queries), "trial_count": len(by_trial),
                          "demo_row_error_mm_p50": float(np.percentile(errors, 50)),
                          "demo_row_error_mm_p90": float(np.percentile(errors, 90)),
                          "axes": axes}
    result["selection_score_mm"] = float(np.mean([
        result["grasp"]["demo_row_error_mm_p50"], result["release"]["demo_row_error_mm_p50"]]))
    return result


def _labels_cmd_obj_inputs() -> tuple[list[Path], list[Path]]:
    source_files = [LABEL_DIR / name for name in _LABEL_NAMES]
    inputs = [ROWS, CMD_FILE, CMD_NORM, NODES, ALIGN_REF,
              *source_files, V3_ROOT / "labels_cmd.done.json", V3_ROOT / "cmd_targets.done.json"]
    outputs = [LABEL_OBJ_DIR / name for name in (*_LABEL_NAMES, "delta.npy", "event_points.json", "summary.json")]
    return inputs, outputs


def run_labels_cmd_obj() -> dict:
    _require_ssd_output()
    inputs, outputs = _labels_cmd_obj_inputs()
    config = {
        "stage": "labels_cmd_obj", "source_labels": "labels_cmd unchanged",
        "variants": ["meas", "cmd"], "event_phase": {"grasp": 1, "release": 2},
        "phase_delta": {"0": "G_i-G_j", "1": "(1-alpha)(G_i-G_j)+alpha(B_i-B_j)", "2": [0, 0, 0]},
        "alpha": "clip((t_q-t_g)/(t_b-t_g),0,1)", "apply_to": "same xyz displacement to all five waypoints; rotation and grip unchanged",
        "selection": "mean of grasp/release train-window demo row-error p50",
        "event_location_requires_event_row": True,
        "output_root": str(OUTPUT_ROOT),
    }
    started, input_sha, config_sha, done = stage_start(
        "labels_cmd_obj", inputs, config, outputs, marker_root=OUTPUT_ROOT)
    if done is not None:
        return {"stage": "labels_cmd_obj", "skipped": True, **done["result"]}

    rows = stages._load_npz(ROWS)
    cmd = stages._load_npz(CMD_FILE, ("y_cmd", "chunks"))
    norm = stages._load_npz(CMD_NORM)
    labels = {name.removesuffix(".npy"): np.load(LABEL_DIR / name, mmap_mode="r", allow_pickle=False)
              for name in _LABEL_NAMES}
    nodes = stages._load_npz(NODES)
    align_doc = read_json(ALIGN_REF)
    align = {str(item["trial"]): item for item in align_doc["trials"]}
    offset = np.asarray(align_doc["o_f_tip"], dtype=np.float64)
    event_points = _event_points(rows, cmd, align, offset)

    # K1: an all-zero translation must be the exact identity for every stored goal row.
    for lo in range(0, len(labels["goals"]), 256):
        hi = min(len(labels["goals"]), lo + 256)
        zero_applied = _apply_deltas(labels["goals"][lo:hi],
                                     np.zeros((hi - lo, 65, 3), dtype=np.float32),
                                     norm["cmd_mean"], norm["cmd_std"])
        if not np.array_equal(zero_applied, labels["goals"][lo:hi]):
            raise PolicyLearningError(f"K1 zero-delta goals differ from labels_cmd in rows {lo}:{hi}")
    print("labels_cmd_obj K1 passed: zero-delta goals are bit-identical", flush=True)

    sample_count = min(256, len(labels["row_index"]))
    sample_labels = {key: np.asarray(value[:sample_count]) for key, value in labels.items()}
    node_trial_names = nodes["trial_names"].astype(str)[np.asarray(nodes["trial"], dtype=np.int64)]
    row_trial_names = rows["trial_names"].astype(str)[np.asarray(rows["row_trial"], dtype=np.int64)]
    sample_query_names = row_trial_names[np.asarray(sample_labels["row_index"], dtype=np.int64)]
    sample_same = np.all(node_trial_names[np.asarray(sample_labels["candidate_ids"], dtype=np.int64)] ==
                         sample_query_names[:, None], axis=1)
    for variant in ("meas", "cmd"):
        sample_delta, _ = _variant_deltas(rows, sample_labels, nodes, event_points, variant)
        sample_goals = _apply_deltas(sample_labels["goals"], sample_delta,
                                     norm["cmd_mean"], norm["cmd_std"])
        if not np.all(np.isfinite(sample_goals)):
            raise PolicyLearningError(f"K2 sample goals are non-finite for {variant}")
        if not np.all(np.abs(np.asarray(sample_labels["weights"], dtype=np.float64).sum(axis=1) - 1.0) <= 1e-6):
            raise PolicyLearningError(f"K2 sample weights do not sum to one for {variant}")
        if np.any(sample_same) and not np.array_equal(sample_goals[sample_same], sample_labels["goals"][sample_same]):
            raise PolicyLearningError(f"K3 sample same-trial-only rows changed for {variant}")
    print(f"labels_cmd_obj K1-K3 sample precheck passed: {sample_count} rows", flush=True)

    variant_results = {}
    variant_payload = {}
    for variant in ("meas", "cmd"):
        deltas, delta_stats = _variant_deltas(rows, labels, nodes, event_points, variant)
        goals = _apply_deltas(labels["goals"], deltas, norm["cmd_mean"], norm["cmd_std"])
        if not np.all(np.isfinite(goals)):
            raise PolicyLearningError(f"K2 non-finite translated goals for {variant}")
        weight_sum = np.asarray(labels["weights"], dtype=np.float64).sum(axis=1)
        if not np.all(np.abs(weight_sum - 1.0) <= 1e-6):
            raise PolicyLearningError(f"K2 weights do not sum to one for {variant}")
        node_trial_names = nodes["trial_names"].astype(str)[np.asarray(nodes["trial"], dtype=np.int64)]
        row_trial_names = rows["trial_names"].astype(str)[np.asarray(rows["row_trial"], dtype=np.int64)]
        same_trial_rows = np.all(node_trial_names[np.asarray(labels["candidate_ids"], dtype=np.int64)] ==
                                 row_trial_names[np.asarray(labels["row_index"], dtype=np.int64)[:, None]], axis=1)
        same_trial_count = int(np.count_nonzero(same_trial_rows))
        if same_trial_count and not np.array_equal(goals[same_trial_rows], labels["goals"][same_trial_rows]):
            raise PolicyLearningError(f"K3 same-trial-only rows changed for {variant}")
        metrics = _label_window_metrics(rows, cmd, goals, labels["weights"], labels["row_index"],
                                        event_points, align, norm["cmd_mean"], norm["cmd_std"], offset)
        metrics["delta"] = delta_stats
        metrics["K2"] = {"all_finite": True, "weights_sum_within_1e-6": True}
        metrics["K3"] = {"same_trial_only_row_count": same_trial_count,
                          "unchanged": True if same_trial_count else None}
        variant_results[variant] = metrics
        variant_payload[variant] = (goals, deltas)
        print(f"labels_cmd_obj {variant}: selection_score_mm={metrics['selection_score_mm']:.6f}", flush=True)

    selected = min(("meas", "cmd"), key=lambda name: variant_results[name]["selection_score_mm"])
    selected_goals, selected_deltas = variant_payload[selected]
    train_rows = np.asarray(labels["row_index"], dtype=np.int64)
    physical_first = (selected_goals[:, :, :10].astype(np.float64) * norm["cmd_std"][None, None, :] +
                      norm["cmd_mean"][None, None, :])
    expected = np.einsum("bs,bsd->bd", np.asarray(labels["weights"], dtype=np.float64), physical_first)
    pos, rot = absolute_pose_errors(expected, rows["hand_p"][train_rows], rows["hand_r6"][train_rows])
    phases = np.asarray(rows["phase"][train_rows], dtype=np.int64)
    weighted_waypoint = {
        "position_mm": stages._phase_percentiles(pos, phases, unit="mm"),
        "rotation_deg": stages._phase_percentiles(rot, phases, unit="deg"),
    }
    summary = {
        "stage": "labels_cmd_obj", "row_count": len(train_rows), "selected_variant": selected,
        "selection_score_mean_grasp_release_demo_row_p50_mm": variant_results[selected]["selection_score_mm"],
        "selection": {name: {"grasp_demo_row_error_mm_p50": variant_results[name]["grasp"]["demo_row_error_mm_p50"],
                             "release_demo_row_error_mm_p50": variant_results[name]["release"]["demo_row_error_mm_p50"],
                             "mean_p50_mm": variant_results[name]["selection_score_mm"]}
                      for name in ("meas", "cmd")},
        "variants": variant_results,
        "weighted_delta_norm_mm_p50_p90_by_phase": variant_results[selected]["delta"]["weighted_norm_mm_by_phase_p50_p90"],
        "delta_zero_slot_count": variant_results[selected]["delta"]["zero_delta_slot_count"],
        "delta_missing_required_position_slot_count": variant_results[selected]["delta"]["missing_required_position_slot_count"],
        "weighted_waypoint1_vs_measured": weighted_waypoint,
        "K1": {"pass": True, "scope_rows": len(train_rows), "zero_delta_goals_bit_identical": True},
        "K2": {"all_finite": bool(np.all(np.isfinite(selected_goals))),
               "weights_sum_within_1e-6": bool(np.all(np.abs(np.asarray(labels["weights"], dtype=np.float64).sum(axis=1) - 1.0) <= 1e-6))},
        "K3": variant_results[selected]["K3"],
        "seconds": time.perf_counter() - started,
    }
    if not summary["K2"]["all_finite"] or not summary["K2"]["weights_sum_within_1e-6"]:
        raise PolicyLearningError(f"labels_cmd_obj K2 failed: {summary['K2']}")

    LABEL_OBJ_DIR.parent.mkdir(parents=True, exist_ok=True)
    building = LABEL_OBJ_DIR.with_name(f"{LABEL_OBJ_DIR.name}.building.{os.getpid()}")
    building.mkdir(parents=False, exist_ok=False)
    copied = {
        "row_index.npy": np.asarray(labels["row_index"], dtype=np.int64),
        "zhat.npy": np.asarray(labels["zhat"], dtype=np.float32),
        "mprev.npy": np.asarray(labels["mprev"], dtype=np.uint8),
        "goals.npy": np.asarray(selected_goals, dtype=np.float32),
        "weights.npy": np.asarray(labels["weights"], dtype=np.float32),
        "energy.npy": np.asarray(labels["energy"], dtype=np.float32),
        "candidate_ids.npy": np.asarray(labels["candidate_ids"], dtype=np.int64),
        "map_weights.npy": np.asarray(labels["map_weights"], dtype=np.float32),
        "map_slot.npy": np.asarray(labels["map_slot"], dtype=bool),
        "delta.npy": np.asarray(selected_deltas, dtype=np.float32),
    }
    for name, value in copied.items():
        _save_npy_once(building / name, value)
    with (building / "event_points.json").open("x", encoding="utf-8") as stream:
        json.dump(event_points, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    json_once(building / "summary.json", summary)
    if LABEL_OBJ_DIR.exists():
        raise PolicyLearningError(f"refusing to replace existing label output {LABEL_OBJ_DIR}")
    os.replace(building, LABEL_OBJ_DIR)
    return finish_stage("labels_cmd_obj", input_sha, config_sha, outputs, summary,
                        marker_root=OUTPUT_ROOT)


def run_gc_obj() -> dict:
    _require_ssd_output()
    return stages._train_v3("gc", label_dir=LABEL_OBJ_DIR, output_dir=GC_OBJ_DIR,
                            stage_name="gc_obj",
                            label_done_marker=OUTPUT_ROOT / "labels_cmd_obj.done.json",
                            marker_root=OUTPUT_ROOT,
                            checkpoint_write_each=GC_OBJ_ONLY)


def _check_window_entries(rows: dict, split: dict, align: dict) -> tuple[dict, dict]:
    train_names = set(map(str, split["train_trials"]))
    held_names = set(map(str, split["held_out_trials"]))
    if train_names & held_names:
        raise PolicyLearningError("train and held-out trial sets overlap")
    names = rows["trial_names"].astype(str)
    entries = {window: {name: [] for name in ("train", "held-out")} for window in ("grasp", "release")}
    missing = {window: [] for window in ("grasp", "release")}
    for trial_id, name_value in enumerate(names):
        name = str(name_value)
        split_name = "train" if name in train_names else ("held-out" if name in held_names else None)
        if split_name is None:
            raise PolicyLearningError(f"trial absent from split manifest: {name}")
        for window, phase in (("grasp", 1), ("release", 2)):
            event_row, selected = parcel_follow._trial_window_rows(rows, trial_id, phase)
            if event_row is None:
                missing[window].append(name)
                continue
            if name not in align:
                missing[window].append(name)
                continue
            tip_key = "g_tip" if window == "grasp" else "b_tip"
            point = align[name].get(tip_key)
            if point is None:
                missing[window].append(name)
                continue
            event_time = int(rows["row_times_ns"][event_row])
            for row in selected:
                delta_ns = event_time - int(rows["row_times_ns"][row])
                waypoint = int(np.clip(np.rint(delta_ns / 200_000_000.0), 0, 4))
                entries[window][split_name].append((int(row), waypoint, name, np.asarray(point, dtype=np.float64)))
    return entries, missing


def _label_pad_for_entries(entries: list[tuple], labels: dict, row_local: dict[int, int],
                           mean: np.ndarray, std: np.ndarray, offset: np.ndarray) -> np.ndarray:
    row_ids = np.asarray([item[0] for item in entries], dtype=np.int64)
    waypoints = np.asarray([item[1] for item in entries], dtype=np.int64)
    local = np.asarray([row_local[int(row)] for row in row_ids], dtype=np.int64)
    return _goal_pads(labels["goals"][local], labels["weights"][local], waypoints,
                      mean, std, offset)


def _summarize_c2_group(entries: list[tuple], predictions: dict[str, np.ndarray],
                        prediction_local: dict[int, int], cmd_chunks: np.ndarray,
                        label_sources: dict[str, dict], label_local: dict[int, int],
                        mean: np.ndarray, std: np.ndarray, offset: np.ndarray,
                        prediction_sources: tuple[str, ...] = ("BC", "GC v3", "GC-obj")) -> tuple[dict, dict]:
    if not entries:
        return {"row_count": 0, "trial_count": 0, "sources": {}}, {"trial_means": {}}
    row_ids = np.asarray([item[0] for item in entries], dtype=np.int64)
    waypoints = np.asarray([item[1] for item in entries], dtype=np.int64)
    trial_names = np.asarray([item[2] for item in entries], dtype=str)
    parcel_points = np.asarray([item[3] for item in entries], dtype=np.float64)
    demo = np.asarray([_pad_position(cmd_chunks[row, waypoint], offset)
                       for row, waypoint in zip(row_ids, waypoints, strict=True)], dtype=np.float64)
    values: dict[str, np.ndarray] = {"demo": demo}
    for source in prediction_sources:
        values[source] = np.asarray([
            _pad_position(predictions[source][prediction_local[int(row)], waypoint], offset)
            for row, waypoint in zip(row_ids, waypoints, strict=True)], dtype=np.float64)
    for source, labels in label_sources.items():
        values[source] = _label_pad_for_entries(entries, labels, label_local,
                                                  mean, std, offset)
    source_stats = {}
    plot_data = {"trial_means": {}}
    for source, source_values in values.items():
        if source == "demo":
            row_error = None
        else:
            row_error = _percentiles(np.linalg.norm(source_values - demo, axis=1) * 1000.0)
        trial_means = {}
        for name in dict.fromkeys(trial_names.tolist()):
            mask = trial_names == name
            trial_means[name] = {
                "source": np.mean(source_values[mask], axis=0),
                "demo": np.mean(demo[mask], axis=0),
                "measured": parcel_points[np.flatnonzero(mask)[0]],
            }
        axes = {}
        for dim, axis_name in enumerate(("x", "y", "z")):
            axes[axis_name] = {
                "measured_event": parcel_follow._axis_fit(
                    np.asarray([x["measured"][dim] for x in trial_means.values()]),
                    np.asarray([x["source"][dim] for x in trial_means.values()])),
                "demo": parcel_follow._axis_fit(
                    np.asarray([x["demo"][dim] for x in trial_means.values()]),
                    np.asarray([x["source"][dim] for x in trial_means.values()])),
            }
        source_stats[source] = {
            "row_count": int(len(source_values)), "trial_count": int(len(trial_means)),
            "row_error_reference": None if row_error is None else "demo",
            "row_error_mm_p50_p90": row_error,
            "trial_axis_A_event_parcel": {axis: axes[axis]["measured_event"] for axis in ("x", "y", "z")},
            "trial_axis_B_demo": {axis: axes[axis]["demo"] for axis in ("x", "y", "z")},
        }
        plot_data["trial_means"][source] = [
            {"trial": name, "source": item["source"].tolist(), "parcel_tip": item["measured"].tolist()}
            for name, item in trial_means.items()]
    return {"row_count": int(len(entries)), "trial_count": int(len(set(trial_names.tolist()))),
            "sources": source_stats}, plot_data


def _draw_scatter_xyz(path: Path, window: str, groups: dict) -> None:
    colors = {"demo": (70, 70, 70), "BC": (30, 70, 220), "GC v3": (30, 150, 30),
              "GC-obj": (210, 80, 20), "label": (180, 40, 180), "label_obj": (30, 170, 180)}
    panel_w, panel_h = 600, 420
    width, height = panel_w * 3, panel_h * 2 + 50
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    for row, split_name in enumerate(("train", "held-out")):
        group = groups[split_name]
        for axis, axis_name in enumerate(("x", "y", "z")):
            x0, y0 = axis * panel_w + 38, row * panel_h + 45
            x1, y1 = x0 + panel_w - 72, y0 + panel_h - 100
            cv2.putText(canvas, f"{split_name}  {window}  {axis_name} (m)", (x0, y0 - 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)
            pairs = []
            for source, trials in group.get("plot", {}).get("trial_means", {}).items():
                for item in trials:
                    pairs.append((source, float(item["parcel_tip"][axis]), float(item["source"][axis])))
            if not pairs:
                continue
            values = [v for _, x, y in pairs for v in (x, y)]
            low, high = min(values), max(values)
            pad = max((high - low) * 0.08, 0.005)
            low, high = low - pad, high + pad
            def point(x, y):
                px = int(x0 + (x - low) / (high - low) * (x1 - x0))
                py = int(y1 - (y - low) / (high - low) * (y1 - y0))
                return px, py
            cv2.line(canvas, (x0, y1), (x1, y1), (0, 0, 0), 1)
            cv2.line(canvas, (x0, y0), (x0, y1), (0, 0, 0), 1)
            cv2.line(canvas, point(low, low), point(high, high), (120, 120, 120), 1, cv2.LINE_AA)
            for source, x, y in pairs:
                cv2.circle(canvas, point(x, y), 4, colors[source], -1, cv2.LINE_AA)
    legend_y = height - 15
    x = 28
    for name, color in colors.items():
        cv2.circle(canvas, (x + 5, legend_y - 4), 5, color, -1)
        cv2.putText(canvas, name, (x + 16, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1)
        x += 205
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise PolicyLearningError(f"could not write C2 scatter figure {path}")


def _write_real_reference(step: int, checkpoint: Path, rows: dict,
                          diag_trials: np.ndarray, diag_rows: np.ndarray,
                          diag_v2_indices: np.ndarray, token_path: Path,
                          row_frame: np.ndarray, device: torch.device) -> Path:
    destination = GC_OBJ_DIR / f"real_ref_h_gc_{step}.npz"
    if destination.exists():
        raise PolicyLearningError(f"refusing to overwrite client reference {destination}")
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    pool = HeadTokenPool().to(device).eval()
    pool.load_state_dict(state["pool"], strict=True)
    cache = np.load(token_path, mmap_mode="r", allow_pickle=False)
    frames = np.asarray(row_frame[diag_v2_indices], dtype=np.int64)
    result = np.empty((len(frames), 128), dtype=np.float32)
    with torch.inference_mode():
        for lo in range(0, len(frames), 64):
            hi = min(len(frames), lo + 64)
            token_batch = torch.from_numpy(stages._read_cached_tokens_sorted(cache, frames[lo:hi])).to(
                device=device, dtype=torch.float32)
            result[lo:hi] = pool(token_batch).float().cpu().numpy()
    temporary = destination.with_name(f"{destination.name}.tmp.{os.getpid()}")
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, trial=np.asarray(diag_trials).astype(str),
                            row=np.asarray(diag_rows, dtype=np.int64), h_gc=result)
    os.replace(temporary, destination)
    del pool, cache, state
    torch.cuda.empty_cache()
    return destination


def _c1_rows(metrics: dict, source: str, definition: str) -> list[dict]:
    result = []
    for phase in ("0", "1", "2"):
        item = metrics["by_phase"][phase]
        result.append({"source": source, "definition": definition, "phase": int(phase),
                       "count": int(item["count"]),
                       "position_mm": item["waypoint1_position_error_mm"],
                       "rotation_deg": item["waypoint1_rotation_error_deg"],
                       "ik_failure_rate": item["ik_failure_rate"],
                       "grip_close_ratio": item["grip_close_ratio"]})
    return result


def _run_c1(rows: dict, check_v3: dict) -> dict:
    if not torch.cuda.is_available():
        raise PolicyLearningError("check_gc_obj requires CUDA")
    selected, future, _identity = stages._heldout_decisions(rows)
    old = check_v3["by_policy"]
    current: dict[str, dict] = {}
    rows_used = {"selected": selected.tolist(), "future": future.tolist()}
    theta = float(check_v3["theta_rad"])
    kin = G1Dex1Model()
    rows_out = []
    for source, policy in (("BC", "bc"), ("GC v3", "gc")):
        rows_out.extend(_c1_rows(old["bc_v3" if policy == "bc" else "gc_v3"], source, "r+5 (existing check_v3)"))
        prediction = stages._predict_training_rows(policy, rows, selected, step=100_000)
        current[source] = stages._decision_metrics(rows, selected, selected, prediction, theta, kin)
        rows_out.extend(_c1_rows(current[source], source, "r (current command)"))
        del prediction
        torch.cuda.empty_cache()
    gc_obj = {}
    for step in FLOW_CHECKPOINTS:
        checkpoint = GC_OBJ_DIR / f"ema_{step}.pt"
        prediction = stages._predict_training_rows("gc", rows, selected, step=step,
                                                    checkpoint_path=checkpoint)
        previous = stages._decision_metrics(rows, selected, future, prediction, theta, kin)
        corrected = stages._decision_metrics(rows, selected, selected, prediction, theta, kin)
        gc_obj[str(step)] = {"r_plus_5": previous, "r": corrected}
        rows_out.extend(_c1_rows(previous, f"GC-obj {step}", "r+5"))
        rows_out.extend(_c1_rows(corrected, f"GC-obj {step}", "r"))
        del prediction
        torch.cuda.empty_cache()
    return {"row_count": int(len(selected)), "phase_counts": {
                str(p): int(np.count_nonzero(rows["phase"][selected] == p)) for p in (0, 1, 2)},
            "rows": rows_used, "BC_GC_v3_current_r": current,
            "GC_obj": gc_obj, "table_rows": rows_out}


def _run_c1_gc_obj_only(rows: dict, theta: float) -> dict:
    if not torch.cuda.is_available():
        raise PolicyLearningError("check_gc_obj requires CUDA")
    selected, future, identities = stages._heldout_decisions(rows)
    kin = G1Dex1Model()
    gc_obj = {}
    rows_out = []
    for step in FLOW_CHECKPOINTS:
        checkpoint = GC_OBJ_DIR / f"ema_{step}.pt"
        prediction = stages._predict_training_rows("gc", rows, selected, step=step,
                                                    checkpoint_path=checkpoint)
        previous = stages._decision_metrics(rows, selected, future, prediction, theta, kin)
        corrected = stages._decision_metrics(rows, selected, selected, prediction, theta, kin)
        gc_obj[str(step)] = {"r_plus_5": previous, "r": corrected}
        rows_out.extend(_c1_rows(previous, f"GC-obj {step}", "r+5"))
        rows_out.extend(_c1_rows(corrected, f"GC-obj {step}", "r"))
        del prediction
        torch.cuda.empty_cache()
    return {"row_count": int(len(selected)),
            "phase_counts": {str(p): int(np.count_nonzero(rows["phase"][selected] == p))
                             for p in (0, 1, 2)},
            "rows": {"selected": selected.tolist(), "future": future.tolist(),
                     "identity": identities.tolist()},
            "GC_obj": gc_obj, "table_rows": rows_out}


def _run_c2(rows: dict, cmd: dict, labels_old: dict, labels_obj: dict,
            align_doc: dict, split: dict,
            checkpoints: dict[str, Path], norm: dict, *, gc_obj_only: bool = False) -> tuple[dict, dict]:
    align = {str(item["trial"]): item for item in align_doc["trials"]}
    offset = np.asarray(align_doc["o_f_tip"], dtype=np.float64)
    windows, missing = _check_window_entries(rows, split, align)
    all_rows = sorted({entry[0] for window in windows.values()
                       for split_rows in window.values() for entry in split_rows})
    if not all_rows:
        raise PolicyLearningError("C2 has no event-window rows")
    query = np.asarray(all_rows, dtype=np.int64)
    prediction_local = {int(row): i for i, row in enumerate(query)}
    predictions = {}
    prediction_specs = (("GC-obj", "gc", checkpoints["100000"]),) if gc_obj_only else (
        ("BC", "bc", V3_ROOT / "bc/ema_100000.pt"),
        ("GC v3", "gc", V3_ROOT / "gc/ema_100000.pt"),
        ("GC-obj", "gc", checkpoints["100000"]),
    )
    for source, policy, checkpoint in prediction_specs:
        predictions[source] = stages._predict_training_rows(policy, rows, query,
                                                             checkpoint_path=checkpoint)
        torch.cuda.empty_cache()
    old_local = {int(row): local for local, row in enumerate(np.asarray(labels_old["row_index"], dtype=np.int64))}
    if not np.array_equal(labels_old["row_index"], labels_obj["row_index"]):
        raise PolicyLearningError("C2 old and object-frame label row_index arrays differ")
    for window in ("grasp", "release"):
        for split_name in ("train", "held-out"):
            entries = windows[window][split_name]
            labels_available = {}
            if split_name == "train":
                labels_available = {
                    "label": {"goals": labels_old["goals"], "weights": labels_old["weights"]},
                    "label_obj": {"goals": labels_obj["goals"], "weights": labels_obj["weights"]},
                }
            group, plot = _summarize_c2_group(entries, predictions, prediction_local,
                                               cmd["chunks"], labels_available, old_local,
                                               norm["cmd_mean"], norm["cmd_std"], offset,
                                               prediction_sources=tuple(item[0] for item in prediction_specs))
            windows[window][split_name] = group | {"plot": plot}
    return {"windows": windows, "missing_event_trials": missing}, predictions


def _real_reference_rows(rows: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(V1_ROOT / "data/rows.npz", allow_pickle=False) as saved:
        v1_ids = saved["row_ids"].astype(np.int64)
        v1_trial = saved["row_trial"].astype(np.int64)
        v1_names = saved["trial_names"].astype(str)
    v1_keys = [(str(v1_names[int(tid)]), int(row)) for tid, row in zip(v1_trial, v1_ids, strict=True)]
    with np.load(DIAG_REAL_REF, allow_pickle=False) as saved:
        diag_trials = saved["trial"].astype(str)
        diag_rows = saved["row"].astype(np.int64)
    diag_keys = [(str(trial), int(row)) for trial, row in zip(diag_trials, diag_rows, strict=True)]
    if len(v1_keys) != len(set(v1_keys)) or len(diag_keys) != len(set(diag_keys)) or set(v1_keys) != set(diag_keys):
        raise PolicyLearningError("C3 diag/real_ref keys do not exactly match V1 real rows")
    v2_names = rows["trial_names"].astype(str)
    v2_keys = [(str(v2_names[int(tid)]), int(row)) for tid, row in
               zip(rows["row_trial"], rows["row_ids"], strict=True)]
    v2_lookup = {key: index for index, key in enumerate(v2_keys)}
    try:
        v2_indices = np.asarray([v2_lookup[key] for key in diag_keys], dtype=np.int64)
    except KeyError as exc:
        raise PolicyLearningError(f"C3 V1 diag row missing from V2 real rows: {exc}") from exc
    return diag_trials, diag_rows, v2_indices


def _c2_source_table(result: dict, window: str, split_name: str) -> list[dict]:
    group = result["windows"][window][split_name]
    rows = []
    for source, item in group["sources"].items():
        rows.append({"window": window, "split": split_name, "source": source,
                     "row_count": item["row_count"], "trial_count": item["trial_count"],
                     "row_error_mm_p50_p90": item["row_error_mm_p50_p90"],
                     "trial_axis_A_event_parcel": item["trial_axis_A_event_parcel"],
                     "trial_axis_B_demo": item["trial_axis_B_demo"]})
    return rows


def _check_inputs(token_path: Path, *, gc_obj_only: bool = False) -> tuple[list[Path], list[Path]]:
    checkpoint_paths = [GC_OBJ_DIR / f"ema_{step}.pt" for step in FLOW_CHECKPOINTS]
    ref_paths = [GC_OBJ_DIR / f"real_ref_h_gc_{step}.npz" for step in FLOW_CHECKPOINTS]
    inputs = [ROWS, CMD_FILE, CMD_NORM, NODES, SPLIT, ALIGN_REF,
              V3_ROOT / "bc/ema_100000.pt", V3_ROOT / "gc/ema_100000.pt",
              *checkpoint_paths, V3_ROOT / "bc/summary.json", V3_ROOT / "gc/summary.json",
              GC_OBJ_DIR / "summary.json", V3_ROOT / "labels_cmd.done.json",
              OUTPUT_ROOT / "labels_cmd_obj.done.json", V3_ROOT / "gc_v3.done.json",
              OUTPUT_ROOT / "gc_obj.done.json", V3_ROOT / "bc_v3.done.json",
              V3_ROOT / "check_v3/summary.json", V3_ROOT / "check_v3.done.json",
              V3_ROOT / "diag/real_ref.npz", V1_ROOT / "data/rows.npz",
              V2_ROOT / "norm.npz", stages.HEAD_ROW_FRAME, stages.HEAD_TOKENS_SUMMARY,
              token_path,
              *[LABEL_DIR / name for name in _LABEL_NAMES],
              *[LABEL_OBJ_DIR / name for name in (*_LABEL_NAMES, "delta.npy", "event_points.json")],
              Path(__file__).resolve().parents[3] / "assets/robot/g1_29dof_with_dex1.urdf"]
    if gc_obj_only:
        inputs = [ROWS, CMD_FILE, CMD_NORM, NODES, SPLIT, ALIGN_REF,
                  *checkpoint_paths, GC_OBJ_DIR / "summary.json", V3_ROOT / "labels_cmd.done.json",
                  OUTPUT_ROOT / "labels_cmd_obj.done.json", OUTPUT_ROOT / "gc_obj.done.json",
                  V1_ROOT / "data/rows.npz", V2_ROOT / "norm.npz", stages.HEAD_ROW_FRAME,
                  stages.HEAD_TOKENS_SUMMARY, token_path, THETA_SUMMARY,
                  *[LABEL_DIR / name for name in _LABEL_NAMES],
                  *[LABEL_OBJ_DIR / name for name in (*_LABEL_NAMES, "delta.npy", "event_points.json")],
                  Path(__file__).resolve().parents[3] / "assets/robot/g1_29dof_with_dex1.urdf"]
    outputs = [CHECK_DIR / "summary.json", *ref_paths,
               FIGURE_DIR / "scatter_grasp.png", FIGURE_DIR / "scatter_release.png", REPORT_PATH]
    if gc_obj_only:
        outputs.append(CHECK_DIR / "identity.json")
    return inputs, outputs


def _check_config(*, gc_obj_only: bool = False) -> dict:
    config = {
        "stage": "check_gc_obj", "checkpoint_steps": list(FLOW_CHECKPOINTS),
        "C1": "heldout decisions; legacy r+5 and corrected current r; _decision_metrics",
        "C2": "parcel_follow windows; train/held-out; axes xyz; event measured pad and demo references",
        "C3": "gc_obj checkpoint HeadTokenPool output; exact diag/real_ref key order",
        "analysis_root": str(ANALYSIS_ROOT), "output_root": str(OUTPUT_ROOT),
        "flow_sample_steps": 10,
    }
    if gc_obj_only:
        config["mode"] = "gc_obj_only"
        config["C3"] = "gc_obj checkpoint HeadTokenPool output; all V2 rows in V2 row order"
        config["C4"] = {
            "identity_rows": 4,
            "policy_name": "gc_v3",
            "checkpoint": str(GC_OBJ_DIR / "ema_100000.pt"),
            "limits": {"position_mm": 1.0, "rotation_deg": 0.5, "grip_rad": 0.01},
        }
    return config


def run_check_gc_obj() -> dict:
    _require_ssd_output()
    token_path = stages._head_tokens_path()
    inputs, outputs = _check_inputs(token_path, gc_obj_only=GC_OBJ_ONLY)
    config = _check_config(gc_obj_only=GC_OBJ_ONLY)
    started, input_sha, config_sha, done = stage_start(
        "check_gc_obj", inputs, config, outputs, marker_root=OUTPUT_ROOT)
    if done is not None:
        return {"stage": "check_gc_obj", "skipped": True, **done["result"]}
    if not torch.cuda.is_available():
        raise PolicyLearningError("check_gc_obj requires CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    rows = stages._load_npz(ROWS)
    cmd = stages._load_npz(CMD_FILE, ("chunks", "y_cmd", "future_indices"))
    norm = stages._load_npz(CMD_NORM)
    old_labels = {name.removesuffix(".npy"): np.load(LABEL_DIR / name, mmap_mode="r", allow_pickle=False)
                  for name in ("row_index.npy", "goals.npy", "weights.npy")}
    obj_labels = {name.removesuffix(".npy"): np.load(LABEL_OBJ_DIR / name, mmap_mode="r", allow_pickle=False)
                  for name in ("row_index.npy", "goals.npy", "weights.npy")}
    nodes = stages._load_npz(NODES)
    align_doc = read_json(ALIGN_REF)
    split = read_json(SPLIT)
    gc_training = read_json(GC_OBJ_DIR / "summary.json")
    theta_doc = read_json(THETA_SUMMARY if GC_OBJ_ONLY else V3_ROOT / "check_v3/summary.json")
    if GC_OBJ_ONLY:
        thresholds = [float(item["arms"]["right"]["theta"])
                      for item in theta_doc["per_trial"].values()
                      if item["arms"]["right"]["theta"] is not None]
        if not thresholds:
            raise PolicyLearningError("theta summary has no right-arm thresholds")
        theta = float(np.median(thresholds))
        c1 = _run_c1_gc_obj_only(rows, theta)
    else:
        theta = float(theta_doc["theta_rad"])
        c1 = _run_c1(rows, theta_doc)
    c2, _predictions = _run_c2(rows, cmd, old_labels, obj_labels, align_doc, split,
                               {str(step): GC_OBJ_DIR / f"ema_{step}.pt" for step in FLOW_CHECKPOINTS}, norm,
                               gc_obj_only=GC_OBJ_ONLY)
    del _predictions
    torch.cuda.empty_cache()

    if GC_OBJ_ONLY:
        diag_trials = rows["trial_names"].astype(str)[np.asarray(rows["row_trial"], dtype=np.int64)]
        diag_rows = np.asarray(rows["row_ids"], dtype=np.int64)
        diag_v2_indices = np.arange(len(diag_rows), dtype=np.int64)
    else:
        diag_trials, diag_rows, diag_v2_indices = _real_reference_rows(rows)
    row_frame = np.asarray(np.load(stages.HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False), dtype=np.int64)
    if np.any(diag_v2_indices >= len(row_frame)):
        raise PolicyLearningError("C3 row_frame mapping is out of range")
    ref_paths = {}
    for step in FLOW_CHECKPOINTS:
        ref_paths[str(step)] = str(_write_real_reference(
            step, GC_OBJ_DIR / f"ema_{step}.pt", rows, diag_trials, diag_rows,
            diag_v2_indices, token_path, row_frame, device))

    figures = {window: FIGURE_DIR / f"scatter_{window}.png" for window in ("grasp", "release")}
    for window in ("grasp", "release"):
        _draw_scatter_xyz(figures[window], window, c2["windows"][window])
        for split_name in ("train", "held-out"):
            c2["windows"][window][split_name].pop("plot", None)
    c2_table = [row for window in ("grasp", "release") for split_name in ("train", "held-out")
                for row in _c2_source_table(c2, window, split_name)]
    c4 = None
    identities = None
    if GC_OBJ_ONLY:
        _, _, identity_indices = stages._heldout_decisions(rows)
        identity_predictions = stages._predict_training_rows(
            "gc", rows, identity_indices, checkpoint_path=GC_OBJ_DIR / "ema_100000.pt")
        row_frame = np.asarray(np.load(stages.HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False),
                               dtype=np.int64)
        with np.load(stages.HEAD_FRAMES, allow_pickle=False) as saved:
            frames = {key: saved[key].copy() for key in saved.files}
        align = read_json(stages.TIME_ALIGN)["per_trial"]
        identities = [
            stages._identity_row(int(index), rows, row_frame, frames, align,
                                 {"gc_v3": identity_predictions[local]}, policies=("gc_v3",))
            for local, index in enumerate(identity_indices)
        ]
        del identity_predictions
        torch.cuda.empty_cache()
        equivalence = stages._runtime_equivalence(
            identities, rows, policies=("gc_v3",),
            checkpoint_paths={"gc_v3": GC_OBJ_DIR / "ema_100000.pt"})
        if not equivalence["passed"]:
            raise PolicyLearningError(f"GC-obj real inference path hard check failed: {equivalence}")
        c4 = {"identity_row_count": len(identities), "identity": {"rows": identities},
              "real_path_equivalence": equivalence}
    result = {
        "stage": "check_gc_obj", "mode": "gc_obj_only" if GC_OBJ_ONLY else "legacy",
        "theta_rad": theta, "C1": c1, "C2": c2,
        "C2_table": c2_table, "C3_real_reference_files": ref_paths,
        "gc_obj_training": gc_training,
        "figures": {key: str(path) for key, path in figures.items()},
        "analysis_root": str(ANALYSIS_ROOT), "seconds": time.perf_counter() - started,
    }
    if c4 is not None:
        result["C4"] = {key: value for key, value in c4.items() if key != "identity"}
    report = _render_report_gc_obj_only(result) if GC_OBJ_ONLY else _render_report(result)
    CHECK_DIR.mkdir(parents=True, exist_ok=False)
    json_once(CHECK_DIR / "summary.json", result)
    if identities is not None:
        json_once(CHECK_DIR / "identity.json", {"rows": identities})
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    return finish_stage("check_gc_obj", input_sha, config_sha, outputs, result,
                        marker_root=OUTPUT_ROOT)


def _fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}g}"
    return str(value)


def _render_report(summary: dict) -> str:
    label_summary = read_json(LABEL_OBJ_DIR / "summary.json")
    train = summary["gc_obj_training"]
    lines = ["# BOOST gray v3 GC object-frame labels (gc_obj)", "",
             "## labels_cmd_obj 변형 선택", "",
             "| 변형 | grasp 행 오차 p50 (mm) | release 행 오차 p50 (mm) | 선택 점수 평균 (mm) |", "|---|---:|---:|---:|"]
    for variant in ("meas", "cmd"):
        item = label_summary["selection"][variant]
        lines.append(f"| {variant} | {_fmt(item['grasp_demo_row_error_mm_p50'])} | {_fmt(item['release_demo_row_error_mm_p50'])} | {_fmt(item['mean_p50_mm'])} |")
    lines += ["", f"채택 변형: **{label_summary['selected_variant']}** (grasp/release 행 오차 p50 평균이 더 작음).", "",
              "### 채택 변형 목표 오차 기울기", "",
              "| 창 | 축 | event measured β/R²/spread | demo β/R²/spread | 행 수 | trial 수 |", "|---|---|---|---|---:|---:|"]
    selected_metrics = label_summary["variants"][label_summary["selected_variant"]]
    for window in ("grasp", "release"):
        for axis in ("x", "y", "z"):
            item = selected_metrics[window]["axes"][axis]
            def fit(value):
                return " / ".join(_fmt(value[k]) for k in ("slope", "r2", "spread_ratio"))
            lines.append(f"| {window} | {axis} | {fit(item['measured_event'])} | {fit(item['demo'])} | {selected_metrics[window]['row_count']} | {selected_metrics[window]['trial_count']} |")
    lines += ["", "### Δ 통계와 K1–K3", "",
              "| 항목 | 값 |", "|---|---:|"]
    for phase in ("0", "1", "2"):
        p50, p90 = label_summary["weighted_delta_norm_mm_p50_p90_by_phase"][phase]
        lines.append(f"| phase {phase} 가중 ‖Δ‖ p50/p90 (mm) | {_fmt(p50)} / {_fmt(p90)} |")
    lines += [f"| Δ=0 슬롯 수 | {label_summary['delta_zero_slot_count']} |",
              f"| 필요한 사건 위치 누락 슬롯 수 | {label_summary['delta_missing_required_position_slot_count']} |",
              f"| K1 zero-delta exact identity | {label_summary['K1']['pass']} ({label_summary['K1']['scope_rows']}행) |",
              f"| K2 finite goals / weights sum | {label_summary['K2']['all_finite']} / {label_summary['K2']['weights_sum_within_1e-6']} |",
              f"| K3 same-trial-only rows / unchanged | {label_summary['K3']['same_trial_only_row_count']} / {label_summary['K3']['unchanged']} |",
              "", "### `weighted_waypoint1_vs_measured`", "",
              "| phase | n | 위치 p50/p90 (mm) | 회전 p50/p90 (°) |", "|---:|---:|---|---|"]
    for phase in ("0", "1", "2"):
        pos = label_summary["weighted_waypoint1_vs_measured"]["position_mm"]["by_phase"][phase]
        rot = label_summary["weighted_waypoint1_vs_measured"]["rotation_deg"]["by_phase"][phase]
        lines.append(f"| {phase} | {pos['count']} | {_fmt(pos['p50'])}/{_fmt(pos['p90'])} | {_fmt(rot['p50'])}/{_fmt(rot['p90'])} |")

    lines += ["", "## gc_obj 학습", "",
              f"- 실행 시간: {_fmt(train['seconds'], 6)} s; device: `{train['device']}`.",
              f"- 조건 {train['condition_dim']}, 출력 {train['action_dim']}, batch {train['config']['batch']}, steps {train['steps']}, seed {train['config']['seed']}.",
              f"- token storage: `{train['token_storage']['mode']}`; token bytes: {train['token_storage']['token_bytes']}.",
              f"- GPU peak allocated/reserved: {train['gpu_peak_allocated_bytes']} / {train['gpu_peak_reserved_bytes']} bytes.",
              "", "| step | MSE | 평균 step (s) | ETA (s) |", "|---:|---:|---:|---:|"]
    for item in train["loss_and_timing"]:
        lines.append(f"| {item['step']} | {_fmt(item['mse'], 7)} | {_fmt(item['step_seconds'], 6)} | {_fmt(item['eta_seconds'], 6)} |")
    lines += ["", f"체크포인트: {', '.join(str(step) for step in FLOW_CHECKPOINTS)}.",
              f"산출물 경로: `{OUTPUT_ROOT}` (라벨, 체크포인트, 검사 결과, 완료 표식).",
              f"checkpoint 경로: `{GC_OBJ_DIR}/ema_{{step}}.pt`.",
              f"단계 wall time (s): labels_cmd_obj {_fmt(label_summary['seconds'], 6)}; gc_obj {_fmt(train['seconds'], 6)}; check_gc_obj {_fmt(summary['seconds'], 6)}.",
              "", "## C1 — held-out real 행동", "",
              f"결정 행 {summary['C1']['row_count']}; phase count {summary['C1']['phase_counts']}.",
              "`r+5`는 기존 check_v3 값(BC/GC v3) 또는 이번 GC-obj 직접 계산, `r`은 현재 명령 기준 재계산입니다.", "",
              "| 정책 | 정의 | phase | n | 위치 p50/p90 (mm) | 회전 p50/p90 (°) | IK 실패율 | grip 닫힘 비율 |",
              "|---|---|---:|---:|---|---|---:|---:|"]
    for item in summary["C1"]["table_rows"]:
        pos, rot = item["position_mm"], item["rotation_deg"]
        lines.append(f"| {item['source']} | {item['definition']} | {item['phase']} | {item['count']} | {_fmt(pos['p50'])}/{_fmt(pos['p90'])} | {_fmt(rot['p50'])}/{_fmt(rot['p90'])} | {_fmt(item['ik_failure_rate'])} | {_fmt(item['grip_close_ratio'])} |")

    lines += ["", "## C2 — parcel 추종", "",
              "β/R²/spread는 trial 평균에서 계산했습니다. A 기준은 사건 순간 측정 pad, B 기준은 demo입니다.", ""]
    for window in ("grasp", "release"):
        lines += [f"### {window}", "",
                  "| split | source | 행 | trial | A x β/R² | A y β/R² | A z β/R² | B x β/R² | B y β/R² | B z β/R² | demo 행 오차 p50/p90 (mm) |",
                  "|---|---|---:|---:|---|---|---|---|---|---|---|"]
        for split_name in ("train", "held-out"):
            group = summary["C2"]["windows"][window][split_name]
            for source in ("demo", "BC", "GC v3", "GC-obj", "label", "label_obj"):
                item = group["sources"].get(source)
                if item is None:
                    continue
                def fit(axis, field):
                    value = item[field][axis]
                    return f"{_fmt(value['slope'])}/{_fmt(value['r2'])}"
                err = item["row_error_mm_p50_p90"]
                err_text = "—" if err is None else f"{_fmt(err['p50'])}/{_fmt(err['p90'])}"
                lines.append(f"| {split_name} | {source} | {item['row_count']} | {item['trial_count']} | {fit('x','trial_axis_A_event_parcel')} | {fit('y','trial_axis_A_event_parcel')} | {fit('z','trial_axis_A_event_parcel')} | {fit('x','trial_axis_B_demo')} | {fit('y','trial_axis_B_demo')} | {fit('z','trial_axis_B_demo')} | {err_text} |")
        lines.append("")
    lines += ["## 판정", ""]
    verdicts = []
    grasp_train = summary["C2"]["windows"]["grasp"]["train"]["sources"]
    gc_obj = grasp_train.get("GC-obj", {}).get("trial_axis_B_demo", {})
    gc_v3 = grasp_train.get("GC v3", {}).get("trial_axis_B_demo", {})
    follow = all(gc_obj.get(axis, {}).get("slope") is not None and gc_obj[axis]["slope"] >= 0.7
                 for axis in ("x", "y")) and all(gc_v3.get(axis, {}).get("slope") is not None
                                                   and gc_v3[axis]["slope"] < 0.5 for axis in ("x", "y"))
    verdicts.append("GC-obj는 trial별 parcel 위치를 따라감" if follow else "해당 없음")
    gc_v3_p50 = summary["C1"]["BC_GC_v3_current_r"]["GC v3"]["by_phase"]["0"]["waypoint1_position_error_mm"]["p50"]
    gc_obj_p50 = summary["C1"]["GC_obj"]["100000"]["r"]["by_phase"]["0"]["waypoint1_position_error_mm"]["p50"]
    verdicts.append("새 trial에서도 목표 정확도 개선" if gc_obj_p50 < gc_v3_p50 else "해당 없음")
    lines += [f"- {verdicts[0]}", f"- {verdicts[1]}",
              f"  phase 0 current-r position p50 (mm): GC v3 {_fmt(gc_v3_p50)}, GC-obj {_fmt(gc_obj_p50)}.",
              "", "## C3 — client 진단 기준", "",
              "| checkpoint | reference 파일 |", "|---:|---|"]
    for step, path in summary["C3_real_reference_files"].items():
        lines.append(f"| {step} | `{path}` |")
    lines += ["", "## 그림", "",
              f"- 잡기: `{summary['figures']['grasp']}`",
              f"- 놓기: `{summary['figures']['release']}`",
              "", "## 부록: 수정 내역", "",
              "- `_train_v3`에 label/output/stage 경로 인자를 추가했습니다. 기본 호출의 stage 이름, config, 입력 목록, 출력 경로는 유지됩니다.",
              "- gc_obj는 기존 GC v3 training 설정과 token loading 경로를 사용하고 label directory만 전환했습니다.",
              f"- `labels_cmd_obj`, `gc_obj`, `check_gc_obj` 산출물과 done marker는 `{OUTPUT_ROOT}`에 저장했습니다. 재사용 입력은 기존 V3_ROOT에서 읽습니다.",
              "- 해당 phase event row가 없는 trial의 측정 사건 위치를 `null`로 두도록 수정하고 결과를 재생성했습니다. 수정 전 label stage 결과는 `.r1`로 보존했습니다.", ""]
    return "\n".join(lines)


def _render_report_gc_obj_only(summary: dict) -> str:
    label_summary = read_json(LABEL_OBJ_DIR / "summary.json")
    train = summary["gc_obj_training"]
    lines = ["# BOOST gray combined GC-obj check", "",
             "## 비교군", "",
             "- BC v3 비교: 해당 없음 (비교군 없음)",
             "- GC v3 비교: 해당 없음 (비교군 없음)", "",
             "## C1 — held-out real 행동", "",
             f"결정 행 {summary['C1']['row_count']}; phase count {summary['C1']['phase_counts']}; θ={_fmt(summary['theta_rad'], 7)} rad.", "",
             "| 정책 | 정의 | phase | n | 위치 p50/p90 (mm) | 회전 p50/p90 (°) | IK 실패율 | grip 닫힘 비율 |",
             "|---|---|---:|---:|---|---|---:|---:|"]
    for item in summary["C1"]["table_rows"]:
        pos, rot = item["position_mm"], item["rotation_deg"]
        lines.append(f"| {item['source']} | {item['definition']} | {item['phase']} | {item['count']} | "
                     f"{_fmt(pos['p50'])}/{_fmt(pos['p90'])} | {_fmt(rot['p50'])}/{_fmt(rot['p90'])} | "
                     f"{_fmt(item['ik_failure_rate'])} | {_fmt(item['grip_close_ratio'])} |")
    lines += ["", "## C2 — parcel 추종", "",
              "β/R²/spread는 trial 평균에서 계산했습니다. A 기준은 사건 순간 측정 pad, B 기준은 demo입니다.", ""]
    for window in ("grasp", "release"):
        lines += [f"### {window}", "",
                  "| split | source | 행 | trial | A x β/R² | A y β/R² | A z β/R² | B x β/R² | B y β/R² | B z β/R² | demo 행 오차 p50/p90 (mm) |",
                  "|---|---|---:|---:|---|---|---|---|---|---|---|"]
        for split_name in ("train", "held-out"):
            group = summary["C2"]["windows"][window][split_name]
            for source in ("demo", "GC-obj", "label", "label_obj"):
                item = group["sources"].get(source)
                if item is None:
                    continue
                def fit(axis, field):
                    value = item[field][axis]
                    return f"{_fmt(value['slope'])}/{_fmt(value['r2'])}"
                err = item["row_error_mm_p50_p90"]
                err_text = "—" if err is None else f"{_fmt(err['p50'])}/{_fmt(err['p90'])}"
                lines.append(f"| {split_name} | {source} | {item['row_count']} | {item['trial_count']} | "
                             f"{fit('x', 'trial_axis_A_event_parcel')} | {fit('y', 'trial_axis_A_event_parcel')} | "
                             f"{fit('z', 'trial_axis_A_event_parcel')} | {fit('x', 'trial_axis_B_demo')} | "
                             f"{fit('y', 'trial_axis_B_demo')} | {fit('z', 'trial_axis_B_demo')} | {err_text} |")
        lines.append("")
    lines += ["## C3 — 실측 head 기준", "",
              f"전체 V2 행 순서 reference 파일 수: {len(summary['C3_real_reference_files'])} checkpoint.", "",
              "| checkpoint | reference 파일 |", "|---:|---|"]
    for step, path in summary["C3_real_reference_files"].items():
        lines.append(f"| {step} | `{path}` |")
    lines += ["", "## C4 — 실기 추론 경로 일치", "",
              f"identity 행: {summary['C4']['identity_row_count']}; hard check: {summary['C4']['real_path_equivalence']['passed']}.",
              "", "| 정책 | 행 | 위치 차 (mm) | 회전 차 (°) | grip 차 (rad) |",
              "|---|---|---:|---:|---:|"]
    for policy, records in summary["C4"]["real_path_equivalence"]["by_policy"].items():
        for item in records:
            lines.append(f"| {policy} | {item['trial']}:{item['global_row']} | "
                         f"{item['waypoint1_position_mm']:.6f} | {item['waypoint1_rotation_deg']:.6f} | "
                         f"{item['waypoint1_grip_abs_error_rad']:.7f} |")
    lines += ["", "## GC-obj 학습 요약", "",
              f"steps: {train['steps']}; device: `{train['device']}`; token storage: `{train['token_storage']['mode']}`; "
              f"seconds/step: {_fmt(train.get('seconds_per_step'))}.", "",
              "| step | MSE | 평균 step (s) | ETA (s) |", "|---:|---:|---:|---:|"]
    for item in train["loss_and_timing"]:
        lines.append(f"| {item['step']} | {_fmt(item['mse'], 7)} | {_fmt(item['step_seconds'], 6)} | {_fmt(item['eta_seconds'], 6)} |")
    lines += ["", "## labels_cmd_obj", "",
              f"선택 변형: {label_summary['selected_variant']}; K1: {label_summary['K1']['pass']}; "
              f"K2 finite/sum: {label_summary['K2']['all_finite']}/{label_summary['K2']['weights_sum_within_1e-6']}; "
              f"K3 same-trial/unchanged: {label_summary['K3']['same_trial_only_row_count']}/{label_summary['K3']['unchanged']}.",
              "", f"산출물: `{OUTPUT_ROOT}`.", f"보고서: `{REPORT_PATH}`.", ""]
    return "\n".join(lines)


def run_bundle_gc_obj() -> dict:
    if not GC_OBJ_ONLY:
        raise PolicyLearningError("bundle_gc_obj is available only with BOOST_GRAY_VARIANT=combined")
    _require_ssd_output()
    if not SSD_ROOT.is_mount():
        raise PolicyLearningError(f"SSD is not mounted; refusing to write bundle: {SSD_ROOT}")
    for directory in (MODEL_ROOT, HF_HUB_CACHE, HF_MODULES_CACHE):
        if not directory.is_dir() or not any(directory.iterdir()):
            raise PolicyLearningError(f"required read-only model/cache directory is missing or empty: {directory}")
    checkpoint_paths = [GC_OBJ_DIR / f"ema_{step}.pt" for step in FLOW_CHECKPOINTS]
    input_paths = [V3_ROOT / "cmd_targets.done.json", V3_ROOT / "head_cache.done.json",
                   V3_ROOT / "theia_base.done.json", V3_ROOT / "labels_cmd.done.json",
                   V3_ROOT / "head_tokens.done.json", stages.HEAD_TOKENS_SUMMARY,
                   OUTPUT_ROOT / "labels_cmd_obj.done.json", OUTPUT_ROOT / "gc_obj.done.json",
                   OUTPUT_ROOT / "check_gc_obj.done.json", CHECK_DIR / "summary.json",
                   CHECK_DIR / "identity.json", V3_ROOT / "cmd_targets.npz", V2_ROOT / "norm.npz",
                   THETA_SUMMARY, Path(__file__).resolve().parents[3] / "assets/robot/g1_29dof_with_dex1.urdf",
                   IMAGE_ROOT / "graph/pca_right_wrist.npz", *checkpoint_paths]
    input_paths.extend(stages._all_files(MODEL_ROOT))
    input_paths.extend(stages._all_files(HF_HUB_CACHE))
    input_paths.extend(stages._all_files(HF_MODULES_CACHE))
    config = {
        "stage": "bundle_gc_obj", "mode": "gc_obj_only", "bundle": str(BUNDLE_ROOT),
        "checkpoint_steps": list(FLOW_CHECKPOINTS), "policies": ["gc"], "gc_source": "gc_obj",
        "include": ["GC-obj checkpoints", "norms", "right-wrist PCA/center", "theta",
                    "identity", "Theia-base", "dedicated HF caches", "manifest"],
    }
    inputs, input_sha = stage_hash(input_paths)
    from .common import sha256_json
    config_sha = sha256_json(config)
    marker_path = V3_ROOT / "bundle_gc_obj.done.json"
    summary_path = V3_ROOT / "bundle_gc_obj_summary.json"
    if marker_path.is_file():
        saved_marker = read_json(marker_path)
        recorded_outputs = saved_marker.get("outputs")
        if not isinstance(recorded_outputs, dict):
            raise PolicyLearningError("bundle_gc_obj done marker has no output hash mapping")
        outputs = [Path(path) for path in recorded_outputs]
        done = validate_stage("bundle_gc_obj", input_sha, config_sha, outputs)
        if done is not None:
            return {"stage": "bundle_gc_obj", "skipped": True, **done["result"]}
        raise PolicyLearningError("bundle_gc_obj marker exists but one or more recorded outputs are invalid")
    if BUNDLE_ROOT.exists() or summary_path.exists():
        raise PolicyLearningError("combined bundle or summary exists without a matching done marker; refusing overwrite")

    building = BUNDLE_ROOT.with_name(f".{BUNDLE_ROOT.name}.building")
    if building.exists():
        raise PolicyLearningError(f"incomplete bundle build exists; preserving it for inspection: {building}")
    started = time.perf_counter()
    building.mkdir(parents=True, exist_ok=False)
    try:
        for step, source in zip(FLOW_CHECKPOINTS, checkpoint_paths, strict=True):
            destination = building / "policy_v3/gc" / f"ema_{step}.pt"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        policy_root = building / "policy_v3"
        shutil.copy2(V3_ROOT / "norm_cmd.npz", policy_root / "norm_cmd.npz")
        (building / "policy_v2").mkdir(parents=True, exist_ok=False)
        shutil.copy2(V2_ROOT / "norm.npz", building / "policy_v2/norm.npz")
        pca_dir = building / "pca"
        pca_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(IMAGE_ROOT / "graph/pca_right_wrist.npz", pca_dir / "pca_right_wrist.npz")
        from . import v2_runtime
        blocks = np.zeros((5, 64), dtype=np.float32)
        blocks[4] = v2_runtime._projection_centers()["right_wrist"]
        stages._write_npz_once(pca_dir / "features_mu_sigma.npz", mu=blocks.reshape(-1),
                               component_dims=np.full(5, 64, dtype=np.int32))
        check = read_json(CHECK_DIR / "summary.json")
        real_config = {
            "dataset": "gray", "grip_close_threshold_rad": float(check["theta_rad"]),
            "theta_source": str(THETA_SUMMARY.resolve()), "policies": ["gc"],
            "gc_source": "gc_obj", "variant": "combined",
        }
        stages._write_json_atomic(building / "real_config.json", real_config)
        shutil.copy2(CHECK_DIR / "identity.json", building / "identity.json")
        shutil.copytree(MODEL_ROOT, building / "models/theia-base")
        shutil.copytree(HF_HUB_CACHE, building / "hf_cache_extra")
        shutil.copytree(HF_MODULES_CACHE, building / "hf_modules_extra")

        checkpoint_hashes = {source.name: sha256_file(source) for source in checkpoint_paths}
        payload_count = sum(1 for path in building.rglob("*") if path.is_file()) + 1
        report = (
            "# BOOST gray combined GC-obj bundle\n\n"
            f"- Input manifest SHA256: `{input_sha}`\n"
            f"- Checkpoint SHA256: `{json.dumps(checkpoint_hashes, sort_keys=True)}`\n"
            f"- θ (rad): `{float(check['theta_rad']):.9g}`\n"
            f"- Payload file count (manifest excluded): `{payload_count}`\n"
        )
        (building / "report.md").write_text(report, encoding="utf-8")
        from .gray_real_bundle_v3 import write_manifest, verify_bundle
        write_manifest(building)
        threshold = verify_bundle(building)
        BUNDLE_ROOT.parent.mkdir(parents=True, exist_ok=True)
        os.replace(building, BUNDLE_ROOT)
        threshold = verify_bundle(BUNDLE_ROOT)
        result = {
            "stage": "bundle_gc_obj", "bundle": str(BUNDLE_ROOT), "threshold_rad": threshold,
            "policies": ["gc"], "gc_source": "gc_obj", "payload_file_count": payload_count,
            "input_sha256": input_sha, "checkpoint_sha256": checkpoint_hashes,
            "bundle_manifest_sha256": sha256_file(BUNDLE_ROOT / "manifest.json"),
            "seconds": time.perf_counter() - started,
        }
        json_once(summary_path, result)
        outputs = stages._all_files(BUNDLE_ROOT) + [summary_path]
        return finish_stage("bundle_gc_obj", input_sha, config_sha, outputs, result)
    except Exception:
        if building.exists():
            shutil.rmtree(building)
        raise


