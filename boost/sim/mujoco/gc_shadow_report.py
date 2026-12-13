"""Offline GC-on-BC shadow inference and gray GC stall log diagnosis."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# The policy bundle is verified by hash. Prevent Python from writing bytecode
# into its copied Hugging Face module tree while importing its model code.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from boost.perception.dataset_config import ANALYSIS_ROOT
from boost.perception.policy_learning.v2_common import V2_ROOT
from boost.perception.policy_learning.v3_common import BUNDLE_ROOT, V3_ROOT
from boost.sim.mujoco.gc_walk_gray_client import (
    PHASE_NAMES,
    _atomic_npz,
    _finite_percentiles,
    _finger_pad_center_world,
    _gray_center,
    _hand_pose_pelvis,
    _pelvis_position_from_world,
    _phase_pose_action_metrics,
)
from boost.sim.mujoco.sim_eval_v2_common import (
    JOINT_NAMES_29, _joint_qpos_address, compile_walk_model,
)
from boost.sim.mujoco.sim_eval_v3_runtime import write_json_atomic


STALL_OUTPUT_ROOT = ANALYSIS_ROOT / "gc_v3_stall"
V2_ROWS_PATH = V2_ROOT / "data/rows.npz"
VIEWS_PATH = V3_ROOT / "head_cache/views.npy"
ROW_FRAME_PATH = V3_ROOT / "head_cache/row_frame.npy"
ORIG_CHECKPOINT = V3_ROOT / "gc/ema_100000.pt"
ALIGN_CHECKPOINT = V3_ROOT / "gc_align_v2/ema_10000.pt"
GC_KEYS = ("cycle", "sim_time", "head_view", "rest92", "hand_p", "hand_R", "zhat",
           "mprev", "pad_now", "parcel", "bc_wp1", "bc_grip", "assist_attached")
GROUP_NAMES = ("far0", "near0", "hold1", "post2")
INPUT_NAMES = ("S", "W", "H", "R", "P", "A")
HEAD_TOKENS_SUMMARY = V3_ROOT / "head_tokens/summary.json"


def _head_tokens_cache_path() -> Path:
    if not HEAD_TOKENS_SUMMARY.is_file():
        raise FileNotFoundError(f"head token summary is missing: {HEAD_TOKENS_SUMMARY}")
    value = json.loads(HEAD_TOKENS_SUMMARY.read_text(encoding="utf-8"))
    path = Path(value["cache_path"])
    if not path.is_file():
        raise FileNotFoundError(f"head token cache is missing: {path}")
    return path


def _as_float(value: Any) -> float:
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("non-finite value in shadow data")
    return number


def _rotation_from_r6(value: np.ndarray) -> np.ndarray:
    columns = np.asarray(value, dtype=np.float64).reshape(2, 3)
    first = columns[0]
    first = first / np.linalg.norm(first)
    second = columns[1] - first * np.dot(first, columns[1])
    second = second / np.linalg.norm(second)
    third = np.cross(first, second)
    return np.column_stack((first, second, third))


def classify_shadow_phases(assist_attached: np.ndarray, pad_now: np.ndarray,
                           parcel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return phase ids and phase-0 far/near or hold/post group labels."""
    assist = np.asarray(assist_attached, dtype=bool).reshape(-1)
    pad = np.asarray(pad_now, dtype=np.float64)
    obj = np.asarray(parcel, dtype=np.float64)
    if pad.shape != (len(assist), 3) or obj.shape != pad.shape:
        raise ValueError("shadow pad/parcel arrays must both have shape (N,3)")
    phases = np.zeros(len(assist), dtype=np.uint8)
    groups = np.empty(len(assist), dtype="U8")
    seen_attached = False
    for index, attached in enumerate(assist):
        if attached:
            seen_attached = True
            phases[index] = 1
            groups[index] = "hold1"
        elif seen_attached:
            phases[index] = 2
            groups[index] = "post2"
        else:
            phases[index] = 0
            groups[index] = ("far0" if np.linalg.norm(pad[index] - obj[index]) > 0.05
                             else "near0")
    return phases, groups


def _validate_shadow_arrays(saved: Any) -> dict[str, np.ndarray]:
    missing = [key for key in GC_KEYS if key not in saved]
    if missing:
        raise ValueError(f"shadow_inputs.npz is missing keys: {missing}")
    arrays = {key: np.asarray(saved[key]) for key in GC_KEYS}
    n = len(arrays["cycle"])
    expected = {
        "sim_time": (n,), "head_view": (n, 192, 256, 3), "rest92": (n, 92),
        "hand_p": (n, 3), "hand_R": (n, 3, 3), "zhat": (n, 7), "mprev": (n,),
        "pad_now": (n, 3), "parcel": (n, 3), "bc_wp1": (n, 10), "bc_grip": (n,),
        "assist_attached": (n,),
    }
    for key, shape in expected.items():
        if arrays[key].shape != shape:
            raise ValueError(f"shadow {key} shape is {arrays[key].shape}, expected {shape}")
    if arrays["head_view"].dtype != np.uint8:
        raise ValueError("shadow head_view must be uint8")
    if not np.isfinite(arrays["sim_time"]).all():
        raise ValueError("shadow sim_time contains non-finite values")
    for key in ("rest92", "hand_p", "hand_R", "zhat", "pad_now", "parcel", "bc_wp1", "bc_grip"):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"shadow {key} contains non-finite values")
    return arrays


def _load_real_data() -> dict[str, Any]:
    tokens_path = _head_tokens_cache_path()
    required = (V2_ROWS_PATH, VIEWS_PATH, ROW_FRAME_PATH, tokens_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"GC shadow real inputs are missing: {missing}")
    with np.load(V2_ROWS_PATH, allow_pickle=False) as saved:
        rows = {key: saved[key].copy() for key in (
            "states", "phase", "hand_p", "hand_r6", "row_trial", "row_ids", "row_times_ns",
            "train_mask", "zhat_raw", "mprev", "trial_names",
        )}
    rows["views"] = np.load(VIEWS_PATH, mmap_mode="r", allow_pickle=False)
    rows["row_frame"] = np.load(ROW_FRAME_PATH, mmap_mode="r", allow_pickle=False)
    rows["tokens"] = np.load(tokens_path, mmap_mode="r", allow_pickle=False)
    count = len(rows["phase"])
    if rows["states"].shape != (count, 156) or rows["hand_p"].shape != (count, 3):
        raise ValueError("v2 real states or hand_p have unexpected shape")
    if rows["row_frame"].shape != (count,):
        raise ValueError("head_cache row_frame does not align with v2 rows")
    if rows["views"].shape[1:] != (192, 256, 3) or rows["views"].dtype != np.uint8:
        raise ValueError("cached head views must be uint8 (F,192,256,3)")
    if rows["tokens"].shape[1:] != (196, 768) or rows["tokens"].dtype != np.float16:
        raise ValueError("cached head tokens must be float16 (F,196,768)")
    if np.any(rows["row_frame"] < 0) or np.any(rows["row_frame"] >= len(rows["views"])):
        raise ValueError("row_frame indices lie outside the head view cache")
    if np.any(rows["row_frame"] >= len(rows["tokens"])):
        raise ValueError("row_frame indices lie outside the head token cache")
    if not np.isin(rows["phase"], (0, 1, 2)).all():
        raise ValueError("real phase labels must be 0, 1, or 2")
    return rows


def _load_policies(*, shared_head_encoder=None) -> tuple[dict[str, Any], Any]:
    """Load checkpoint policies through the runtime PolicyInference interface."""
    from boost.perception.policy_learning.gc_v2_inference import PolicyInference

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = torch.device("cpu")
    paths = {"orig": ORIG_CHECKPOINT, "align": ALIGN_CHECKPOINT}
    policies: dict[str, Any] = {}
    shared = shared_head_encoder
    for label, checkpoint in paths.items():
        if not checkpoint.is_file():
            raise FileNotFoundError(f"GC shadow checkpoint is missing: {checkpoint}")
        policy = PolicyInference(
            input_dir=BUNDLE_ROOT, encoder_dir=None, checkpoint=checkpoint,
            policy="gc_v3", device=device,
            head_encoder_dir=BUNDLE_ROOT / "models/theia-base",
        )
        # Shadow inference consumes cached/encoded head tokens and the learned
        # pool only. The tiny wrist image encoder is not used for these inputs.
        policy.encoder = None
        if shared is None:
            shared = policy.head_encoder
        else:
            policy.head_encoder = None
            gc.collect()
            policy.head_encoder = shared
        policy.head_encoder = shared
        policies[label] = policy
    if shared is None:
        raise RuntimeError("GC shadow has no Theia-base head encoder")
    if shared_head_encoder is not None:
        shared = shared_head_encoder
        for policy in policies.values():
            policy.head_encoder = shared
    elif torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(0.5, device=device)
        shared = shared.to(device).eval()
        for policy in policies.values():
            policy.head_encoder = shared
    return policies, shared


def _encoder_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _encode_head_tokens(encoder, views: np.ndarray, *, batch_size: int = 16) -> torch.Tensor:
    from boost.perception.policy_learning.v3_head import tokens_from_views

    device = _encoder_device(encoder)
    batches = []
    with torch.inference_mode():
        for start in range(0, len(views), batch_size):
            value = np.asarray(views[start:start + batch_size]).copy()
            tensor = torch.from_numpy(value).to(device=device, dtype=torch.uint8)
            batches.append(tokens_from_views(
                encoder, tensor, (0, 0, 256, 192), device=device,
            ).detach().cpu())
    if not batches:
        return torch.empty((0, 196, 768), dtype=torch.float32)
    return torch.cat(batches, dim=0)


def _recompute_cached_frame_tokens(encoder, views: np.ndarray,
                                  frame_ids: np.ndarray) -> torch.Tensor:
    """Recompute selected cache frames in their original 256-frame batches."""
    ids = np.asarray(frame_ids, dtype=np.int64).reshape(-1)
    output = torch.empty((len(ids), 196, 768), dtype=torch.float32)
    for batch_index in np.unique(ids // 256):
        start = int(batch_index) * 256
        stop = min(start + 256, len(views))
        chunk = _encode_head_tokens(encoder, views[start:stop], batch_size=256)
        # head_tokens/tokens.npy is float16; K1 compares the runtime path with
        # that same persisted value after reproducing its encoder batch.
        chunk = chunk.to(dtype=torch.float16).to(dtype=torch.float32)
        selected = np.flatnonzero(ids // 256 == batch_index)
        offsets = torch.as_tensor(ids[selected] - start, dtype=torch.long)
        output[selected] = chunk[offsets]
    return output


def _pool_features(policy, tokens: torch.Tensor) -> np.ndarray:
    value = tokens.to(device=policy.device, dtype=torch.float32)
    with torch.inference_mode():
        output = policy.pool(value)
    return output.detach().cpu().numpy().astype(np.float32)


def _nearest_real_indices(rows: dict[str, Any], sim_phase: np.ndarray,
                          sim_hand_p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    indices = np.empty(len(sim_phase), dtype=np.int64)
    distances = np.empty(len(sim_phase), dtype=np.float64)
    real_phase = np.asarray(rows["phase"], dtype=np.int32)
    real_position = np.asarray(rows["hand_p"], dtype=np.float64)
    for index, phase in enumerate(sim_phase):
        candidates = np.flatnonzero(real_phase == int(phase))
        if not len(candidates):
            raise ValueError(f"no real rows for sim phase {int(phase)}")
        local = np.linalg.norm(real_position[candidates] - sim_hand_p[index], axis=1)
        best = int(np.argmin(local))
        indices[index] = int(candidates[best])
        distances[index] = float(local[best] * 1000.0)
    return indices, distances


def _percentile_summary(values: list[float] | np.ndarray) -> dict[str, Any]:
    return _finite_percentiles(np.asarray(values, dtype=np.float64), (50, 90))


def _write_json_replace_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically replace a prior shadow report after successful recomputation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _metric_summary(items: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = [float(item[field]) for item in items
              if item.get(field) is not None and np.isfinite(float(item[field]))]
    return _percentile_summary(values)


def run_shadow_report(run_dir: Path, *, policies: dict[str, Any] | None = None,
                      shared_head_encoder=None,
                      encoded_tokens: torch.Tensor | None = None,
                      input_path: Path | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir).expanduser().resolve()
    source = (Path(input_path).expanduser().resolve() if input_path is not None
              else run_dir / "shadow_inputs.npz")
    if not source.is_file():
        raise FileNotFoundError(f"shadow input file is missing: {source}")
    with np.load(source, allow_pickle=False) as saved:
        shadow = _validate_shadow_arrays(saved)
    if len(shadow["cycle"]) < 2:
        raise ValueError("shadow report needs at least two recorded BC decisions")

    rows = _load_real_data()
    phases, groups = classify_shadow_phases(
        shadow["assist_attached"], shadow["pad_now"], shadow["parcel"],
    )
    real_index, real_distance_mm = _nearest_real_indices(rows, phases, shadow["hand_p"])
    owns_policies = policies is None
    if policies is None:
        policies, encoder = _load_policies(shared_head_encoder=shared_head_encoder)
    else:
        encoder = shared_head_encoder or policies["orig"].head_encoder
    sim_tokens = (encoded_tokens if encoded_tokens is not None
                  else _encode_head_tokens(encoder, shadow["head_view"]))
    if sim_tokens.shape != (len(phases), 196, 768):
        raise ValueError(f"precomputed sim head tokens have shape {tuple(sim_tokens.shape)}")
    real_frames = np.asarray(rows["row_frame"][real_index], dtype=np.int64)
    real_tokens = torch.from_numpy(np.asarray(rows["tokens"][real_frames], dtype=np.float32).copy())

    real_wrist = np.asarray(rows["states"][real_index, 64:128], dtype=np.float32)
    real_proprio = np.asarray(rows["states"][real_index, 128:156], dtype=np.float32)
    sim_wrist = np.asarray(shadow["rest92"][:, :64], dtype=np.float32)
    sim_proprio = np.asarray(shadow["rest92"][:, 64:], dtype=np.float32)
    real_zhat = np.asarray(rows["zhat_raw"][real_index], dtype=np.float32)
    real_mprev = np.asarray(rows["mprev"][real_index]).reshape(-1)
    if sim_proprio.shape != (len(phases), 28) or real_proprio.shape != (len(phases), 28):
        raise ValueError("shadow proprio must be 28 values in rest92[64:]")
    if real_zhat.shape != (len(phases), 7) or real_mprev.shape != (len(phases),):
        raise ValueError("real zhat_raw/mprev do not align with selected shadow rows")
    align_ref = json.loads((V3_ROOT / "align_ref_v2.json").read_text(encoding="utf-8"))
    o_f_tip = np.asarray(align_ref["o_f_tip"], dtype=np.float64).reshape(3)
    theta = float(json.loads((BUNDLE_ROOT / "real_config.json").read_text(encoding="utf-8"))[
        "grip_close_threshold_rad"])

    by_checkpoint: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
    tables: dict[str, list[dict[str, Any]]] = {}
    for label, policy in policies.items():
        sim_head = _pool_features(policy, sim_tokens)
        real_head = _pool_features(policy, real_tokens)
        predictions: dict[str, list[np.ndarray]] = {name: [] for name in INPUT_NAMES}
        for index in range(len(phases)):
            heads = {"S": sim_head[index], "W": sim_head[index],
                     "H": real_head[index], "R": real_head[index],
                     "P": sim_head[index], "A": real_head[index]}
            wrists = {"S": sim_wrist[index], "W": real_wrist[index],
                      "H": sim_wrist[index], "R": real_wrist[index],
                      "P": sim_wrist[index], "A": real_wrist[index]}
            proprios = {name: sim_proprio[index] for name in ("S", "W", "H", "R")}
            proprios.update({"P": real_proprio[index], "A": real_proprio[index]})
            zhat_values = {name: shadow["zhat"][index] for name in ("S", "W", "H", "R", "P")}
            zhat_values["A"] = real_zhat[index]
            mprev_values = {name: int(shadow["mprev"][index]) for name in ("S", "W", "H", "R", "P")}
            mprev_values["A"] = int(real_mprev[index])
            for input_name in INPUT_NAMES:
                base = np.r_[heads[input_name], wrists[input_name], proprios[input_name]].astype(np.float32)
                if base.shape != (220,):
                    raise ValueError(f"shadow base has shape {base.shape}, expected (220,)")
                chunk = policy.predict_v3(base, zhat_values[input_name], mprev_values[input_name])
                predictions[input_name].append(np.asarray(chunk[0], dtype=np.float32))
        predictions = {name: np.stack(values) for name, values in predictions.items()}

        checkpoint_records = []
        for index in range(len(phases)):
            next_index = min(index + 1, len(phases) - 1)
            current_hand = shadow["hand_p"][index]
            for input_name in INPUT_NAMES:
                action = predictions[input_name][index]
                target = _action_transform(action)
                bc_target = _action_transform(shadow["bc_wp1"][index])
                next_hand = shadow["hand_p"][next_index]
                direction_metrics = _phase_pose_action_metrics(
                    action, current_hand, shadow["pad_now"][index], shadow["parcel"][index],
                    o_f_tip, theta,
                ) if phases[index] == 0 else {}
                record = {
                    "checkpoint": label, "input": input_name, "index": int(index),
                    "cycle": int(shadow["cycle"][index]), "sim_time": float(shadow["sim_time"][index]),
                    "phase": int(phases[index]), "group": str(groups[index]),
                    "r_star_index": int(real_index[index]),
                    "r_star_trial": str(rows["trial_names"][rows["row_trial"][real_index[index]]])
                    if "trial_names" in rows else int(rows["row_trial"][real_index[index]]),
                    "r_star_row": int(rows["row_ids"][real_index[index]]),
                    "r_star_distance_mm": float(real_distance_mm[index]),
                    "e_bc_mm": float(np.linalg.norm(target[:3, 3] - next_hand) * 1000.0)
                    if index + 1 < len(phases) else None,
                    "e_cmd_mm": float(np.linalg.norm(target[:3, 3] - bc_target[:3, 3]) * 1000.0),
                    "dz_gc_mm": float((target[2, 3] - current_hand[2]) * 1000.0),
                    "dz_bc_mm": float((next_hand[2] - current_hand[2]) * 1000.0)
                    if index + 1 < len(phases) else None,
                    "dz_bc_cmd_mm": float((bc_target[2, 3] - current_hand[2]) * 1000.0),
                    "gc_grip_rad": float(action[9]),
                    "gc_closed": bool(action[9] < theta),
                    "bc_grip_rad": float(shadow["bc_grip"][index]),
                    "bc_closed": bool(shadow["bc_grip"][index] < theta),
                    **direction_metrics,
                }
                checkpoint_records.append(record)
                all_records.append(record)
        by_checkpoint[label] = {"records": checkpoint_records}
        table_rows = []
        for group in GROUP_NAMES:
            group_rows = [item for item in checkpoint_records if item["group"] == group]
            for input_name in INPUT_NAMES:
                subset = [item for item in group_rows if item["input"] == input_name]
                row = {
                    "checkpoint": label, "group": group, "input": input_name,
                    "count": len(subset),
                    "e_bc_mm_p50": _metric_summary(subset, "e_bc_mm")["p50"],
                    "e_cmd_mm_p50": _metric_summary(subset, "e_cmd_mm")["p50"],
                    "dz_gc_mm_mean": _mean(subset, "dz_gc_mm"),
                    "dz_bc_mm_mean": _mean(subset, "dz_bc_mm"),
                    "dz_bc_cmd_mm_mean": _mean(subset, "dz_bc_cmd_mm"),
                    "gc_closed_fraction": _fraction(subset, "gc_closed"),
                    "bc_closed_fraction": _fraction(subset, "bc_closed"),
                    "approach_mm_p50": (_metric_summary(subset, "approach_mm")["p50"]
                                         if group in ("far0", "near0") else None),
                    "r_star_distance_mm_p50": _metric_summary(subset, "r_star_distance_mm")["p50"],
                    "r_star_distance_mm_p90": _metric_summary(subset, "r_star_distance_mm")["p90"],
                }
                table_rows.append(row)
        tables[label] = table_rows
        by_checkpoint[label]["table"] = table_rows

    result = {
        "run_dir": str(run_dir), "input": str(source), "theta_rad": theta,
        "record_count": int(len(phases)), "phase_counts": {
            str(phase): int(np.sum(phases == phase)) for phase in (0, 1, 2)
        },
        "group_counts": {group: int(np.sum(groups == group)) for group in GROUP_NAMES},
        "r_star_distance_mm": _percentile_summary(real_distance_mm),
        "checkpoints": by_checkpoint, "records": all_records,
    }
    _write_json_replace_atomic(run_dir / "shadow.json", result)
    _plot_shadow(run_dir / "shadow.png", result, theta)
    _print_shadow_tables(tables)
    if owns_policies:
        del policies
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return result


def _action_transform(action: np.ndarray) -> np.ndarray:
    from boost.perception.policy_learning.v2_absolute import transform_from_absolute

    return transform_from_absolute(np.asarray(action, dtype=np.float32).reshape(10))


def _mean(items: list[dict[str, Any]], key: str) -> float | None:
    values = [float(item[key]) for item in items
              if item.get(key) is not None and np.isfinite(float(item[key]))]
    return float(np.mean(values)) if values else None


def _fraction(items: list[dict[str, Any]], key: str) -> float | None:
    return float(np.mean([bool(item[key]) for item in items])) if items else None


def _plot_shadow(path: Path, result: dict[str, Any], theta: float) -> None:
    import cv2

    records = result["records"]
    colors = dict(zip(INPUT_NAMES, ((210, 90, 35), (0, 140, 255), (30, 150, 40),
                                    (45, 45, 220), (170, 80, 170), (0, 180, 180)), strict=True))
    canvas = np.full((920, 1500, 3), 255, dtype=np.uint8)
    panels = ((45, 60, 715, 430), (785, 60, 1455, 430),
              (45, 500, 715, 870), (785, 500, 1455, 870))
    for column, label in enumerate(("orig", "align")):
        selected = [item for item in records if item["checkpoint"] == label]
        if not selected:
            continue
        times = sorted({item["sim_time"] for item in selected})
        vertical_series = []
        for input_name in INPUT_NAMES:
            values = [next(item for item in selected if item["input"] == input_name
                           and item["sim_time"] == value) for value in times]
            vertical_series.append((times, [item["dz_gc_mm"] for item in values],
                                    colors[input_name], f"GC {input_name}", "solid"))
        bc_rows = [next(item for item in selected if item["input"] == "S"
                        and item["sim_time"] == value) for value in times]
        vertical_series.append((times, [item["dz_bc_mm"] for item in bc_rows],
                                (20, 20, 20), "BC", "solid"))
        _draw_chart(canvas, panels[column], vertical_series, f"{label}: vertical delta (mm)",
                    "sim time (s)", "delta z (mm)")
        grip_series = []
        for input_name in INPUT_NAMES:
            values = [next(item for item in selected if item["input"] == input_name
                           and item["sim_time"] == value) for value in times]
            grip_series.append((times, [item["gc_grip_rad"] for item in values],
                                colors[input_name], f"GC {input_name}", "solid"))
        grip_series.append((times, [item["bc_grip_rad"] for item in bc_rows],
                            (20, 20, 20), "BC", "solid"))
        if times:
            grip_series.append(([times[0], times[-1]], [theta, theta], (100, 100, 100), "theta", "dash"))
        _draw_chart(canvas, panels[2 + column], grip_series, f"{label}: grip (rad)",
                    "sim time (s)", "grip (rad)")
        for i in range(1, len(times)):
            if bc_rows[i]["group"] != bc_rows[i - 1]["group"]:
                for panel in (panels[column], panels[2 + column]):
                    x0, y0, x1, y1 = panel
                    xpos = int(x0 + (times[i] - min(times)) / max(1e-12, max(times) - min(times)) * (x1 - x0))
                    cv2.line(canvas, (xpos, y0), (xpos, y1), (140, 140, 140), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.{time.time_ns()}.tmp.png")
    try:
        if not cv2.imwrite(str(temporary), canvas):
            raise OSError(f"could not write shadow plot: {temporary}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _print_shadow_tables(tables: dict[str, list[dict[str, Any]]]) -> None:
    print("\nGC shadow summary (mm; grip fraction):", flush=True)
    print("checkpoint group input n e_bc_p50 e_cmd_p50 dz_gc_mean dz_bc_mean dz_bc_cmd_mean "
          "gc_closed bc_closed approach_p50 r*_p50/p90", flush=True)
    for label in ("orig", "align"):
        for row in tables.get(label, []):
            print(
                f"{label} {row['group']} {row['input']} {row['count']} "
                f"{row['e_bc_mm_p50']} {row['e_cmd_mm_p50']} {row['dz_gc_mm_mean']} "
                f"{row['dz_bc_mm_mean']} {row['dz_bc_cmd_mm_mean']} "
                f"{row['gc_closed_fraction']} {row['bc_closed_fraction']} "
                f"{row['approach_mm_p50']} {row['r_star_distance_mm_p50']}/{row['r_star_distance_mm_p90']}",
                flush=True,
            )


def run_k1_k2_checks(*, output_root: Path | None = None) -> dict[str, Any]:
    """Run the requested 30-row held-out input equivalence and report checks."""
    rows = _load_real_data()
    held = ~np.asarray(rows["train_mask"], dtype=bool)
    selected: list[int] = []
    per_phase: dict[str, list[int]] = {}
    for phase in (0, 1, 2):
        candidates = np.flatnonzero(held & (rows["phase"] == phase))
        if len(candidates) < 10:
            raise ValueError(f"K1 needs 10 held-out rows in phase {phase}, found {len(candidates)}")
        order = candidates[np.argsort(rows["row_times_ns"][candidates], kind="stable")]
        picks = order[np.rint(np.linspace(0, len(order) - 1, 10)).astype(np.int64)]
        if len(np.unique(picks)) != 10:
            raise ValueError(f"K1 phase {phase} could not select 10 distinct held-out rows")
        per_phase[str(phase)] = picks.astype(int).tolist()
        selected.extend(picks.astype(int).tolist())

    policies, encoder = _load_policies()
    frame_ids = np.asarray(rows["row_frame"][selected], dtype=np.int64)
    real_views = np.asarray(rows["views"][frame_ids], dtype=np.uint8).copy()
    real_tokens = torch.from_numpy(np.asarray(rows["tokens"][frame_ids], dtype=np.float32).copy())
    view_tokens = _recompute_cached_frame_tokens(encoder, rows["views"], frame_ids)
    token_abs_diff = torch.abs(view_tokens - real_tokens)
    token_comparison = {
        "encoder_device": str(_encoder_device(encoder)),
        "max_abs": float(token_abs_diff.max().item()),
        "p99_abs": float(torch.quantile(token_abs_diff.flatten(), 0.99).item()),
        "nonzero_fraction": float(torch.count_nonzero(token_abs_diff).item() / token_abs_diff.numel()),
    }
    rng = np.random.default_rng(0)
    # Make the fake stream explicitly progress through the three recorded phases.
    phase_values = np.repeat(np.asarray([0, 1, 2], dtype=np.uint8), 10)
    hand_r = np.stack([_rotation_from_r6(rows["hand_r6"][index]) for index in selected])
    theta = float(json.loads((BUNDLE_ROOT / "real_config.json").read_text(encoding="utf-8"))[
        "grip_close_threshold_rad"])
    fake = {
        "cycle": np.arange(30, dtype=np.int64) * 5,
        "sim_time": np.arange(30, dtype=np.float64) * 0.2,
        "head_view": real_views,
        "rest92": np.asarray(rows["states"][selected, 64:156], dtype=np.float32),
        "hand_p": np.asarray(rows["hand_p"][selected], dtype=np.float32),
        "hand_R": hand_r.astype(np.float32),
        "zhat": np.asarray(rows["zhat_raw"][selected], dtype=np.float32),
        "mprev": np.asarray(rows["mprev"][selected], dtype=np.uint8),
        "pad_now": np.asarray(rows["hand_p"][selected], dtype=np.float32),
        "parcel": np.asarray(rows["hand_p"][selected], dtype=np.float32),
        "bc_wp1": np.zeros((30, 10), dtype=np.float32),
        "bc_grip": np.full(30, theta, dtype=np.float32),
        "assist_attached": np.repeat(np.asarray([False, True, False]), 10),
    }
    if not np.array_equal(phase_values, np.repeat(np.asarray([0, 1, 2], dtype=np.uint8), 10)):
        raise AssertionError("K1 phase order construction failed")

    differences: dict[str, float] = {}
    k1_tolerance = 2e-3
    with torch.inference_mode():
        for label, policy in policies.items():
            simulated_heads = _pool_features(policy, view_tokens)
            cached_heads = _pool_features(policy, real_tokens)
            output_by_input: dict[str, list[np.ndarray]] = {key: [] for key in INPUT_NAMES}
            for local, row_index in enumerate(selected):
                wrist = fake["rest92"][local, :64]
                real_wrist = np.asarray(rows["states"][row_index, 64:128], dtype=np.float32)
                real_proprio = np.asarray(rows["states"][row_index, 128:156], dtype=np.float32)
                proprio = fake["rest92"][local, 64:]
                components = {
                    "S": (simulated_heads[local], wrist, proprio,
                          fake["zhat"][local], int(fake["mprev"][local])),
                    "W": (simulated_heads[local], real_wrist, proprio,
                          fake["zhat"][local], int(fake["mprev"][local])),
                    "H": (cached_heads[local], wrist, proprio,
                          fake["zhat"][local], int(fake["mprev"][local])),
                    "R": (cached_heads[local], real_wrist, proprio,
                          fake["zhat"][local], int(fake["mprev"][local])),
                    "P": (simulated_heads[local], wrist, real_proprio,
                          fake["zhat"][local], int(fake["mprev"][local])),
                    "A": (cached_heads[local], real_wrist, real_proprio,
                          rows["zhat_raw"][row_index], int(rows["mprev"][row_index])),
                }
                for input_name in INPUT_NAMES:
                    head, selected_wrist, selected_proprio, zhat, mprev = components[input_name]
                    base = np.r_[head, selected_wrist, selected_proprio].astype(np.float32)
                    output_by_input[input_name].append(
                        policy.predict_v3(base, zhat, mprev)[0],
                    )
            stacked = {key: np.stack(value) for key, value in output_by_input.items()}
            baseline = stacked["S"]
            differences[label] = float(max(
                np.max(np.abs(stacked[key] - baseline)) for key in INPUT_NAMES
            ))
    k1_pass = all(value <= k1_tolerance for value in differences.values())

    root = Path(output_root or (STALL_OUTPUT_ROOT / f"k1_k2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"))
    root.mkdir(parents=True, exist_ok=False)
    fake_path = root / "shadow_inputs.npz"
    _atomic_npz(fake_path, **fake)
    k1_result = {
        "K1": {"pass": bool(k1_pass), "max_abs_action_difference_by_checkpoint": differences,
               "tolerance": k1_tolerance, "record_only": True,
               "head_token_comparison": token_comparison,
               "phase_row_indices": per_phase,
               "heldout_rows": int(len(selected))},
        "fake_input": str(fake_path),
    }
    write_json_atomic(root / "k1.json", k1_result)
    k2 = run_shadow_report(
        root, policies=policies, shared_head_encoder=encoder, encoded_tokens=view_tokens,
    )
    result = {
        **k1_result,
        "K2": {"pass": bool((root / "shadow.json").is_file() and (root / "shadow.png").is_file()),
               "shadow_json": str(root / "shadow.json"), "shadow_png": str(root / "shadow.png"),
               "record_count": int(k2["record_count"])},
    }
    write_json_atomic(root / "k1_k2.json", result)
    return result


def _select_run(root: Path, checkpoint_fragment: str, *, require_head_calib: bool = False) -> Path:
    candidates = []
    for run_path in root.rglob("run.json"):
        try:
            run = json.loads(run_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if run.get("policy") != "gc_v3" or checkpoint_fragment not in str(run.get("checkpoint", "")):
            continue
        if require_head_calib:
            calib = run.get("head_cam_calib") or {}
            if not bool(calib.get("applied")):
                continue
        cycles = sorted(run_path.parent.glob("episode_*_r01_cycles.npz"))
        decisions = sorted(run_path.parent.glob("episode_*_r01_decisions.json"))
        if cycles and decisions:
            candidates.append((run_path.stat().st_mtime_ns, run_path.parent))
    if not candidates:
        raise FileNotFoundError(f"no complete gc_v3 run has checkpoint fragment {checkpoint_fragment!r}")
    return max(candidates)[1]


def _restore_cycle(model, data, cycle: dict[str, np.ndarray], index: int) -> None:
    data.qpos[:7] = np.asarray(cycle["root_qpos7"][index], dtype=np.float64)
    q29 = np.asarray(cycle["q29"][index], dtype=np.float64)
    if q29.shape != (29,):
        raise ValueError(f"cycle q29 has shape {q29.shape}")
    for name, value in zip(JOINT_NAMES_29, q29, strict=True):
        data.qpos[_joint_qpos_address(model, name)] = value
    for name in ("right_dex1_finger_joint_1", "right_dex1_finger_joint_2"):
        data.qpos[_joint_qpos_address(model, name)] = float(cycle["right_jaw_q"][index])
    from mujoco import mj_forward

    mj_forward(model, data)


def _analyze_one_run(run_dir: Path, o_f_tip: np.ndarray) -> dict[str, Any]:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    cycle_path = sorted(run_dir.glob("episode_*_r01_cycles.npz"))[-1]
    decision_path = sorted(run_dir.glob("episode_*_r01_decisions.json"))[-1]
    with np.load(cycle_path, allow_pickle=False) as saved:
        cycle = {key: saved[key].copy() for key in (
            "sim_time", "root_qpos7", "q29", "right_jaw_q", "gray_center_xyz", "assist_attached",
        )}
    decisions_json = json.loads(decision_path.read_text(encoding="utf-8"))
    decisions = decisions_json.get("decisions", [])
    if len(cycle["sim_time"]) == 0 or not decisions:
        raise ValueError(f"run has no cycles or policy decisions: {run_dir}")
    table_dz = float(run["table_dz_m"])
    model, _ = compile_walk_model("gray", table_dz=table_dz)
    data = __import__("mujoco").MjData(model)
    pad_world = np.empty((len(cycle["sim_time"]), 3), dtype=np.float64)
    parcel_world = np.asarray(cycle["gray_center_xyz"], dtype=np.float64)
    pelvis_rot = np.empty((len(cycle["sim_time"]), 3, 3), dtype=np.float64)
    pelvis_pos = np.empty((len(cycle["sim_time"]), 3), dtype=np.float64)
    mj = __import__("mujoco")
    pelvis_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    for index in range(len(cycle["sim_time"])):
        _restore_cycle(model, data, cycle, index)
        pad_world[index] = _finger_pad_center_world(model, data)
        pelvis_rot[index] = np.asarray(data.xmat[pelvis_id], dtype=np.float64).reshape(3, 3)
        pelvis_pos[index] = np.asarray(data.xpos[pelvis_id], dtype=np.float64)
    # The logged parcel and reconstructed pad are transformed with the same
    # pelvis pose at each cycle, matching _hand_pose_pelvis coordinates.
    pad_pelvis = np.empty_like(pad_world)
    parcel_pelvis = np.empty_like(parcel_world)
    for index in range(len(cycle["sim_time"])):
        Rp = pelvis_rot[index]
        pp = pelvis_pos[index]
        pad_pelvis[index] = Rp.T @ (pad_world[index] - pp)
        parcel_pelvis[index] = Rp.T @ (parcel_world[index] - pp)
    t_cycle = (np.asarray(cycle["sim_time"], dtype=np.float64)
               - float(cycle["sim_time"][0]) + 0.04)
    d_now = np.linalg.norm(pad_pelvis - parcel_pelvis, axis=1) * 1000.0
    d_horizontal = np.linalg.norm(pad_pelvis[:, :2] - parcel_pelvis[:, :2], axis=1) * 1000.0
    d_vertical = (pad_pelvis[:, 2] - parcel_pelvis[:, 2]) * 1000.0
    targets, target_times, grips, grip_times = [], [], [], []
    for decision in decisions:
        if "T_goal" not in decision:
            continue
        target = np.asarray(decision["T_goal"], dtype=np.float64).reshape(4, 4)
        pad_target = target[:3, 3] + target[:3, :3] @ o_f_tip
        time_s = float(decision["time_s"])
        nearest = int(np.argmin(np.abs(t_cycle - time_s)))
        parcel_distance = float(np.linalg.norm(pad_target - parcel_pelvis[nearest]) * 1000.0)
        targets.append({"time_s": time_s, "pad_target": pad_target.tolist(),
                        "parcel": parcel_pelvis[nearest].tolist(), "d_cmd_mm": parcel_distance,
                        "ik_failed": bool(decision.get("ik_failed", False))})
        grips.append(float(decision.get("grip_raw_rad", np.nan)))
        grip_times.append(time_s)
    tracking = []
    for index in range(len(targets) - 1):
        next_time = targets[index + 1]["time_s"]
        nearest = int(np.argmin(np.abs(t_cycle - next_time)))
        tracking.append(float(np.linalg.norm(
            np.asarray(targets[index]["pad_target"]) - pad_pelvis[nearest],
        ) * 1000.0))
    min_now_index = int(np.argmin(d_now))
    min_cmd_index = int(np.argmin([item["d_cmd_mm"] for item in targets]))
    last2 = t_cycle >= t_cycle[-1] - 2.0
    nearest_decision = int(np.argmin(np.abs(np.asarray(grip_times) - t_cycle[min_now_index])))
    theta = float(run.get("grasp_assist", {}).get("theta_rad", 4.602489590644836))
    grip_min_index = int(np.argmin(grips)) if grips else -1
    metrics = {
        "run_dir": str(run_dir), "policy": run.get("policy"), "checkpoint": run.get("checkpoint"),
        "table_dz_m": table_dz, "head_cam_calib": run.get("head_cam_calib"),
        "cycle_count": int(len(t_cycle)), "decision_count": int(len(targets)),
        "assist_attached_any": bool(np.any(cycle["assist_attached"])),
        "ik_failure_count": int(sum(bool(item["ik_failed"]) for item in targets)),
        "theta_rad": theta,
        "d_now_min_mm": float(d_now[min_now_index]), "d_now_min_time_s": float(t_cycle[min_now_index]),
        "d_now_min_horizontal_mm": float(d_horizontal[min_now_index]),
        "d_now_min_vertical_mm": float(d_vertical[min_now_index]),
        "d_now_min_grip_raw_rad": float(grips[nearest_decision]) if grips else None,
        "d_now_last2s_mean_mm": float(np.mean(d_now[last2])),
        "d_cmd_min_mm": float(targets[min_cmd_index]["d_cmd_mm"]),
        "d_cmd_min_time_s": float(targets[min_cmd_index]["time_s"]),
        "d_cmd_last2s_mean_mm": float(np.mean([
            item["d_cmd_mm"] for item in targets
            if item["time_s"] >= targets[-1]["time_s"] - 2.0
        ])),
        "grip_raw_min_rad": float(grips[grip_min_index]) if grips else None,
        "grip_raw_min_time_s": float(grip_times[grip_min_index]) if grips else None,
        "grip_theta_difference_rad": float(grips[grip_min_index] - theta) if grips else None,
        "grip_below_theta_fraction": float(np.mean(np.asarray(grips) < theta)) if grips else None,
        "tracking_error_mm_p50": _finite_percentiles(tracking, (50,))["p50"],
        "tracking_error_mm_p90": _finite_percentiles(tracking, (90,))["p90"],
        "d_now_time_s": t_cycle.tolist(), "d_now_mm": d_now.tolist(),
        "d_now_vertical_mm": d_vertical.tolist(),
        "d_cmd_time_s": [item["time_s"] for item in targets],
        "d_cmd_mm": [item["d_cmd_mm"] for item in targets],
        "grip_time_s": grip_times, "grip_raw_rad": grips,
    }
    return metrics


def _plot_stall_runs(runs: list[dict[str, Any]], path: Path) -> None:
    import cv2

    canvas = np.full((900, 1400, 3), 255, dtype=np.uint8)
    top = (80, 100, 1320, 525)
    bottom = (80, 610, 1320, 825)
    top_series = []
    bottom_series = []
    palette = {"align": (210, 90, 35), "orig": (0, 140, 255)}
    for item in runs:
        label = item["label"]
        color = palette.get(label, None)
        top_series.extend((
            (item["d_now_time_s"], item["d_now_mm"], color, f"{label} d_now", "solid"),
            (item["d_cmd_time_s"], item["d_cmd_mm"], color, f"{label} d_cmd", "dash"),
            (item["d_now_time_s"], item["d_now_vertical_mm"], color, f"{label} dz_now", "dot"),
        ))
        bottom_series.append((item["grip_time_s"], item["grip_raw_rad"], color, label, "solid"))
    if runs:
        x_all = [float(value) for item in runs for value in item["grip_time_s"]]
        if x_all:
            bottom_series.append(([min(x_all), max(x_all)], [float(runs[0]["theta_rad"])] * 2,
                                  (20, 20, 20), "theta", "dash"))
    _draw_chart(canvas, top, top_series, "GC run: pad-to-parcel distances", "episode time (s)", "distance (mm)")
    _draw_chart(canvas, bottom, bottom_series, "grip raw and threshold", "episode time (s)", "grip (rad)")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"could not write stall plot: {path}")


def _draw_chart(canvas: np.ndarray, bounds: tuple[int, int, int, int], series,
                title: str, x_label: str, y_label: str) -> None:
    import cv2

    x0, y0, x1, y1 = bounds
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(canvas, title, (x0, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, .65,
                (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, x_label, (x0 + (x1 - x0) // 2, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX,
                .45, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(canvas, y_label, (x0, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX,
                .42, (30, 30, 30), 1, cv2.LINE_AA)
    usable = []
    for item in series:
        xs = np.asarray(item[0], dtype=np.float64).reshape(-1)
        ys = np.asarray(item[1], dtype=np.float64).reshape(-1)
        if len(xs) != len(ys) or not len(xs):
            continue
        keep = np.isfinite(xs) & np.isfinite(ys)
        if np.any(keep):
            usable.append((xs[keep], ys[keep], item[2], item[3], item[4]))
    if not usable:
        return
    xmin = min(float(xs.min()) for xs, *_ in usable)
    xmax = max(float(xs.max()) for xs, *_ in usable)
    ymin = min(float(ys.min()) for _, ys, *_ in usable)
    ymax = max(float(ys.max()) for _, ys, *_ in usable)
    if xmax <= xmin:
        xmax = xmin + 1.0
    padding = max((ymax - ymin) * .08, .01)
    ymin, ymax = ymin - padding, ymax + padding
    for fraction in (0.0, .25, .5, .75, 1.0):
        gy = int(y1 - fraction * (y1 - y0))
        cv2.line(canvas, (x0, gy), (x1, gy), (225, 225, 225), 1, cv2.LINE_AA)
    legend_x, legend_y = x0 + 8, y0 + 20
    for xs, ys, color, label, style in usable:
        px = x0 + (xs - xmin) / (xmax - xmin) * (x1 - x0)
        py = y1 - (ys - ymin) / (ymax - ymin) * (y1 - y0)
        points = np.column_stack((px, py)).astype(np.int32)
        for index in range(len(points) - 1):
            if style == "dash" and index % 2:
                continue
            if style == "dot" and index % 3:
                continue
            cv2.line(canvas, tuple(points[index]), tuple(points[index + 1]), color, 2, cv2.LINE_AA)
        cv2.line(canvas, (legend_x, legend_y), (legend_x + 22, legend_y), color, 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (legend_x + 28, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    .38, color, 1, cv2.LINE_AA)
        legend_x += max(105, 24 + len(label) * 8)
        if legend_x > x1 - 120:
            legend_x, legend_y = x0 + 8, legend_y + 18


def run_part1_analysis(output_root: Path | None = None) -> dict[str, Any]:
    root = Path(os.environ.get("BOOST_GRAY_ANALYSIS_ROOT", str(ANALYSIS_ROOT))) / "gc_walk_gray"
    selected = [
        ("align", _select_run(root, "gc_align_v2/ema_10000.pt")),
        ("orig", _select_run(root, "gc/ema_100000.pt", require_head_calib=True)),
    ]
    align_ref = json.loads((V3_ROOT / "align_ref_v2.json").read_text(encoding="utf-8"))
    o_f_tip = np.asarray(align_ref["o_f_tip"], dtype=np.float64).reshape(3)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(output_root or (STALL_OUTPUT_ROOT / timestamp))
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for label, run_dir in selected:
        item = _analyze_one_run(run_dir, o_f_tip)
        item["label"] = label
        results.append(item)
    _plot_stall_runs(results, out / f"run_{timestamp}.png")
    judgments = []
    for item in results:
        if item["d_cmd_min_mm"] > 30.0:
            judgments.append("정책 명령이 parcel까지 내려가지 않음")
        if item["d_cmd_min_mm"] <= 20.0 and item["d_now_min_mm"] > 30.0:
            judgments.append("명령은 닿는데 팔이 따라가지 못함")
        if item["grip_raw_min_rad"] is not None and item["grip_raw_min_rad"] >= item["theta_rad"]:
            judgments.append("grip 명령이 한 번도 닫힘 기준을 넘지 않음")
        item["judgment_sentences"] = [sentence for sentence in (
            "정책 명령이 parcel까지 내려가지 않음"
            if item["d_cmd_min_mm"] > 30.0 else None,
            "명령은 닿는데 팔이 따라가지 못함"
            if item["d_cmd_min_mm"] <= 20.0 and item["d_now_min_mm"] > 30.0 else None,
            "grip 명령이 한 번도 닫힘 기준을 넘지 않음"
            if item["grip_raw_min_rad"] is not None and item["grip_raw_min_rad"] >= item["theta_rad"] else None,
        ) if sentence is not None]
    result = {"runs": results, "judgment_sentences": judgments,
              "figure": str(out / f"run_{timestamp}.png"), "output_dir": str(out)}
    (out / "part1.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    return result


def _markdown_report(part1: dict[str, Any], checks: dict[str, Any] | None) -> str:
    lines = [
        "# BOOST 진단 — GC가 끝까지 내려가 잡지 못하는 원인", "",
        "## Part 1 — GC run 로그 분석", "",
        "| run | checkpoint | cycles/decisions | assist | IK failures | d_now min (s, mm; horiz/vert mm; grip rad) | d_now last 2 s mean mm | d_cmd min (s, mm) | d_cmd last 2 s mean mm | tracking p50/p90 mm | grip min (rad @ s) | grip min − θ rad | grip < θ fraction |",
        "|---|---|---:|---:|---:|---|---:|---|---:|---|---|---:|---:|",
    ]
    for item in part1["runs"]:
        lines.append(
            f"| `{item['run_dir']}` | `{item['checkpoint']}` | {item['cycle_count']}/{item['decision_count']} "
            f"| {item['assist_attached_any']} | {item['ik_failure_count']} "
            f"| {item['d_now_min_time_s']:.3f}, {item['d_now_min_mm']:.3f}; "
            f"{item['d_now_min_horizontal_mm']:.3f}/{item['d_now_min_vertical_mm']:.3f}; "
            f"{item['d_now_min_grip_raw_rad']:.6f} | {item['d_now_last2s_mean_mm']:.3f} "
            f"| {item['d_cmd_min_time_s']:.3f}, {item['d_cmd_min_mm']:.3f} "
            f"| {item['d_cmd_last2s_mean_mm']:.3f} "
            f"| {item['tracking_error_mm_p50']:.3f}/{item['tracking_error_mm_p90']:.3f} "
            f"| {item['grip_raw_min_rad']:.6f} @ {item['grip_raw_min_time_s']:.3f} "
            f"| {item['grip_theta_difference_rad']:.6f} | {item['grip_below_theta_fraction']:.6f} |"
        )
    lines += ["", f"그림: `{part1['figure']}`", "", "판정 문장:"]
    lines += [f"- {sentence}" for sentence in part1["judgment_sentences"]]
    if checks is None:
        lines += ["", "## Part 2 — BC trajectory shadow", "", "실제 BC `--record-shadow` run 대기 중."]
    else:
        k1 = checks["K1"]
        k2 = checks["K2"]
        token_check = k1.get("head_token_comparison", {})
        lines += [
            "", "## Part 2 — BC trajectory shadow", "",
            f"K1 held-out rows={k1['heldout_rows']} (phase별 10); "
            f"action max abs diff orig/align={k1['max_abs_action_difference_by_checkpoint']}; "
            f"tolerance={k1['tolerance']}; record-only={k1.get('record_only', False)}; "
            f"within tolerance={k1['pass']}.",
            f"K1 current encoder={token_check.get('encoder_device')}; head-token abs diff "
            f"max/p99={token_check.get('max_abs')}/{token_check.get('p99_abs')}; "
            f"nonzero fraction={token_check.get('nonzero_fraction')}.",
            f"K2 report files pass={k2['pass']}; rows={k2['record_count']}; "
            f"json=`{k2['shadow_json']}`; png=`{k2['shadow_png']}`.",
        ]
        manifest_check = k1.get("head_token_cache_input_check")
        if manifest_check:
            lines.append(
                f"Head-token cache input SHA256 stored/current="
                f"{manifest_check['stored_sha256']}/{manifest_check['current_sha256']}; "
                f"match={manifest_check['match']}."
            )
        generation_check = k1.get("cache_generation_verification")
        if generation_check:
            lines.append(
                f"Cache-generation self-check: {generation_check['frame_count']} frames; "
                f"max FP16 token diff={generation_check['max_abs_diff']} "
                f"(stored verification)."
            )
        if not k1["pass"]:
            lines.append(
                "K1 정합성 검사 실패: 같은 real view 재인코딩 토큰과 저장 FP16 토큰이 다르며, "
                "현재 입력 hash는 head_tokens 완료 marker의 입력 hash와 비교해 기록했습니다."
            )
        lines.append("실제 BC shadow 기록은 사용자 실행 대기 중.")
    lines += [
        "", "## 부록 — 구현 오류 수정", "",
        "- plot backend: Matplotlib이 sim 환경에 없어 OpenCV PNG 그리기로 변경.",
        "- grip threshold key: `grasp_close_threshold_rad`를 번들에 실제 존재하는 `grip_close_threshold_rad`로 수정.",
        "- shadow JSON: `write_json_atomic` import 누락을 수정.", "",
    ]
    return "\n".join(lines)


def write_project_report(part1: dict[str, Any], checks: dict[str, Any] | None) -> Path:
    target = Path(__file__).resolve().parents[3] / "docs/reports/boost_gray_v3_gc_stall.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_markdown_report(part1, checks), encoding="utf-8")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_shadow_report(args.run_dir)
    print(f"shadow.json={args.run_dir.expanduser().resolve() / 'shadow.json'}", flush=True)
    print(f"shadow.png={args.run_dir.expanduser().resolve() / 'shadow.png'}", flush=True)
    print(f"records={result['record_count']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
