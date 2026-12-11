from __future__ import annotations

"""Offline gray/orange policy diagnostics. No model training or physics stepping."""

import csv
import importlib.util
import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import cv2
import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from boost.perception.dataset_config import ANALYSIS_ROOT, DATA_ROOT, DERIVED_ROOT
from boost.perception.image_graph_theia_t.embedding import pool_spatial_tokens
from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField, flow_sample
from boost.perception.policy_learning.ik import G1Dex1Model, JOINT_NAMES_29
from boost.perception.policy_learning.v2_absolute import rotation6_to_matrix, transform_from_absolute
from boost.perception.policy_learning.v2_dataset import NORM_PATH as GRAY_NORM_PATH
from boost.perception.policy_learning.v2_dataset import ROWS_PATH as GRAY_ROWS_PATH
from boost.perception.policy_learning.v2_runtime import _state_from_pooled
from boost.sim.mujoco.sim_eval_v2_common import RIGHT_ARM_JOINT_NAMES


ROOT = Path(__file__).resolve().parents[3]
GRAY_ROOT = DERIVED_ROOT
ORANGE_ROOT = Path("/home/yjw/data/boost/derived/prep_v1")
OUT = ANALYSIS_ROOT / "policy_diag_v1"
REPORT = ROOT / "docs/reports/boost_gray_policy_diag_v1.md"
ADAPT = Path("/media/yjw/Extreme SSD/theia_sim_real_check/parcel_gray_adaptation")
THEIA_ROOT = ADAPT.parent
CAMERAS = ("head", "right_wrist")
DECISION_STRIDE = 5
BATCH = 512
PHASE_NAMES = {0: "pre-grasp", 1: "grasping", 2: "post-release"}


def _write_json_once(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                         allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def _write_text_once(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(value)


def _replace_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, (dict, list)):
        raise ValueError(f"expected JSON object or array: {path}")
    return value


def _summary(values: Any, points=(10, 50, 90)) -> dict[str, float | None]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    result = {f"p{p}": float(np.percentile(array, p)) if len(array) else None for p in points}
    result["count"] = int(len(array))
    return result


def _mean(values: Any) -> float | None:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    return float(np.mean(array)) if len(array) else None


def _cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    return float(np.dot(aa, bb) / den) if den > 1e-12 else None


def _matrix(p: np.ndarray, r6: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation6_to_matrix(np.asarray(r6, dtype=np.float64))
    result[:3, 3] = np.asarray(p, dtype=np.float64)
    return result


def _rotation_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))


def _load_dataset(root: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict, dict]:
    v2 = root / "policy_v2"
    rows_path = v2 / "data/rows.npz"
    norm_path = v2 / "norm.npz"
    with np.load(rows_path, allow_pickle=False) as saved:
        data = {name: saved[name].copy() for name in (
            "states", "state_raw", "actions", "q29", "arm_command", "hand_p", "hand_r6",
            "row_trial", "row_ids", "row_times_ns", "phase", "zhat_raw", "mprev",
            "trial_names", "train_mask",
        )}
    with np.load(norm_path, allow_pickle=False) as saved:
        norm = {name: saved[name].copy() for name in saved.files}
    split = _read_json(root / "policy_v1/split.json")
    grades_path = ANALYSIS_ROOT / "trial_grades.json" if root == GRAY_ROOT else root / "trial_grades.json"
    grades = _read_json(grades_path) if grades_path.is_file() else {"grades": {}}
    rows_n = len(data["states"])
    expected_shapes = {
        "states": (rows_n, 156), "state_raw": (rows_n, 156), "actions": (rows_n, 8),
        "q29": (rows_n, 29), "hand_p": (rows_n, 3), "hand_r6": (rows_n, 6),
    }
    for name, shape in expected_shapes.items():
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise RuntimeError(f"{root.name} row array {name} invalid: {data[name].shape}, expected {shape}")
    if (np.any(data["row_trial"] < 0) or np.any(data["row_trial"] >= len(data["trial_names"]))
            or not np.isfinite(data["row_times_ns"].astype(np.float64)).all()):
        raise RuntimeError(f"{root.name} row trial/time mapping is invalid")
    return data, norm, split, grades.get("grades", {})


def _row_lookup(data: dict[str, np.ndarray]) -> tuple[dict[tuple[int, int], int], list[np.ndarray]]:
    lookup = {(int(tid), int(row)): i for i, (tid, row) in
              enumerate(zip(data["row_trial"], data["row_ids"]))}
    by_trial = [np.flatnonzero(data["row_trial"] == tid) for tid in range(len(data["trial_names"]))]
    return lookup, by_trial


def _future_rows(data: dict[str, np.ndarray]) -> np.ndarray:
    lookup, _ = _row_lookup(data)
    return np.asarray([lookup.get((int(tid), int(row) + DECISION_STRIDE), -1)
                       for tid, row in zip(data["row_trial"], data["row_ids"])], dtype=np.int64)


def _decision_rows(data: dict[str, np.ndarray], trials: set[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    future = _future_rows(data)
    names = np.asarray(data["trial_names"]).astype(str)
    row_names = names[np.asarray(data["row_trial"], dtype=np.int64)]
    mask = (future >= 0) & (np.asarray(data["row_ids"]) % DECISION_STRIDE == 0)
    if trials is not None:
        mask &= np.isin(row_names, np.asarray(sorted(trials), dtype=str))
    ids = np.flatnonzero(mask)
    return ids.astype(np.int64), future[ids]


def _load_events(root: Path, trials: list[str]) -> dict[str, dict]:
    result = {}
    for trial in trials:
        path = root / trial / "grasp_segments.json"
        if not path.is_file():
            raise FileNotFoundError(f"grasp segment file is missing: {path}")
        record = _read_json(path)
        segments = [item for item in record.get("grasp_segments", [])
                    if item.get("arm", "right") == "right"]
        segments.sort(key=lambda item: int(item["t_c_row"] if item.get("t_c_row") is not None
                                           else item.get("t_c_ns", -1)))
        result[trial] = {"segments": segments,
                         "threshold": record.get("arm_thresholds", {}).get("right", {})}
    return result


def _thresholds(dataset: str, trials: list[str], events: dict[str, dict], grades: dict) -> dict[str, float | None]:
    if dataset == "orange":
        return {trial: 2.7 for trial in trials}
    rule = _read_json(ANALYSIS_ROOT / "grasp_rule/summary.json").get("per_trial", {})
    result = {}
    for trial in trials:
        theta = rule.get(trial, {}).get("arms", {}).get("right", {}).get("theta")
        if theta is None:
            theta = events[trial]["threshold"].get("theta")
        result[trial] = float(theta) if theta is not None and np.isfinite(float(theta)) else None
    return result


def _load_model(path: Path, condition_dim: int, action_dim: int, device: torch.device) -> ConditionalFlowVectorField:
    if not path.is_file():
        raise FileNotFoundError(f"policy checkpoint is missing: {path}")
    model = ConditionalFlowVectorField(condition_dim, action_dim).to(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _flow_zero(model: ConditionalFlowVectorField, condition: np.ndarray,
               device: torch.device) -> np.ndarray:
    output = []
    with torch.inference_mode():
        for lo in range(0, len(condition), BATCH):
            batch = torch.as_tensor(condition[lo:lo + BATCH], dtype=torch.float32, device=device)
            output.append(flow_sample(model, batch, steps=10).cpu().numpy())
    return np.concatenate(output, axis=0) if output else np.empty((0, model.action_dim), np.float32)


def _flow_noise(model: ConditionalFlowVectorField, condition: np.ndarray, noise: np.ndarray,
                device: torch.device) -> np.ndarray:
    if noise.ndim != 3 or noise.shape[0] != len(condition) or noise.shape[2] != model.action_dim:
        raise ValueError(f"noise tensor shape mismatch: {noise.shape}")
    batch_n, count, dim = noise.shape
    outputs = []
    with torch.inference_mode():
        for lo in range(0, batch_n, max(1, BATCH // count)):
            hi = min(batch_n, lo + max(1, BATCH // count))
            cond = torch.as_tensor(condition[lo:hi], dtype=torch.float32, device=device)
            cond = cond[:, None, :].expand(-1, count, -1).reshape(-1, cond.shape[-1])
            value = torch.as_tensor(noise[lo:hi], dtype=torch.float32, device=device).reshape(-1, dim)
            delta = 0.1
            for step in range(10):
                time_value = torch.full((len(value), 1), step * delta, dtype=value.dtype, device=device)
                value = value + delta * model(cond, value, time_value)
            outputs.append(value.reshape(hi - lo, count, dim).cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.empty_like(noise)


def _policy_condition(data: dict[str, np.ndarray], rows: np.ndarray,
                      norm: dict[str, np.ndarray], kind: str) -> np.ndarray:
    state = np.asarray(data["states"][rows], dtype=np.float32)
    if kind == "bc":
        return state.copy()
    if kind == "gc_abs":
        zmean, zstd = norm["z_mean"], norm["z_std"]
        zhat = (data["zhat_raw"][rows] - zmean) / zstd
        zhat = np.where(data["mprev"][rows, None] > 0, zhat, 0.0)
        return np.concatenate((state, data["mprev"][rows, None] * zhat,
                               data["mprev"][rows, None].astype(np.float32)), axis=1).astype(np.float32)
    if kind == "gc":
        zmean, zstd = norm["z_mean"], norm["z_std"]
        zhat = (data["zhat_raw"][rows] - zmean) / zstd
        zhat = np.where(data["mprev"][rows, None] > 0, zhat, 0.0)
        return np.concatenate((state, data["mprev"][rows, None] * zhat,
                               data["mprev"][rows, None].astype(np.float32)), axis=1).astype(np.float32)
    raise ValueError(f"unsupported policy kind: {kind}")


def _decode_predictions(model, data, norm, rows, future, kind, kinematics, device):
    condition = _policy_condition(data, rows, norm, kind)
    sampled = _flow_zero(model, condition, device)
    if kind == "bc":
        actions = sampled * norm["action_std"] + norm["action_mean"]
        actions[:, :7] = np.clip(actions[:, :7], kinematics.arm_lower, kinematics.arm_upper)
        actions[:, 7] = np.clip(actions[:, 7], 0.0, 5.4)
        hand_goal = np.empty((len(rows), 4, 4), dtype=np.float64)
        ik_q = actions[:, :7].copy()
        for local, row in enumerate(rows):
            q_goal = np.asarray(data["q29"][row], dtype=np.float64).copy()
            q_goal[kinematics.arm_positions] = actions[local, :7]
            hand_goal[local] = kinematics.forward(q_goal)
        return {"actions": actions.astype(np.float32), "goal": hand_goal,
                "ik_q": ik_q, "ik_failed": np.zeros(len(rows), dtype=bool)}
    if kind == "gc_abs":
        goal = sampled * norm["abs_std"] + norm["abs_mean"]
        goal[:, 9] = np.clip(goal[:, 9], 0.0, 5.4)
        transforms = transform_from_absolute(goal)
        arm = np.empty((len(rows), 7), dtype=np.float64)
        failed = np.zeros(len(rows), dtype=bool)
        for local, row in enumerate(rows):
            solution = kinematics.ik_right_arm(data["q29"][row].astype(np.float64), transforms[local])
            arm[local], failed[local] = solution.q_arm7, solution.failed
        return {"actions": np.column_stack((arm, goal[:, 9])).astype(np.float32),
                "goal": transforms, "absolute": goal.astype(np.float32),
                "ik_q": arm, "ik_failed": failed}
    if kind == "gc":
        z = sampled * norm["z_std"] + norm["z_mean"]
        z[:, 6] = np.clip(z[:, 6], 0.0, 5.4)
        transforms = np.asarray([_matrix(data["hand_p"][r], data["hand_r6"][r]) for r in rows])
        delta = np.repeat(np.eye(4)[None], len(rows), axis=0)
        delta[:, :3, :3] = Rotation.from_rotvec(z[:, 3:6]).as_matrix()
        delta[:, :3, 3] = z[:, :3]
        target = transforms @ delta
        arm = np.empty((len(rows), 7), dtype=np.float64)
        failed = np.zeros(len(rows), dtype=bool)
        for local, row in enumerate(rows):
            solution = kinematics.ik_right_arm(data["q29"][row].astype(np.float64), target[local])
            arm[local], failed[local] = solution.q_arm7, solution.failed
        return {"actions": np.column_stack((arm, z[:, 6])).astype(np.float32),
                "goal": target, "relative": z.astype(np.float32),
                "ik_q": arm, "ik_failed": failed}
    raise ValueError(f"unsupported policy kind: {kind}")


def _load_policy_for(dataset: str, policy: str, step: int, device: torch.device):
    root = GRAY_ROOT if dataset == "gray" else ORANGE_ROOT
    if policy == "bc":
        folder, condition_dim, action_dim = "bc", 156, 8
    elif policy == "gc_abs":
        folder, condition_dim, action_dim = "gc_abs", 164, 10
    elif policy == "gc":
        folder, condition_dim, action_dim = "gc", 164, 7
    else:
        raise ValueError(policy)
    return _load_model(root / "policy_v2" / folder / f"ema_{step}.pt", condition_dim, action_dim, device)


def _trial_series(data: dict[str, np.ndarray], tid: int, by_trial: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    ids = by_trial[tid]
    order = np.argsort(np.asarray(data["row_ids"])[ids], kind="stable")
    ids = ids[order]
    seconds = (np.asarray(data["row_times_ns"])[ids].astype(np.float64)
               - float(data["row_times_ns"][ids[0]])) / 1e9
    if len(ids) > 1 and np.any(np.diff(seconds) <= 0):
        raise RuntimeError(f"trial {data['trial_names'][tid]} has non-increasing row timestamps")
    return ids, seconds


def _event_indices(trial: str, events: dict[str, dict], data: dict[str, np.ndarray],
                   lookup: dict[tuple[int, int], int], tid: int) -> list[dict[str, Any]]:
    result = []
    trial_rows = np.flatnonzero(np.asarray(data["row_trial"]) == tid)
    trial_rows = trial_rows[np.argsort(np.asarray(data["row_times_ns"])[trial_rows], kind="stable")]
    trial_times = np.asarray(data["row_times_ns"])[trial_rows].astype(np.int64)
    for segment in events[trial]["segments"]:
        fields = {}
        for name in ("t_c", "t_e", "t_r", "t_s"):
            row = segment.get(f"{name}_row")
            if row is not None:
                index = lookup.get((tid, int(row)))
            else:
                event_ns = segment.get(f"{name}_ns")
                index = None
                if event_ns is not None and len(trial_times):
                    position = int(np.searchsorted(trial_times, int(event_ns), side="left"))
                    candidates = [candidate for candidate in (position - 1, position)
                                  if 0 <= candidate < len(trial_times)]
                    nearest = min(candidates, key=lambda candidate: abs(
                        int(trial_times[candidate]) - int(event_ns)))
                    index = int(trial_rows[nearest])
            fields[name] = index
        if fields.get("t_c") is not None and fields.get("t_r") is not None:
            result.append(fields)
    return result


def _svg_escape(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _write_svg_once(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def _chart_svg(x: float, y: float, width: float, height: float, title: str,
               series: list[dict[str, Any]], *, xlim: tuple[float, float] | None = None,
               vlines: list[tuple[float, str, str]] | None = None,
               xlabel: str = "", ylabel: str = "") -> str:
    pad_l, pad_r, pad_t, pad_b = 58.0, 18.0, 30.0, 48.0
    px, py = x + pad_l, y + pad_t
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    all_x = [float(value) for item in series for value in item["x"]
             if value is not None and np.isfinite(float(value))]
    all_y = [float(value) for item in series for value in item["y"]
             if value is not None and np.isfinite(float(value))]
    if xlim is None:
        xmin, xmax = (min(all_x), max(all_x)) if all_x else (0.0, 1.0)
    else:
        xmin, xmax = xlim
    if xmax <= xmin:
        xmax = xmin + 1.0
    ymin, ymax = (min(all_y), max(all_y)) if all_y else (0.0, 1.0)
    if ymax <= ymin:
        margin = max(abs(ymin) * 0.05, 0.05)
        ymin, ymax = ymin - margin, ymax + margin
    else:
        margin = (ymax - ymin) * 0.06
        ymin, ymax = ymin - margin, ymax + margin
    sx = lambda value: px + (float(value) - xmin) / (xmax - xmin) * pw
    sy = lambda value: py + ph - (float(value) - ymin) / (ymax - ymin) * ph
    pieces = [f'<g><rect x="{x}" y="{y}" width="{width}" height="{height}" fill="white" stroke="#d0d0d0"/>',
              f'<text x="{x + width / 2}" y="{y + 18}" text-anchor="middle" font-size="14">{_svg_escape(title)}</text>']
    for index in range(5):
        gx = px + pw * index / 4.0
        value = xmin + (xmax - xmin) * index / 4.0
        pieces.append(f'<line x1="{gx:.2f}" y1="{py:.2f}" x2="{gx:.2f}" y2="{py + ph:.2f}" stroke="#e8e8e8"/>')
        pieces.append(f'<text x="{gx:.2f}" y="{py + ph + 17:.2f}" text-anchor="middle" font-size="10">{value:.2f}</text>')
    for index in range(5):
        gy = py + ph * index / 4.0
        value = ymax - (ymax - ymin) * index / 4.0
        pieces.append(f'<line x1="{px:.2f}" y1="{gy:.2f}" x2="{px + pw:.2f}" y2="{gy:.2f}" stroke="#e8e8e8"/>')
        pieces.append(f'<text x="{px - 6:.2f}" y="{gy + 3:.2f}" text-anchor="end" font-size="10">{value:.3g}</text>')
    for xv, label, color in vlines or []:
        if xmin <= xv <= xmax:
            vx = sx(xv)
            pieces.append(f'<line x1="{vx:.2f}" y1="{py:.2f}" x2="{vx:.2f}" y2="{py + ph:.2f}" stroke="{color}" stroke-dasharray="5,4"/>')
            pieces.append(f'<text x="{vx + 3:.2f}" y="{py + 12:.2f}" font-size="9" fill="{color}">{_svg_escape(label)}</text>')
    for item in series:
        points = []
        for xv, yv in zip(item["x"], item["y"]):
            if xv is None or yv is None or not np.isfinite(float(xv)) or not np.isfinite(float(yv)):
                if len(points) > 1:
                    coords = " ".join(f"{a:.2f},{b:.2f}" for a, b in points)
                    pieces.append(f'<polyline points="{coords}" fill="none" stroke="{item["color"]}" stroke-width="1.6"/>')
                points = []
            else:
                points.append((sx(xv), sy(yv)))
        if len(points) > 1:
            coords = " ".join(f"{a:.2f},{b:.2f}" for a, b in points)
            pieces.append(f'<polyline points="{coords}" fill="none" stroke="{item["color"]}" stroke-width="1.6"/>')
    pieces.append(f'<text x="{px + pw / 2:.2f}" y="{y + height - 5:.2f}" text-anchor="middle" font-size="11">{_svg_escape(xlabel)}</text>')
    pieces.append(f'<text x="{x + 13:.2f}" y="{py + ph / 2:.2f}" text-anchor="middle" font-size="11" transform="rotate(-90 {x + 13:.2f} {py + ph / 2:.2f})">{_svg_escape(ylabel)}</text>')
    legend_x, legend_y = px + 8, py + 13
    for index, item in enumerate(series):
        lx = legend_x + index * 108
        pieces.append(f'<line x1="{lx:.2f}" y1="{legend_y:.2f}" x2="{lx + 18:.2f}" y2="{legend_y:.2f}" stroke="{item["color"]}" stroke-width="2"/>')
        pieces.append(f'<text x="{lx + 22:.2f}" y="{legend_y + 4:.2f}" font-size="9">{_svg_escape(item["label"])}</text>')
    pieces.append("</g>")
    return "\n".join(pieces)


def _d0_dataset(dataset: str, root: Path, data: dict[str, np.ndarray],
                events: dict[str, dict], grades: dict[str, str]) -> dict[str, Any]:
    names = np.asarray(data["trial_names"]).astype(str).tolist()
    lookup, by_trial = _row_lookup(data)
    thresholds = _thresholds(dataset, names, events, grades)
    per_trial: dict[str, Any] = {}
    curves: dict[str, list[dict[str, float]]] = {"tc": [], "tr": []}
    grid = np.arange(-2.0, 3.0001, 0.1)
    for tid, trial in enumerate(names):
        ids, seconds = _trial_series(data, tid, by_trial)
        if not len(ids):
            continue
        grip = np.asarray(data["actions"])[ids, 7].astype(np.float64)
        hand = np.asarray(data["hand_p"])[ids].astype(np.float64)
        event_rows = _event_indices(trial, events, data, lookup, tid)
        first = event_rows[0] if event_rows else {}
        last = event_rows[-1] if event_rows else {}
        trial_record: dict[str, Any] = {
            "grade": grades.get(trial), "row_count": int(len(ids)),
            "o": None, "m": None, "s": None, "theta": thresholds[trial],
            "closed_ratio": None, "pre_grasp_duration_s": None,
            "grasp_duration_s": None, "post_release_duration_s": None,
            "return_d_r_mm": None, "return_d_end_mm": None, "return_ratio": None,
            "post_release_path_mm": None, "pre_grasp_z_change_mm": None,
            "segments": [],
        }
        threshold = events[trial]["threshold"]
        for key in ("o", "m", "s"):
            value = threshold.get(key)
            trial_record[key] = float(value) if value is not None and np.isfinite(float(value)) else None
        if trial_record["o"] is None:
            trial_record["o"] = float(np.max(grip))
        if trial_record["m"] is None:
            trial_record["m"] = float(np.min(grip))
        if trial_record["s"] is None:
            trial_record["s"] = trial_record["o"] - trial_record["m"]
        if thresholds[trial] is not None:
            trial_record["closed_ratio"] = float(np.mean(grip <= thresholds[trial]))
        for segment in event_rows:
            tc_i, tr_i = int(segment["t_c"]), int(segment["t_r"])
            tc_row = int(data["row_ids"][tc_i])
            tr_row = int(data["row_ids"][tr_i])
            tc_rel = float((data["row_times_ns"][tc_i] - data["row_times_ns"][ids[0]]) / 1e9)
            tr_rel = float((data["row_times_ns"][tr_i] - data["row_times_ns"][ids[0]]) / 1e9)
            tc_local = int(np.flatnonzero(ids == tc_i)[0])
            tr_local = int(np.flatnonzero(ids == tr_i)[0])
            start_p, release_p, end_p = hand[0], hand[tr_local], hand[-1]
            d_release = float(np.linalg.norm(release_p - start_p))
            d_end = float(np.linalg.norm(end_p - start_p))
            pre_idx = int(np.searchsorted(seconds, max(0.0, tc_rel - 1.0), side="left"))
            record = {
                "t_c_row": tc_row, "t_e_row": int(data["row_ids"][segment["t_e"]]) if segment.get("t_e") is not None else None,
                "t_r_row": tr_row, "pre_grasp_duration_s": tc_rel,
                "grasp_duration_s": tr_rel - tc_rel,
                "post_release_duration_s": float(seconds[-1] - tr_rel),
                "return_d_r_mm": d_release * 1000.0,
                "return_d_end_mm": d_end * 1000.0,
                "return_ratio": d_end / d_release if d_release > 1e-12 else None,
                "post_release_path_mm": float(np.linalg.norm(np.diff(hand[tr_local:], axis=0), axis=1).sum() * 1000.0),
                "pre_grasp_z_change_mm": float((hand[tc_local, 2] - hand[pre_idx, 2]) * 1000.0),
            }
            trial_record["segments"].append(record)
            if len(trial_record["segments"]) == 1:
                for field in ("pre_grasp_duration_s", "grasp_duration_s", "post_release_duration_s",
                              "return_d_r_mm", "return_d_end_mm", "return_ratio",
                              "post_release_path_mm", "pre_grasp_z_change_mm"):
                    trial_record[field] = record[field]
            rel_tc = (np.asarray(data["row_times_ns"])[ids].astype(np.float64)
                      - float(data["row_times_ns"][tc_i])) / 1e9
            rel_tr = (np.asarray(data["row_times_ns"])[ids].astype(np.float64)
                      - float(data["row_times_ns"][tr_i])) / 1e9
            for anchor, rel in (("tc", rel_tc), ("tr", rel_tr)):
                if len(rel) >= 2:
                    sample = {}
                    for axis, key in enumerate(("x", "y", "z")):
                        values = np.interp(grid, rel, hand[:, axis], left=np.nan, right=np.nan)
                        sample[key] = [float(value) if np.isfinite(value) else None for value in values]
                    values = np.interp(grid, rel, grip, left=np.nan, right=np.nan)
                    sample["grip"] = [float(value) if np.isfinite(value) else None for value in values]
                    curves[anchor].append(sample)
        per_trial[trial] = trial_record

    distribution_fields = (
        "o", "m", "s", "theta", "closed_ratio", "pre_grasp_duration_s", "grasp_duration_s",
        "post_release_duration_s", "return_ratio", "post_release_path_mm", "pre_grasp_z_change_mm",
        "return_d_r_mm", "return_d_end_mm",
    )
    distributions = {}
    for field in distribution_fields:
        distributions[field] = _summary([row[field] for row in per_trial.values()
                                         if row.get(field) is not None])
    train_rows = np.flatnonzero(np.asarray(data["train_mask"], dtype=bool))
    normalized_grip = np.asarray(data.get("actions_normalized", np.empty((0, 8))))
    if normalized_grip.shape != (len(data["states"]), 8):
        norm_path = root / "policy_v2/data/rows.npz"
        with np.load(norm_path, allow_pickle=False) as saved:
            normalized_grip = saved["actions_normalized"].copy()
    mode_counts = {"open": 0, "closed": 0, "intermediate": 0, "undefined_theta": 0}
    row_names = np.asarray(data["trial_names"]).astype(str)[data["row_trial"]]
    for row in train_rows:
        theta = thresholds[str(row_names[row])]
        command = float(data["actions"][row, 7])
        if theta is None:
            mode_counts["undefined_theta"] += 1
        elif command <= theta:
            mode_counts["closed"] += 1
        elif command >= (events[str(row_names[row])]["threshold"].get("o") or 5.4) - 1e-6:
            mode_counts["open"] += 1
        else:
            mode_counts["intermediate"] += 1
    denom = max(1, sum(mode_counts.values()) - mode_counts["undefined_theta"])
    mode_proportions = {key: (float(value / denom) if key != "undefined_theta" else int(value))
                        for key, value in mode_counts.items()}
    return {
        "dataset": dataset, "trial_count": len(per_trial), "per_trial": per_trial,
        "distributions": distributions,
        "normalized_train_grip": _summary(normalized_grip[train_rows, 7]),
        "train_grip_modes": mode_proportions,
        "curve_grid_s": grid.tolist(), "curves": curves,
        "theta_by_trial": thresholds,
    }


def _plot_d0(gray: dict, orange: dict, path: Path) -> None:
    panels = []
    panel_w, panel_h = 390, 245
    for row, anchor in enumerate(("tc", "tr")):
        for col, feature in enumerate(("x", "y", "z", "grip")):
            series = []
            for record, label, color in ((gray, "gray", "#1f77b4"), (orange, "orange", "#ff7f0e")):
                samples = record["curves"][anchor]
                if not samples:
                    continue
                values = np.asarray([item[feature] for item in samples], dtype=np.float64)
                with np.errstate(invalid="ignore"):
                    mean = np.nanmean(values, axis=0)
                series.append({"label": label, "x": record["curve_grid_s"],
                               "y": [float(v) if np.isfinite(v) else None for v in mean],
                               "color": color})
            panels.append(_chart_svg(col * panel_w, row * panel_h, panel_w, panel_h,
                                     f"{anchor} aligned · {feature}", series, xlim=(-2.0, 3.0),
                                     vlines=[(0.0, anchor, "#444444")],
                                     xlabel="time from event (s)", ylabel="m" if feature != "grip" else "rad"))
    payload = ('<svg xmlns="http://www.w3.org/2000/svg" width="1560" height="490" '
               'viewBox="0 0 1560 490">\n' + "\n".join(panels) + "\n</svg>\n")
    _replace_text(path, payload)


def _select_gray_train_trials(split: dict, grades: dict[str, str]) -> list[str]:
    rng = np.random.default_rng(0)
    selected = []
    for grade, count in (("Best", 2), ("Okay", 1), ("Worse", 1)):
        candidates = sorted(trial for trial in split["train_trials"] if grades.get(trial) == grade)
        if len(candidates) < count:
            raise RuntimeError(f"gray train split has fewer than {count} {grade} trials")
        selected.extend(np.asarray(candidates, dtype=object)[rng.choice(len(candidates), count, replace=False)].tolist())
    return selected


def _first_right_event(trial: str, events: dict[str, dict], data: dict[str, np.ndarray],
                       lookup: dict[tuple[int, int], int], tid: int) -> tuple[int | None, int | None]:
    event_rows = _event_indices(trial, events, data, lookup, tid)
    if not event_rows:
        return None, None
    return int(event_rows[0]["t_c"]), int(event_rows[-1]["t_r"])


def _d1_policy(dataset: str, policy: str, data: dict[str, np.ndarray], norm: dict[str, np.ndarray],
               trials: list[str], events: dict[str, dict], theta: dict[str, float | None],
               device: torch.device, kinematics: G1Dex1Model) -> dict[str, Any]:
    trial_names = np.asarray(data["trial_names"]).astype(str)
    trial_ids = {trial: i for i, trial in enumerate(trial_names.tolist())}
    target_set = set(trials)
    decisions, future = _decision_rows(data, target_set)
    if not len(decisions):
        raise RuntimeError(f"D1 has no decision transitions for {dataset}/{policy}")
    kind = "gc_abs" if policy in ("gc_abs", "gc_abs_v2") else ("gc" if policy == "gc_v2" else "bc")
    model = _load_policy_for(dataset, kind, 100_000 if dataset == "gray" or policy != "bc" else 25_000, device)
    prediction = _decode_predictions(model, data, norm, decisions, future, kind, kinematics, device)
    del model
    current_p = np.asarray(data["hand_p"])[decisions].astype(np.float64)
    actual_next_p = np.asarray(data["hand_p"])[future].astype(np.float64)
    predicted_p = prediction["goal"][:, :3, 3]
    actual_delta = actual_next_p - current_p
    predicted_delta = predicted_p - current_p
    cosines = np.asarray([_cosine(a, b) if _cosine(a, b) is not None else np.nan
                          for a, b in zip(predicted_delta, actual_delta)], dtype=np.float64)
    actual_down = actual_delta[:, 2] < 0.0
    pred_down = predicted_delta[:, 2] < 0.0
    row_trial_name = trial_names[np.asarray(data["row_trial"])[decisions]]
    decision_phase = np.asarray(data["phase"])[decisions].astype(np.int64)
    predicted_grip = prediction["actions"][:, 7].astype(np.float64)
    actual_grip = np.asarray(data["actions"])[future, 7].astype(np.float64)
    confusion: dict[str, dict[str, int]] = {}
    overall_valid = np.zeros(len(decisions), dtype=bool)
    pred_closed = np.zeros(len(decisions), dtype=bool)
    actual_closed = np.zeros(len(decisions), dtype=bool)
    for local, trial in enumerate(row_trial_name):
        threshold = theta[str(trial)]
        if threshold is None:
            continue
        overall_valid[local] = True
        pred_closed[local] = predicted_grip[local] <= threshold
        actual_closed[local] = actual_grip[local] <= threshold
    for phase in (0, 1, 2):
        mask = (decision_phase == phase) & overall_valid
        confusion[str(phase)] = {
            "actual_open_pred_open": int(np.count_nonzero(mask & ~actual_closed & ~pred_closed)),
            "actual_open_pred_closed": int(np.count_nonzero(mask & ~actual_closed & pred_closed)),
            "actual_closed_pred_open": int(np.count_nonzero(mask & actual_closed & ~pred_closed)),
            "actual_closed_pred_closed": int(np.count_nonzero(mask & actual_closed & pred_closed)),
            "unclassified_theta": int(np.count_nonzero((decision_phase == phase) & ~overall_valid)),
        }
    direction_by_phase = {}
    for phase in (0, 1, 2):
        mask = decision_phase == phase
        direction_by_phase[str(phase)] = _summary(cosines[mask])

    lookup, _ = _row_lookup(data)
    per_trial = {}
    trial_close_flags = []
    close_offsets, reopen_offsets = [], []
    plot_rows = {}
    for trial in trials:
        ix = np.flatnonzero(row_trial_name == trial)
        if not len(ix):
            continue
        tid = trial_ids[trial]
        tc_i, tr_i = _first_right_event(trial, events, data, lookup, tid)
        close_local = ix[pred_closed[ix]]
        any_close = bool(len(close_local))
        trial_close_flags.append(any_close)
        tc_offset = tr_offset = None
        if tc_i is not None:
            if any_close:
                first = int(close_local[np.argmin(data["row_times_ns"][decisions[close_local]])])
                tc_offset = float((data["row_times_ns"][decisions[first]]
                                   - data["row_times_ns"][tc_i]) / 1e9)
                close_offsets.append(tc_offset)
                opens_after = ix[(data["row_times_ns"][decisions[ix]] > data["row_times_ns"][decisions[first]])
                                 & (~pred_closed[ix]) & overall_valid[ix]]
                if len(opens_after) and tr_i is not None:
                    first_open = int(opens_after[np.argmin(data["row_times_ns"][decisions[opens_after]])])
                    tr_offset = float((data["row_times_ns"][decisions[first_open]]
                                        - data["row_times_ns"][tr_i]) / 1e9)
                    reopen_offsets.append(tr_offset)
        per_trial[trial] = {
            "any_predicted_close": any_close,
            "first_close_minus_tc_s": tc_offset,
            "first_reopen_after_close_minus_tr_s": tr_offset,
            "decision_count": int(len(ix)),
            "phase_counts": {str(p): int(np.count_nonzero(decision_phase[ix] == p)) for p in (0, 1, 2)},
        }
        time_rel = (np.asarray(data["row_times_ns"])[decisions[ix]].astype(np.float64)
                    - float(np.asarray(data["row_times_ns"])[decisions[ix][0]])) / 1e9
        tc_rel = ((float(data["row_times_ns"][tc_i] - data["row_times_ns"][decisions[ix][0]]) / 1e9)
                  if tc_i is not None else None)
        tr_rel = ((float(data["row_times_ns"][tr_i] - data["row_times_ns"][decisions[ix][0]]) / 1e9)
                  if tr_i is not None else None)
        plot_rows[trial] = {
            "time_s": time_rel.tolist(),
            "tc_s": tc_rel, "tr_s": tr_rel,
            "actual_grip": actual_grip[ix].tolist(), "predicted_grip": predicted_grip[ix].tolist(),
            "actual_hand_z": actual_next_p[ix, 2].tolist(),
            "predicted_hand_z": predicted_p[ix, 2].tolist(),
        }
    valid_pre = (decision_phase == 0) & actual_down & overall_valid
    return {
        "dataset": dataset, "policy": policy, "target_trials": trials,
        "decision_count": int(len(decisions)), "theta_defined_count": int(overall_valid.sum()),
        "trial_close_fraction": _mean(trial_close_flags),
        "first_close_minus_tc_s": _summary(close_offsets, (50, 90)),
        "first_reopen_minus_tr_s": _summary(reopen_offsets, (50, 90)),
        "confusion_by_phase": confusion,
        "movement_direction_cosine_by_phase": direction_by_phase,
        "pregrasp_z_sign_agreement": float(np.mean(pred_down[valid_pre])) if np.any(valid_pre) else None,
        "pregrasp_z_sign_count": int(valid_pre.sum()),
        "post_release_direction_cosine_p50": direction_by_phase["2"]["p50"],
        "ik_failure_count": int(np.count_nonzero(prediction["ik_failed"])),
        "trial_metrics": per_trial, "plot_data": plot_rows,
    }


def _plot_d1(records: list[dict[str, Any]], outdir: Path) -> list[str]:
    written = []
    grouped: dict[tuple[str, str], list[tuple[dict, dict]]] = {}
    for record in records:
        for trial, item in record["plot_data"].items():
            grouped.setdefault((record["dataset"], trial), []).append((record, item))
    for (dataset, trial), group in grouped.items():
        path = outdir / f"d1_{dataset}_{trial}.svg"
        first_item = group[0][1]
        grip_series = [{"label": "actual r+5", "x": first_item["time_s"],
                        "y": first_item["actual_grip"], "color": "#111111"}]
        z_series = [{"label": "actual r+5", "x": first_item["time_s"],
                     "y": first_item["actual_hand_z"], "color": "#111111"}]
        colors = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")
        for index, (record, item) in enumerate(group):
            color = colors[index % len(colors)]
            grip_series.append({"label": record["policy"], "x": item["time_s"],
                                "y": item["predicted_grip"], "color": color})
            z_series.append({"label": record["policy"], "x": item["time_s"],
                             "y": item["predicted_hand_z"], "color": color})
        event_lines = []
        if first_item["tc_s"] is not None:
            event_lines.append((float(first_item["tc_s"]), "t_c", "#b22222"))
        if first_item["tr_s"] is not None:
            event_lines.append((float(first_item["tr_s"]), "t_r", "#228b22"))
        time_values = np.asarray(first_item["time_s"], dtype=np.float64)
        xlim = (float(np.min(time_values)), float(np.max(time_values))) if len(time_values) else (0.0, 1.0)
        panels = [
            _chart_svg(0, 0, 1000, 330, f"{dataset} · {trial} · grip", grip_series,
                       xlim=xlim, vlines=event_lines, xlabel="time from first decision (s)", ylabel="grip (rad)"),
            _chart_svg(0, 330, 1000, 330, f"{dataset} · {trial} · hand z", z_series,
                       xlim=xlim, vlines=event_lines, xlabel="time from first decision (s)", ylabel="hand z (m)"),
        ]
        payload = ('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="660" '
                   'viewBox="0 0 1000 660">\n' + "\n".join(panels) + "\n</svg>\n")
        _replace_text(path, payload)
        written.append(str(path))
    return written


def _sample_grip(raw: np.ndarray, norm: dict[str, np.ndarray], kind: str) -> np.ndarray:
    if kind == "bc":
        value = raw * norm["action_std"][7] + norm["action_mean"][7]
    elif kind == "gc_abs":
        value = raw * norm["abs_std"][9] + norm["abs_mean"][9]
    elif kind == "gc":
        value = raw * norm["z_std"][6] + norm["z_mean"][6]
    else:
        raise ValueError(kind)
    return np.clip(value, 0.0, 5.4)


def _d2_policy(dataset: str, policy: str, data: dict[str, np.ndarray], norm: dict[str, np.ndarray],
               trials: list[str], theta: dict[str, float | None], device: torch.device) -> dict[str, Any]:
    kind = "gc_abs" if policy in ("gc_abs", "gc_abs_v2") else ("gc" if policy == "gc_v2" else "bc")
    step = 100_000 if dataset == "gray" or kind != "bc" else 25_000
    model = _load_policy_for(dataset, kind, step, device)
    decisions, future = _decision_rows(data, set(trials))
    if not len(decisions):
        raise RuntimeError(f"D2 has no decisions for {dataset}/{policy}")
    condition = _policy_condition(data, decisions, norm, kind)
    eps0 = _flow_zero(model, condition, device)
    eps0_grip = _sample_grip(eps0[:, -1], norm, kind)
    phase = np.asarray(data["phase"])[decisions].astype(np.int64)
    names = np.asarray(data["trial_names"]).astype(str)[np.asarray(data["row_trial"])[decisions]]
    threshold = np.asarray([theta[str(name)] if theta[str(name)] is not None else np.nan for name in names])
    keep = np.isfinite(threshold)
    actual = np.asarray(data["actions"])[future, 7]
    actual_closed = keep & (actual <= np.nan_to_num(threshold, nan=-np.inf))
    generator = torch.Generator(device=device).manual_seed(0)
    all_sample_grip = np.empty((len(decisions), 16), dtype=np.float32)
    for lo in range(0, len(decisions), max(1, BATCH // 16)):
        hi = min(len(decisions), lo + max(1, BATCH // 16))
        noise = torch.randn((hi - lo, 16, model.action_dim), generator=generator,
                            dtype=torch.float32, device=device).cpu().numpy()
        sample = _flow_noise(model, condition[lo:hi], noise, device)
        all_sample_grip[lo:hi] = _sample_grip(sample[:, :, -1], norm, kind)
    fractions = (all_sample_grip <= np.nan_to_num(threshold[:, None], nan=np.inf)).mean(axis=1)
    majority = fractions > 0.5
    eps0_closed = keep & (eps0_grip <= np.nan_to_num(threshold, nan=-np.inf))
    by_phase = {}
    for value in (0, 1, 2):
        mask = (phase == value) & keep
        actual_mask = mask & actual_closed
        sample_percentile = []
        for index in np.flatnonzero(mask):
            samples = np.asarray(all_sample_grip[index], dtype=np.float64)
            sample_percentile.append(100.0 * (np.count_nonzero(samples < eps0_grip[index])
                                               + 0.5 * np.count_nonzero(samples == eps0_grip[index])) / len(samples))
        by_phase[str(value)] = {
            "decision_count": int(mask.sum()),
            "sample_closed_fraction_p50": _summary(fractions[mask], (50, 90)),
            "epsilon0_closed_fraction": float(np.mean(eps0_closed[mask])) if np.any(mask) else None,
            "actual_closed_count": int(actual_mask.sum()),
            "sample_majority_closed_recall_actual_closed": (
                float(np.mean(majority[actual_mask])) if np.any(actual_mask) else None),
            "epsilon0_closed_recall_actual_closed": (
                float(np.mean(eps0_closed[actual_mask])) if np.any(actual_mask) else None),
            "epsilon0_grip_sample_percentile": _summary(sample_percentile, (50, 90)),
        }
    return {
        "dataset": dataset, "policy": policy, "rows": int(len(decisions)), "K": 16,
        "noise_source": "standard_normal N(0,I), matching torch.randn training source",
        "seed": 0, "by_phase": by_phase,
    }


def _gc_condition(state: np.ndarray, zhat: np.ndarray, mprev: np.ndarray,
                  norm: dict[str, np.ndarray]) -> np.ndarray:
    m = np.asarray(mprev, dtype=np.float32).reshape(-1, 1)
    normalized = (np.asarray(zhat, dtype=np.float32) - norm["z_mean"]) / norm["z_std"]
    normalized = np.where(m > 0, normalized, 0.0)
    return np.concatenate((state, m * normalized, m), axis=1).astype(np.float32)


def _d3_gray(data: dict[str, np.ndarray], norm: dict[str, np.ndarray],
             split: dict, device: torch.device) -> dict[str, Any]:
    held = set(map(str, split["held_out_trials"]))
    decisions, future = _decision_rows(data, held)
    if not len(decisions):
        raise RuntimeError("D3 has no gray held-out decisions")
    states = np.asarray(data["states"])[decisions].astype(np.float32)
    zhat = np.asarray(data["zhat_raw"])[decisions].astype(np.float32)
    mprev = np.asarray(data["mprev"])[decisions].astype(np.float32)
    ablations = {
        "full": (np.zeros_like(states), None),
        "image128_to_0": (slice(0, 128), None),
        "head64_to_0": (slice(0, 64), None),
        "right_wrist64_to_0": (slice(64, 128), None),
        "proprio28_to_0": (slice(128, 156), None),
        "zhat_mprev_to_0": (None, "zero_history"),
    }
    result: dict[str, Any] = {"decision_count": int(len(decisions)), "by_condition": {}}
    bc = _load_policy_for("gray", "bc", 100_000, device)
    gc = _load_policy_for("gray", "gc_abs", 100_000, device)
    bc_ref_raw = _flow_zero(bc, states, device)
    arm_lower = G1Dex1Model().arm_lower
    arm_upper = G1Dex1Model().arm_upper
    bc_ref = bc_ref_raw * norm["action_std"] + norm["action_mean"]
    bc_ref[:, :7] = np.clip(bc_ref[:, :7], arm_lower, arm_upper)
    bc_ref[:, 7] = np.clip(bc_ref[:, 7], 0.0, 5.4)
    gc_ref_cond = _gc_condition(states, zhat, mprev, norm)
    gc_ref_raw = _flow_zero(gc, gc_ref_cond, device)
    gc_ref = gc_ref_raw * norm["abs_std"] + norm["abs_mean"]
    gc_ref_t = transform_from_absolute(gc_ref)
    gc_ref[:, 9] = np.clip(gc_ref[:, 9], 0.0, 5.4)
    for name, (block, history) in ablations.items():
        if name == "full":
            bc_out, gc_out = bc_ref.copy(), gc_ref.copy()
            gc_t = gc_ref_t.copy()
        else:
            state = states.copy()
            if block is not None:
                state[:, block] = 0.0
            if history == "zero_history":
                hist = np.zeros_like(zhat)
                mp = np.zeros_like(mprev)
            else:
                hist, mp = zhat, mprev
            bc_raw = _flow_zero(bc, state, device)
            bc_out = bc_raw * norm["action_std"] + norm["action_mean"]
            bc_out[:, :7] = np.clip(bc_out[:, :7], arm_lower, arm_upper)
            bc_out[:, 7] = np.clip(bc_out[:, 7], 0.0, 5.4)
            gc_cond = _gc_condition(state, hist, mp, norm)
            gc_raw = _flow_zero(gc, gc_cond, device)
            gc_out = gc_raw * norm["abs_std"] + norm["abs_mean"]
            gc_t = transform_from_absolute(gc_out)
            gc_out[:, 9] = np.clip(gc_out[:, 9], 0.0, 5.4)
        bc_arm_diff = bc_out[:, :7] - bc_ref[:, :7]
        bc_grip_diff = bc_out[:, 7] - bc_ref[:, 7]
        gc_pos_diff = np.linalg.norm(gc_t[:, :3, 3] - gc_ref_t[:, :3, 3], axis=1) * 1000.0
        gc_rot_diff = np.asarray([_rotation_error_deg(gc_ref_t[i], gc_t[i]) for i in range(len(gc_t))])
        gc_grip_diff = gc_out[:, 9] - gc_ref[:, 9]
        result["by_condition"][name] = {
            "bc_arm_rmse_rad_vs_full": float(np.sqrt(np.mean(np.square(bc_arm_diff)))),
            "bc_grip_rmse_rad_vs_full": float(np.sqrt(np.mean(np.square(bc_grip_diff)))),
            "gc_goal_position_delta_mm": _summary(gc_pos_diff, (50, 90)),
            "gc_goal_rotation_delta_deg": _summary(gc_rot_diff, (50, 90)),
            "gc_grip_rmse_rad_vs_full": float(np.sqrt(np.mean(np.square(gc_grip_diff)))),
        }
    return result


def _d5_gray(data: dict[str, np.ndarray], events: dict[str, dict], theta: dict[str, float | None],
             split: dict) -> dict[str, Any]:
    label_root = GRAY_ROOT / "policy_v2/labels_abs"
    goals = np.load(label_root / "goals.npy", mmap_mode="r", allow_pickle=False)
    weights = np.load(label_root / "weights.npy", mmap_mode="r", allow_pickle=False)
    source = np.load(label_root / "source.npy", mmap_mode="r", allow_pickle=False)
    names = np.asarray(data["trial_names"]).astype(str)
    name_to_tid = {name: i for i, name in enumerate(names.tolist())}
    lookup, _ = _row_lookup(data)
    tc_time = {}
    for trial in names:
        segments = events[trial]["segments"]
        if segments:
            tid = name_to_tid[trial]
            index = lookup.get((tid, int(segments[0]["t_c_row"])))
            tc_time[trial] = int(data["row_times_ns"][index]) if index is not None else None
        else:
            tc_time[trial] = None
    samples = {"tc_minus_1s": [], "phase1": []}
    phase_directions: dict[str, list[float]] = {str(p): [] for p in (0, 1, 2)}
    for label_i, src in enumerate(source):
        trial = str(src["trial"])
        row_id = int(src["row"])
        if trial not in name_to_tid:
            raise RuntimeError(f"labels_abs source trial is missing from policy rows: {trial}")
        current = lookup.get((name_to_tid[trial], row_id))
        future = lookup.get((name_to_tid[trial], row_id + DECISION_STRIDE))
        if current is None or future is None:
            continue
        t_c = tc_time[trial]
        is_before = t_c is not None and (t_c - 1_000_000_000 <= int(data["row_times_ns"][current]) < t_c)
        is_phase1 = int(data["phase"][current]) == 1
        w = np.asarray(weights[label_i], dtype=np.float64)
        g = np.asarray(goals[label_i], dtype=np.float64)
        active = w > 0
        if not np.any(active):
            continue
        actual_grip = float(data["actions"][future, 7])
        weighted_grip = float(np.sum(w * g[:, 9]))
        map_slot = int(np.argmax(w))
        map_grip = float(g[map_slot, 9])
        threshold = theta[trial]
        closed_ratio = float(np.sum(w[active] * (g[active, 9] <= threshold)) if threshold is not None else np.nan)
        target = g[map_slot, :3]
        current_p = np.asarray(data["hand_p"][current], dtype=np.float64)
        actual_next_p = np.asarray(data["hand_p"][future], dtype=np.float64)
        cosine = _cosine(target - current_p, actual_next_p - current_p)
        phase_directions[str(int(data["phase"][current]))].append(float(cosine) if cosine is not None else np.nan)
        record = {
            "trial": trial, "row": row_id, "phase": int(data["phase"][current]),
            "weighted_grip": weighted_grip, "map_grip": map_grip, "actual_r_plus_5_grip": actual_grip,
            "weighted_grip_abs_error": abs(weighted_grip - actual_grip),
            "map_grip_abs_error": abs(map_grip - actual_grip),
            "weighted_closed_candidate_ratio": closed_ratio,
        }
        if is_before:
            samples["tc_minus_1s"].append(record)
        if is_phase1:
            samples["phase1"].append(record)
    groups = {}
    for group, records in samples.items():
        groups[group] = {
            "count": len(records),
            "weighted_grip_abs_error_rad": _summary([r["weighted_grip_abs_error"] for r in records], (50, 90)),
            "map_grip_abs_error_rad": _summary([r["map_grip_abs_error"] for r in records], (50, 90)),
            "weighted_closed_candidate_ratio": _summary([r["weighted_closed_candidate_ratio"] for r in records], (50, 90)),
            "per_trial": records,
        }
    return {
        "label_count": int(len(source)), "selected": groups,
        "map_goal_direction_cosine_by_phase": {phase: _summary(values, (50, 90))
                                                 for phase, values in phase_directions.items()},
    }


def _render_two(replay) -> tuple[list[np.ndarray], list[np.ndarray]]:
    result = []
    for camera in ("head_camera_left", "right_wrist_camera"):
        replay.renderer.update_scene(replay.d, camera=camera, scene_option=replay.opt)
        image = replay.renderer.render()
        result.append(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return result, []


def _encode_rendered_pair(theia, images_bgr: list[np.ndarray], device: torch.device) -> dict[str, np.ndarray]:
    if len(images_bgr) != 2 or any(image.shape[:2] != (480, 640) for image in images_bgr):
        raise RuntimeError("D4 replay images must be head/right-wrist 640x480")
    batch = np.stack([
        cv2.cvtColor(cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        for image in images_bgr
    ])
    tensor = torch.from_numpy(batch).to(device=device, dtype=torch.uint8)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        tokens = theia.forward_feature(tensor)
    if tokens.ndim != 3 or tuple(tokens.shape) != (2, 196, 192):
        raise RuntimeError(f"D4 Theia output shape mismatch: {tuple(tokens.shape)}")
    pooled = pool_spatial_tokens(tokens.float().cpu().numpy()).astype(np.float32)
    if pooled.shape != (2, 768) or not np.isfinite(pooled).all():
        raise RuntimeError("D4 Theia pooled outputs are invalid")
    return {"head_pooled": pooled[0], "right_wrist_pooled": pooled[1]}


def _single_state_prediction(kind: str, model, norm: dict[str, np.ndarray], state: np.ndarray,
                             q29: np.ndarray, zhat: np.ndarray, mprev: int,
                             kinematics: G1Dex1Model, device: torch.device) -> dict[str, Any]:
    state = np.asarray(state, dtype=np.float32).reshape(1, 156)
    if kind == "bc":
        raw = _flow_zero(model, state, device)[0]
        action = raw * norm["action_std"] + norm["action_mean"]
        action[:7] = np.clip(action[:7], kinematics.arm_lower, kinematics.arm_upper)
        action[7] = np.clip(action[7], 0.0, 5.4)
        target_q = np.asarray(q29, dtype=np.float64).copy()
        target_q[kinematics.arm_positions] = action[:7]
        target = kinematics.forward(target_q)
        return {"actions": action.astype(np.float32), "goal": target, "ik_failed": False}
    zhat = np.asarray(zhat, dtype=np.float32).reshape(1, 7)
    mp = np.asarray([mprev], dtype=np.float32)
    condition = _gc_condition(state, zhat, mp, norm)
    raw = _flow_zero(model, condition, device)[0]
    goal = raw * norm["abs_std"] + norm["abs_mean"]
    goal[9] = np.clip(goal[9], 0.0, 5.4)
    target = transform_from_absolute(goal)
    solution = kinematics.ik_right_arm(np.asarray(q29, dtype=np.float64), target)
    return {"actions": np.r_[solution.q_arm7, goal[9]].astype(np.float32),
            "goal": target, "absolute": goal.astype(np.float32), "ik_failed": bool(solution.failed)}


def _action_difference(policy: str, a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    if policy == "bc":
        return {
            "arm_l2_rad": float(np.linalg.norm(a["actions"][:7] - b["actions"][:7])),
            "grip_abs_rad": float(abs(float(a["actions"][7] - b["actions"][7]))),
            "hand_goal_position_mm": float(np.linalg.norm(a["goal"][:3, 3] - b["goal"][:3, 3]) * 1000.0),
            "hand_goal_rotation_deg": _rotation_error_deg(a["goal"], b["goal"]),
        }
    return {
        "goal_position_mm": float(np.linalg.norm(a["goal"][:3, 3] - b["goal"][:3, 3]) * 1000.0),
        "goal_rotation_deg": _rotation_error_deg(a["goal"], b["goal"]),
        "grip_abs_rad": float(abs(float(a["actions"][7] - b["actions"][7]))),
    }


def _world_goal_parcel_distance_mm(goal: np.ndarray, base_xyz: np.ndarray,
                                  base_quat_wxyz: np.ndarray, parcel_xyz: np.ndarray) -> float:
    rotation = Rotation.from_quat(np.asarray(base_quat_wxyz, dtype=np.float64), scalar_first=True).as_matrix()
    world_goal = np.asarray(base_xyz, dtype=np.float64) + rotation @ np.asarray(goal[:3, 3], dtype=np.float64)
    return float(np.linalg.norm(world_goal - np.asarray(parcel_xyz, dtype=np.float64)) * 1000.0)


def _d4_gray(data: dict[str, np.ndarray], norm: dict[str, np.ndarray],
             device: torch.device, kinematics: G1Dex1Model) -> dict[str, Any]:
    pairs_path = ADAPT / "pairs.json"
    tokens_path = ADAPT / "theia_tokens.npz"
    replay_path = ADAPT / "prepare_pairs.py"
    paired_dir = ADAPT / "paired"
    model_path = THEIA_ROOT / "model"
    scene_path = ROOT / "boost/sim/mujoco/scene_29dof_with_dex1_box_parcel_gray.xml"
    required = (pairs_path, tokens_path, replay_path, paired_dir, model_path, scene_path)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"D4 replay inputs are missing: {missing}")
    with pairs_path.open(encoding="utf-8") as stream:
        pairs = json.load(stream)
    if len(pairs) != 73:
        raise RuntimeError(f"D4 expected 73 adaptation pairs, got {len(pairs)}")
    open_pairs = [item for item in pairs if item.get("phase") in ("early_open", "late_open")]
    if len(open_pairs) != 62:
        raise RuntimeError(f"D4 expected 62 open pairs, got {len(open_pairs)}")
    phase_counts = {name: sum(item["phase"] == name for item in open_pairs)
                    for name in ("early_open", "late_open")}
    if phase_counts != {"early_open": 41, "late_open": 21}:
        raise RuntimeError(f"D4 open pair phase counts differ: {phase_counts}")
    with np.load(tokens_path, allow_pickle=False) as saved:
        ref_tokens = saved["raw_paired"].copy()
    if ref_tokens.shape != (73, 2, 3, 196, 192):
        raise RuntimeError(f"D4 cached token shape differs: {ref_tokens.shape}")
    try:
        from transformers import AutoModel
    except ImportError as exc:
        raise RuntimeError(f"cannot import Theia loader for D4: {exc}") from exc
    theia = AutoModel.from_pretrained(
        model_path, trust_remote_code=True, feature_reduce_method=None,
        use_safetensors=True, local_files_only=True,
    ).eval().to(device)
    bc = _load_policy_for("gray", "bc", 100_000, device)
    gc = _load_policy_for("gray", "gc_abs", 100_000, device)
    spec = importlib.util.spec_from_file_location("boost_gray_adaptation_prepare_pairs", replay_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load D4 replay module: {replay_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.REPO = ROOT
    module.MODEL = scene_path
    detect_original = module.detect

    def detect_with_equalized_retry(detector, image: np.ndarray, wanted: set[int]):
        found = detect_original(detector, image, wanted)
        if wanted <= found.keys():
            return found
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        equalized = cv2.cvtColor(cv2.equalizeHist(gray), cv2.COLOR_GRAY2BGR)
        return detect_original(detector, equalized, wanted)

    module.detect = detect_with_equalized_retry
    replay = module.Replay(JOINT_NAMES_29)
    replay.render = lambda: _render_two(replay)
    lookup, _ = _row_lookup(data)
    name_to_tid = {str(name): i for i, name in enumerate(data["trial_names"].astype(str).tolist())}
    rows_cache: dict[str, list[dict[str, str]]] = {}
    input_distances: dict[str, list[float]] = {"head": [], "right_wrist": []}
    per_pair: dict[str, list[dict[str, Any]]] = {"start_open": [], "approach_open": []}
    for pair in open_pairs:
        trial = str(pair["trial"])
        if trial not in rows_cache:
            with (DATA_ROOT / trial / "data.csv").open(newline="", encoding="utf-8") as stream:
                rows_cache[trial] = list(csv.DictReader(stream))
        trial_rows = rows_cache[trial]
        raw_row_index = int(pair["row"])
        if raw_row_index < 0 or raw_row_index >= len(trial_rows):
            raise RuntimeError(f"D4 pair row falls outside data.csv: {trial}/{raw_row_index}")
        raw_row = trial_rows[raw_row_index]
        for camera in ("head", "left_wrist", "right_wrist"):
            if int(raw_row[f"{camera}_seq"]) != int(pair["sequences"][camera]):
                raise RuntimeError(f"D4 data.csv/pairs.json {camera} sequence mismatch: {trial}/{raw_row_index}")
        tid = name_to_tid.get(trial)
        global_row = lookup.get((tid, raw_row_index)) if tid is not None else None
        if global_row is None:
            raise RuntimeError(f"D4 pair row is absent from policy data: {trial}/{raw_row_index}")
        q29 = np.asarray([float(raw_row[f"q_{name}"]) for name in JOINT_NAMES_29], dtype=np.float64)
        if float(np.max(np.abs(q29 - data["q29"][global_row]))) > 1e-5:
            raise RuntimeError(f"D4 recorded q29 differs from policy row: {trial}/{raw_row_index}")
        jaw = np.asarray([float(raw_row["dex1_left_q"]), float(raw_row["dex1_right_q"])], dtype=np.float64)
        source_images = []
        for camera in ("head", "left_wrist", "right_wrist"):
            image_path = paired_dir / f"{int(pair['id']):03d}_real_{camera}.png"
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"D4 saved paired source image is unreadable: {image_path}")
            source_images.append(image)
        if any(image.shape[:2] != (480, 640) for image in source_images):
            raise RuntimeError(f"D4 saved paired source image dimensions are invalid: {trial}/{raw_row_index}")
        skew = float(pair.get("camera_receive_span_ms", 0.0))
        sample = (raw_row_index, float(pair.get("elapsed_s", 0.0)), q29, jaw, pair["files"], skew)
        replayed = replay.pair(sample, source_images, str(pair["phase"]), None)
        if replayed is None:
            raise RuntimeError(f"D4 exact replay did not resolve recorded tags: {trial}/{raw_row_index}")
        info, sim_images, _ = replayed
        if abs(float(info["right_gripper_q_rad"]) - float(pair["right_gripper_q_rad"])) > 1e-4:
            raise RuntimeError(f"D4 q/gripper pair metadata mismatch: {trial}/{raw_row_index}")
        hand_position_error = float(np.linalg.norm(
            np.asarray(info["right_hand_pelvis_xyz_m"]) - np.asarray(pair["right_hand_pelvis_xyz_m"])))
        if hand_position_error > 1e-3:
            raise RuntimeError(f"D4 pair FK mismatch {hand_position_error:.6g} m: {trial}/{raw_row_index}")
        present_obs = _encode_rendered_pair(theia, sim_images, device)
        for cam_i, cam in enumerate(CAMERAS):
            ref_pool = pool_spatial_tokens(ref_tokens[int(pair["id"]), 1,
                                                        0 if cam == "head" else 2][None].astype(np.float32))[0]
            similarity = _cosine(present_obs["head_pooled" if cam == "head" else "right_wrist_pooled"], ref_pool)
            gap = 1.0 - similarity if similarity is not None else None
            if gap is None:
                raise RuntimeError(f"D4 pooled feature has zero norm for {pair['id']}/{cam}")
            input_distances[cam].append(float(gap))

        present_qpos = replay.d.qpos[replay.nodeadr].copy()
        replay.d.qpos[replay.nodeadr] = present_qpos + np.asarray([5.0, 0.0, 0.0])
        mj.mj_forward(replay.m, replay.d)
        absent_images, _ = _render_two(replay)
        replay.d.qpos[replay.nodeadr] = present_qpos
        mj.mj_forward(replay.m, replay.d)
        absent_obs = _encode_rendered_pair(theia, absent_images, device)
        proprio = data["state_raw"][global_row, 128:].astype(np.float32)
        present_state = _state_from_pooled({**present_obs, "proprio": proprio}, norm, "mean_shift")
        absent_state = _state_from_pooled({**absent_obs, "proprio": proprio}, norm, "mean_shift")
        real_state = data["states"][global_row].astype(np.float32)
        zhat = data["zhat_raw"][global_row]
        mprev = int(data["mprev"][global_row])
        bc_present = _single_state_prediction("bc", bc, norm, present_state, q29, zhat, mprev,
                                              kinematics, device)
        bc_absent = _single_state_prediction("bc", bc, norm, absent_state, q29, zhat, mprev,
                                             kinematics, device)
        bc_real = _single_state_prediction("bc", bc, norm, real_state, q29, zhat, mprev,
                                           kinematics, device)
        gc_present = _single_state_prediction("gc_abs", gc, norm, present_state, q29, zhat, mprev,
                                              kinematics, device)
        gc_absent = _single_state_prediction("gc_abs", gc, norm, absent_state, q29, zhat, mprev,
                                             kinematics, device)
        gc_real = _single_state_prediction("gc_abs", gc, norm, real_state, q29, zhat, mprev,
                                           kinematics, device)
        phase_key = "start_open" if pair["phase"] == "early_open" else "approach_open"
        future = lookup.get((tid, raw_row_index + DECISION_STRIDE))
        if future is None:
            raise RuntimeError(f"D4 pair has no same-trial row+5: {trial}/{raw_row_index}")
        base_xyz = np.asarray(info["pelvis_xyz_m"], dtype=np.float64)
        base_quat = np.asarray(info["pelvis_quat_wxyz"], dtype=np.float64)
        parcel_xyz = np.asarray(info["parcel_xyz_m"], dtype=np.float64)
        row_record = {
            "pair_id": int(pair["id"]), "trial": trial, "row": raw_row_index,
            "phase": pair["phase"], "base_position_error_m": float(pair.get("pelvis_position_error_m", 0.0)),
            "bc_present_absent": _action_difference("bc", bc_present, bc_absent),
            "bc_sim_present_vs_real": _action_difference("bc", bc_present, bc_real),
            "gc_abs_present_absent": _action_difference("gc_abs", gc_present, gc_absent),
            "gc_abs_sim_present_vs_real": _action_difference("gc_abs", gc_present, gc_real),
            "bc_hand_goal_parcel_distance_mm": {
                "present": _world_goal_parcel_distance_mm(bc_present["goal"], base_xyz, base_quat, parcel_xyz),
                "absent": _world_goal_parcel_distance_mm(bc_absent["goal"], base_xyz, base_quat, parcel_xyz),
            },
            "gc_hand_goal_parcel_distance_mm": {
                "present": _world_goal_parcel_distance_mm(gc_present["goal"], base_xyz, base_quat, parcel_xyz),
                "absent": _world_goal_parcel_distance_mm(gc_absent["goal"], base_xyz, base_quat, parcel_xyz),
            },
            "ik_failed": {"present": bool(gc_present["ik_failed"]), "absent": bool(gc_absent["ik_failed"]),
                          "real": bool(gc_real["ik_failed"])},
            "repro_cosine_distance": {cam: input_distances[cam][-1] for cam in CAMERAS},
            "actual_5row_action_change": {
                "arm_l2_rad": float(np.linalg.norm(data["actions"][future, :7] - data["actions"][global_row, :7])),
                "grip_abs_rad": float(abs(float(data["actions"][future, 7] - data["actions"][global_row, 7]))),
                "hand_position_mm": float(np.linalg.norm(data["hand_p"][future] - data["hand_p"][global_row]) * 1000.0),
                "hand_rotation_deg": float(np.degrees(Rotation.from_matrix(
                    rotation6_to_matrix(data["hand_r6"][global_row]).T
                    @ rotation6_to_matrix(data["hand_r6"][future])).magnitude())),
            },
        }
        per_pair[phase_key].append(row_record)
        if (int(pair["id"]) + 1) % 10 == 0:
            print(f"D4 replayed {int(pair['id']) + 1}/73 pairs", flush=True)
    replay.renderer.close()

    summaries: dict[str, Any] = {}
    for phase_key, records in per_pair.items():
        if not records:
            summaries[phase_key] = {"count": 0}
            continue
        summarize_nested = lambda path: _summary([_get_nested(row, path) for row in records], (50, 90))
        bc_change_fields = ("arm_l2_rad", "grip_abs_rad", "hand_goal_position_mm", "hand_goal_rotation_deg")
        gc_change_fields = ("goal_position_mm", "goal_rotation_deg", "grip_abs_rad")
        bc_change = {key: _summary([row["bc_present_absent"][key] for row in records], (50, 90))
                     for key in bc_change_fields}
        gc_change = {key: _summary([row["gc_abs_present_absent"][key] for row in records], (50, 90))
                     for key in gc_change_fields}
        bc_real_diff = {key: _summary([row["bc_sim_present_vs_real"][key] for row in records], (50, 90))
                        for key in bc_change_fields}
        gc_real_diff = {key: _summary([row["gc_abs_sim_present_vs_real"][key] for row in records], (50, 90))
                        for key in gc_change_fields}
        baseline = {
            key: _summary([row["actual_5row_action_change"][key] for row in records], (50, 90))
            for key in ("arm_l2_rad", "grip_abs_rad", "hand_position_mm", "hand_rotation_deg")
        }
        ratios = {
            "bc_arm_l2_over_real_arm_l2_p50": (
                bc_change["arm_l2_rad"]["p50"] / baseline["arm_l2_rad"]["p50"]
                if baseline["arm_l2_rad"]["p50"] not in (None, 0.0) else None),
            "bc_grip_over_real_grip_p50": (
                bc_change["grip_abs_rad"]["p50"] / baseline["grip_abs_rad"]["p50"]
                if baseline["grip_abs_rad"]["p50"] not in (None, 0.0) else None),
            "gc_goal_pos_over_real_hand_pos_p50": (
                gc_change["goal_position_mm"]["p50"] / baseline["hand_position_mm"]["p50"]
                if baseline["hand_position_mm"]["p50"] not in (None, 0.0) else None),
            "gc_goal_rot_over_real_hand_rot_p50": (
                gc_change["goal_rotation_deg"]["p50"] / baseline["hand_rotation_deg"]["p50"]
                if baseline["hand_rotation_deg"]["p50"] not in (None, 0.0) else None),
            "gc_grip_over_real_grip_p50": (
                gc_change["grip_abs_rad"]["p50"] / baseline["grip_abs_rad"]["p50"]
                if baseline["grip_abs_rad"]["p50"] not in (None, 0.0) else None),
        }
        summaries[phase_key] = {
            "count": len(records), "bc_present_absent": bc_change,
            "gc_abs_present_absent": gc_change,
            "baseline_real_5row_action_change": baseline,
            "present_absent_to_baseline_p50_ratio": ratios,
            "hand_goal_to_parcel_center_mm": {
                "bc_present": summarize_nested(("bc_hand_goal_parcel_distance_mm", "present")),
                "bc_absent": summarize_nested(("bc_hand_goal_parcel_distance_mm", "absent")),
                "gc_present": summarize_nested(("gc_hand_goal_parcel_distance_mm", "present")),
                "gc_absent": summarize_nested(("gc_hand_goal_parcel_distance_mm", "absent")),
            },
            "sim_present_vs_real_image": {"bc": bc_real_diff, "gc_abs": gc_real_diff},
            "ik_failure_count": {
                key: sum(bool(row["ik_failed"][key]) for row in records) for key in ("present", "absent", "real")
            },
            "pairs": records,
        }
    return {
        "pair_count": len(pairs), "open_pair_count": len(open_pairs),
        "phase_counts": phase_counts,
        "reproduction_cosine_distance": {cam: _summary(vals, (50, 90)) | {"max": float(np.max(vals))}
                                          for cam, vals in input_distances.items()},
        "by_phase": summaries,
    }


def _get_nested(value: dict, path: tuple[str, ...]) -> float:
    item: Any = value
    for key in path:
        item = item[key]
    return float(item)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "—"
        return f"{float(value):.{digits}f}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def _md_summary_table(headers: list[str], rows: list[list[Any]]) -> str:
    line = "| " + " | ".join(headers) + " |\n"
    line += "|" + "|".join(["---"] * len(headers)) + "|\n"
    for row in rows:
        line += "| " + " | ".join(_fmt(value) for value in row) + " |\n"
    return line


def _make_report(d0: dict, d1: list[dict], d2: list[dict], d3: dict,
                 d5: dict, d4: dict, stage_times: dict[str, float],
                 execution: dict | None, cuda_peak_mb: float | None,
                 plot_paths: list[str]) -> str:
    sections = ["# BOOST gray policy 진단 v1\n"]
    summary_rows = []
    held_records = {(row["dataset"], row["policy"]): row for row in d1 if row.get("subset") == "held-out"}
    d4_groups = d4.get("by_phase", {})
    d4_present = {}
    for group_name in ("start_open", "approach_open"):
        group = d4_groups.get(group_name, {})
        d4_present[group_name] = group
    image_bc = d3.get("by_condition", {}).get("image128_to_0", {}).get("bc_arm_rmse_rad_vs_full")
    image_gc = d3.get("by_condition", {}).get("image128_to_0", {}).get("gc_goal_position_delta_mm", {}).get("p50")
    for dataset, policies in (("gray", ("bc", "gc_abs")), ("orange", ("bc", "gc_v2"))):
        for policy in policies:
            record = held_records.get((dataset, policy), {})
            close_fraction = record.get("trial_close_fraction")
            tc = record.get("first_close_minus_tc_s", {}).get("p50")
            z_agree = record.get("pregrasp_z_sign_agreement")
            post_cos = record.get("post_release_direction_cosine_p50")
            if dataset == "gray":
                presence_group = d4_present["start_open"]
                presence_metric = (presence_group.get("bc_present_absent", {}).get("arm_l2_rad", {}).get("p50")
                                   if policy == "bc" else
                                   presence_group.get("gc_abs_present_absent", {}).get("goal_position_mm", {}).get("p50"))
                presence_ratio = (presence_group.get("present_absent_to_baseline_p50_ratio", {}).get("bc_arm_l2_over_real_arm_l2_p50")
                                  if policy == "bc" else
                                  presence_group.get("present_absent_to_baseline_p50_ratio", {}).get("gc_goal_pos_over_real_hand_pos_p50"))
                img = image_bc if policy == "bc" else image_gc
            else:
                presence_metric = presence_ratio = img = None
            summary_rows.append([dataset, policy, close_fraction, tc, z_agree, post_cos, img,
                                 presence_metric, presence_ratio])
    sections.append("## 요약\n")
    sections.append(_md_summary_table(
        ["데이터셋", "정책", "닫힘 발생 trial 비율", "첫 닫힘−t_c p50 (s)",
         "접근 하강 부호 일치율", "놓은 뒤 방향 cosine p50", "이미지 128 제거 변화",
         "parcel 유무 변화 p50", "변화/실측 5행 기준 p50"], summary_rows))

    sections.append("## D0 데이터 통계\n")
    for record in (d0["gray"], d0["orange"]):
        dist = record["distributions"]
        sections.append(f"### {record['dataset']} · {record['trial_count']} trials\n")
        d0_rows = []
        for key in ("pre_grasp_duration_s", "grasp_duration_s", "post_release_duration_s",
                    "o", "m", "s", "theta", "closed_ratio", "return_ratio",
                    "post_release_path_mm", "pre_grasp_z_change_mm"):
            value = dist[key]
            d0_rows.append([key, value.get("p10"), value.get("p50"), value.get("p90"), value.get("count")])
        sections.append(_md_summary_table(["지표", "p10", "p50", "p90", "trial 수"], d0_rows))
        sections.append("학습 grip 정규화 분포: " + json.dumps(record["normalized_train_grip"], ensure_ascii=False) + "\n")
        sections.append("학습 grip 모드 비율/미정 θ 행 수: " + json.dumps(record["train_grip_modes"], ensure_ascii=False) + "\n")
    sections.append(f"평균 xyz/grip 곡선: `{OUT / 'd0_mean_curves.svg'}`\n")

    sections.append("## D1 Teacher-forced 재현\n")
    d1_rows = []
    for record in d1:
        d1_rows.append([record.get("dataset"), record.get("subset"), record.get("policy"),
                        record.get("decision_count"), record.get("trial_close_fraction"),
                        record.get("first_close_minus_tc_s", {}).get("p50"),
                        record.get("first_reopen_minus_tr_s", {}).get("p50"),
                        record.get("pregrasp_z_sign_agreement"),
                        record.get("pregrasp_z_sign_count"),
                        record.get("post_release_direction_cosine_p50"),
                        record.get("ik_failure_count")])
    sections.append(_md_summary_table(["데이터셋", "subset", "정책", "행", "닫힘 trial 비율",
                                       "닫힘−t_c p50 s", "열림−t_r p50 s", "접근 하강 일치율", "하강 판정 행",
                                       "놓은 뒤 cosine p50", "IK 실패"], d1_rows))
    direction_rows = []
    for record in d1:
        for phase in (0, 1, 2):
            metric = record["movement_direction_cosine_by_phase"][str(phase)]
            direction_rows.append([record["dataset"], record.get("subset"), record["policy"], phase,
                                   metric.get("count"), metric.get("p50"), metric.get("p90")])
    sections.append("### phase별 손 이동 방향 cosine\n")
    sections.append(_md_summary_table(["데이터셋", "subset", "정책", "phase", "행", "p50", "p90"],
                                      direction_rows))
    for record in d1:
        sections.append(f"### {record['dataset']} {record.get('subset')} {record['policy']} 혼동 행렬\n")
        rows = []
        for phase in (0, 1, 2):
            cell = record["confusion_by_phase"][str(phase)]
            rows.append([phase, cell["actual_open_pred_open"], cell["actual_open_pred_closed"],
                         cell["actual_closed_pred_open"], cell["actual_closed_pred_closed"],
                         cell["unclassified_theta"]])
        sections.append(_md_summary_table(["phase", "open→open", "open→closed", "closed→open",
                                           "closed→closed", "θ 미정"], rows))
        for trial, metrics in record["trial_metrics"].items():
            sections.append(f"`{trial}` close={int(metrics['any_predicted_close'])}, "
                            f"first−t_c={_fmt(metrics['first_close_minus_tc_s'])} s, "
                            f"reopen−t_r={_fmt(metrics['first_reopen_after_close_minus_tr_s'])} s.\n")
    sections.append("그림: " + ", ".join(f"`{path}`" for path in plot_paths) + "\n")

    sections.append("## D2 ε=0 / Gaussian source 샘플링\n")
    for record in d2:
        sections.append(f"### {record['dataset']} {record['policy']} · K={record['K']} · seed={record['seed']}\n")
        rows = []
        for phase in (0, 1, 2):
            item = record["by_phase"][str(phase)]
            rows.append([phase, item["decision_count"], item["sample_closed_fraction_p50"]["p50"],
                         item["epsilon0_closed_fraction"], item["sample_majority_closed_recall_actual_closed"],
                         item["epsilon0_closed_recall_actual_closed"],
                         item["epsilon0_grip_sample_percentile"]["p50"],
                         item["epsilon0_grip_sample_percentile"]["p90"]])
        sections.append(_md_summary_table(["phase", "행", "sample close fraction p50", "ε=0 close fraction",
                                           "실제 closed 재현율: 과반", "실제 closed 재현율: ε=0",
                                           "ε=0 샘플 분위 p50", "p90"], rows))

    sections.append("## D3 입력 ablation\n")
    d3_rows = []
    for key, item in d3["by_condition"].items():
        d3_rows.append([key, item["bc_arm_rmse_rad_vs_full"], item["bc_grip_rmse_rad_vs_full"],
                        item["gc_goal_position_delta_mm"]["p50"],
                        item["gc_goal_position_delta_mm"]["p90"],
                        item["gc_goal_rotation_delta_deg"]["p50"],
                        item["gc_grip_rmse_rad_vs_full"]])
    sections.append(_md_summary_table(["조건", "BC arm RMSE rad", "BC grip RMSE rad", "GC goal Δp p50 mm",
                                       "p90 mm", "GC goal ΔR p50 °", "GC grip RMSE rad"], d3_rows))

    sections.append("## D5 labels_abs\n")
    d5_rows = []
    for group, item in d5["selected"].items():
        d5_rows.append([group, item["count"], item["weighted_grip_abs_error_rad"]["p50"],
                        item["weighted_grip_abs_error_rad"]["p90"], item["map_grip_abs_error_rad"]["p50"],
                        item["map_grip_abs_error_rad"]["p90"],
                        item["weighted_closed_candidate_ratio"]["p50"]])
    sections.append(_md_summary_table(["행 집합", "행", "weighted grip error p50", "p90", "MAP grip error p50",
                                       "p90", "closed candidate weight p50"], d5_rows))
    sections.append(_md_summary_table(["phase", "MAP goal/current cosine p50", "p90"],
        [[phase, item["p50"], item["p90"]]
         for phase, item in d5["map_goal_direction_cosine_by_phase"].items()]))

    sections.append("## D4 parcel present/absent 반사실\n")
    sections.append(f"pairs={d4['pair_count']}, open={d4['open_pair_count']}, "
                    f"start_open={d4['phase_counts']['early_open']}, "
                    f"approach_open={d4['phase_counts']['late_open']}\n")
    d4_rows = []
    d4_metrics = (
        ("BC", "bc_present_absent", "arm_l2_rad", "arm_l2_rad"),
        ("BC", "bc_present_absent", "grip_abs_rad", "grip_abs_rad"),
        ("BC", "bc_present_absent", "hand_goal_position_mm", "hand_position_mm"),
        ("BC", "bc_present_absent", "hand_goal_rotation_deg", "hand_rotation_deg"),
        ("GC abs", "gc_abs_present_absent", "goal_position_mm", "hand_position_mm"),
        ("GC abs", "gc_abs_present_absent", "goal_rotation_deg", "hand_rotation_deg"),
        ("GC abs", "gc_abs_present_absent", "grip_abs_rad", "grip_abs_rad"),
    )
    for phase, item in d4["by_phase"].items():
        for policy, group, metric_name, baseline_name in d4_metrics:
            metric = item[group][metric_name]
            baseline = item["baseline_real_5row_action_change"][baseline_name]["p50"]
            ratio = metric["p50"] / baseline if baseline not in (None, 0.0) else None
            d4_rows.append([phase, item.get("count"), policy, metric_name, metric.get("p50"),
                            metric.get("p90"), baseline, ratio])
    sections.append("### present vs absent 행동 차이와 실데이터 5행 기준\n")
    sections.append(_md_summary_table(["phase", "쌍", "정책", "지표", "Δ p50", "Δ p90",
                                       "실데이터 5행 p50", "p50 비율"], d4_rows))
    distance_rows = []
    sim_real_rows = []
    for phase, item in d4["by_phase"].items():
        for metric, values in item["hand_goal_to_parcel_center_mm"].items():
            distance_rows.append([phase, metric, values.get("p50"), values.get("p90")])
        for policy, metrics in item["sim_present_vs_real_image"].items():
            for metric, values in metrics.items():
                sim_real_rows.append([phase, policy, metric, values.get("p50"), values.get("p90")])
    sections.append("### 손 목표–parcel 중심 거리\n")
    sections.append(_md_summary_table(["phase", "정책·입력", "p50 mm", "p90 mm"], distance_rows))
    sections.append("### sim present 입력 vs 실측 이미지 행동 차이\n")
    sections.append(_md_summary_table(["phase", "정책", "지표", "p50", "p90"], sim_real_rows))
    sections.append("재생 pooled 일치도: " + json.dumps(d4["reproduction_cosine_distance"], ensure_ascii=False) + "\n")
    sections.append("D4 세부 pair 행: `policy_diag_v1/d4.json`\n")

    sections.append("## 실행 자원\n")
    resource_rows = [[name, seconds, execution.get("max_pss_bytes") / (1024 ** 2) if execution else None,
                      cuda_peak_mb if name == "total" else None]
                     for name, seconds in [*stage_times.items(), ("total", sum(stage_times.values()))]]
    sections.append(_md_summary_table(["단계", "wall s", "실행 전체 최대 PSS MiB", "최대 CUDA allocated MiB"], resource_rows))
    sections.append(f"MemoryMax bytes: {_fmt(execution.get('memory_max_bytes') if execution else None, 0)}; "
                    f"감시 실행 수: {_fmt(execution.get('attempt_count') if execution else None, 0)}; "
                    f"최대 PSS: {_fmt((execution.get('max_pss_bytes') / (1024 ** 2)) if execution and execution.get('max_pss_bytes') is not None else None)} MiB\n")
    sections.append("## 입력·모델\n")
    sections.append(_md_summary_table(["입력", "경로"], [
        ["gray BC", str(GRAY_ROOT / "policy_v2/bc/ema_100000.pt")],
        ["gray GC abs", str(GRAY_ROOT / "policy_v2/gc_abs/ema_100000.pt")],
        ["orange BC", str(ORANGE_ROOT / "policy_v2/bc/ema_25000.pt")],
        ["orange GC relative", str(ORANGE_ROOT / "policy_v2/gc/ema_100000.pt")],
        ["adaptation", str(ADAPT)],
    ]))
    sections.append("## 구현 수정 기록\n")
    sections.append("| 회차 | 상태 | 수정 |\n|---|---|---|\n")
    sections.append("| 1 | matplotlib 미설치로 그림 생성 실패 | 새 의존성 없이 표준 라이브러리 SVG 생성으로 변경 |\n")
    sections.append("| 2 | prepare_pairs.py의 REC 경로가 노트북 dataset layout과 다름 | 쌍에 저장된 동일 프레임 `paired/*_real_*.png` 사용, row·sequence 확인 |\n")
    sections.append("| 3 | D1 JSON 최상위가 배열 | JSON loader가 object와 array를 모두 읽도록 수정 |\n")
    sections.append("| 4 | OpenCV 4.11에서 저대비 parcel 태그 검출 누락 | 원본 검출 실패 프레임에 한해 histogram equalization 후 재검출 |\n")
    sections.append("| 5 | orange grasp segment가 `t_c_ns`/`t_r_ns`만 제공 | trial 행 시각 중 가장 가까운 행으로 이벤트 인덱스 연결 |\n")
    sections.append("\n")
    return "\n".join(sections).rstrip() + "\n"


def main() -> int:
    if os.environ.get("BOOST_DATASET") != "gray":
        raise RuntimeError("set BOOST_DATASET=gray for the gray policy diagnostic")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("gray policy diagnostics require CUDA for policy and Theia inference")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(0.5, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    OUT.mkdir(parents=True, exist_ok=True)
    start_all = time.perf_counter()
    stage_times: dict[str, float] = {}
    print("Loading gray and orange policy rows", flush=True)
    gray, gray_norm, gray_split, gray_grades = _load_dataset(GRAY_ROOT)
    orange, orange_norm, orange_split, orange_grades = _load_dataset(ORANGE_ROOT)
    gray_trials = np.asarray(gray["trial_names"]).astype(str).tolist()
    orange_trials = np.asarray(orange["trial_names"]).astype(str).tolist()
    gray_events = _load_events(GRAY_ROOT, gray_trials)
    orange_events = _load_events(ORANGE_ROOT, orange_trials)
    gray_theta = _thresholds("gray", gray_trials, gray_events, gray_grades)
    orange_theta = _thresholds("orange", orange_trials, orange_events, orange_grades)
    gray_held = list(map(str, gray_split["held_out_trials"]))
    gray_train_selected = _select_gray_train_trials(gray_split, gray_grades)
    orange_held = list(map(str, orange_split["held_out_trials"]))
    kinematics = G1Dex1Model()

    def load_or_run(name: str, function):
        path = OUT / f"{name}.json"
        timing_path = OUT / "stage_times.json"
        saved_times = _read_json(timing_path) if timing_path.is_file() else {}
        if path.is_file():
            print(f"Resume: reuse {path.name}", flush=True)
            if name in saved_times:
                stage_times[name] = float(saved_times[name])
            return _read_json(path)
        start = time.perf_counter()
        value = function()
        stage_times[name] = time.perf_counter() - start
        _write_json_once(path, value)
        saved_times[name] = stage_times[name]
        _write_stage_times(timing_path, saved_times)
        print(f"Completed {name} in {stage_times[name]:.1f} s", flush=True)
        return value

    d0 = load_or_run("d0", lambda: {
        "gray": _d0_dataset("gray", GRAY_ROOT, gray, gray_events, gray_grades),
        "orange": _d0_dataset("orange", ORANGE_ROOT, orange, orange_events, orange_grades),
    })
    curve_path = OUT / "d0_mean_curves.svg"
    _plot_d0(d0["gray"], d0["orange"], curve_path)
    if not stage_times.get("d0"):
        stage_times["d0"] = 0.0

    def run_d1():
        records = []
        for subset, trials in (("held-out", gray_held), ("train", gray_train_selected)):
            for policy in ("bc", "gc_abs"):
                record = _d1_policy("gray", policy, gray, gray_norm, trials,
                                    gray_events, gray_theta, device, kinematics)
                record["subset"] = subset
                records.append(record)
                print(f"D1 gray {subset} {policy}: {len(trials)} trials", flush=True)
        for policy in ("bc", "gc_v2"):
            record = _d1_policy("orange", policy, orange, orange_norm, orange_held,
                                orange_events, orange_theta, device, kinematics)
            record["subset"] = "held-out"
            records.append(record)
            print(f"D1 orange held-out {policy}: {len(orange_held)} trials", flush=True)
        return records

    d1 = load_or_run("d1", run_d1)
    d1_plots = _plot_d1(d1, OUT / "plots")
    if not stage_times.get("d1"):
        stage_times["d1"] = 0.0

    def run_d2():
        records = []
        for dataset, policy, data, norm, trials, theta in (
            ("gray", "bc", gray, gray_norm, gray_held, gray_theta),
            ("gray", "gc_abs", gray, gray_norm, gray_held, gray_theta),
            ("orange", "bc", orange, orange_norm, orange_held, orange_theta),
            ("orange", "gc_v2", orange, orange_norm, orange_held, orange_theta),
        ):
            records.append(_d2_policy(dataset, policy, data, norm, trials, theta, device))
            print(f"D2 {dataset} {policy}", flush=True)
        return records
    d2 = load_or_run("d2", run_d2)
    if not stage_times.get("d2"):
        stage_times["d2"] = 0.0

    d3 = load_or_run("d3", lambda: _d3_gray(gray, gray_norm, gray_split, device))
    if not stage_times.get("d3"):
        stage_times["d3"] = 0.0
    d5 = load_or_run("d5", lambda: _d5_gray(gray, gray_events, gray_theta, gray_split))
    if not stage_times.get("d5"):
        stage_times["d5"] = 0.0
    previous_stage_times = _read_json(OUT / "stage_times.json") if (OUT / "stage_times.json").is_file() else {}
    previous_stage_times.update(stage_times)
    _write_stage_times(OUT / "stage_times.json", previous_stage_times)
    del gray, orange
    torch.cuda.empty_cache()
    d4 = load_or_run("d4", lambda: _d4_gray(
        _load_dataset(GRAY_ROOT)[0], gray_norm, device, kinematics,
    ))
    if not stage_times.get("d4"):
        stage_times["d4"] = 0.0
    _write_stage_times(OUT / "stage_times.json", stage_times)
    cuda_peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    previous_summary_path = OUT / "run_summary.json"
    if previous_summary_path.is_file():
        previous_summary = _read_json(previous_summary_path)
        cuda_peak_mb = max(cuda_peak_mb, float(previous_summary.get("cuda_peak_allocated_mb", 0.0)))
    _replace_text(OUT / "run_summary.json", json.dumps({
        "stage_wall_s": stage_times, "total_wall_s": time.perf_counter() - start_all,
        "cuda_peak_allocated_mb": cuda_peak_mb,
    }, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    execution_path = OUT / "execution_attempts.json"
    execution_records = _read_json(execution_path) if execution_path.is_file() else []
    if not isinstance(execution_records, list):
        raise ValueError(f"monitor attempt history is not an array: {execution_path}")
    if (OUT / "execution.json").is_file():
        current = _read_json(OUT / "execution.json")
        if not any(item.get("wall_time_s") == current.get("wall_time_s")
                   and item.get("max_pss_bytes") == current.get("max_pss_bytes") for item in execution_records):
            execution_records.append(current)
    execution = None
    if execution_records:
        execution = {
            "attempt_count": len(execution_records),
            "memory_max_bytes": max(int(item.get("memory_max_bytes", 0)) for item in execution_records),
            "max_pss_bytes": max(int(item.get("max_pss_bytes", 0)) for item in execution_records),
            "wall_time_s": sum(float(item.get("wall_time_s", 0.0)) for item in execution_records),
            "all_exit_codes_zero": all(int(item.get("exit_code", 1)) == 0 for item in execution_records),
        }
    report_text = _make_report(d0, d1, d2, d3, d5, d4, stage_times,
                               execution, cuda_peak_mb, d1_plots)
    if not REPORT.exists():
        _write_text_once(REPORT, report_text)
    output_report = OUT / "report.md"
    if not output_report.exists():
        _write_text_once(output_report, report_text)
    elapsed = time.perf_counter() - start_all
    print(json.dumps({"output": str(OUT), "report": str(REPORT), "stage_wall_s": stage_times,
                      "total_wall_s": elapsed, "cuda_peak_allocated_mb": cuda_peak_mb,
                      "gray_train_selected": gray_train_selected}, ensure_ascii=False), flush=True)
    return 0


def _write_stage_times(path: Path, values: dict[str, float]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = json.dumps(values, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def finalize_report() -> int:
    required = [OUT / f"{name}.json" for name in ("d0", "d1", "d2", "d3", "d5", "d4")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"diagnostic results are incomplete: {missing}")
    d0, d1, d2, d3, d5, d4 = [_read_json(path) for path in required]
    stage_times_path = OUT / "stage_times.json"
    stage_times = _read_json(stage_times_path) if stage_times_path.is_file() else {}
    run_summary_path = OUT / "run_summary.json"
    run_summary = _read_json(run_summary_path) if run_summary_path.is_file() else {}
    execution_path = OUT / "execution.json"
    history_path = OUT / "execution_attempts.json"
    execution_records = _read_json(history_path) if history_path.is_file() else []
    if not isinstance(execution_records, list):
        raise ValueError(f"monitor attempt history is not an array: {history_path}")
    current = _read_json(execution_path) if execution_path.is_file() else None
    if current is not None and not any(
        (item.get("wall_time_s"), item.get("max_pss_bytes"), item.get("exit_code"))
        == (current.get("wall_time_s"), current.get("max_pss_bytes"), current.get("exit_code"))
        for item in execution_records
    ):
        execution_records.append(current)
    execution = None
    if execution_records:
        execution = {
            "attempt_count": len(execution_records),
            "memory_max_bytes": max(int(item.get("memory_max_bytes", 0)) for item in execution_records),
            "max_pss_bytes": max(int(item.get("max_pss_bytes", 0)) for item in execution_records),
            "wall_time_s": sum(float(item.get("wall_time_s", 0.0)) for item in execution_records),
            "all_exit_codes_zero": all(int(item.get("exit_code", 1)) == 0 for item in execution_records),
        }
    plot_paths = sorted(str(path) for path in (OUT / "plots").glob("d1_*.svg"))
    text = _make_report(d0, d1, d2, d3, d5, d4, stage_times, execution,
                        run_summary.get("cuda_peak_allocated_mb"), plot_paths)
    _replace_text(REPORT, text)
    _replace_text(OUT / "report.md", text)
    print(f"Final report refreshed with execution monitor: {REPORT}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize-report", action="store_true")
    args = parser.parse_args()
    raise SystemExit(finalize_report() if args.finalize_report else main())
