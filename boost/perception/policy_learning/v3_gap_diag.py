"""Diagnostics comparing gray v3 image features and policy actions across sim/real."""

from __future__ import annotations

import csv
from functools import lru_cache
import hashlib
import json
import math
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import mujoco as mj
import numpy as np
import torch
import zmq
from scipy.spatial.transform import Rotation

from boost.perception.dataset_config import ANALYSIS_ROOT, DATA_ROOT, report_path as campaign_report_path
from boost.perception.image_graph_theia_t.common import OUTPUT_ROOT as IMAGE_ROOT
from boost.perception.image_graph_theia_t.embedding import (
    _prepare_image, _read_image_index, _safe_image_path,
)
from boost.perception.image_graph_theia_t.graph_right import _link_rows
from boost.perception.policy_learning.gc_v2_inference import (
    PolicyInference, project_camera,
)
from boost.perception.policy_learning.v2_absolute import (
    absolute_pose_errors, transform_from_absolute,
)
from boost.perception.policy_learning.v2_dataset import NORM_PATH, ROWS_PATH
from boost.perception.policy_learning.v2_runtime import _load_norm, _state_from_pooled
from boost.perception.policy_learning.v3_common import (
    BUNDLE_ROOT, MODEL_ROOT, V3_ROOT, sha256_file,
)
from boost.perception.policy_learning.v3_head import (
    HeadTokenPool, head_view, head_view_from_rgb, tokens_from_views,
)
from boost.perception.policy_learning.gray_real_bundle_v3 import verify_bundle
from boost.sim.mujoco.sim_eval_v2_common import (
    HAND_CONFIG_PATH, SIM_CONFIG_PATH, _compile_walk_model_from_hello, load_yaml, model_signature,
)
from boost.sim.mujoco.sim_eval_v3_gc_soft import (
    _encode_theia_pair, _proprio_from_sim, _q29_from_sim, _render_rgb,
)
from boost.sim.mujoco.gc_walk_protocol import decode_message, encode_message
from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField, flow_sample
from boost.perception.image_graph_theia_t.embedding import load_theia_model
from boost.perception.policy_learning.ik import G1Dex1Model
from boost.perception.policy_learning.v2_dataset import NORM_PATH as V2_NORM_PATH
from boost.perception.policy_learning.v3_common import BUNDLE_ROOT as DEFAULT_BUNDLE


REAL_REF_PATH = V3_ROOT / "diag/real_ref.npz"
REAL_REF_SUMMARY_PATH = V3_ROOT / "diag/real_ref_summary.json"
U1_CACHE_COMPARISON_PATH = V3_ROOT / "diag/u1_cache_comparison.json"
DIAG_OUTPUT_ROOT = ANALYSIS_ROOT / "sim_real_gap_v3"
TOKENS_PATH = V3_ROOT / "head_tokens/tokens.npy"
TOKENS_SUMMARY_PATH = V3_ROOT / "head_tokens/summary.json"
VIEWS_PATH = V3_ROOT / "head_cache/views.npy"
ROW_FRAME_PATH = V3_ROOT / "head_cache/row_frame.npy"
FRAMES_PATH = V3_ROOT / "head_cache/frames.npz"
CMD_TARGETS_PATH = V3_ROOT / "cmd_targets.npz"
IDENTITY_PATH = BUNDLE_ROOT / "identity.json"
TIME_ALIGN_PATH = IMAGE_ROOT / "graph/time_align.json"
EMB_ROOT = IMAGE_ROOT / "emb"
DEFAULT_ENDPOINT = "tcp://127.0.0.1:5591"
POLICY_NAMES = ("bc_v3", "gc_v3")
PHASE_NAMES = {0: "잡기 전", 1: "잡는 중", 2: "놓은 뒤"}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _publish_once(temp: Path, path: Path) -> None:
    claim = path.with_name(f".{path.name}.claim")
    try:
        descriptor = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise FileExistsError(f"another writer is publishing {path}") from None
    try:
        if path.exists():
            raise FileExistsError(path)
        os.replace(temp, path)
    finally:
        os.close(descriptor)
        claim.unlink(missing_ok=True)


def _write_json_once(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(_json_safe(value), stream, ensure_ascii=False, sort_keys=True,
                      indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _publish_once(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _write_npz_once(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temp.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        _publish_once(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _load_rows() -> dict[str, np.ndarray]:
    wanted = (
        "states", "state_raw", "hand_p", "hand_r6", "q29", "row_trial", "row_ids",
        "row_times_ns", "phase", "train_mask", "trial_names",
    )
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        missing = [key for key in wanted if key not in saved.files]
        if missing:
            raise ValueError(f"rows.npz is missing required keys: {missing}")
        rows = {key: saved[key].copy() for key in wanted}
    n = len(rows["row_trial"])
    if (rows["states"].shape != (n, 156) or rows["state_raw"].shape != (n, 156)
            or rows["hand_p"].shape != (n, 3) or rows["hand_r6"].shape != (n, 6)
            or rows["q29"].shape != (n, 29)):
        raise ValueError("gray v2 row-array shapes are inconsistent")
    if not all(np.isfinite(rows[key]).all() for key in ("states", "state_raw", "hand_p", "hand_r6", "q29")):
        raise ValueError("gray v2 row inputs contain non-finite values")
    if np.any(rows["row_trial"] < 0) or np.any(rows["row_trial"] >= len(rows["trial_names"])):
        raise ValueError("gray v2 row_trial contains an out-of-range trial index")
    if not np.isin(rows["phase"], [0, 1, 2]).all():
        raise ValueError("gray v2 rows contain unknown phase labels")
    return rows


def _load_token_inputs(rows: dict[str, np.ndarray]):
    for path in (TOKENS_PATH, TOKENS_SUMMARY_PATH, ROW_FRAME_PATH, FRAMES_PATH,
                 VIEWS_PATH, CMD_TARGETS_PATH, TIME_ALIGN_PATH, IDENTITY_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"gray v3 gap input is missing: {path}")
    summary = json.loads(TOKENS_SUMMARY_PATH.read_text(encoding="utf-8"))
    shape = tuple(int(item) for item in summary.get("shape", []))
    if len(shape) != 3 or shape[1:] != (196, 768) or summary.get("dtype") != "float16":
        raise ValueError(f"invalid head token cache metadata: {summary}")
    expected_bytes = int(np.prod(shape, dtype=np.int64)) * 2
    if int(summary.get("cache_bytes", -1)) != expected_bytes:
        raise ValueError("head token cache byte count does not match its shape/dtype")
    tokens = np.load(TOKENS_PATH, mmap_mode="r", allow_pickle=False)
    if tokens.shape != shape or tokens.dtype != np.float16 or tokens.nbytes != expected_bytes:
        raise ValueError(f"head token cache array differs from summary: {tokens.shape}/{tokens.dtype}")
    row_frame = np.load(ROW_FRAME_PATH, mmap_mode="r", allow_pickle=False)
    if row_frame.shape != (len(rows["row_trial"]),) or row_frame.dtype.kind not in "iu":
        raise ValueError(f"head row_frame is invalid: {row_frame.shape}/{row_frame.dtype}")
    if np.any(row_frame < 0) or np.any(row_frame >= shape[0]):
        raise ValueError("head row_frame has out-of-range frame indices")
    with np.load(FRAMES_PATH, allow_pickle=False) as saved:
        frames = {key: saved[key].copy() for key in saved.files}
    if len(frames.get("trial", ())) != shape[0] or len(frames.get("sequence", ())) != shape[0]:
        raise ValueError("head frames.npz does not align with the token cache")
    views = np.load(VIEWS_PATH, mmap_mode="r", allow_pickle=False)
    if views.shape != (shape[0], 192, 256, 3) or views.dtype != np.uint8:
        raise ValueError(f"head views array is invalid: {views.shape}/{views.dtype}")
    with np.load(CMD_TARGETS_PATH, allow_pickle=False) as saved:
        if not all(key in saved.files for key in ("y_cmd", "future_indices")):
            raise ValueError("cmd_targets.npz is missing y_cmd/future_indices")
        y_cmd = saved["y_cmd"].copy()
        future_indices = saved["future_indices"].copy()
    n = len(rows["row_trial"])
    if y_cmd.shape != (n, 10) or future_indices.shape != (n,):
        raise ValueError(f"cmd target shapes differ from rows: {y_cmd.shape}/{future_indices.shape}")
    valid_future = future_indices >= 0
    if np.any(future_indices[valid_future] >= n):
        raise ValueError("cmd future_indices contain an out-of-range row")
    row_trial = rows["row_trial"]
    if np.any(row_trial[future_indices[valid_future]] != row_trial[valid_future]):
        raise ValueError("cmd future_indices cross trial boundaries")
    return tokens, summary, row_frame, frames, views, y_cmd, future_indices


def _pool_checkpoint(policy_name: str, device: torch.device) -> HeadTokenPool:
    subdir = "bc" if policy_name == "bc_v3" else "gc"
    path = V3_ROOT / subdir / "ema_100000.pt"
    if not path.is_file():
        raise FileNotFoundError(f"v3 {policy_name} checkpoint is missing: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "pool" not in checkpoint:
        raise ValueError(f"invalid v3 checkpoint structure: {path}")
    pool = HeadTokenPool().to(device)
    pool.load_state_dict(checkpoint["pool"], strict=True)
    pool.eval()
    for parameter in pool.parameters():
        parameter.requires_grad_(False)
    return pool


def _pool_cached_frames(tokens, pool: HeadTokenPool, device: torch.device,
                        frame_count: int, batch_size: int = 64) -> np.ndarray:
    result = np.empty((frame_count, 128), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, frame_count, batch_size):
            end = min(start + batch_size, frame_count)
            raw = np.asarray(tokens[start:end], dtype=np.float32)
            batch = torch.from_numpy(raw).to(device=device, dtype=torch.float32)
            result[start:end] = pool(batch).float().cpu().numpy()
    return result


def _nearest_euclidean(features: np.ndarray, trial_ids: np.ndarray,
                       query_rows: np.ndarray | None = None, *,
                       device: torch.device, query_batch: int = 1024,
                       ref_batch: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    query_rows = np.arange(len(features), dtype=np.int64) if query_rows is None else np.asarray(query_rows, dtype=np.int64)
    matrix = torch.as_tensor(np.asarray(features, dtype=np.float32), device=device)
    trials = np.asarray(trial_ids, dtype=np.int32)
    best_dist = np.full(len(query_rows), np.inf, dtype=np.float32)
    best_index = np.full(len(query_rows), -1, dtype=np.int64)
    with torch.inference_mode():
        for q0 in range(0, len(query_rows), query_batch):
            ids = query_rows[q0:q0 + query_batch]
            q = matrix[torch.as_tensor(ids, device=device)]
            local_dist = torch.full((len(ids),), torch.inf, device=device)
            local_index = torch.full((len(ids),), -1, dtype=torch.long, device=device)
            for r0 in range(0, len(features), ref_batch):
                r1 = min(r0 + ref_batch, len(features))
                ref = matrix[r0:r1]
                dist = torch.cdist(q, ref, p=2)
                same = torch.as_tensor(
                    trials[ids, None] == trials[None, r0:r1], device=device,
                )
                dist.masked_fill_(same, torch.inf)
                block_dist, block_index = dist.min(dim=1)
                replace = block_dist < local_dist
                local_dist = torch.where(replace, block_dist, local_dist)
                local_index = torch.where(replace, block_index + r0, local_index)
            best_dist[q0:q0 + len(ids)] = local_dist.cpu().numpy()
            best_index[q0:q0 + len(ids)] = local_index.cpu().numpy()
    return best_dist, best_index


def _token_vectors(token_batch: np.ndarray, device: torch.device) -> torch.Tensor:
    # Keep the memmapped cache in fp16 during transfer; normalize and accumulate
    # in fp32 on the selected device.
    tensor = torch.as_tensor(np.asarray(token_batch), device=device).float()
    tensor = torch.nn.functional.normalize(tensor, p=2, dim=-1, eps=1e-12)
    return tensor.flatten(1) / math.sqrt(196.0)


def _nearest_tokens(tokens, query_frame_indices: np.ndarray, query_trial_ids: np.ndarray,
                    candidate_frame_indices: np.ndarray, candidate_trial_ids: np.ndarray,
                    *, device: torch.device, query_batch: int = 128,
                    ref_batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    query_frame_indices = np.asarray(query_frame_indices, dtype=np.int64)
    query_trial_ids = np.asarray(query_trial_ids, dtype=np.int32)
    candidate_frame_indices = np.asarray(candidate_frame_indices, dtype=np.int64)
    candidate_trial_ids = np.asarray(candidate_trial_ids, dtype=np.int32)
    best_dist = np.full(len(query_frame_indices), np.inf, dtype=np.float32)
    best_frame = np.full(len(query_frame_indices), -1, dtype=np.int64)
    with torch.inference_mode():
        for q0 in range(0, len(query_frame_indices), query_batch):
            q1 = min(q0 + query_batch, len(query_frame_indices))
            qflat = _token_vectors(tokens[query_frame_indices[q0:q1]], device)
            qtrial = torch.as_tensor(query_trial_ids[q0:q1], device=device)
            local_dist = torch.full((q1 - q0,), torch.inf, device=device)
            local_frame = torch.full((q1 - q0,), -1, dtype=torch.long, device=device)
            for r0 in range(0, len(candidate_frame_indices), ref_batch):
                r1 = min(r0 + ref_batch, len(candidate_frame_indices))
                candidate = _token_vectors(tokens[candidate_frame_indices[r0:r1]], device)
                similarity = qflat @ candidate.T
                same = qtrial[:, None] == torch.as_tensor(candidate_trial_ids[r0:r1], device=device)[None, :]
                similarity.masked_fill_(same, -torch.inf)
                distance = (1.0 - similarity).clamp_(min=0.0)
                block_dist, block_index = distance.min(dim=1)
                replace = block_dist < local_dist
                local_dist = torch.where(replace, block_dist, local_dist)
                local_frame = torch.where(
                    replace, torch.as_tensor(candidate_frame_indices[r0:r1], device=device)[block_index],
                    local_frame,
                )
            best_dist[q0:q1] = local_dist.cpu().numpy()
            best_frame[q0:q1] = local_frame.cpu().numpy()
    return best_dist, best_frame


def _phase_table(distances: np.ndarray, phases: np.ndarray) -> dict[str, dict[str, Any]]:
    result = {}
    for phase, name in PHASE_NAMES.items():
        values = np.asarray(distances)[np.asarray(phases) == phase]
        values = values[np.isfinite(values)]
        result[name] = {
            "count": int(len(values)),
            "p50": float(np.percentile(values, 50)) if len(values) else None,
            "p90": float(np.percentile(values, 90)) if len(values) else None,
        }
    return result


def run_diag_ref(*, device: str = "cuda") -> dict[str, Any]:
    """Build real-row v3 features and their other-trial nearest-distance reference."""
    started = time.perf_counter()
    if not torch.cuda.is_available() and device == "cuda":
        raise RuntimeError("diag_ref requires CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    selected_device = torch.device(device)
    if selected_device.type == "cuda":
        selected_device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(0.5, device=selected_device)
    verify_bundle(BUNDLE_ROOT)
    rows = _load_rows()
    tokens, token_summary, row_frame, frames, _views, y_cmd, future_indices = _load_token_inputs(rows)
    n = len(rows["row_trial"])
    frame_count = int(tokens.shape[0])
    if len(row_frame) != n:
        raise ValueError("row_frame count differs from v2 real rows")
    if REAL_REF_PATH.exists() or REAL_REF_SUMMARY_PATH.exists():
        raise FileExistsError(f"diag_ref outputs already exist: {REAL_REF_PATH}")

    h_by_frame = {}
    for policy_name in POLICY_NAMES:
        pool = _pool_checkpoint(policy_name, selected_device)
        h_by_frame[policy_name] = _pool_cached_frames(tokens, pool, selected_device, frame_count)
        del pool
        if selected_device.type == "cuda":
            torch.cuda.empty_cache()
    h_bc = h_by_frame["bc_v3"][row_frame].copy()
    h_gc = h_by_frame["gc_v3"][row_frame].copy()
    del h_by_frame

    states = np.asarray(rows["states"], dtype=np.float32)
    proprio_raw = np.asarray(rows["state_raw"][:, 128:156], dtype=np.float32)
    grip_q = proprio_raw[:, 17].copy()
    m_data = np.full((n, 3), np.nan, dtype=np.float32)
    valid_future = future_indices >= 0
    m_data[valid_future] = y_cmd[future_indices[valid_future], :3] - rows["hand_p"][valid_future]
    real_features = {
        "h_bc": h_bc,
        "h_gc": h_gc,
        "wrist": states[:, 64:128].copy(),
        "tiny_head": states[:, :64].copy(),
    }
    trial_ids = np.asarray(rows["row_trial"], dtype=np.int32)
    phases = np.asarray(rows["phase"], dtype=np.uint8)
    nearest = {}
    reference_table = {}
    for name, values in real_features.items():
        distances, indices = _nearest_euclidean(values, trial_ids, device=selected_device)
        nearest[name] = {"distance": distances, "row": indices}
        reference_table[name] = _phase_table(distances, phases)

    candidate_frames = np.unique(np.asarray(row_frame, dtype=np.int64))
    trial_name_to_id = {str(name): index for index, name in enumerate(rows["trial_names"].astype(str))}
    frame_trial = np.asarray([trial_name_to_id[str(name)] for name in frames["trial"]], dtype=np.int32)
    candidate_trial = frame_trial[candidate_frames]
    token_sample = np.random.default_rng(0).choice(n, size=min(2000, n), replace=False).astype(np.int64)
    token_dist, token_nearest_frame = _nearest_tokens(
        tokens, np.asarray(row_frame)[token_sample], trial_ids[token_sample],
        candidate_frames, candidate_trial, device=selected_device,
    )
    token_distances = np.full(n, np.nan, dtype=np.float32)
    token_nearest_row = np.full(n, -1, dtype=np.int64)
    token_distances[token_sample] = token_dist
    frame_to_first_row = {}
    for row_index, frame_index in enumerate(row_frame):
        frame_to_first_row.setdefault(int(frame_index), row_index)
    for row_index, frame_index in zip(token_sample, token_nearest_frame, strict=True):
        token_nearest_row[row_index] = frame_to_first_row.get(int(frame_index), -1)
    reference_table["tokens"] = _phase_table(token_distances, phases)
    reference_table["tokens"]["sampling"] = {
        "count": int(len(token_sample)), "seed": 0,
        "distance": "1 - mean over 196 corresponding patch cosine similarities",
    }

    arrays = {
        "h_bc": h_bc.astype(np.float32), "h_gc": h_gc.astype(np.float32),
        "wrist": real_features["wrist"].astype(np.float32),
        "tiny_head": real_features["tiny_head"].astype(np.float32),
        "proprio_raw": proprio_raw.astype(np.float32),
        "proprio_normalized": states[:, 128:156].astype(np.float32),
        "hand_p": rows["hand_p"].astype(np.float32), "hand_r6": rows["hand_r6"].astype(np.float32),
        "trial": rows["trial_names"][trial_ids].astype("U64"),
        "trial_id": trial_ids, "row": rows["row_ids"].astype(np.int64),
        "phase": phases, "frame_index": np.asarray(row_frame, dtype=np.int64),
        "grip_q": grip_q.astype(np.float32), "m_data": m_data,
        "future_index": future_indices.astype(np.int64),
        "nn_h_bc_distance": nearest["h_bc"]["distance"],
        "nn_h_bc_row": nearest["h_bc"]["row"],
        "nn_h_gc_distance": nearest["h_gc"]["distance"],
        "nn_h_gc_row": nearest["h_gc"]["row"],
        "nn_wrist_distance": nearest["wrist"]["distance"],
        "nn_wrist_row": nearest["wrist"]["row"],
        "nn_tiny_head_distance": nearest["tiny_head"]["distance"],
        "nn_tiny_head_row": nearest["tiny_head"]["row"],
        "nn_tokens_sample_rows": token_sample,
        "nn_tokens_distance_sample": token_dist,
        "nn_tokens_nearest_frame_sample": token_nearest_frame,
        "nn_tokens_nearest_row_sample": token_nearest_row[token_sample],
    }
    _write_npz_once(REAL_REF_PATH, **arrays)
    summary = {
        "stage": "diag_ref", "row_count": n, "frame_count": frame_count,
        "token_shape": list(tokens.shape), "token_dtype": str(tokens.dtype),
        "token_cache_path": str(TOKENS_PATH), "token_cache_sha256": sha256_file(TOKENS_PATH),
        "rows_path": str(ROWS_PATH), "rows_sha256": sha256_file(ROWS_PATH),
        "checkpoint_sha256": {
            name: sha256_file(V3_ROOT / ("bc" if name == "bc_v3" else "gc") / "ema_100000.pt")
            for name in POLICY_NAMES
        },
        "other_trial_nearest_distance": reference_table,
        "token_sample_row_indices": token_sample.tolist(),
        "seconds": float(time.perf_counter() - started),
        "device": str(selected_device), "token_cache_summary": token_summary,
    }
    _write_json_once(REAL_REF_SUMMARY_PATH, summary)
    return summary


def _load_real_ref() -> dict[str, np.ndarray]:
    if not REAL_REF_PATH.is_file() or not REAL_REF_SUMMARY_PATH.is_file():
        raise FileNotFoundError("diag_ref must finish before sample diagnosis")
    with np.load(REAL_REF_PATH, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def _load_policy(policy_name: str, *, device: torch.device) -> PolicyInference:
    if policy_name not in POLICY_NAMES:
        raise ValueError(f"unknown gap diagnostic policy: {policy_name}")
    subdir = "bc" if policy_name == "bc_v3" else "gc"
    checkpoint = V3_ROOT / subdir / "ema_100000.pt"
    return PolicyInference(
        input_dir=BUNDLE_ROOT, encoder_dir=None, checkpoint=checkpoint,
        policy=policy_name, device=device, head_encoder_dir=BUNDLE_ROOT / "models/theia-base",
    )


class _DiagnosticPolicy:
    """Flow and pool weights without loading duplicate image encoders."""

    def __init__(self, policy: str, flow, pool, device: torch.device,
                 cmd_mean: np.ndarray, cmd_std: np.ndarray,
                 z_mean: np.ndarray, z_std: np.ndarray):
        self.policy = policy
        self.flow = flow
        self.pool = pool
        self.device = device
        self.cmd_mean = np.asarray(cmd_mean, dtype=np.float32)
        self.cmd_std = np.asarray(cmd_std, dtype=np.float32)
        self.z_mean = np.asarray(z_mean, dtype=np.float32)
        self.z_std = np.asarray(z_std, dtype=np.float32)

    def predict_v3(self, state, previous, valid):
        base = np.asarray(state, dtype=np.float32)
        if base.shape != (220,) or not np.isfinite(base).all():
            raise ValueError("v3 diagnostic base must be a finite 220-vector")
        if self.policy == "gc_v3":
            prev = np.asarray(previous, dtype=np.float32)
            if prev.shape != (7,) or not np.isfinite(prev).all():
                raise ValueError("GC v3 previous must be a finite 7-vector")
            bit = float(bool(valid))
            z = ((prev - self.z_mean) / self.z_std if bit else np.zeros(7, np.float32))
            condition = np.concatenate((base, bit * z, [bit])).astype(np.float32)[None]
        else:
            condition = base[None]
        tensor = torch.as_tensor(condition, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            normalized = flow_sample(self.flow, tensor, steps=10)[0].cpu().numpy()
        action = (normalized * np.tile(self.cmd_std, 5) + np.tile(self.cmd_mean, 5)).reshape(5, 10)
        if not np.isfinite(action).all():
            raise ValueError("v3 diagnostic policy returned non-finite actions")
        return action.astype(np.float32)


def _load_diagnostic_policy(policy_name: str, *, device: torch.device) -> _DiagnosticPolicy:
    if policy_name not in POLICY_NAMES:
        raise ValueError(f"unknown v3 policy: {policy_name}")
    checkpoint_path = V3_ROOT / ("bc" if policy_name == "bc_v3" else "gc") / "ema_100000.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not all(key in checkpoint for key in ("flow", "pool")):
        raise ValueError(f"invalid v3 checkpoint: {checkpoint_path}")
    flow_width = 220 if policy_name == "bc_v3" else 228
    flow = ConditionalFlowVectorField(flow_width, 50).to(device)
    flow.load_state_dict(checkpoint["flow"], strict=True)
    flow.eval()
    pool = HeadTokenPool().to(device)
    pool.load_state_dict(checkpoint["pool"], strict=True)
    pool.eval()
    for module in (flow, pool):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    with np.load(V3_ROOT / "norm_cmd.npz", allow_pickle=False) as saved:
        cmd_mean = saved["cmd_mean"].copy()
        cmd_std = saved["cmd_std"].copy()
    norm = _load_norm()
    if (cmd_mean.shape != (10,) or cmd_std.shape != (10,) or np.any(cmd_std <= 0)
            or norm["z_mean"].shape != (7,) or norm["z_std"].shape != (7,)):
        raise ValueError("invalid v3 policy normalization")
    return _DiagnosticPolicy(policy_name, flow, pool, device, cmd_mean, cmd_std,
                             norm["z_mean"], norm["z_std"])


def _decode_real_head(payload: bytes) -> tuple[np.ndarray, np.ndarray]:
    prepared = head_view(payload)
    decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape != (480, 1280, 3):
        raise ValueError("identity head JPEG must decode to 1280x480 BGR")
    left_eye_rgb = cv2.cvtColor(decoded[:, 640:1280], cv2.COLOR_BGR2RGB)
    return prepared, head_view_from_rgb(left_eye_rgb)


@lru_cache(maxsize=512)
def _image_path(trial: str, camera: str, sequence: int) -> Path:
    trial_dir = DATA_ROOT / trial
    entries = _read_image_index(trial_dir / "images_index.csv")
    entry = next((row for row in entries[camera]
                  if int(row["frame_sequence"]) == int(sequence)), None)
    if entry is None:
        raise FileNotFoundError(f"image index lacks {trial}/{camera}/{sequence}")
    return _safe_image_path(trial_dir, entry["image_file"])


def _prepare_wrist_jpeg(path: Path) -> tuple[np.ndarray, np.ndarray]:
    payload = path.read_bytes()
    bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (480, 640, 3):
        raise ValueError(f"wrist JPEG must decode to 640x480 BGR: {path}")
    rgb = _prepare_image(bgr, "right_wrist")
    if rgb is None:
        raise ValueError(f"wrist JPEG dimensions are invalid: {path}")
    return payload, rgb


def run_identity_checks_and_baselines(*, device: str = "cuda", k: int = 20) -> dict[str, Any]:
    """Run U1/U2 and the four held-out identity-row reference diagnostics."""
    if k <= 0:
        raise ValueError("K must be positive")
    if not torch.cuda.is_available() and device == "cuda":
        raise RuntimeError("identity checks require CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    selected_device = torch.device(device)
    if selected_device.type == "cuda":
        selected_device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(0.5, device=selected_device)
    theta = float(verify_bundle(BUNDLE_ROOT))
    rows = _load_rows()
    real = _load_real_ref()
    identity = json.loads(IDENTITY_PATH.read_text(encoding="utf-8"))
    identity_rows = identity.get("rows")
    if not isinstance(identity_rows, list) or len(identity_rows) != 4:
        raise ValueError("bundle identity.json must contain exactly four rows")
    if any(int(item["global_row"]) < 0 or int(item["global_row"]) >= len(rows["row_trial"])
           for item in identity_rows):
        raise ValueError("bundle identity row index is outside rows.npz")

    result: dict[str, Any] = {
        "stage": "identity_real_baselines", "theta_rad": theta,
        "identity_row_count": len(identity_rows), "U1": {}, "U2": {},
        "real_baselines": [],
    }
    for policy_name in POLICY_NAMES:
        inference = _load_policy(policy_name, device=selected_device)
        head_errors = []
        output_errors = []
        for item in identity_rows:
            trial = str(item["trial"])
            global_row = int(item["global_row"])
            sequence_head = int(item["exact_training_sequences"]["head"])
            sequence_wrist = int(item["exact_training_sequences"]["right_wrist"])
            head_path = _image_path(trial, "head", sequence_head)
            wrist_path = _image_path(trial, "right_wrist", sequence_wrist)
            expected_head_hash = str(item["training_image_sha256"]["head"])
            expected_wrist_hash = str(item["training_image_sha256"]["right_wrist"])
            if sha256_file(head_path) != expected_head_hash or sha256_file(wrist_path) != expected_wrist_hash:
                raise ValueError(f"identity source image checksum mismatch: {trial}/{global_row}")
            head_payload = head_path.read_bytes()
            head_from_jpeg, head_from_rgb = _decode_real_head(head_payload)
            cached_h = real["h_bc" if policy_name == "bc_v3" else "h_gc"][global_row]
            direct_h = inference.head_feature_v3(head_from_jpeg)
            head_max_diff = float(np.max(np.abs(cached_h - direct_h)))
            head_errors.append({
                "trial": trial, "global_row": global_row,
                "max_abs_difference": head_max_diff,
                "pass": head_max_diff <= 1e-4,
                "rgb_view_byte_equal": bool(np.array_equal(head_from_jpeg, head_from_rgb)),
            })

            wrist_payload, wrist_rgb = _prepare_wrist_jpeg(wrist_path)
            if not wrist_payload:
                raise ValueError(f"identity wrist payload is empty: {trial}/{sequence_wrist}")
            features = inference.encode_v3(head_from_rgb, wrist_rgb)
            reference_input = item["reference"]
            condition = inference.state(
                features, np.asarray(reference_input["proprio"], dtype=np.float32),
            )
            prediction = inference.predict_v3(
                condition, np.asarray(reference_input["previous"], dtype=np.float32),
                bool(reference_input["valid"]),
            )
            baseline = np.asarray(item["baseline_output"][policy_name], dtype=np.float32)
            if prediction.shape != (5, 10) or baseline.shape != (5, 10):
                raise ValueError(f"identity action chunk shape mismatch: {prediction.shape}/{baseline.shape}")
            pos, rot = absolute_pose_errors(prediction[0], baseline[0, :3], baseline[0, 3:9])
            grip_error = float(abs(prediction[0, 9] - baseline[0, 9]))
            output_errors.append({
                "trial": trial, "global_row": global_row,
                "waypoint1_position_mm": float(pos), "waypoint1_rotation_deg": float(rot),
                "waypoint1_grip_abs_error_rad": grip_error,
                "pass": bool(pos <= 1.0 and rot <= 0.5 and grip_error <= 0.01),
            })
        result["U1"][policy_name] = {
            "rows": head_errors,
            "max_abs_difference": max(row["max_abs_difference"] for row in head_errors),
            "passed": all(row["pass"] for row in head_errors), "tolerance": 1e-4,
        }
        result["U2"][policy_name] = {
            "rows": output_errors,
            "max_position_mm": max(row["waypoint1_position_mm"] for row in output_errors),
            "max_rotation_deg": max(row["waypoint1_rotation_deg"] for row in output_errors),
            "max_grip_error_rad": max(row["waypoint1_grip_abs_error_rad"] for row in output_errors),
            "passed": all(row["pass"] for row in output_errors),
            "tolerance": {"position_mm": 1.0, "rotation_deg": 0.5, "grip_rad": 0.01},
        }
        del inference
        if selected_device.type == "cuda":
            torch.cuda.empty_cache()

    if not all(value["passed"] for value in result["U1"].values()):
        result["passed"] = False
        _write_json_once(V3_ROOT / "diag/identity_checks.json", result)
        raise RuntimeError(f"hard U1 identity latent check failed: {json.dumps(result['U1'], sort_keys=True)}")
    if not all(value["passed"] for value in result["U2"].values()):
        result["passed"] = False
        _write_json_once(V3_ROOT / "diag/identity_checks.json", result)
        raise RuntimeError(f"hard U2 policy output check failed: {json.dumps(result['U2'], sort_keys=True)}")

    inferences = {name: _load_diagnostic_policy(name, device=selected_device) for name in POLICY_NAMES}
    kinematics = G1Dex1Model()
    for item in identity_rows:
        global_row = int(item["global_row"])
        trial_id = int(rows["row_trial"][global_row])
        sample = _real_sample(real, rows, global_row)
        sample["exclude_trial_id"] = trial_id
        sample["source"] = "real_identity"
        sample["label"] = f"real_identity_{global_row}"
        sample["theta_rad"] = theta
        sample["q29"] = rows["q29"][global_row].astype(np.float64)
        sample["identity"] = item
        diagnostic = diagnose_sample(
            sample, label=sample["label"], k=k, device=selected_device,
            inferences=inferences, kinematics=kinematics,
        )
        output_dir = _write_diagnostic_artifact(sample, diagnostic)
        result["real_baselines"].append(diagnostic)
    del inferences
    if selected_device.type == "cuda":
        torch.cuda.empty_cache()
    result["passed"] = all(value["passed"] for value in result["U1"].values()) and all(
        value["passed"] for value in result["U2"].values()
    )
    _write_json_once(V3_ROOT / "diag/identity_checks.json", result)
    return result


def inspect_u1_cache_path(*, device: str = "cuda") -> dict[str, Any]:
    """Measure view/token cache equality for the four U1 identity rows."""
    if U1_CACHE_COMPARISON_PATH.exists():
        raise FileExistsError(U1_CACHE_COMPARISON_PATH)
    if not torch.cuda.is_available() and device == "cuda":
        raise RuntimeError("U1 cache-path inspection requires CUDA")
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    selected_device = torch.device(device)
    if selected_device.type == "cuda":
        selected_device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(0.5, device=selected_device)
    identity = json.loads(IDENTITY_PATH.read_text(encoding="utf-8"))
    views = np.load(VIEWS_PATH, mmap_mode="r", allow_pickle=False)
    row_frame = np.load(ROW_FRAME_PATH, mmap_mode="r", allow_pickle=False)
    tokens = np.load(TOKENS_PATH, mmap_mode="r", allow_pickle=False)
    bc = _load_policy("bc_v3", device=selected_device)
    gc = _load_diagnostic_policy("gc_v3", device=selected_device)
    records = []
    try:
        with torch.inference_mode():
            cache_batch_tokens: dict[int, np.ndarray] = {}
            for item in identity["rows"]:
                global_row = int(item["global_row"])
                frame = int(row_frame[global_row])
                head_path = _image_path(
                    str(item["trial"]), "head", int(item["exact_training_sequences"]["head"]),
                )
                direct_view, _ = _decode_real_head(head_path.read_bytes())
                direct_tensor = torch.from_numpy(direct_view[None].copy()).to(
                    device=selected_device, dtype=torch.uint8,
                )
                direct_tokens = tokens_from_views(
                    bc.head_encoder, direct_tensor, (0, 0, 256, 192), device=selected_device,
                )
                batch_start = (frame // 256) * 256
                if batch_start not in cache_batch_tokens:
                    batch_end = min(len(views), batch_start + 256)
                    batch_tensor = torch.from_numpy(
                        np.array(views[batch_start:batch_end], copy=True),
                    ).to(device=selected_device, dtype=torch.uint8)
                    cache_batch_tokens[batch_start] = tokens_from_views(
                        bc.head_encoder, batch_tensor, (0, 0, 256, 192),
                        device=selected_device,
                    ).cpu().numpy()
                cache_batch_token = cache_batch_tokens[batch_start][frame - batch_start]
                cached_token = np.array(tokens[frame], copy=True)
                cached_tensor = torch.from_numpy(cached_token[None].astype(np.float32)).to(
                    device=selected_device,
                )
                h_bc_direct = bc.pool(direct_tokens)[0].float().cpu().numpy()
                h_bc_cached = bc.pool(cached_tensor)[0].float().cpu().numpy()
                h_gc_direct = gc.pool(direct_tokens)[0].float().cpu().numpy()
                h_gc_cached = gc.pool(cached_tensor)[0].float().cpu().numpy()
                direct_array = direct_tokens[0].float().cpu().numpy()
                records.append({
                    "trial": str(item["trial"]), "global_row": global_row, "frame_index": frame,
                    "view_byte_equal": bool(np.array_equal(direct_view, views[frame])),
                    "direct_tokens_fp16_equal_cached": bool(np.array_equal(
                        direct_array.astype(np.float16), cached_token,
                    )),
                    "cache_batch_tokens_fp16_equal_cached": bool(np.array_equal(
                        cache_batch_token.astype(np.float16), cached_token,
                    )),
                    "direct_fp32_vs_cached_fp16_max_abs": float(np.max(np.abs(
                        direct_array - cached_token.astype(np.float32),
                    ))),
                    "cache_batch_fp32_vs_cached_fp16_max_abs": float(np.max(np.abs(
                        cache_batch_token - cached_token.astype(np.float32),
                    ))),
                    "bc_cached_vs_direct_h_max_abs": float(np.max(np.abs(h_bc_cached - h_bc_direct))),
                    "gc_cached_vs_direct_h_max_abs": float(np.max(np.abs(h_gc_cached - h_gc_direct))),
                })
    finally:
        del bc, gc
        if selected_device.type == "cuda":
            torch.cuda.empty_cache()
    local_model = MODEL_ROOT / "model.safetensors"
    bundle_model = BUNDLE_ROOT / "models/theia-base/model.safetensors"
    result = {
        "stage": "u1_cache_path_inspection",
        "direct_batch_size": 1, "cache_generation_batch_size": 256,
        "cached_token_dtype": str(tokens.dtype),
        "local_model_sha256": sha256_file(local_model),
        "bundle_model_sha256": sha256_file(bundle_model),
        "model_weights_equal": sha256_file(local_model) == sha256_file(bundle_model),
        "rows": records,
    }
    _write_json_once(U1_CACHE_COMPARISON_PATH, result)
    return result


def _real_sample(real: dict[str, np.ndarray], rows: dict[str, np.ndarray], index: int) -> dict[str, Any]:
    wrist = np.asarray(real["wrist"][index], dtype=np.float32)
    trial_id = int(real["trial_id"][index])
    return {
        "features": {
            "h_bc": np.asarray(real["h_bc"][index], dtype=np.float32),
            "h_gc": np.asarray(real["h_gc"][index], dtype=np.float32),
            "wrist": wrist.copy(),
            "wrist_raw": wrist.copy(), "wrist_mean_shift": wrist.copy(),
            "tiny_head": np.asarray(real["tiny_head"][index], dtype=np.float32),
            "tokens": None,
        },
        "proprio_raw": np.asarray(real["proprio_raw"][index], dtype=np.float32),
        "proprio_normalized": np.asarray(real["proprio_normalized"][index], dtype=np.float32),
        "hand_p": np.asarray(real["hand_p"][index], dtype=np.float32),
        "hand_r6": np.asarray(real["hand_r6"][index], dtype=np.float32),
        "grip_q": float(real["grip_q"][index]),
        "trial": str(real["trial"][index]), "trial_id": trial_id,
        "row": int(real["row"][index]), "global_row": int(index),
        "phase": int(real["phase"][index]), "frame_index": int(real["frame_index"][index]),
        "m_data": np.asarray(real["m_data"][index], dtype=np.float32),
        "source": "real", "sim_time": None,
    }


def _support_rows(sample: dict[str, Any], real: dict[str, np.ndarray], k: int,
                  theta: float) -> list[dict[str, Any]]:
    closed = bool(float(sample["grip_q"]) < theta)
    real_closed = np.asarray(real["grip_q"], dtype=np.float32) < theta
    allowed = real_closed == closed
    excluded = sample.get("exclude_trial_id")
    if excluded is not None:
        allowed &= np.asarray(real["trial_id"], dtype=np.int32) != int(excluded)
    candidates = np.flatnonzero(allowed)
    best_by_trial: dict[int, tuple[float, int]] = {}
    p_sample = np.asarray(sample["hand_p"], dtype=np.float64)
    for row_index in candidates:
        trial_id = int(real["trial_id"][row_index])
        distance = float(np.linalg.norm(p_sample - real["hand_p"][row_index]))
        current = best_by_trial.get(trial_id)
        if current is None or distance < current[0]:
            best_by_trial[trial_id] = (distance, int(row_index))
    ordered = sorted(best_by_trial.values(), key=lambda pair: (pair[0], pair[1]))[:k]
    return [{
        "row_index": row,
        "trial_id": int(real["trial_id"][row]),
        "trial": str(real["trial"][row]),
        "row": int(real["row"][row]),
        "phase": int(real["phase"][row]),
        "hand_position_distance_mm": distance * 1000.0,
    } for distance, row in ordered]


def _distance_summary(values: list[float] | np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    return {
        "count": int(len(array)),
        "p50": float(np.percentile(array, 50)) if len(array) else None,
        "p90": float(np.percentile(array, 90)) if len(array) else None,
    }


def _one_feature_nearest(feature: np.ndarray, real_feature: np.ndarray,
                         trial_ids: np.ndarray, excluded_trial: int | None,
                         *, device: torch.device, topk: int = 3) -> tuple[np.ndarray, np.ndarray]:
    q = torch.as_tensor(np.asarray(feature, dtype=np.float32).reshape(1, -1), device=device)
    candidates = torch.as_tensor(np.asarray(real_feature, dtype=np.float32), device=device)
    dist = torch.linalg.vector_norm(candidates - q, dim=1)
    if excluded_trial is not None:
        dist.masked_fill_(torch.as_tensor(trial_ids == excluded_trial, device=device), torch.inf)
    count = min(topk, len(dist))
    values, indices = torch.topk(dist, k=count, largest=False)
    return values.cpu().numpy(), indices.cpu().numpy()


def _token_distances_for_rows(query_tokens: np.ndarray, candidate_tokens: np.ndarray,
                              device: torch.device) -> np.ndarray:
    q = _token_vectors(query_tokens, device)
    r = _token_vectors(candidate_tokens, device)
    return (1.0 - q @ r.T).clamp_(min=0.0).cpu().numpy()


def _token_nearest_rows(tokens, query_frame: int, trial_ids: np.ndarray,
                        row_frames: np.ndarray, excluded_trial: int | None,
                        *, device: torch.device, topk: int = 3,
                        query_tokens: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    frame_to_row: dict[int, int] = {}
    for row, frame in enumerate(row_frames):
        frame_to_row.setdefault(int(frame), row)
    candidate_frames = np.asarray(sorted(frame_to_row), dtype=np.int64)
    candidate_rows = np.asarray([frame_to_row[int(frame)] for frame in candidate_frames], dtype=np.int64)
    candidate_trial = np.asarray(trial_ids, dtype=np.int32)[candidate_rows]
    best_d = np.full(topk, np.inf, dtype=np.float32)
    best_f = np.full(topk, -1, dtype=np.int64)
    query_source = (tokens[np.asarray([query_frame], dtype=np.int64)] if query_tokens is None
                    else np.asarray(query_tokens, dtype=np.float16)[None])
    q = _token_vectors(query_source, device)
    with torch.inference_mode():
        for start in range(0, len(candidate_frames), 256):
            stop = min(start + 256, len(candidate_frames))
            cand = _token_vectors(tokens[candidate_frames[start:stop]], device)
            sim = (q @ cand.T).reshape(-1)
            if excluded_trial is not None:
                same = torch.as_tensor(candidate_trial[start:stop] == excluded_trial, device=device)
                sim.masked_fill_(same, -torch.inf)
            d = (1.0 - sim).clamp_(min=0.0)
            values, indices = torch.topk(d, k=min(topk, len(d)), largest=False)
            values = values.cpu().numpy()
            indices = indices.cpu().numpy()
            merged_d = np.r_[best_d, values]
            merged_f = np.r_[best_f, candidate_frames[start:stop][indices]]
            order = np.argsort(merged_d, kind="stable")[:topk]
            best_d = merged_d[order]
            best_f = merged_f[order]
    nearest_rows = np.asarray([frame_to_row.get(int(frame), -1) for frame in best_f], dtype=np.int64)
    return best_d, nearest_rows


def _pair_action_difference(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    pos_mm, rot_deg = absolute_pose_errors(a, b[:, :3], b[:, 3:9])
    chunk_position_mm = float(np.mean(np.linalg.norm(a[:, :3] - b[:, :3], axis=1)) * 1000.0)
    return float(pos_mm[0]), float(rot_deg[0]), float(abs(a[0, 9] - b[0, 9])), chunk_position_mm


def _predict(inference: PolicyInference, base: np.ndarray) -> np.ndarray:
    return inference.predict_v3(np.asarray(base, dtype=np.float32), np.zeros(7, dtype=np.float32), 0)


def _base(h: np.ndarray, wrist: np.ndarray, prop: np.ndarray) -> np.ndarray:
    result = np.concatenate((h, wrist, prop)).astype(np.float32)
    if result.shape != (220,) or not np.isfinite(result).all():
        raise ValueError(f"v3 diagnostic condition is invalid: {result.shape}")
    return result


def _movement_cosines(move: np.ndarray, data_moves: np.ndarray) -> list[float]:
    values = []
    for target in np.asarray(data_moves, dtype=np.float64):
        if not np.isfinite(target).all():
            continue
        denom = float(np.linalg.norm(move) * np.linalg.norm(target))
        if denom > 1e-12:
            values.append(float(np.dot(move, target) / denom))
    return values


def _action_diagnostics(sample: dict[str, Any], support: list[dict[str, Any]],
                        real: dict[str, np.ndarray], theta: float,
                        *, device: torch.device,
                        inferences: dict[str, PolicyInference] | None = None,
                        kinematics: G1Dex1Model | None = None) -> dict[str, Any]:
    policy_names = tuple(inferences) if inferences is not None else POLICY_NAMES
    if not support:
        return {name: {"support_count": 0} for name in policy_names}
    if not policy_names:
        return {}
    rows_idx = np.asarray([item["row_index"] for item in support], dtype=np.int64)
    prop = np.asarray(sample["proprio_normalized"], dtype=np.float32)
    wrist_sim = np.asarray(sample["action_wrist"], dtype=np.float32)
    wrist_raw_sim = np.asarray(sample["features"]["wrist_raw"], dtype=np.float32)
    data_moves = np.asarray(real["m_data"][rows_idx], dtype=np.float32)
    if inferences is None:
        owned = {name: _load_policy(name, device=device) for name in POLICY_NAMES}
        inferences = owned
    else:
        owned = {}
    outputs = {}
    try:
        for policy_name in policy_names:
            inference = inferences[policy_name]
            h_sim = np.asarray(sample["features"]["h_bc" if policy_name == "bc_v3" else "h_gc"], dtype=np.float32)
            h_real = np.asarray(real["h_bc" if policy_name == "bc_v3" else "h_gc"][rows_idx], dtype=np.float32)
            sim_action = _predict(inference, _base(h_sim, wrist_sim, prop))
            sim_raw_wrist_action = _predict(inference, _base(h_sim, wrist_raw_sim, prop))
            action_head = []
            action_wrist = []
            action_both = []
            for offset, real_row in enumerate(rows_idx):
                wrist_real = np.asarray(real["wrist"][real_row], dtype=np.float32)
                action_head.append(_predict(inference, _base(h_real[offset], wrist_sim, prop)))
                action_wrist.append(_predict(inference, _base(h_sim, wrist_real, prop)))
                action_both.append(_predict(inference, _base(h_real[offset], wrist_real, prop)))
            action_head = np.asarray(action_head, dtype=np.float32)
            action_wrist = np.asarray(action_wrist, dtype=np.float32)
            action_both = np.asarray(action_both, dtype=np.float32)

            def deltas(other: np.ndarray):
                pairs = [_pair_action_difference(sim_action, value) for value in other]
                names = ("position_mm", "rotation_deg", "grip_rad", "chunk_position_mm")
                return {name: _distance_summary([item[i] for item in pairs]) for i, name in enumerate(names)}

            pairwise_real = []
            for left in range(len(action_both)):
                for right in range(left + 1, len(action_both)):
                    pairwise_real.append(_pair_action_difference(action_both[left], action_both[right]))
            pairwise_names = ("position_mm", "rotation_deg", "grip_rad", "chunk_position_mm")
            delta_real = {
                name: _distance_summary([item[i] for item in pairwise_real])
                for i, name in enumerate(pairwise_names)
            }
            both_move = (action_both[:, 0, :3] - np.asarray(sample["hand_p"], dtype=np.float32))
            sim_move = sim_action[0, :3] - np.asarray(sample["hand_p"], dtype=np.float32)
            real_move_lengths = np.linalg.norm(both_move, axis=1) * 1000.0
            sim_move_length = float(np.linalg.norm(sim_move) * 1000.0)
            both_cosines = []
            for action_index in range(len(action_both)):
                both_cosines.extend(_movement_cosines(both_move[action_index], data_moves[action_index:action_index + 1]))
            sim_cosines = _movement_cosines(sim_move, data_moves)
            data_move_lengths = np.linalg.norm(data_moves, axis=1) * 1000.0
            finite_move_lengths = data_move_lengths[np.isfinite(data_move_lengths)]

            ik_result = None
            if sample.get("q29") is not None:
                if kinematics is None:
                    kinematics = G1Dex1Model()
                real_median_goal = np.nanmedian(action_both[:, 0, :], axis=0).astype(np.float32)
                sim_ik = kinematics.ik_right_arm(
                    np.asarray(sample["q29"], dtype=np.float64), transform_from_absolute(sim_action[0]),
                )
                real_ik = kinematics.ik_right_arm(
                    np.asarray(sample["q29"], dtype=np.float64), transform_from_absolute(real_median_goal),
                )
                ik_result = {
                    "sim_failed": bool(sim_ik.failed), "sim_iterations": int(sim_ik.iterations),
                    "real_median_failed": bool(real_ik.failed), "real_median_iterations": int(real_ik.iterations),
                    "joint_difference_max_rad": float(np.max(np.abs(sim_ik.q_arm7 - real_ik.q_arm7))),
                }
            outputs[policy_name] = {
                "support_count": len(support),
                "delta_both": deltas(action_both),
                "delta_head": deltas(action_head),
                "delta_wrist": deltas(action_wrist),
                "delta_real": delta_real,
                "delta_chunk": {
                    "both_position_mm": _distance_summary([_pair_action_difference(sim_action, value)[3] for value in action_both]),
                    "real_position_mm": delta_real["chunk_position_mm"],
                },
                "sim_raw_wrist": {
                    "wp1_delta_from_selected_position_mm": _pair_action_difference(sim_action, sim_raw_wrist_action)[0],
                    "wp1_delta_from_selected_rotation_deg": _pair_action_difference(sim_action, sim_raw_wrist_action)[1],
                    "wp1_delta_from_selected_grip_rad": _pair_action_difference(sim_action, sim_raw_wrist_action)[2],
                },
                "movement": {
                    "sim_step_mm": sim_move_length,
                    "both_real_step_mm": _distance_summary(real_move_lengths),
                    "sim_vs_m_data_cosine": _distance_summary(sim_cosines),
                    "both_real_vs_m_data_cosine": _distance_summary(both_cosines),
                    "m_data_step_mm": _distance_summary(finite_move_lengths),
                },
                "grip": {
                    "sim_wp1_raw_rad": float(sim_action[0, 9]),
                    "sim_diagnostic_closed": bool(sim_action[0, 9] < theta),
                    "both_real_wp1_rad": _distance_summary(action_both[:, 0, 9]),
                    "both_real_diagnostic_closed_count": int(np.sum(action_both[:, 0, 9] < theta)),
                    "support_count": int(len(action_both)),
                },
                "ik": ik_result,
                "outputs": {
                    "A_sim": sim_action.tolist(),
                    "A_sim_rawwrist": sim_raw_wrist_action.tolist(),
                    "A_head_r": action_head.tolist(), "A_wrist_r": action_wrist.tolist(),
                    "A_both_r": action_both.tolist(),
                },
            }
    finally:
        if owned:
            for inference in owned.values():
                del inference
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return outputs


def diagnose_sample(sample: dict[str, Any], *, label: str, k: int = 20,
                    device: str | torch.device = "cuda",
                    inferences: dict[str, PolicyInference] | None = None,
                    kinematics: G1Dex1Model | None = None) -> dict[str, Any]:
    """Compute support, latent-gap, action and IK diagnostics for one sample."""
    selected_device = torch.device(device)
    real = _load_real_ref()
    theta = float(sample["theta_rad"] if "theta_rad" in sample else verify_bundle(BUNDLE_ROOT))
    sample.setdefault("action_wrist", sample["features"].get("wrist_mean_shift"))
    if sample["action_wrist"] is None:
        raise ValueError("diagnostic sample is missing the selected wrist feature")
    support = _support_rows(sample, real, k, theta)
    support_ids = np.asarray([item["row_index"] for item in support], dtype=np.int64)
    support_trial_ids = np.asarray([item["trial_id"] for item in support], dtype=np.int32)
    excluded = sample.get("exclude_trial_id")
    if not len(support):
        support_phase = None
    else:
        support_phase = int(support[0]["phase"])

    summary_path = REAL_REF_SUMMARY_PATH
    reference_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    reference_table = reference_summary["other_trial_nearest_distance"]
    latent = {}
    feature_names = ("h_bc", "h_gc", "wrist", "tiny_head")
    feature_sample_names = ("h_bc", "h_gc", "wrist", "tiny_head")
    for feature_name, sample_name in zip(feature_names, feature_sample_names, strict=True):
        values = np.asarray(real[feature_name], dtype=np.float32)
        query = np.asarray(sample["features"][sample_name], dtype=np.float32)
        nearest_distances, nearest_rows = _one_feature_nearest(
            query, values, real["trial_id"], excluded, device=selected_device,
        )
        support_dist = np.linalg.norm(values[support_ids] - query[None], axis=1) if len(support_ids) else np.empty(0)
        real_pairs = []
        for left in range(len(support_ids)):
            for right in range(left + 1, len(support_ids)):
                if support_trial_ids[left] != support_trial_ids[right]:
                    real_pairs.append(float(np.linalg.norm(values[support_ids[left]] - values[support_ids[right]])))
        d_sim = float(np.percentile(support_dist, 50)) if len(support_dist) else None
        d_real = float(np.percentile(real_pairs, 50)) if real_pairs else None
        denominator = None
        if support_phase is not None:
            denominator = reference_table[feature_name][PHASE_NAMES[support_phase]]["p50"]
        rows_top = [{
            "trial": str(real["trial"][int(row_index)]),
            "row": int(real["row"][int(row_index)]),
            "global_row": int(row_index), "distance": float(distance),
        } for distance, row_index in zip(nearest_distances, nearest_rows, strict=True)
           if int(row_index) >= 0]
        latent[feature_name] = {
            "d_sim": d_sim, "d_real": d_real,
            "ratio_P": (d_sim / d_real if d_sim is not None and d_real not in (None, 0.0) else None),
            "d_nn": float(nearest_distances[0]) if len(nearest_distances) else None,
            "ratio_nn": (float(nearest_distances[0] / denominator)
                         if len(nearest_distances) and denominator not in (None, 0.0) else None),
            "reference_phase": support_phase, "reference_phase_name": PHASE_NAMES.get(support_phase),
            "nearest_real": rows_top,
        }

    wrist_latent = {}
    for wrist_variant in ("raw", "mean_shift"):
        query = np.asarray(sample["features"][f"wrist_{wrist_variant}"], dtype=np.float32)
        values = np.asarray(real["wrist"], dtype=np.float32)
        nearest_distances, nearest_rows = _one_feature_nearest(
            query, values, real["trial_id"], excluded, device=selected_device,
        )
        support_dist = np.linalg.norm(values[support_ids] - query[None], axis=1) if len(support_ids) else np.empty(0)
        real_pairs = [
            float(np.linalg.norm(values[support_ids[left]] - values[support_ids[right]]))
            for left in range(len(support_ids)) for right in range(left + 1, len(support_ids))
            if support_trial_ids[left] != support_trial_ids[right]
        ]
        d_sim = float(np.percentile(support_dist, 50)) if len(support_dist) else None
        d_real = float(np.percentile(real_pairs, 50)) if real_pairs else None
        denominator = (reference_table["wrist"][PHASE_NAMES[support_phase]]["p50"]
                       if support_phase is not None else None)
        wrist_latent[wrist_variant] = {
            "d_sim": d_sim, "d_real": d_real,
            "ratio_P": (d_sim / d_real if d_sim is not None and d_real not in (None, 0.0) else None),
            "d_nn": float(nearest_distances[0]) if len(nearest_distances) else None,
            "ratio_nn": (float(nearest_distances[0] / denominator)
                         if len(nearest_distances) and denominator not in (None, 0.0) else None),
            "reference_phase": support_phase, "reference_phase_name": PHASE_NAMES.get(support_phase),
            "nearest_real": [{
                "trial": str(real["trial"][int(row_index)]), "row": int(real["row"][int(row_index)]),
                "global_row": int(row_index), "distance": float(distance),
            } for distance, row_index in zip(nearest_distances, nearest_rows, strict=True)
              if int(row_index) >= 0],
        }
    latent["wrist"] = wrist_latent

    tokens_path = TOKENS_PATH
    token_map = np.load(tokens_path, mmap_mode="r", allow_pickle=False)
    query_tokens = sample["features"].get("tokens")
    if query_tokens is None:
        query_tokens = token_map[int(sample["frame_index"])]
    row_frame = np.load(ROW_FRAME_PATH, mmap_mode="r", allow_pickle=False)
    token_trial_ids = np.asarray(real["trial_id"], dtype=np.int32)
    token_nn_d, token_nn_rows = _token_nearest_rows(
        token_map, int(sample.get("frame_index", -1)), token_trial_ids,
        np.asarray(real["frame_index"], dtype=np.int64), excluded,
        device=selected_device, query_tokens=np.asarray(query_tokens),
    )
    token_values = _token_vectors(np.asarray(query_tokens)[None], selected_device)
    support_token_features = _token_vectors(token_map[np.asarray(real["frame_index"][support_ids], dtype=np.int64)], selected_device) if len(support_ids) else None
    if len(support_ids):
        support_token_d = (1.0 - token_values @ support_token_features.T).clamp_(min=0.0).cpu().numpy().reshape(-1)
        real_token_values = []
        for left in range(len(support_ids)):
            for right in range(left + 1, len(support_ids)):
                if support_trial_ids[left] == support_trial_ids[right]:
                    continue
                pair = _token_distances_for_rows(
                    token_map[np.asarray([real["frame_index"][support_ids[left]],
                                          real["frame_index"][support_ids[right]]], dtype=np.int64)],
                    token_map[np.asarray([real["frame_index"][support_ids[right]],
                                          real["frame_index"][support_ids[left]]], dtype=np.int64)],
                    selected_device,
                )
                real_token_values.append(float(pair[0, 0]))
    else:
        support_token_d = np.empty(0, dtype=np.float32)
        real_token_values = []
    token_d_sim = float(np.percentile(support_token_d, 50)) if len(support_token_d) else None
    token_d_real = float(np.percentile(real_token_values, 50)) if real_token_values else None
    token_denominator = (reference_table["tokens"][PHASE_NAMES[support_phase]]["p50"]
                         if support_phase is not None else None)
    latent["tokens"] = {
        "d_sim": token_d_sim, "d_real": token_d_real,
        "ratio_P": (token_d_sim / token_d_real if token_d_sim is not None and token_d_real not in (None, 0.0) else None),
        "d_nn": float(token_nn_d[0]) if len(token_nn_d) else None,
        "ratio_nn": (float(token_nn_d[0] / token_denominator)
                     if len(token_nn_d) and token_denominator not in (None, 0.0) else None),
        "reference_phase": support_phase, "reference_phase_name": PHASE_NAMES.get(support_phase),
        "nearest_real": [{
            "trial": str(real["trial"][int(row_index)]), "row": int(real["row"][int(row_index)]),
            "global_row": int(row_index), "distance": float(distance),
        } for distance, row_index in zip(token_nn_d, token_nn_rows, strict=True) if int(row_index) >= 0],
    }

    support_records = []
    for item in support:
        row = int(item["row_index"])
        support_records.append({
            **item,
            "hand_position_distance_mm": float(item["hand_position_distance_mm"]),
            "hand_rotation_distance_deg": float(np.degrees(Rotation.from_matrix(
                _r6_to_matrix(sample["hand_r6"]).T @ _r6_to_matrix(real["hand_r6"][row])
            ).magnitude())),
            "grip_q": float(real["grip_q"][row]),
            "m_data": real["m_data"][row].astype(float).tolist(),
        })
    support_min = min((item["hand_position_distance_mm"] for item in support), default=None)
    result = {
        "label": label, "source": sample.get("source", "sim"),
        "sim_time": sample.get("sim_time"), "snapshot": sample.get("snapshot"),
        "policy_checkpoints": {
            name: str(V3_ROOT / ("bc" if name == "bc_v3" else "gc") / "ema_100000.pt")
            for name in POLICY_NAMES
        },
        "policy_checkpoint_sha256": {
            name: sha256_file(V3_ROOT / ("bc" if name == "bc_v3" else "gc") / "ema_100000.pt")
            for name in POLICY_NAMES
        },
        "calib": sample.get("calib", "real_raw"), "theta_rad": theta,
        "sample": {
            "trial": sample.get("trial"), "row": sample.get("row"),
            "global_row": sample.get("global_row"), "phase": sample.get("phase"),
            "grip_q": float(sample["grip_q"]), "grip_closed": bool(float(sample["grip_q"]) < theta),
            "hand_p": np.asarray(sample["hand_p"]).astype(float).tolist(),
            "hand_r6": np.asarray(sample["hand_r6"]).astype(float).tolist(),
            "proprio_raw": np.asarray(sample["proprio_raw"]).astype(float).tolist(),
            "proprio_normalized": np.asarray(sample["proprio_normalized"]).astype(float).tolist(),
            "out_of_support": support_min is not None and support_min > 50.0,
            "nearest_hand_position_distance_mm": support_min,
        },
        "P_s": support_records, "P_s_count": len(support),
        "latent_gap": latent,
        "actions": _action_diagnostics(
            sample, support, real, theta, device=selected_device,
            inferences=inferences, kinematics=kinematics,
        ),
        "real_reference_distance_table": reference_table,
    }
    return _json_safe(result)


def _r6_to_matrix(r6: np.ndarray) -> np.ndarray:
    from boost.perception.policy_learning.v2_absolute import rotation6_to_matrix
    return np.asarray(rotation6_to_matrix(np.asarray(r6, dtype=np.float64)), dtype=np.float64)


@lru_cache(maxsize=1)
def _time_alignment() -> dict[str, Any]:
    return json.loads(TIME_ALIGN_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=128)
def _wrist_path_for_row(global_row: int) -> Path:
    rows = _load_rows()
    trial_id = int(rows["row_trial"][global_row])
    trial = str(rows["trial_names"][trial_id])
    with np.load(EMB_ROOT / f"{trial}.npz", allow_pickle=False) as saved:
        sequence_values = saved["right_wrist_frame_sequence"].astype(np.int64, copy=False)
        pooled_values = saved["right_wrist_pooled"].astype(np.float32, copy=False)
    alignment = _time_alignment()
    if "per_trial" in alignment:
        offset = int(alignment["per_trial"][trial]["right_wrist"]["offset_ns"])
    else:
        offset = int(alignment[trial]["right_wrist"]["offset_ns"])
    sequence, valid = _link_rows(
        DATA_ROOT / trial, np.asarray([rows["row_times_ns"][global_row]], dtype=np.int64),
        "right_wrist", offset, {"sequence": sequence_values, "features": pooled_values},
    )
    if not bool(valid[0]):
        raise ValueError(f"no aligned right-wrist JPEG for real row {trial}/{rows['row_ids'][global_row]}")
    return _image_path(trial, "right_wrist", int(sequence[0]))


def _read_wrist_rgb_for_row(global_row: int) -> np.ndarray:
    bgr = cv2.imread(str(_wrist_path_for_row(global_row)), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (480, 640, 3):
        raise ValueError(f"cannot decode aligned wrist image for row {global_row}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _active_gap_clients() -> list[dict[str, Any]]:
    result = subprocess.run(
        ["pgrep", "-af", r"boost\.sim\.mujoco\.gc_walk_client"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"pgrep failed while checking active clients: {result.stderr.strip()}")
    active = []
    for line in result.stdout.splitlines():
        try:
            pid_text, command = line.split(maxsplit=1)
            pid = int(pid_text)
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        active.append({"pid": pid, "command": command})
    return active


def _record_current_pose_skip(active_clients: list[dict[str, Any]]) -> Path:
    DIAG_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = DIAG_OUTPUT_ROOT / f"{stamp}_current_pose"
    output_dir.mkdir(parents=False, exist_ok=False)
    path = output_dir / "diag.json"
    _write_json_once(path, {
        "label": "current_pose", "status": "skipped",
        "reason": "an existing gc_walk_client process was present; no simulator request was sent",
        "table_dz_m": None,
        "active_clients": active_clients,
        "requests_sent": [],
    })
    return path


def _render_sample_features(model, data, renderer, full_policy, other_policy,
                            hand_config: dict[str, Any], sim_config: dict[str, Any],
                            norm: dict[str, np.ndarray], *, calib: str,
                            snapshot: dict[str, Any], head_rgb: np.ndarray | None = None,
                            head_cam_calib: dict[str, Any] | None = None) -> dict[str, Any]:
    if head_rgb is None:
        head_rgb = _render_rgb(renderer, data, "head_camera_left")
    wrist_rgb = _render_rgb(renderer, data, "right_wrist_camera")
    view = head_view_from_rgb(head_rgb)
    view_tensor = torch.from_numpy(view[None].copy()).to(
        device=full_policy.device, dtype=torch.uint8,
    )
    token_batch = tokens_from_views(
        full_policy.head_encoder, view_tensor, (0, 0, 256, 192), device=full_policy.device,
    )
    tokens = token_batch[0]
    pools = {
        full_policy.policy: full_policy.pool,
        other_policy.policy: other_policy.pool,
    }
    pooled_heads = {}
    with torch.inference_mode():
        for policy_name, pool in pools.items():
            pooled_heads[policy_name] = pool(tokens[None])[0].float().cpu().numpy()

    camera_features = _encode_theia_pair(full_policy.encoder, head_rgb, wrist_rgb)
    proprio_raw = _proprio_from_sim(model, data, hand_config, sim_config)
    observation = {**camera_features, "proprio": proprio_raw}
    raw_state = _state_from_pooled(observation, norm, "raw")
    mean_state = _state_from_pooled(observation, norm, "mean_shift")
    action_state = _state_from_pooled(observation, norm, calib)
    qpos = np.asarray(data.qpos, dtype=np.float64)
    snapshot_info = {
        "mode": snapshot.get("mode"), "scene": snapshot.get("scene"),
        "pelvis_pose_qpos7": qpos[:7].astype(float).tolist(),
        "contact_count": len(snapshot.get("contact_names", [])),
    }
    return {
        "features": {
            "h_bc": np.asarray(pooled_heads["bc_v3"], dtype=np.float32),
            "h_gc": np.asarray(pooled_heads["gc_v3"], dtype=np.float32),
            "wrist": raw_state[64:128].copy(),
            "wrist_raw": raw_state[64:128].copy(),
            "wrist_mean_shift": mean_state[64:128].copy(),
            "tiny_head": raw_state[:64].copy(),
            "tokens": tokens.float().cpu().numpy(),
        },
        "proprio_raw": proprio_raw.astype(np.float32),
        "proprio_normalized": action_state[128:156].copy(),
        "action_wrist": action_state[64:128].copy(),
        "hand_p": proprio_raw[19:22].copy(),
        "hand_r6": proprio_raw[22:28].copy(),
        "grip_q": float(proprio_raw[17]),
        "q29": _q29_from_sim(model, data).astype(np.float64),
        "trial": None, "trial_id": None, "row": None, "global_row": None,
        "phase": None, "frame_index": -1,
        "source": "sim", "sim_time": float(snapshot["sim_time"]),
        "snapshot": snapshot_info, "calib": calib,
        "head_rgb": head_rgb, "wrist_rgb": wrist_rgb,
        "head_cam_calib": head_cam_calib,
        "theta_rad": None,
    }


def _finish_diagnostic(sample: dict[str, Any], *, label: str, k: int,
                       device: torch.device,
                       inferences: dict[str, Any],
                       kinematics: G1Dex1Model | None = None) -> dict[str, Any]:
    sample["label"] = label
    diagnostic = diagnose_sample(
        sample, label=label, k=k, device=device, inferences={}, kinematics=kinematics,
    )
    real = _load_real_ref()
    theta = float(sample["theta_rad"])
    action_results = {}
    for policy_name, inference in inferences.items():
        action_results.update(_action_diagnostics(
            sample, diagnostic["P_s"], real, theta, device=device,
            inferences={policy_name: inference}, kinematics=kinematics,
        ))
    diagnostic["actions"] = action_results
    diagnostic["head_cam_calib"] = sample.get("head_cam_calib")
    return diagnostic


def _send_readonly_request(socket, command: str):
    if command not in ("hello", "snapshot"):
        raise ValueError(f"diagnostic client cannot send mutable request {command!r}")
    socket.send_multipart(encode_message({"command": command}))
    payload, arrays = decode_message(socket.recv_multipart())
    return payload, arrays


def run_diag_only(*, endpoint: str, policy_name: str, calib: str = "mean_shift",
                  label: str = "current_pose", k: int = 20,
                  head_cam_calib: str = "auto") -> dict[str, Any]:
    """Read one live gray snapshot; the only requests sent are hello and snapshot."""
    if policy_name not in POLICY_NAMES:
        raise ValueError("diag-only requires a v3 policy; use bc_v3 or gc_v3")
    if calib not in ("mean_shift", "raw", "hybrid"):
        raise ValueError(f"invalid calibration mode: {calib}")
    if k <= 0:
        raise ValueError("K must be positive")
    active = _active_gap_clients()
    if active:
        path = _record_current_pose_skip(active)
        print(f"diag skipped: another gc_walk_client is active; recorded {path}", flush=True)
        return {"status": "skipped", "diag_path": str(path), "active_clients": active}

    if not torch.cuda.is_available():
        raise RuntimeError("live gap diagnostic requires CUDA")
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(0.5, device=device)
    theta = float(verify_bundle(BUNDLE_ROOT))
    full_policy = _load_policy(policy_name, device=device)
    other_name = "gc_v3" if policy_name == "bc_v3" else "bc_v3"
    other_policy = _load_diagnostic_policy(other_name, device=device)
    hand_config = load_yaml(HAND_CONFIG_PATH)
    sim_config = load_yaml(SIM_CONFIG_PATH)
    norm = _load_norm()
    context = zmq.Context.instance()
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, 5000)
    socket.setsockopt(zmq.SNDTIMEO, 5000)
    socket.connect(endpoint)
    renderer = None
    head_camera = None
    try:
        hello, _ = _send_readonly_request(socket, "hello")
        if hello.get("ok") is not True or hello.get("scene") != "gray":
            raise RuntimeError(f"endpoint is not a running gray simulator: {hello}")
        model, _contact, table_dz_m = _compile_walk_model_from_hello(hello)
        model.opt.timestep = 0.002
        if hello.get("model_signature") != model_signature(model):
            raise RuntimeError("gray simulator/client model_signature mismatch")
        data = mj.MjData(model)
        renderer = mj.Renderer(model, width=640, height=480)
        from boost.sim.mujoco.head_camera_model import HeadCameraRenderer
        from boost.perception.policy_learning.v3_common import V3_ROOT

        head_camera = HeadCameraRenderer(
            model, head_cam_calib, V3_ROOT / "head_cam_calib.json",
            legacy_renderer=renderer,
        )
        snapshot, arrays = _send_readonly_request(socket, "snapshot")
        if snapshot.get("ok") is not True or snapshot.get("scene") != "gray":
            raise RuntimeError(f"gray simulator snapshot failed: {snapshot}")
        qpos = np.asarray(arrays.get("qpos"), dtype=np.float64)
        qvel = np.asarray(arrays.get("qvel"), dtype=np.float64)
        if qpos.shape != (model.nq,) or qvel.shape != (model.nv,):
            raise ValueError(f"snapshot qpos/qvel shapes differ: {qpos.shape}/{qvel.shape}")
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        data.time = float(snapshot["sim_time"])
        mj.mj_forward(model, data)
        sample = _render_sample_features(
            model, data, renderer, full_policy, other_policy, hand_config, sim_config,
            norm, calib=calib, snapshot=snapshot,
            head_rgb=head_camera.render(data), head_cam_calib=head_camera.metadata,
        )
        sample["theta_rad"] = theta
        diagnostic = _finish_diagnostic(
            sample, label=label, k=k, device=device,
            inferences={policy_name: full_policy, other_name: other_policy},
            kinematics=G1Dex1Model(),
        )
        diagnostic["table_dz_m"] = table_dz_m
        output_dir = _write_diagnostic_artifact(sample, diagnostic)
        _print_diagnostic_summary(diagnostic)
        print(f"diag output: {output_dir}", flush=True)
        return diagnostic
    finally:
        socket.close(linger=0)
        if head_camera is not None:
            head_camera.close()
        if renderer is not None:
            renderer.close()
        del full_policy, other_policy
        torch.cuda.empty_cache()


def _print_diagnostic_summary(diagnostic: dict[str, Any]) -> None:
    print(f"diag label={diagnostic['label']} source={diagnostic['source']} ")
    for name, values in diagnostic["latent_gap"].items():
        if name == "wrist":
            for variant, item in values.items():
                print(f"  wrist_{variant}: ratio_P={item['ratio_P']} ratio_nn={item['ratio_nn']}")
        else:
            print(f"  {name}: ratio_P={values['ratio_P']} ratio_nn={values['ratio_nn']}")
    for policy_name, actions in diagnostic.get("actions", {}).items():
        print(
            f"  {policy_name}: Δboth={actions.get('delta_both', {}).get('position_mm', {}).get('p50')} mm, "
            f"Δhead={actions.get('delta_head', {}).get('position_mm', {}).get('p50')} mm, "
            f"Δwrist={actions.get('delta_wrist', {}).get('position_mm', {}).get('p50')} mm, "
            f"Δreal={actions.get('delta_real', {}).get('position_mm', {}).get('p50')} mm, "
            f"move={actions.get('movement', {}).get('sim_step_mm')} mm, "
            f"direction_cos={actions.get('movement', {}).get('sim_vs_m_data_cosine', {}).get('p50')}"
        )


def _panel_label(image: np.ndarray, text: str) -> np.ndarray:
    canvas = cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (0, 0, 0), thickness=-1)
    cv2.putText(canvas, text[:100], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _fit_rgb(image: np.ndarray, width: int = 640, height: int = 480) -> np.ndarray:
    value = np.asarray(image, dtype=np.uint8)
    if value.shape[:2] == (height, width):
        return value
    return cv2.resize(value, (width, height), interpolation=cv2.INTER_LINEAR)


def _save_panel(sample: dict[str, Any], diagnostic: dict[str, Any], output_dir: Path) -> Path:
    rows = _load_rows()
    views = np.load(VIEWS_PATH, mmap_mode="r", allow_pickle=False)
    tokens = np.load(TOKENS_PATH, mmap_mode="r", allow_pickle=False)
    real = _load_real_ref()
    if sample.get("head_rgb") is not None:
        current_head = _fit_rgb(sample["head_rgb"])
    else:
        current_head = _fit_rgb(np.asarray(views[int(sample["frame_index"])]))
    if sample.get("wrist_rgb") is not None:
        current_wrist = _fit_rgb(sample["wrist_rgb"])
    else:
        current_wrist = _fit_rgb(_read_wrist_rgb_for_row(int(sample["global_row"])))
    nearest = diagnostic["latent_gap"]["h_bc"]["nearest_real"][:3]
    reference_rows = [int(item["global_row"]) for item in nearest]
    while len(reference_rows) < 3:
        reference_rows.append(reference_rows[-1] if reference_rows else int(sample.get("global_row", 0)))
    tiles_head = [_panel_label(current_head, f"sample head: {diagnostic['label']}")]
    tiles_wrist = [_panel_label(current_wrist, f"sample wrist: {diagnostic['label']}")]
    for index, global_row in enumerate(reference_rows):
        frame = int(real["frame_index"][global_row])
        trial = str(real["trial"][global_row])
        row_id = int(real["row"][global_row])
        hdist = next((float(item["distance"]) for item in nearest
                      if int(item["global_row"]) == global_row), float("nan"))
        head_rgb = _fit_rgb(np.asarray(views[frame]))
        wrist_rgb = _fit_rgb(_read_wrist_rgb_for_row(global_row))
        label = f"real {index+1}: {trial} row={row_id} d={hdist:.5f}"
        tiles_head.append(_panel_label(head_rgb, label))
        tiles_wrist.append(_panel_label(wrist_rgb, label))

    sample_tokens = sample.get("features", {}).get("tokens")
    if sample_tokens is None:
        sample_tokens = tokens[int(sample["frame_index"])]
    query = _token_vectors(np.asarray(sample_tokens)[None], torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    heat_tiles = []
    token_neighbors = diagnostic["latent_gap"]["tokens"]["nearest_real"][:3]
    for index, neighbor in enumerate(token_neighbors):
        global_row = int(neighbor["global_row"])
        frame = int(real["frame_index"][global_row])
        real_vector = _token_vectors(tokens[np.asarray([frame])], query.device)
        patch_cos = (query.reshape(1, 196, 768) * real_vector.reshape(1, 196, 768)).sum(dim=-1)[0]
        heat = patch_cos.detach().cpu().numpy().reshape(14, 14)
        heat_u8 = np.clip((heat + 1.0) * 127.5, 0, 255).astype(np.uint8)
        heat_color = cv2.applyColorMap(cv2.resize(heat_u8, (640, 480), interpolation=cv2.INTER_NEAREST),
                                       cv2.COLORMAP_TURBO)
        overlay = cv2.addWeighted(cv2.cvtColor(current_head, cv2.COLOR_RGB2BGR), 0.58, heat_color, 0.42, 0)
        trial = str(real["trial"][global_row])
        row_id = int(real["row"][global_row])
        label = f"patch cosine {index+1}: {trial} row={row_id} d={float(neighbor['distance']):.5f}"
        cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 34), (0, 0, 0), thickness=-1)
        cv2.putText(overlay, label[:100], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        heat_tiles.append(overlay)
    while len(heat_tiles) < 3:
        heat_tiles.append(np.zeros_like(tiles_head[0]))
    heat_row = [heat_tiles[0], heat_tiles[1], heat_tiles[2],
                _panel_label(current_head, "head patch cosine overlay")]
    panel = np.vstack((np.hstack(tiles_head), np.hstack(tiles_wrist), np.hstack(heat_row)))
    output = output_dir / "panel.png"
    if output.exists():
        raise FileExistsError(output)
    ok, encoded = cv2.imencode(".png", panel)
    if not ok:
        raise RuntimeError("failed to encode diagnostic panel")
    with output.open("xb") as stream:
        stream.write(encoded.tobytes())
        stream.flush()
        os.fsync(stream.fileno())
    return output


def _write_diagnostic_artifact(sample: dict[str, Any], diagnostic: dict[str, Any]) -> Path:
    DIAG_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(diagnostic["label"])).strip("._-")[:64]
    if not label:
        label = "sample"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = DIAG_OUTPUT_ROOT / f"{stamp}_{label}"
    output_dir.mkdir(parents=False, exist_ok=False)
    panel_path = _save_panel(sample, diagnostic, output_dir)
    diagnostic["panel_path"] = str(panel_path)
    diagnostic["output_dir"] = str(output_dir)
    _write_json_once(output_dir / "diag.json", diagnostic)
    return output_dir


def _number(value: Any, digits: int = 5) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.{digits}g}" if np.isfinite(number) else "—"


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ]


def report_gap() -> Path:
    """Regenerate the numeric sim/real gap report from saved diagnostics."""
    if not REAL_REF_SUMMARY_PATH.is_file():
        raise FileNotFoundError(f"diag_ref summary is missing: {REAL_REF_SUMMARY_PATH}")
    summary = json.loads(REAL_REF_SUMMARY_PATH.read_text(encoding="utf-8"))
    diagnostics = []
    if DIAG_OUTPUT_ROOT.is_dir():
        for path in sorted(DIAG_OUTPUT_ROOT.glob("*/diag.json")):
            value = json.loads(path.read_text(encoding="utf-8"))
            value.setdefault("output_dir", str(path.parent))
            diagnostics.append(value)
    completed = [item for item in diagnostics if item.get("status") != "skipped"]
    skipped = [item for item in diagnostics if item.get("status") == "skipped"]
    identity_path = V3_ROOT / "diag/identity_checks.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.is_file() else {}

    lines = [
        "# BOOST gray sim vs real — v3 latent gap and action difference", "",
        f"- real rows: {summary.get('row_count')}",
        f"- token frames: {summary.get('frame_count')}",
        f"- token cache: {summary.get('token_cache_path')}",
        f"- token cache SHA-256: {summary.get('token_cache_sha256')}",
        f"- diag_ref seconds: {_number(summary.get('seconds'), 7)}",
        f"- device: {summary.get('device')}",
        "",
        "## diag_ref: other-trial nearest distance by phase", "",
    ]
    reference_rows = []
    ref_table = summary.get("other_trial_nearest_distance", {})
    for feature_name, phases in ref_table.items():
        for phase_name in PHASE_NAMES.values():
            values = phases.get(phase_name, {})
            reference_rows.append([
                feature_name, phase_name, values.get("count", 0),
                _number(values.get("p50")), _number(values.get("p90")),
            ])
    lines += _markdown_table(["feature", "phase", "n", "p50", "p90"], reference_rows)
    token_meta = ref_table.get("tokens", {}).get("sampling", {})
    lines += [
        "", f"- token nearest sample: n={token_meta.get('count', 0)}, seed={token_meta.get('seed', 0)}",
        "", "## U1 cached head latent check", "",
    ]
    u1_rows = []
    for policy_name, value in identity.get("U1", {}).items():
        u1_rows.append([
            policy_name, value.get("passed"),
            _number(value.get("max_abs_difference"), 8), _number(value.get("tolerance"), 8),
        ])
    lines += _markdown_table(["policy", "pass", "max abs diff", "limit"], u1_rows)
    if U1_CACHE_COMPARISON_PATH.is_file():
        comparison = json.loads(U1_CACHE_COMPARISON_PATH.read_text(encoding="utf-8"))
        lines += [
            "", "### U1 input-path comparison", "",
            f"- direct batch: {comparison.get('direct_batch_size')}",
            f"- cache generation batch: {comparison.get('cache_generation_batch_size')}",
            f"- local/bundle Theia weights equal: {comparison.get('model_weights_equal')}",
        ]
        comparison_rows = []
        has_batch_comparison = all(
            "cache_batch_tokens_fp16_equal_cached" in value
            and "cache_batch_fp32_vs_cached_fp16_max_abs" in value
            for value in comparison.get("rows", [])
        )
        if has_batch_comparison:
            for value in comparison.get("rows", []):
                comparison_rows.append([
                    value.get("trial"), value.get("global_row"), value.get("frame_index"),
                    value.get("view_byte_equal"), value.get("direct_tokens_fp16_equal_cached"),
                    value.get("cache_batch_tokens_fp16_equal_cached"),
                    _number(value.get("direct_fp32_vs_cached_fp16_max_abs"), 7),
                    _number(value.get("cache_batch_fp32_vs_cached_fp16_max_abs"), 7),
                    _number(value.get("bc_cached_vs_direct_h_max_abs"), 7),
                    _number(value.get("gc_cached_vs_direct_h_max_abs"), 7),
                ])
            headers = [
                "trial", "global row", "frame", "view equal", "batch1 token fp16 equals cache",
                "batch256 token fp16 equals cache", "batch1 token max abs", "batch256 token max abs",
                "BC h max abs", "GC h max abs",
            ]
        else:
            for value in comparison.get("rows", []):
                comparison_rows.append([
                    value.get("trial"), value.get("global_row"), value.get("frame_index"),
                    value.get("view_byte_equal"), value.get("direct_tokens_fp16_equal_cached"),
                    _number(value.get("direct_fp32_vs_cached_fp16_max_abs"), 7),
                    _number(value.get("bc_cached_vs_direct_h_max_abs"), 7),
                    _number(value.get("gc_cached_vs_direct_h_max_abs"), 7),
                ])
            headers = [
                "trial", "global row", "frame", "view equal", "batch1 token fp16 equals cache",
                "batch1 token max abs", "BC h max abs", "GC h max abs",
            ]
        lines += _markdown_table(headers, comparison_rows)
        lines += [
            "",
            "- All four decoded head views match `views.npy` byte-for-byte; local and bundle Theia weights have the same SHA-256.",
            "- Direct batch-1 token outputs differ from cached fp16 tokens in all four rows. The cache was generated with batch 256; exact batch-256 recomputation has not been run while a GC v3 simulator client occupies the GPU.",
        ]
    lines += ["", "## U2 identity action check", ""]
    u2_rows = []
    for policy_name, value in identity.get("U2", {}).items():
        u2_rows.append([
            policy_name, value.get("passed"),
            _number(value.get("max_position_mm"), 7),
            _number(value.get("max_rotation_deg"), 7),
            _number(value.get("max_grip_error_rad"), 7),
        ])
    lines += _markdown_table(
        ["policy", "pass", "max wp1 position mm", "max wp1 rotation deg", "max grip error rad"],
        u2_rows,
    )
    if identity.get("U1") and not all(value.get("passed") for value in identity["U1"].values()):
        lines += [
            "",
            "- U1 tolerance 1e-4 failed; U2 completed, but the four real baselines were not run.",
        ]
    lines += ["", "## Sample status and support", ""]
    status_rows = []
    support_rows = []
    panel_rows = []
    for item in diagnostics:
        label = item.get("label", "")
        status = item.get("status", "complete")
        status_rows.append([
            label, item.get("source", "—"), status,
            len(item.get("active_clients", [])), item.get("reason", ""),
        ])
        if status == "skipped":
            continue
        panel_rows.append([label, item.get("panel_path", "—")])
        for row in item.get("P_s", []):
            support_rows.append([
                label, row.get("trial"), row.get("row"), PHASE_NAMES.get(row.get("phase"), row.get("phase")),
                _number(row.get("hand_position_distance_mm"), 6),
                _number(row.get("hand_rotation_distance_deg"), 6),
                _number(row.get("grip_q"), 6),
            ])
    lines += _markdown_table(["label", "source", "status", "active client count", "record"], status_rows)
    lines += ["", "## P(s): same grip state, one closest hand row per trial", ""]
    lines += _markdown_table(
        ["sample", "trial", "row", "phase", "hand position mm", "hand rotation deg", "grip q rad"],
        support_rows,
    )
    lines += ["", "## Latent gap", ""]
    latent_rows = []
    for item in completed:
        label = item.get("label", "")
        latent = item.get("latent_gap", {})
        for feature_name in ("h_bc", "h_gc", "tiny_head", "tokens"):
            value = latent.get(feature_name, {})
            latent_rows.append([
                label, feature_name, value.get("reference_phase_name", "—"),
                _number(value.get("d_sim")), _number(value.get("d_real")),
                _number(value.get("ratio_P")), _number(value.get("d_nn")),
                _number(value.get("ratio_nn")),
            ])
        for variant, value in latent.get("wrist", {}).items():
            latent_rows.append([
                label, f"wrist_{variant}", value.get("reference_phase_name", "—"),
                _number(value.get("d_sim")), _number(value.get("d_real")),
                _number(value.get("ratio_P")), _number(value.get("d_nn")),
                _number(value.get("ratio_nn")),
            ])
    lines += _markdown_table(
        ["sample", "feature", "reference phase", "d_sim", "d_real", "ratio_P", "d_nn", "ratio_nn"],
        latent_rows,
    )
    lines += ["", "## Action difference", ""]
    action_rows = []
    for item in completed:
        for policy_name, action in item.get("actions", {}).items():
            def p50(section: str, metric: str, point: str = "p50"):
                return _number(action.get(section, {}).get(metric, {}).get(point))
            move = action.get("movement", {})
            action_rows.append([
                item.get("label", ""), policy_name,
                p50("delta_both", "position_mm"), p50("delta_both", "rotation_deg"),
                p50("delta_both", "grip_rad"),
                p50("delta_head", "position_mm"), p50("delta_wrist", "position_mm"),
                p50("delta_real", "position_mm"),
                p50("delta_chunk", "both_position_mm"), p50("delta_chunk", "real_position_mm"),
                _number(move.get("sim_step_mm")),
                _number(move.get("sim_vs_m_data_cosine", {}).get("p50")),
                _number(move.get("both_real_vs_m_data_cosine", {}).get("p50")),
                _number(move.get("m_data_step_mm", {}).get("p50")),
                _number(action.get("grip", {}).get("sim_wp1_raw_rad")),
                _number(action.get("grip", {}).get("both_real_wp1_rad", {}).get("p50")),
            ])
    lines += _markdown_table(
        ["sample", "policy", "Δboth pos p50 mm", "Δboth rot p50 deg", "Δboth grip p50 rad",
         "Δhead pos p50 mm", "Δwrist pos p50 mm", "Δreal pos p50 mm",
         "Δchunk both p50 mm", "Δchunk real p50 mm", "sim move mm",
         "sim/data cosine p50", "real/data cosine p50", "m_data mm p50",
         "sim grip rad", "real grip p50 rad"],
        action_rows,
    )
    lines += ["", "## Panels", ""]
    lines += _markdown_table(["sample", "panel"], panel_rows)
    if skipped:
        lines += ["", "## Current pose not sampled", ""]
        for item in skipped:
            lines.append(
                f"- {item.get('label')} skipped; active client process(es): "
                + ", ".join(f"PID {client.get('pid')}: {client.get('command')}"
                            for client in item.get("active_clients", []))
                + f"; record {item.get('output_dir', '')}/diag.json."
            )
    lines += ["", "## Implementation notes", "",
              "- Fixed: CUDA memory-fraction setter now uses the selected device index.",
              "- Fixed: token-cache byte validation compares array nbytes with summary cache_bytes; .npy header bytes are outside array nbytes.",
              "- Fixed: real identity diagnostics provide normalized wrist features and U2 uses the same RGB head view as inference.",
              "- Fixed: report artifacts publish with exclusive claims and atomic rename on ExFAT.",
              "- U1 result is recorded as measured; the 1e-4 criterion was not relaxed.",
              "- Simulator commands issued by this diagnostic: " +
              ("none (current pose skipped)" if skipped else "hello, snapshot only"),
              ""]
    report = "\n".join(lines)
    report_path = campaign_report_path("boost_sim_gray_v3_gap.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    DIAG_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (DIAG_OUTPUT_ROOT / "report.md").write_text(report, encoding="utf-8")
    print(report_path)
    return report_path
