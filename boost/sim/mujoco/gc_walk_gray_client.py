"""Gray-parcel BC/GC-absolute inference client for the walkable MuJoCo scene."""

from __future__ import annotations

import csv
import cv2
import json
import math
import os
import re
import select
import shlex
import time
from datetime import datetime
from pathlib import Path
from typing import Any

for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
import torch
import zmq
from scipy.spatial.transform import Rotation

from boost.perception.dataset_config import ANALYSIS_ROOT, DATA_ROOT
from boost.perception.image_graph_theia_t.embedding import (
    _prepare_image, _read_image_index, _safe_image_path,
)
from boost.perception.image_graph_theia_t.common import OUTPUT_ROOT as IMAGE_ROOT
from boost.perception.image_graph_theia_t.embedding import load_theia_model
from boost.perception.image_graph_theia_t.graph_right import _link_rows
from boost.perception.policy_learning.common import GRAPH_ROOT, OUTPUT_ROOT as V1_ROOT
from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField, flow_sample
from boost.perception.policy_learning.ik import G1Dex1Model, RIGHT_ARM_JOINT_NAMES
from boost.perception.policy_learning.v2_absolute import transform_from_absolute
from boost.perception.policy_learning.v2_dataset import NORM_PATH, ROWS_PATH
from boost.perception.policy_learning.gc_v2_inference import PolicyInference, project_camera
from boost.perception.policy_learning.v2_runtime import transform_pooled
from boost.perception.policy_learning.decision_readout import DecisionReadout
from boost.perception.policy_learning.v3_common import BUNDLE_ROOT as V3_BUNDLE_ROOT, V3_ROOT as V3_POLICY_ROOT
from boost.perception.policy_learning.v3_head import head_view, head_view_from_rgb
from boost.perception.policy_learning.gray_real_bundle_v3 import verify_bundle
from boost.perception.policy_learning.phase_rules import PHASE_NAMES
from boost.perception.policy_learning.v2_absolute import absolute_pose_errors, transform_from_absolute
from boost.perception.policy_learning.v2_runtime import (
    _load_norm, _state_from_pooled, gc_abs_act,
)
from boost.sim.mujoco.gc_walk_protocol import decode_message, encode_message
from boost.sim.mujoco.gray_alignment import _finger_pad_center_world
from boost.sim.mujoco.grasp_assist import GrayEpisodeTelemetry
from boost.sim.mujoco.hand_backends import Dex1Stroke
from boost.sim.mujoco.head_camera_model import HeadCameraRenderer
from boost.sim.mujoco.sim_eval_v2_common import (
    BODY_Q_COLUMNS, HAND_CONFIG_PATH, SIM_CONFIG_PATH, _compile_walk_model_from_hello,
    load_yaml, model_signature,
)
from boost.sim.mujoco.sim_eval_v3_gc_soft import (
    CAMERA_NAMES, _encode_theia_pair, _proprio_from_sim, _q29_from_sim, _render_rgb,
)
from boost.sim.mujoco.sim_eval_v3_runtime import (
    GpuHealthMonitor, preflight_gpu_and_kernel, write_json_atomic,
)
from boost.sim.mujoco.sim_eval_v2_s1 import _box_classification as _box_classification_v2


DEFAULT_ENDPOINT = "tcp://127.0.0.1:5591"
OUTPUT_ROOT = ANALYSIS_ROOT / "gc_walk_gray"
V1_ROWS_PATH = V1_ROOT / "data/rows.npz"
V1_NORM_PATH = V1_ROOT / "norm.npz"
TIME_ALIGN_PATH = GRAPH_ROOT / "graph/time_align.json"
GRASP_RULE_PATH = ANALYSIS_ROOT / "grasp_rule/summary.json"
GRAY_V3_REPORT_PATH = Path(__file__).resolve().parents[3] / "docs/reports/boost_sim_gray_v3_walk.md"
PHASE_DIAG_OUTPUT_ROOT = ANALYSIS_ROOT / "sim_real_phase_v3"
REGION_DIAG_OUTPUT_ROOT = ANALYSIS_ROOT / "sim_real_region_v3"
HEAD_CAM_CALIB_PATH = V3_POLICY_ROOT / "head_cam_calib.json"
DECISION_CYCLES = 5
PHYSICS_STEPS_PER_CYCLE = 20
LIFT_THRESHOLD_M = 0.03
SUCCESS_OPEN_SECONDS = 1.0
PHASE_NAMES = {0: "잡기 전", 1: "잡는 중", 2: "놓은 뒤"}


def _phase_row_keys(rows: dict[str, np.ndarray]) -> list[tuple[str, int]]:
    names = np.asarray(rows["trial_names"]).astype(str)
    trial_ids = np.asarray(rows["row_trial"], dtype=np.int64)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    if (trial_ids.shape != row_ids.shape or np.any(trial_ids < 0)
            or np.any(trial_ids >= len(names))):
        raise ValueError("phase diagnostic row trial/id arrays are inconsistent")
    keys = [(str(names[tid]), int(row)) for tid, row in zip(trial_ids, row_ids, strict=True)]
    if len(keys) != len(set(keys)):
        raise ValueError("phase diagnostic rows contain duplicate (trial,row_id) keys")
    return keys


def _phase_load_real_data(gc_reference_path: Path | None = None) -> dict[str, Any]:
    """Load and key-align the saved v1, v2, v3, and align-prime row features."""
    from boost.perception.policy_learning.tcn_variant_report import _progress_rows
    from boost.perception.policy_learning.v2_common import V2_ROOT

    v1_path = V1_ROWS_PATH
    v2_path = V2_ROOT / "data/rows.npz"
    align_dir = V1_ROOT / "dual_nolw/align"
    real_ref_path = V3_POLICY_ROOT / "diag/real_ref.npz"
    split_path = V1_ROOT / "split.json"
    required = (v1_path, v2_path, align_dir / "normalization.npz",
                align_dir / "checkpoints/step_20000.pt", align_dir / "features_rows.npy",
                real_ref_path, V3_POLICY_ROOT / "check_v3/summary.json", split_path,
                V3_POLICY_ROOT / "head_cache/frames.npz",
                V3_POLICY_ROOT / "head_cache/views.npy")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"phase diagnostic inputs are missing: {missing}")

    with np.load(v1_path, allow_pickle=False) as saved:
        v1 = {key: saved[key].copy() for key in (
            "row_trial", "row_ids", "trial_names", "phase", "hand_p", "zhat_raw", "mprev",
        )}
    with np.load(v2_path, allow_pickle=False) as saved:
        v2 = {key: saved[key].copy() for key in (
            "row_trial", "row_ids", "trial_names", "phase", "hand_p", "zhat_raw", "mprev",
            "states", "state_raw",
        )}
    v1_keys, v2_keys = _phase_row_keys(v1), _phase_row_keys(v2)
    if not set(v1_keys).issubset(v2_keys):
        missing_v2 = sorted(set(v1_keys) - set(v2_keys))[:5]
        raise ValueError(
            f"v1 row keys are missing from v2: {missing_v2}"
        )
    v2_lookup = {key: index for index, key in enumerate(v2_keys)}
    v2_for_v1 = np.asarray([v2_lookup[key] for key in v1_keys], dtype=np.int64)
    if not np.array_equal(v1["phase"], v2["phase"][v2_for_v1]):
        raise ValueError("v1/v2 phase labels differ after (trial,row_id) alignment")

    u, _, _ = _progress_rows(v1)
    align_rows = np.load(align_dir / "features_rows.npy", mmap_mode="r", allow_pickle=False)
    if align_rows.shape != (len(v1_keys), 128) or not np.isfinite(align_rows).all():
        raise ValueError(f"align-prime row features are invalid: {align_rows.shape}")
    with np.load(real_ref_path, allow_pickle=False) as saved:
        real = {key: saved[key].copy() for key in (
            "trial", "row", "phase", "h_bc", "h_gc", "wrist", "hand_p", "hand_r6",
            "proprio_normalized", "grip_q", "frame_index",
        )}
    with np.load(V3_POLICY_ROOT / "head_cache/frames.npz", allow_pickle=False) as saved:
        frames = {key: saved[key].copy() for key in saved.files}
    views = np.load(V3_POLICY_ROOT / "head_cache/views.npy", mmap_mode="r", allow_pickle=False)
    real_keys = [(str(trial), int(row)) for trial, row in zip(real["trial"], real["row"], strict=True)]
    if len(real_keys) != len(set(real_keys)) or set(real_keys) != set(v1_keys):
        raise ValueError("v3 real_ref row keys do not match v1/v2 rows")
    gc_reference_used = str(real_ref_path)
    if gc_reference_path is not None and Path(gc_reference_path).is_file():
        with np.load(gc_reference_path, allow_pickle=False) as saved:
            if not {"trial", "row", "h_gc"}.issubset(saved.files):
                raise ValueError(f"GC reference file lacks required keys: {gc_reference_path}")
            reference_trial = saved["trial"].astype(str)
            reference_row = saved["row"].astype(np.int64)
            reference_h = saved["h_gc"].astype(np.float32)
        if (not np.array_equal(reference_trial, real["trial"].astype(str))
                or not np.array_equal(reference_row, real["row"].astype(np.int64))):
            raise ValueError(f"GC reference (trial,row) order differs from diag/real_ref.npz: {gc_reference_path}")
        if reference_h.shape != (len(real_keys), 128) or not np.isfinite(reference_h).all():
            raise ValueError(f"GC reference h_gc has invalid shape/values: {reference_h.shape}")
        real["h_gc"] = reference_h
        gc_reference_used = str(Path(gc_reference_path).resolve())
    real_lookup = {key: index for index, key in enumerate(real_keys)}
    real_for_v1 = np.asarray([real_lookup[key] for key in v1_keys], dtype=np.int64)
    if not np.array_equal(v1["phase"], real["phase"][real_for_v1]):
        raise ValueError("v3 real_ref phase labels differ after (trial,row_id) alignment")
    frame_index = np.asarray(real["frame_index"], dtype=np.int64)
    if (views.ndim != 4 or views.shape[1:] != (192, 256, 3) or views.dtype != np.uint8
            or not all(key in frames for key in ("trial", "sequence"))
            or frame_index.shape != (len(real_keys),)
            or np.any(frame_index < 0) or np.any(frame_index >= len(frames["sequence"]))):
        raise ValueError("v3 head views/frames do not align with real_ref rows")
    if not np.array_equal(np.asarray(frames["trial"]).astype(str)[frame_index], real["trial"].astype(str)):
        raise ValueError("v3 head frame trial differs from its real_ref row")

    trial_names_by_row = np.asarray(v1["trial_names"]).astype(str)[v1["row_trial"]]
    features = {
        "align_prime": np.asarray(align_rows, dtype=np.float32),
        "h_gc": real["h_gc"][real_for_v1].astype(np.float32),
        "h_bc": real["h_bc"][real_for_v1].astype(np.float32),
        "wrist": real["wrist"][real_for_v1].astype(np.float32),
    }
    if any(not np.isfinite(value).all() for value in features.values()):
        raise ValueError("phase diagnostic reference features contain non-finite values")

    with (split_path).open(encoding="utf-8") as stream:
        split = json.load(stream)
    held_out_trials = [str(name) for name in split.get("held_out_trials", [])[:4]]
    if len(held_out_trials) != 4 or len(set(held_out_trials)) != 4:
        raise ValueError("policy split must contain at least four distinct held-out trials")
    real_baseline_rows = []
    row_ids_v1 = np.asarray(v1["row_ids"], dtype=np.int64)
    phase_v1 = np.asarray(v1["phase"], dtype=np.uint8)
    for trial in held_out_trials:
        candidates = np.flatnonzero((trial_names_by_row == trial) & (u >= 0.1))
        if not len(candidates):
            raise ValueError(f"held-out trial has no row with u>=0.1: {trial}")
        index = int(candidates[np.argmin(row_ids_v1[candidates])])
        real_baseline_rows.append({
            "index": index, "trial": trial, "row": int(row_ids_v1[index]),
            "u": float(u[index]), "phase": int(phase_v1[index]),
        })

    z_rows = np.asarray(v2_for_v1, dtype=np.int64)
    mprev = np.asarray(v2["mprev"][z_rows], dtype=np.int32)
    zhat = np.asarray(v2["zhat_raw"][z_rows], dtype=np.float32)
    z2_mask = (u >= 0.1) & (u <= 0.6) & (mprev == 1)
    if not np.any(z2_mask):
        raise ValueError("there are no real u∈[0.1,0.6] rows with mprev=1 for Z2")
    z2_translation_rotation = np.median(zhat[z2_mask, :6], axis=0).astype(np.float32)

    return {
        "v1": v1, "v2": v2, "v2_for_v1": v2_for_v1, "real": real,
        "real_for_v1": real_for_v1, "u": np.asarray(u, dtype=np.float64),
        "trial_by_row": trial_names_by_row, "phase": phase_v1,
        "features": features, "held_out_trials": held_out_trials,
        "frames": frames, "views": views,
        "real_baseline_rows": real_baseline_rows,
        "z2_median": z2_translation_rotation, "z2_count": int(z2_mask.sum()),
        "paths": {"v1_rows": str(v1_path), "v2_rows": str(v2_path),
                  "real_ref": str(real_ref_path), "align_rows": str(align_dir / "features_rows.npy"),
                  "align_normalization": str(align_dir / "normalization.npz"),
                  "align_checkpoint": str(align_dir / "checkpoints/step_20000.pt"),
                  "gc_reference_h_gc": gc_reference_used,
                  "check_v3_summary": str(V3_POLICY_ROOT / "check_v3/summary.json")},
    }


def _phase_space_metrics(query: np.ndarray, features: np.ndarray, data: dict[str, Any],
                         *, exclude_trial: str | None = None) -> dict[str, Any]:
    values = np.asarray(features, dtype=np.float32)
    query = np.asarray(query, dtype=np.float32).reshape(-1)
    if values.ndim != 2 or values.shape[1] != len(query) or not np.isfinite(query).all():
        raise ValueError(f"phase query/reference feature shapes differ: {query.shape}/{values.shape}")
    distances = np.linalg.norm(values - query[None, :], axis=1)
    trial_by_row = np.asarray(data["trial_by_row"]).astype(str)
    u = np.asarray(data["u"], dtype=np.float64)
    phase = np.asarray(data["phase"], dtype=np.int32)
    row_ids = np.asarray(data["v1"]["row_ids"], dtype=np.int64)
    eligible = np.ones(len(values), dtype=bool)
    if exclude_trial is not None:
        eligible &= trial_by_row != str(exclude_trial)
    order = np.flatnonzero(eligible)
    order = order[np.argsort(distances[order], kind="stable")]
    nearest, seen_trials = [], set()
    for index in order:
        name = str(trial_by_row[index])
        if name in seen_trials:
            continue
        seen_trials.add(name)
        nearest.append({
            "trial": name, "row": int(row_ids[index]), "index": int(index),
            "u": float(u[index]), "phase": int(phase[index]),
            "distance": float(distances[index]),
        })
        if len(nearest) == 20:
            break
    if len(nearest) < 20:
        raise ValueError(f"only {len(nearest)} distinct-trial rows are available for phase neighbors")
    start_mask = (u >= 0.0) & (u <= 0.3) & eligible
    end_mask = (u >= 2.7) & eligible
    if not np.any(start_mask) or not np.any(end_mask):
        raise ValueError("S0 or S2 has no eligible rows for phase-distance comparison")
    d_start = float(np.min(distances[start_mask]))
    d_end = float(np.min(distances[end_mask]))
    neighbor_u = np.asarray([item["u"] for item in nearest], dtype=np.float64)
    neighbor_phase = np.asarray([item["phase"] for item in nearest], dtype=np.int32)
    return {
        "nearest_u": _finite_percentiles(neighbor_u, (10, 50, 90)),
        "phase_counts": {PHASE_NAMES[phase]: int(np.sum(neighbor_phase == phase))
                         for phase in (0, 1, 2)},
        "d_start": d_start, "d_end": d_end, "margin": d_end - d_start,
        "nearest_rows": nearest,
    }


def _phase_pose_action_metrics(action: np.ndarray, current_hand_position: np.ndarray,
                               pad_now: np.ndarray, parcel_position: np.ndarray,
                               o_f_tip: np.ndarray, theta: float) -> dict[str, Any]:
    from boost.perception.policy_learning.v2_absolute import transform_from_absolute

    wp1 = np.asarray(action, dtype=np.float32).reshape(10)
    target = transform_from_absolute(wp1)
    move = target[:3, 3] - np.asarray(current_hand_position, dtype=np.float64)
    direction = np.asarray(parcel_position, dtype=np.float64) - np.asarray(pad_now, dtype=np.float64)
    pad_target = target[:3, 3] + target[:3, :3] @ np.asarray(o_f_tip, dtype=np.float64)
    parcel_distance_now = float(np.linalg.norm(np.asarray(pad_now) - parcel_position))
    parcel_distance_target = float(np.linalg.norm(pad_target - parcel_position))
    denominator = float(np.linalg.norm(move) * np.linalg.norm(direction))
    cosine = float(np.dot(move, direction) / denominator) if denominator > 1e-12 else None
    return {
        "wp1_movement_mm": float(np.linalg.norm(move) * 1000.0),
        "approach_mm": (parcel_distance_now - parcel_distance_target) * 1000.0,
        "direction_cos": cosine,
        "grip_rad": float(wp1[9]), "grip_closed": bool(wp1[9] < theta),
    }


def _phase_align_feature(pooled_pair: np.ndarray, mode: str, align_model,
                         align_normalization: dict[str, np.ndarray],
                         calibration: dict[str, dict[str, np.ndarray]],
                         device: torch.device) -> np.ndarray:
    from boost.perception.policy_learning.v2_sim import _apply_calibration_values
    from boost.perception.policy_learning.v2_sim_eval import _align_features, _align_input

    pooled = np.asarray(pooled_pair, dtype=np.float32).reshape(1, 2, 768).copy()
    if mode not in ("raw", "mean_shift"):
        raise ValueError(f"unsupported align-prime feature mode: {mode}")
    if mode == "mean_shift":
        pooled[0, 0] = _apply_calibration_values(pooled[0, 0], "head", mode, calibration["head"])
        pooled[0, 1] = _apply_calibration_values(
            pooled[0, 1], "right_wrist", mode, calibration["right_wrist"],
        )
    encoded = _align_input(pooled, align_normalization)
    return _align_features(align_model, encoded, device)[0]


def _phase_real_image_pair(data: dict[str, Any], row_index: int) -> tuple[np.ndarray, np.ndarray]:
    from boost.perception.policy_learning import v3_gap_diag

    trial = str(data["trial_by_row"][row_index])
    real_index = int(data["real_for_v1"][row_index])
    frame_index = int(data["real"]["frame_index"][real_index])
    sequence = int(data["frames"]["sequence"][frame_index])
    head_path = v3_gap_diag._image_path(trial, "head", sequence)
    head_bgr = cv2.imread(str(head_path), cv2.IMREAD_COLOR)
    if head_bgr is None or head_bgr.shape != (480, 1280, 3):
        raise ValueError(f"real head image must be upright stereo 1280x480: {head_path}")
    head_rgb = cv2.cvtColor(head_bgr[:, 640:1280], cv2.COLOR_BGR2RGB)
    v2_index = int(data["v2_for_v1"][row_index])
    wrist_rgb = v3_gap_diag._read_wrist_rgb_for_row(v2_index)
    if wrist_rgb.shape != (480, 640, 3):
        raise ValueError(f"real right-wrist image must be RGB 640x480, got {wrist_rgb.shape}")
    return head_rgb, wrist_rgb


def _phase_panel(output_path: Path, data: dict[str, Any], sim_head: np.ndarray,
                 sim_wrist: np.ndarray, r0_index: int, nearest: list[dict[str, Any]]) -> None:
    from boost.perception.policy_learning import v3_gap_diag

    selected = [("sim snapshot", None), ("r0 real", r0_index)]
    selected.extend((f"{item['trial']} row={item['row']} u={item['u']:.4f} d={item['distance']:.5f}",
                     int(item["index"])) for item in nearest[:3])
    tile_h, tile_w, label_h = 480, 640, 28
    panel = np.full((len(selected) * (tile_h + label_h), tile_w * 2, 3), 245, dtype=np.uint8)
    for row, (label, index) in enumerate(selected):
        if index is None:
            head, wrist = sim_head, sim_wrist
        else:
            real_index = int(data["real_for_v1"][index])
            frame_index = int(data["real"]["frame_index"][real_index])
            head_view = np.asarray(data["views"][frame_index])
            head = cv2.resize(head_view, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
            wrist = v3_gap_diag._read_wrist_rgb_for_row(int(data["v2_for_v1"][index]))
        if head.shape != (tile_h, tile_w, 3) or wrist.shape != (tile_h, tile_w, 3):
            raise ValueError(f"phase panel image shape mismatch: {head.shape}, {wrist.shape}")
        y = row * (tile_h + label_h)
        panel[y:y + tile_h, :tile_w] = head
        panel[y:y + tile_h, tile_w:] = wrist
        cv2.putText(panel, label, (8, y + tile_h + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (15, 15, 15), 1, cv2.LINE_AA)
        cv2.putText(panel, "head", (8, y + 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, "right wrist", (tile_w + 8, y + 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
    if output_path.exists() or not cv2.imwrite(str(output_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not publish phase diagnostic panel: {output_path}")


def _phase_run_with_models(*, data: dict[str, Any], model, sim_data, renderer,
                           snapshot: dict[str, Any], arrays: dict[str, np.ndarray],
                           head_camera_renderer: HeadCameraRenderer,
                           full_policy, other_policy, hand_config: dict[str, Any],
                           sim_config: dict[str, Any], norm: dict[str, np.ndarray],
                           theta: float, table_dz_m: float, device: torch.device,
                           label: str) -> dict[str, Any]:
    from boost.perception.policy_learning.dual_nolw import AlignNoLeftHead
    from boost.perception.policy_learning.v2_common import V2_ROOT
    from boost.perception.policy_learning.v3_head import tokens_from_views
    from boost.perception.policy_learning.v3_common import V3_ROOT

    align_dir = V1_ROOT / "dual_nolw/align"
    align_normalization_path = align_dir / "normalization.npz"
    align_checkpoint_path = align_dir / "checkpoints/step_20000.pt"
    with np.load(align_normalization_path, allow_pickle=False) as saved:
        align_normalization = {key: saved[key].copy() for key in saved.files}
    align_model = AlignNoLeftHead().to(device)
    checkpoint = torch.load(align_checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"align-prime checkpoint has no model weights: {align_checkpoint_path}")
    align_model.load_state_dict(checkpoint["model"], strict=True)
    align_model.eval()
    for parameter in align_model.parameters():
        parameter.requires_grad_(False)

    calibration_path = V2_ROOT / "sim_calib/params.npz"
    with np.load(calibration_path, allow_pickle=False) as saved:
        calibration = {}
        for camera in ("head", "right_wrist"):
            calibration[camera] = {
                key: saved[f"{camera}_{key}"].copy()
                for key in ("mu_real", "mu_sim", "sigma_real", "sigma_sim", "e")
            }

    qpos = np.asarray(arrays.get("qpos"), dtype=np.float64)
    qvel = np.asarray(arrays.get("qvel"), dtype=np.float64)
    if qpos.shape != (model.nq,) or qvel.shape != (model.nv,):
        raise ValueError(f"phase snapshot qpos/qvel shapes differ: {qpos.shape}/{qvel.shape}")
    sim_data.qpos[:] = qpos
    sim_data.qvel[:] = qvel
    sim_data.time = float(snapshot["sim_time"])
    mj.mj_forward(model, sim_data)

    sim_head = head_camera_renderer.render(sim_data)
    sim_wrist = _render_rgb(renderer, sim_data, "right_wrist_camera")
    view = head_view_from_rgb(sim_head)
    view_tensor = torch.from_numpy(view[None].copy()).to(device=device, dtype=torch.uint8)
    tokens = tokens_from_views(
        full_policy.head_encoder, view_tensor, (0, 0, 256, 192), device=device,
    )
    pools = {full_policy.policy: full_policy.pool, other_policy.policy: other_policy.pool}
    if set(pools) != {"gc_v3", "bc_v3"}:
        raise ValueError(f"phase diagnostic requires both v3 policy heads: {sorted(pools)}")
    with torch.inference_mode():
        h_gc_sim = pools["gc_v3"](tokens)[0].float().cpu().numpy()
        h_bc_sim = pools["bc_v3"](tokens)[0].float().cpu().numpy()
    pooled = _encode_theia_pair(full_policy.encoder, sim_head, sim_wrist)
    proprio_raw = _proprio_from_sim(model, sim_data, hand_config, sim_config)
    observation = {**pooled, "proprio": proprio_raw}
    mean_state = _state_from_pooled(observation, norm, "mean_shift")
    wrist_sim = mean_state[64:128].copy()
    sim_hand_position = proprio_raw[19:22].astype(np.float64)

    eligible_start = np.flatnonzero((data["u"] >= 0.0) & (data["u"] <= 0.3))
    if not len(eligible_start):
        raise ValueError("real S0 has no rows with u∈[0,0.3]")
    hand_positions = np.asarray(data["v1"]["hand_p"], dtype=np.float64)
    hand_distances = np.linalg.norm(hand_positions[eligible_start] - sim_hand_position, axis=1)
    r0_index = int(eligible_start[int(np.argmin(hand_distances))])
    r0_real_index = int(data["real_for_v1"][r0_index])
    r0_trial = str(data["trial_by_row"][r0_index])
    r0_head, r0_wrist = _phase_real_image_pair(data, r0_index)
    r0_pooled = _encode_theia_pair(full_policy.encoder, r0_head, r0_wrist)
    r0_pooled_pair = np.stack((r0_pooled["head_pooled"], r0_pooled["right_wrist_pooled"]))
    sim_pooled_pair = np.stack((pooled["head_pooled"], pooled["right_wrist_pooled"]))

    align_raw = _phase_align_feature(
        sim_pooled_pair, "raw", align_model, align_normalization, calibration, device,
    )
    align_mean_shift = _phase_align_feature(
        sim_pooled_pair, "mean_shift", align_model, align_normalization, calibration, device,
    )
    data_features = data["features"]
    sim_features = {
        "align_prime_raw": align_raw,
        "align_prime_mean_shift": align_mean_shift,
        "h_gc": h_gc_sim.astype(np.float32),
        "h_bc": h_bc_sim.astype(np.float32),
        "wrist": wrist_sim.astype(np.float32),
    }
    space_feature_map = {
        "align_prime_raw": "align_prime", "align_prime_mean_shift": "align_prime",
        "h_gc": "h_gc", "h_bc": "h_bc", "wrist": "wrist",
    }
    space_metrics = {
        name: _phase_space_metrics(query, data_features[space_feature_map[name]], data)
        for name, query in sim_features.items()
    }
    # Both align′ calibration views share the saved real-row embedding space.
    real_baselines = []
    for row in data["real_baseline_rows"]:
        index = int(row["index"])
        metrics = {
            "align_prime_raw": _phase_space_metrics(
                data_features["align_prime"][index], data_features["align_prime"], data,
                exclude_trial=row["trial"],
            ),
            "align_prime_mean_shift": _phase_space_metrics(
                data_features["align_prime"][index], data_features["align_prime"], data,
                exclude_trial=row["trial"],
            ),
            **{
                feature: _phase_space_metrics(
                    data_features[feature][index], data_features[feature], data,
                    exclude_trial=row["trial"],
                ) for feature in ("h_gc", "h_bc", "wrist")
            },
        }
        real_baselines.append({**row, "spaces": metrics})

    camera_swaps = {}
    for mode in ("raw", "mean_shift"):
        for name, pair in (
            ("head_sim_wrist_sim", sim_pooled_pair),
            ("head_sim_wrist_r0", np.stack((sim_pooled_pair[0], r0_pooled_pair[1]))),
            ("head_r0_wrist_sim", np.stack((r0_pooled_pair[0], sim_pooled_pair[1]))),
        ):
            feature = _phase_align_feature(
                pair, mode, align_model, align_normalization, calibration, device,
            )
            metrics = _phase_space_metrics(feature, data_features["align_prime"], data)
            camera_swaps[f"{mode}/{name}"] = {
                "nearest_u": metrics["nearest_u"], "phase_counts": metrics["phase_counts"],
                "d_start": metrics["d_start"], "d_end": metrics["d_end"],
                "margin": metrics["margin"],
            }

    current_grip = snapshot.get("right_grip_q")
    grip_source = "snapshot_command"
    if current_grip is None or not np.isfinite(float(current_grip)):
        current_grip = float(proprio_raw[17])
        grip_source = "measured_joint_fallback"
    current_grip = float(current_grip)
    previous_sets = {
        "Z0": (np.zeros(7, dtype=np.float32), 0),
        "Z1": (np.r_[np.zeros(6, dtype=np.float32), current_grip].astype(np.float32), 1),
        "Z2": (np.r_[data["z2_median"], current_grip].astype(np.float32), 1),
    }
    r0_features = {
        name: data_features[name][r0_index].astype(np.float32)
        for name in ("h_gc", "h_bc", "wrist")
    }
    image_inputs = {
        "I_sim": {"h_gc": sim_features["h_gc"], "h_bc": sim_features["h_bc"], "wrist": wrist_sim},
        "I_r0": r0_features,
    }
    proprio_normalized = mean_state[128:156].astype(np.float32)
    pad_now = _pelvis_position_from_world(model, sim_data, _finger_pad_center_world(model, sim_data))
    parcel_now = _pelvis_position_from_world(
        model, sim_data, _gray_center(
            model, sim_data, int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "parcel_gray")),
        ),
    )
    o_f_tip = np.asarray(json.loads((V3_ROOT / "align_ref_v2.json").read_text())[
        "o_f_tip"], dtype=np.float64)
    action_metrics = {"GC": {}, "BC": {}}
    gc_policy = full_policy if full_policy.policy == "gc_v3" else other_policy
    bc_policy = full_policy if full_policy.policy == "bc_v3" else other_policy
    for image_name, image_features in image_inputs.items():
        gc_base = np.r_[image_features["h_gc"], image_features["wrist"], proprio_normalized].astype(np.float32)
        action_metrics["GC"][image_name] = {}
        for z_name, (previous, valid) in previous_sets.items():
            action = gc_policy.predict_v3(gc_base, previous, valid)
            metrics = _phase_pose_action_metrics(
                action[0], sim_hand_position, pad_now, parcel_now, o_f_tip, theta,
            )
            action_metrics["GC"][image_name][z_name] = metrics
        if image_name in ("I_sim", "I_r0"):
            bc_base = np.r_[image_features["h_bc"], image_features["wrist"],
                            proprio_normalized].astype(np.float32)
            bc_action = bc_policy.predict_v3(bc_base, np.zeros(7, dtype=np.float32), 0)
            action_metrics["BC"][image_name] = _phase_pose_action_metrics(
                bc_action[0], sim_hand_position, pad_now, parcel_now, o_f_tip, theta,
            )

    # On real held-out rows the output can be checked, but no parcel pose is recorded there.
    real_action_checks = []
    for row in real_baselines:
        index = int(row["index"])
        real_index = int(data["real_for_v1"][index])
        base = np.r_[data_features["h_gc"][index], data_features["wrist"][index],
                     data["real"]["proprio_normalized"][real_index]].astype(np.float32)
        grip_q = float(data["real"]["grip_q"][real_index])
        previous = np.r_[data["z2_median"], grip_q].astype(np.float32)
        action = gc_policy.predict_v3(base, previous, 1)[0]
        if not np.isfinite(action).all():
            raise ValueError(f"real baseline GC action is non-finite for {row['trial']}/{row['row']}")
        real_action_checks.append({
            "trial": row["trial"], "row": row["row"], "u": row["u"],
            "gc_i_self_z2_output_finite": bool(np.isfinite(action).all()),
            "gc_i_self_z2_wp1_move_mm": float(np.linalg.norm(action[:3] - data["v1"]["hand_p"][index]) * 1000.0),
            "approach_mm": None,
            "approach_unavailable_reason": "real policy rows contain no parcel pose",
        })

    nearest = space_metrics["align_prime_mean_shift"]["nearest_rows"]
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_.-") or "sample"
    output_dir = PHASE_DIAG_OUTPUT_ROOT / f"{stamp}_{safe_label}"
    output_dir.mkdir(parents=True, exist_ok=False)
    panel_path = output_dir / "panel.png"
    _phase_panel(panel_path, data, sim_head, sim_wrist, r0_index, nearest)
    real_baseline_summary = {}
    for space in sim_features:
        values = [item["spaces"][space]["nearest_u"]["p50"] for item in real_baselines]
        margins = [item["spaces"][space]["margin"] for item in real_baselines]
        real_baseline_summary[space] = {
            "nearest_u_p50_across_four": _finite_percentiles(values),
            "margin_across_four": _finite_percentiles(margins),
        }
    result = {
        "stage": "gray_sim_phase_and_gc_zhat_diagnostic", "label": label,
        "requests_sent": ["hello", "snapshot"],
        "snapshot": {
            "sim_time": float(snapshot["sim_time"]), "scene": snapshot.get("scene"),
            "mode": snapshot.get("mode"), "table_dz_m": float(table_dz_m),
            "grasp_assist": snapshot.get("grasp_assist"),
            "right_grip_q": current_grip, "right_grip_q_source": grip_source,
            "parcel_place_seq": snapshot.get("parcel_place_seq"),
            "parcel_place_time": snapshot.get("parcel_place_time"),
        },
        "real_start_pair_r0": {
            "trial": r0_trial, "row": int(data["v1"]["row_ids"][r0_index]),
            "global_v1_index": r0_index,
            "u": float(data["u"][r0_index]), "phase": int(data["phase"][r0_index]),
            "hand_position_distance_m": float(hand_distances.min()),
        },
        "z2": {"median_zhat_translation_rotation": data["z2_median"].astype(float).tolist(),
               "sample_count": data["z2_count"], "mprev": 1,
               "u_range": [0.1, 0.6]},
        "space_metrics": space_metrics,
        "real_baseline": {
            "source_split": str(V1_ROOT / "split.json"),
            "held_out_trials": data["held_out_trials"],
            "rows": real_baselines, "summary": real_baseline_summary,
        },
        "align_camera_swaps": camera_swaps,
        "actions": action_metrics,
        "sim_inputs": {
            "wrist_feature": wrist_sim.astype(float).tolist(),
            "proprio_normalized": proprio_normalized.astype(float).tolist(),
            "pad_now_pelvis_m": pad_now.astype(float).tolist(),
            "parcel_position_pelvis_m": parcel_now.astype(float).tolist(),
        },
        "real_gc_action_checks": real_action_checks,
        "real_parcel_pose_available": False,
        "grip_close_threshold_rad": float(theta),
        "panel_path": str(panel_path),
        "head_cam_calib": head_camera_renderer.metadata,
        "inputs": data["paths"],
        "gc_reference_h_gc": data["paths"]["gc_reference_h_gc"],
    }
    from boost.perception.policy_learning.v3_gap_diag import _json_safe
    write_json_atomic(output_dir / "phase.json", _json_safe(result))
    print(f"phase label={label} output={output_dir}", flush=True)
    for name, value in space_metrics.items():
        print(f"  {name}: nearest-u-p50={value['nearest_u']['p50']} margin={value['margin']}", flush=True)
    for name, value in camera_swaps.items():
        print(f"  align {name}: nearest-u-p50={value['nearest_u']['p50']} margin={value['margin']}", flush=True)
    for image_name, values in action_metrics["GC"].items():
        for z_name, value in values.items():
            print(f"  GC {image_name}/{z_name}: approach={value['approach_mm']:.3f} mm "
                  f"cos={value['direction_cos']}", flush=True)
    for image_name, value in action_metrics["BC"].items():
        print(f"  BC {image_name}: approach={value['approach_mm']:.3f} mm "
              f"cos={value['direction_cos']}", flush=True)
    return result


def _pelvis_position_from_world(model: mj.MjModel, data: mj.MjData,
                                position_world: np.ndarray) -> np.ndarray:
    pelvis_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    if pelvis_id < 0:
        raise RuntimeError("gray scene has no pelvis body")
    rotation = np.asarray(data.xmat[pelvis_id], dtype=np.float64).reshape(3, 3)
    return rotation.T @ (np.asarray(position_world, dtype=np.float64) - data.xpos[pelvis_id])


def run_phase_diag_only(*, endpoint: str = DEFAULT_ENDPOINT, label: str = "current",
                        policy_name: str = "gc_v3", client=None,
                        head_cam_calib: str = "auto") -> dict[str, Any]:
    """Run phase/zhat diagnosis using only hello and snapshot simulator requests."""
    from boost.perception.policy_learning import v3_gap_diag

    if policy_name not in ("bc_v3", "gc_v3"):
        raise ValueError("phase diagnostic requires a v3 policy")
    active = v3_gap_diag._active_gap_clients()
    if active:
        command = (
            f"bash scripts/run_gc_walk_eval.sh client-gray --policy gc_v3 --diag-only "
            f"--diag-kind phase --label {shlex.quote(label)}"
        )
        print("phase diagnostic skipped: another gc_walk_client is active; no request sent", flush=True)
        print(f"After quitting that client, run: {command}", flush=True)
        return {"status": "skipped", "active_clients": active, "cli": command}
    if not torch.cuda.is_available():
        raise RuntimeError("phase diagnostic requires CUDA")
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = (client.device if client is not None
              else torch.device("cuda", torch.cuda.current_device()))
    torch.cuda.set_per_process_memory_fraction(0.5, device=device)
    gc_reference_path = getattr(client, "gc_reference_path", None) if client is not None else None
    data = _phase_load_real_data(gc_reference_path=gc_reference_path)

    owned_socket = None
    owned_renderer = None
    owned_head_camera = None
    owned_full_policy = None
    other_policy = None
    try:
        if client is None:
            theta = float(verify_bundle(V3_BUNDLE_ROOT))
            owned_full_policy = v3_gap_diag._load_policy(policy_name, device=device)
            full_policy = owned_full_policy
            other_name = "gc_v3" if policy_name == "bc_v3" else "bc_v3"
            other_policy = v3_gap_diag._load_diagnostic_policy(other_name, device=device)
            hand_config = load_yaml(HAND_CONFIG_PATH)
            sim_config = load_yaml(SIM_CONFIG_PATH)
            norm = _load_norm()
            context = zmq.Context.instance()
            owned_socket = context.socket(zmq.REQ)
            owned_socket.setsockopt(zmq.LINGER, 0)
            owned_socket.setsockopt(zmq.RCVTIMEO, 5000)
            owned_socket.setsockopt(zmq.SNDTIMEO, 5000)
            owned_socket.connect(endpoint)
            hello, _ = v3_gap_diag._send_readonly_request(owned_socket, "hello")
            if hello.get("ok") is not True or hello.get("scene") != "gray":
                raise RuntimeError(f"endpoint is not a running gray simulator: {hello}")
            model, _contact, table_dz_m = _compile_walk_model_from_hello(hello)
            model.opt.timestep = 0.002
            if hello.get("model_signature") != model_signature(model):
                raise RuntimeError("gray simulator/client model_signature mismatch")
            sim_data = mj.MjData(model)
            owned_renderer = mj.Renderer(model, width=640, height=480)
            owned_head_camera = HeadCameraRenderer(
                model, head_cam_calib, HEAD_CAM_CALIB_PATH,
                legacy_renderer=owned_renderer,
            )
            snapshot, arrays = v3_gap_diag._send_readonly_request(owned_socket, "snapshot")
            if snapshot.get("ok") is not True or snapshot.get("scene") != "gray":
                raise RuntimeError(f"gray simulator snapshot failed: {snapshot}")
        else:
            if not client.is_v3 or client.v3_policy is None:
                raise RuntimeError("diag-phase is available only for BC v3 or GC v3 clients")
            if client.active:
                raise RuntimeError("diag-phase is unavailable while a policy run is active")
            full_policy = client.v3_policy
            other_name = "gc_v3" if full_policy.policy == "bc_v3" else "bc_v3"
            other_policy = v3_gap_diag._load_diagnostic_policy(other_name, device=device)
            hand_config, sim_config, norm = client.hand, client.sim, client.norm
            model, sim_data, owned_renderer = client.model, client.data, client.renderer
            owned_head_camera = client.head_camera_renderer
            theta, table_dz_m = float(client.v3_bundle_grip_threshold), float(client.table_dz_m)
            snapshot, arrays = client.request("snapshot")
            if snapshot.get("ok") is not True or snapshot.get("scene") != "gray":
                raise RuntimeError(f"gray simulator snapshot failed: {snapshot}")

        result = _phase_run_with_models(
            data=data, model=model, sim_data=sim_data, renderer=owned_renderer,
            head_camera_renderer=owned_head_camera,
            snapshot=snapshot, arrays=arrays, full_policy=full_policy,
            other_policy=other_policy, hand_config=hand_config, sim_config=sim_config,
            norm=norm, theta=theta, table_dz_m=table_dz_m, device=device, label=label,
        )
        result["requests_sent"] = ["hello", "snapshot"]
        return result
    finally:
        if owned_socket is not None:
            owned_socket.close(linger=0)
        if client is None and owned_renderer is not None:
            if owned_head_camera is not None:
                owned_head_camera.close()
            owned_renderer.close()
        if client is None and owned_full_policy is not None:
            del owned_full_policy
        if other_policy is not None:
            del other_policy
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite output: {path}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _finite_percentiles(values: list[float] | np.ndarray, points=(50, 90)) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    return {f"p{point}": float(np.percentile(array, point)) if len(array) else None
            for point in points} | {"count": int(len(array))}


def _strict_load(path: Path, policy: str, device: torch.device) -> ConditionalFlowVectorField:
    dimensions = {"bc": (156, 8), "gc_abs": (164, 10)}
    if policy not in dimensions:
        raise ValueError("gray policy must be bc or gc_abs")
    if not path.is_file():
        raise FileNotFoundError(f"{policy} checkpoint does not exist: {path}")
    condition_dim, action_dim = dimensions[policy]
    model = ConditionalFlowVectorField(condition_dim, action_dim).to(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise RuntimeError(f"checkpoint is not a state dict: {path}")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _gray_input_equality_check() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    required = (V1_ROWS_PATH, V1_NORM_PATH, ROWS_PATH, NORM_PATH, TIME_ALIGN_PATH)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"gray input-equality files are missing: {missing}")
    with np.load(V1_ROWS_PATH, allow_pickle=False) as saved:
        v1 = {key: saved[key].copy() for key in
              ("states", "image_features", "row_trial", "row_ids", "trial_names", "train_mask")}
    with np.load(V1_NORM_PATH, allow_pickle=False) as saved:
        v1_norm = {key: saved[key].copy() for key in ("state_mean", "state_std")}
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        rows = {key: saved[key].copy() for key in
                ("states", "state_raw", "q29", "zhat_raw", "mprev", "arm_command",
                 "row_trial", "row_ids", "row_times_ns", "trial_names", "train_mask")}
    if not (len(v1["states"]) == len(rows["states"]) == len(rows["row_ids"])):
        raise RuntimeError("gray v1/v2 row counts differ")
    if not np.array_equal(v1["row_trial"], rows["row_trial"]) or not np.array_equal(v1["row_ids"], rows["row_ids"]):
        raise RuntimeError("gray v1/v2 row indexes differ")
    train_ids = np.flatnonzero(np.asarray(rows["train_mask"], dtype=bool))
    if len(train_ids) < 4:
        raise RuntimeError(f"gray train rows fewer than four: {len(train_ids)}")
    sample_positions = np.unique(np.linspace(0, len(train_ids) - 1, 4, dtype=np.int64))
    sample_ids = train_ids[sample_positions]
    time_align = json.loads(TIME_ALIGN_PATH.read_text(encoding="utf-8"))
    norm = _load_norm()
    samples: list[dict[str, Any]] = []
    state_errors, v1_errors = [], []
    for global_row in sample_ids:
        trial_id = int(rows["row_trial"][global_row])
        trial = str(rows["trial_names"][trial_id])
        row_id = int(rows["row_ids"][global_row])
        timestamp = int(rows["row_times_ns"][global_row])
        trial_root = DATA_ROOT / trial
        pooled_obs: dict[str, np.ndarray] = {}
        linked_sequences: dict[str, int] = {}
        for camera, obs_key in (("head", "head_pooled"), ("right_wrist", "right_wrist_pooled")):
            path = IMAGE_ROOT / "emb" / f"{trial}.npz"
            with np.load(path, allow_pickle=False) as saved:
                sequence_values = saved[f"{camera}_frame_sequence"].astype(np.int64, copy=False)
                pooled_values = saved[f"{camera}_pooled"].astype(np.float32, copy=False)
                offset = int(time_align["per_trial"][trial][camera]["offset_ns"])
                sequence, valid = _link_rows(
                    trial_root, np.asarray([timestamp], dtype=np.int64), camera, offset,
                    {"sequence": sequence_values, "features": pooled_values},
                )
                if not bool(valid[0]):
                    raise RuntimeError(f"gray row has no aligned {camera} embedding: {trial}/{row_id}")
                lookup = {int(value): index for index, value in enumerate(sequence_values)}
                linked_sequence = int(sequence[0])
                linked_sequences[camera] = linked_sequence
                pooled_obs[obs_key] = pooled_values[lookup[linked_sequence]].copy()
        image_entries = _read_image_index(trial_root / "images_index.csv")
        image_paths = {}
        for camera, sequence in linked_sequences.items():
            entry = next((item for item in image_entries[camera]
                          if int(item["frame_sequence"]) == sequence), None)
            if entry is None:
                raise RuntimeError(f"gray input check image index lacks {camera}/{sequence} in {trial}")
            image_paths[camera] = str(_safe_image_path(trial_root, entry["image_file"]))
        proprio = rows["state_raw"][global_row, 128:].astype(np.float32, copy=True)
        observation = {**pooled_obs, "proprio": proprio}
        reproduced = _state_from_pooled(observation, norm, "raw")
        v2_reference = rows["states"][global_row].astype(np.float32, copy=False)
        state_errors.append(float(np.max(np.abs(reproduced - v2_reference))))

        # Verify the same retained head/right-wrist/proprio columns against the
        # gray policy_v1 normalized 220-D row, which also contains left wrist.
        v1_columns = np.r_[0:64, 128:220]
        v1_image = v1["image_features"][global_row]
        v1_raw = np.r_[v1_image[:64], v1_image[128:192], proprio].astype(np.float32)
        v1_recomputed = ((v1_raw - v1_norm["state_mean"][v1_columns])
                         / v1_norm["state_std"][v1_columns]).astype(np.float32)
        v1_reference = v1["states"][global_row, v1_columns]
        v1_errors.append(float(np.max(np.abs(v1_recomputed - v1_reference))))
        samples.append({
            "row_index": int(global_row), "trial": trial, "row": row_id,
            "observation": observation,
            "image_paths": image_paths,
            "head_sequence": linked_sequences["head"],
            "wrist_sequence": linked_sequences["right_wrist"],
            "state_reference": rows["states"][global_row].astype(np.float32, copy=True),
            "state_raw": rows["state_raw"][global_row].astype(np.float32, copy=True),
            "q_now29": rows["q29"][global_row].astype(np.float64),
            "zhat_raw": rows["zhat_raw"][global_row].astype(np.float32),
            "mprev": int(rows["mprev"][global_row]),
            "current_command_arm": rows["arm_command"][global_row].astype(np.float64),
        })
    maximum = max(state_errors, default=0.0)
    maximum_v1 = max(v1_errors, default=0.0)
    if maximum > 1e-5 or maximum_v1 > 1e-5:
        raise RuntimeError(
            "gray training-row state equality failed: "
            f"v2 max={maximum:.9g}, v1 retained-column max={maximum_v1:.9g}"
        )
    return ({
        "pass": True, "rows_checked": [int(value) for value in sample_ids],
        "max_abs_state_difference_v2": maximum,
        "max_abs_state_difference_v1_retained_columns": maximum_v1,
        "tolerance": 1e-5,
        "reference": str(V1_ROWS_PATH),
    }, samples)


def _decode_head_views(payload: bytes, trial: str, sequence: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the JPEG path and the upright RGB left-eye path used by the sim."""
    from_jpeg = head_view(payload)
    decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape != (480, 1280, 3):
        raise RuntimeError(f"cannot decode gray head JPEG {trial}/{sequence} as 1280x480 BGR")
    left_eye_rgb = cv2.cvtColor(decoded[:, 640:1280], cv2.COLOR_BGR2RGB)
    from_rgb = head_view_from_rgb(left_eye_rgb)
    return from_jpeg, from_rgb


def _is_finetuned_gc_alignment_checkpoint(policy_name: str, checkpoint: Path) -> bool:
    """Aligned GC checkpoints are expected to differ from the original real-path identity."""
    parent = Path(checkpoint).parent.name
    return (policy_name == "gc_v3"
            and (parent == "gc_align" or parent.startswith("gc_align_")))


def _is_v3_identity_checkpoint(policy_name: str, checkpoint: Path, bundle: Path) -> bool:
    """Only the exact v3 checkpoint used to make identity.json gets a hard action comparison."""
    policy_dir = {"bc_v3": "bc", "gc_v3": "gc"}.get(policy_name)
    if policy_dir is None:
        return False
    identity_checkpoint = Path(bundle) / "policy_v3" / policy_dir / "ema_100000.pt"
    checkpoint = Path(checkpoint)
    return (identity_checkpoint.is_file() and checkpoint.is_file()
            and _sha256(identity_checkpoint) == _sha256(checkpoint))


def _v3_startup_checks(policy: PolicyInference, bundle: Path, norm: dict[str, np.ndarray],
                       samples: list[dict[str, Any]]) -> dict[str, Any]:
    identity_path = bundle / "identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    identity_rows = identity.get("rows")
    if not isinstance(identity_rows, list) or len(identity_rows) != 4:
        raise RuntimeError(f"v3 identity.json must contain exactly four rows: {identity_path}")

    view_equalities = []
    real_path_rows = []
    for item in identity_rows:
        trial = str(item["trial"])
        sequences = item["exact_training_sequences"]
        trial_root = DATA_ROOT / trial
        entries = _read_image_index(trial_root / "images_index.csv")
        selected_paths = {}
        for camera in ("head", "right_wrist"):
            sequence = int(sequences[camera])
            entry = next((row for row in entries[camera]
                          if int(row["frame_sequence"]) == sequence), None)
            if entry is None:
                raise RuntimeError(f"identity image missing from index: {trial}/{camera}/{sequence}")
            selected_paths[camera] = _safe_image_path(trial_root, entry["image_file"])
            expected_hash = item["training_image_sha256"][camera]
            actual_hash = _sha256(selected_paths[camera])
            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"identity source image hash differs: {trial}/{camera}/{sequence}"
                )

        head_payload = selected_paths["head"].read_bytes()
        head_from_jpeg, head_from_rgb = _decode_head_views(
            head_payload, trial, int(sequences["head"]),
        )
        equal = bool(np.array_equal(head_from_jpeg, head_from_rgb))
        view_equalities.append({
            "trial": trial, "sequence": int(sequences["head"]), "byte_equal": equal,
            "max_abs_difference": int(np.max(np.abs(
                head_from_jpeg.astype(np.int16) - head_from_rgb.astype(np.int16)
            ))),
        })

        wrist_payload = selected_paths["right_wrist"].read_bytes()
        wrist_bgr = cv2.imdecode(np.frombuffer(wrist_payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if wrist_bgr is None:
            raise RuntimeError(f"cannot decode identity wrist JPEG: {trial}/{sequences['right_wrist']}")
        wrist_rgb = _prepare_image(wrist_bgr, "right_wrist")
        if wrist_rgb is None:
            raise RuntimeError(f"identity wrist JPEG dimensions differ: {trial}/{sequences['right_wrist']}")
        features = policy.encode_v3(head_from_rgb, wrist_rgb)
        reference_input = item["reference"]
        condition = policy.state(
            features,
            np.asarray(reference_input["proprio"], dtype=np.float32),
        )
        predicted = policy.predict_v3(
            condition,
            np.asarray(reference_input["previous"], dtype=np.float32),
            bool(reference_input["valid"]),
        )
        reference = np.asarray(item["baseline_output"][policy.policy], dtype=np.float32)
        if predicted.shape != (5, 10) or reference.shape != (5, 10):
            raise RuntimeError(f"v3 identity output shape differs for {trial}: {predicted.shape}/{reference.shape}")
        position_mm, rotation_deg = absolute_pose_errors(
            predicted[0], reference[0, :3], reference[0, 3:9],
        )
        grip_error = float(abs(predicted[0, 9] - reference[0, 9]))
        real_path_rows.append({
            "trial": trial, "global_row": int(item["global_row"]),
            "waypoint1_position_mm": float(position_mm),
            "waypoint1_rotation_deg": float(rotation_deg),
            "waypoint1_grip_abs_error_rad": grip_error,
        })

    v1_pass = len(view_equalities) == 4 and all(row["byte_equal"] for row in view_equalities)
    position_max = max(row["waypoint1_position_mm"] for row in real_path_rows)
    rotation_max = max(row["waypoint1_rotation_deg"] for row in real_path_rows)
    grip_max = max(row["waypoint1_grip_abs_error_rad"] for row in real_path_rows)
    identity_checkpoint = _is_v3_identity_checkpoint(
        policy.policy, policy.checkpoint, bundle,
    )
    v2_pass = (not identity_checkpoint
               or (position_max <= 1.0 and rotation_max <= 0.5 and grip_max <= 0.01))

    rest_errors = []
    condition_errors = []
    for sample in samples:
        row_id = int(sample["row_index"])
        observation = sample["observation"]
        raw_rest = _state_from_pooled(observation, norm, "raw")[64:156]
        row_rest = np.asarray(sample["state_reference"], dtype=np.float32)[64:156]
        rest_errors.append(float(np.max(np.abs(raw_rest - row_rest))))

        image_paths = sample["image_paths"]
        head_payload = Path(image_paths["head"]).read_bytes()
        head_jpeg_view, head_rgb_view = _decode_head_views(
            head_payload, sample["trial"], int(sample["head_sequence"]),
        )
        if not np.array_equal(head_jpeg_view, head_rgb_view):
            raise RuntimeError(f"V4 head view differs for train row {row_id}")
        head_feature = policy.head_feature_v3(head_rgb_view)
        wrist_pca = project_camera(
            np.asarray(observation["right_wrist_pooled"], dtype=np.float32)[None],
            policy.pca_right, policy.center_right,
        )[0]
        features = np.concatenate((head_feature, wrist_pca)).astype(np.float32)
        proprio = np.asarray(sample["state_raw"][128:], dtype=np.float32)
        policy_rest = policy.state(features, proprio)[128:]
        condition_errors.append(float(np.max(np.abs(policy_rest - raw_rest))))

    rest_max = max(rest_errors, default=0.0)
    condition_max = max(condition_errors, default=0.0)
    checks = {
        "V1_head_view": {
            "pass": bool(v1_pass), "rows_checked": len(view_equalities),
            "rows": view_equalities, "criterion": "byte-for-byte equal",
        },
        "V2_real_path": {
            "pass": bool(v2_pass), "policy": policy.policy, "rows_checked": len(real_path_rows),
            "max_position_mm": position_max, "max_rotation_deg": rotation_max,
            "max_grip_error_rad": grip_max,
            "tolerance": {"position_mm": 1.0, "rotation_deg": 0.5, "grip_rad": 0.01},
            "mode": ("hard_identity_checkpoint_comparison" if identity_checkpoint
                     else "record_only_nonidentity_checkpoint"),
            "identity_checkpoint_match": bool(identity_checkpoint),
            "identity_checkpoint": str(
                Path(bundle) / "policy_v3" /
                {"bc_v3": "bc", "gc_v3": "gc"}.get(policy.policy, "unknown") /
                "ema_100000.pt"
            ),
            "rows": real_path_rows,
        },
        "V3_sim_rest": {
            "pass": rest_max <= 1e-5, "rows_checked": len(rest_errors),
            "row_indices": [int(sample["row_index"]) for sample in samples],
            "max_abs_difference": rest_max, "tolerance": 1e-5,
        },
        "V4_condition": {
            "pass": condition_max <= 1e-5, "rows_checked": len(condition_errors),
            "max_abs_difference": condition_max, "tolerance": 1e-5,
        },
    }
    checks["pass"] = all(check["pass"] for key, check in checks.items() if key != "pass")
    if not checks["pass"]:
        raise RuntimeError(f"gray v3 startup checks failed: {json.dumps(checks, sort_keys=True)}")
    return checks


def _right_threshold() -> dict[str, Any]:
    if not GRASP_RULE_PATH.is_file():
        raise FileNotFoundError(f"gray grasp-rule summary is missing: {GRASP_RULE_PATH}")
    summary = json.loads(GRASP_RULE_PATH.read_text(encoding="utf-8"))
    values = []
    for trial, trial_value in summary["per_trial"].items():
        right = trial_value["arms"]["right"]
        theta = right.get("theta")
        if theta is not None and np.isfinite(float(theta)):
            values.append(float(theta))
    if not values:
        raise RuntimeError("gray grasp-rule summary contains no right-arm theta values")
    return {
        "rule": str(summary["rule"]), "trial_count": len(values),
        "theta_median_rad": float(np.median(values)),
        "theta_values_rad": values,
        "source": str(GRASP_RULE_PATH),
    }


def _apply_gray_episode_reply(reply: dict[str, Any], telemetry: GrayEpisodeTelemetry,
                              *, started: float, center0: np.ndarray,
                              parcel_center: np.ndarray,
                              decisions: list[dict[str, Any]],
                              events: dict[str, Any]) -> tuple[np.ndarray, bool]:
    """Record F5 replies and reset event baselines after successful placement."""
    replaced = telemetry.update(reply, started)
    if replaced:
        print(
            f"[client] parcel 재배치 seq={reply.get('parcel_place_seq')} "
            f"t={float(reply.get('parcel_place_time', reply['sim_time'])):.3f}",
            flush=True,
        )
        center0 = np.asarray(parcel_center, dtype=np.float64).copy()
        events.update({"grasp": None, "transport": None, "success": None})
        if decisions:
            decisions[-1]["parcel_replaced"] = True
    return center0, replaced


def _contact_names(payload: dict, arrays: dict) -> list[dict[str, Any]]:
    contacts = np.asarray(arrays.get("contacts", np.empty((0, 4))), dtype=np.float64).reshape(-1, 4)
    names = payload.get("contact_names", [])
    return [{
        "geom1": names[index][0] if index < len(names) else "?",
        "geom2": names[index][1] if index < len(names) else "?",
        "distance_mm": float(row[2] * 1000.0),
        "normal_force_n": float(row[3]),
    } for index, row in enumerate(contacts)]


def _finger_geom_ids(model: mj.MjModel) -> tuple[set[int], list[int]]:
    body_ids = {int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)) for name in (
        "right_dex1_finger_link_1", "right_dex1_finger_link_2",
    )}
    if min(body_ids) < 0:
        raise RuntimeError("gray scene is missing right Dex1 finger bodies")
    geoms = [index for index in range(model.ngeom)
             if int(model.geom_bodyid[index]) in body_ids
             and (int(model.geom_contype[index]) != 0 or int(model.geom_conaffinity[index]) != 0)]
    if not geoms:
        raise RuntimeError("gray scene has no colliding right Dex1 finger geoms")
    return body_ids, geoms


def _flex_vertices(model: mj.MjModel, data: mj.MjData, flex_id: int) -> np.ndarray:
    start = int(model.flex_vertadr[flex_id])
    stop = start + int(model.flex_vertnum[flex_id])
    vertices = np.asarray(data.flexvert_xpos[start:stop], dtype=np.float64)
    if vertices.shape != (stop - start, 3) or not len(vertices) or not np.all(np.isfinite(vertices)):
        raise RuntimeError("parcel_gray flex vertices are unavailable or non-finite")
    return vertices


def _gray_center(model: mj.MjModel, data: mj.MjData, flex_id: int) -> np.ndarray:
    return _flex_vertices(model, data, flex_id).mean(axis=0)


def _gray_surface_distance(model: mj.MjModel, data: mj.MjData,
                           finger_geoms: list[int], flex_id: int) -> float:
    vertices = _flex_vertices(model, data, flex_id)
    radius = float(model.flex_radius[flex_id])
    if not np.isfinite(radius) or radius < 0:
        raise RuntimeError("parcel_gray flex radius is invalid")
    best = math.inf
    for geom_id in finger_geoms:
        if int(model.geom_type[geom_id]) != int(mj.mjtGeom.mjGEOM_MESH):
            raise RuntimeError(
                f"gray finger contact geom is not a mesh: "
                f"{mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, geom_id)}"
            )
        mesh_id = int(model.geom_dataid[geom_id])
        vert_start = int(model.mesh_vertadr[mesh_id])
        vert_stop = vert_start + int(model.mesh_vertnum[mesh_id])
        face_start = int(model.mesh_faceadr[mesh_id])
        face_stop = face_start + int(model.mesh_facenum[mesh_id])
        mesh_vertices = np.asarray(model.mesh_vert[vert_start:vert_stop], dtype=np.float64)
        mesh_faces = np.asarray(model.mesh_face[face_start:face_stop], dtype=np.int64)
        triangles_local = mesh_vertices[mesh_faces]
        geom_rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
        triangles_world = triangles_local @ geom_rotation.T + data.geom_xpos[geom_id]
        for point in vertices:
            distance = _point_triangle_mesh_distance(point, triangles_world)
            best = min(best, distance - radius)
    if not np.isfinite(best):
        raise RuntimeError("no finite finger-to-gray-flex mesh distance was found")
    return best


def _point_triangle_mesh_distance(point: np.ndarray, triangles: np.ndarray) -> float:
    """Unsigned Euclidean distance from a point to a triangle mesh surface."""
    p = np.asarray(point, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.float64)
    if p.shape != (3,) or tri.ndim != 3 or tri.shape[1:] != (3, 3) or not len(tri):
        raise ValueError("point/triangle mesh shapes are invalid")

    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    closest = np.empty_like(a)
    assigned = np.zeros(len(tri), dtype=bool)

    mask = (d1 <= 0.0) & (d2 <= 0.0)
    closest[mask] = a[mask]
    assigned |= mask

    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    mask = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    closest[mask] = b[mask]
    assigned |= mask

    vc = d1 * d4 - d3 * d2
    mask = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(mask):
        v = d1[mask] / (d1[mask] - d3[mask])
        closest[mask] = a[mask] + v[:, None] * ab[mask]
    assigned |= mask

    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    mask = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    closest[mask] = c[mask]
    assigned |= mask

    vb = d5 * d2 - d1 * d6
    mask = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(mask):
        w = d2[mask] / (d2[mask] - d6[mask])
        closest[mask] = a[mask] + w[:, None] * ac[mask]
    assigned |= mask

    va = d3 * d6 - d5 * d4
    mask = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(mask):
        edge = (d4 - d3)[mask]
        w = edge / (edge + (d5 - d6)[mask])
        closest[mask] = b[mask] + w[:, None] * (c[mask] - b[mask])
    assigned |= mask

    # Remaining triangles contain the projection in their face region.
    mask = ~assigned
    if np.any(mask):
        denominator = va[mask] + vb[mask] + vc[mask]
        valid = np.abs(denominator) > np.finfo(np.float64).eps
        selected = np.flatnonzero(mask)
        if np.any(valid):
            valid_indices = selected[valid]
            inverse = 1.0 / denominator[valid]
            v = vb[valid_indices] * inverse
            w = vc[valid_indices] * inverse
            closest[valid_indices] = (
                a[valid_indices] + v[:, None] * ab[valid_indices]
                + w[:, None] * ac[valid_indices]
            )
        if np.any(~valid):
            invalid_indices = selected[~valid]
            # Degenerate faces are treated as their three boundary segments.
            for index in invalid_indices:
                candidates = np.stack((a[index], b[index], c[index]))
                closest[index] = candidates[np.argmin(np.sum((candidates - p) ** 2, axis=1))]

    squared = np.einsum("ij,ij->i", closest - p, closest - p)
    return float(np.sqrt(np.min(squared)))


def _finger_center_and_gray_center(model: mj.MjModel, data: mj.MjData,
                                   flex_id: int) -> tuple[np.ndarray, np.ndarray]:
    return _finger_pad_center_world(model, data), _gray_center(model, data, flex_id)


def _gray_relative_position(model: mj.MjModel, data: mj.MjData, flex_id: int) -> np.ndarray:
    hand_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
    if hand_id < 0:
        raise RuntimeError("gray scene has no right_dex1_base_link")
    rotation = data.xmat[hand_id].reshape(3, 3)
    return rotation.T @ (_gray_center(model, data, flex_id) - data.xpos[hand_id])


def _hand_pose_pelvis(model: mj.MjModel, data: mj.MjData) -> tuple[np.ndarray, np.ndarray]:
    pelvis_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    hand_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
    if min(pelvis_id, hand_id) < 0:
        raise RuntimeError("gray scene is missing pelvis or right Dex1 base")
    Rp = data.xmat[pelvis_id].reshape(3, 3)
    Rh = data.xmat[hand_id].reshape(3, 3)
    return (Rp.T @ (data.xpos[hand_id] - data.xpos[pelvis_id])).copy(), (Rp.T @ Rh).copy()


def _gc_abs_prediction(observation: dict[str, np.ndarray], norm: dict[str, np.ndarray],
                       calib: str, model: ConditionalFlowVectorField, device: torch.device,
                       kinematics: G1Dex1Model, q_now29: np.ndarray, zhat_raw: np.ndarray,
                       mprev: int, q_closed: float, q_open: float) -> dict[str, Any]:
    state = _state_from_pooled(observation, norm, calib)
    z_mean = np.asarray(norm["z_mean"], dtype=np.float32)
    z_std = np.asarray(norm["z_std"], dtype=np.float32)
    zhat_normalized = ((np.asarray(zhat_raw, dtype=np.float32) - z_mean) / z_std
                       if mprev else np.zeros(7, dtype=np.float32))
    condition_np = np.r_[state, mprev * zhat_normalized, float(bool(mprev))].astype(np.float32)
    if condition_np.shape != (164,):
        raise RuntimeError(f"gray GC abs condition has shape {condition_np.shape}")
    condition = torch.as_tensor(condition_np[None], dtype=torch.float32, device=device)
    with torch.inference_mode():
        normalized_goal = flow_sample(model, condition, steps=10)[0].cpu().numpy()
    goal = normalized_goal * np.asarray(norm["abs_std"], dtype=np.float32) + np.asarray(
        norm["abs_mean"], dtype=np.float32,
    )
    target = transform_from_absolute(goal)
    solution = kinematics.ik_right_arm(q_now29, target)
    grip = float(np.clip(goal[9], min(q_closed, q_open), max(q_closed, q_open)))
    current = kinematics.forward(q_now29)
    return {
        "state": state, "condition": condition_np, "absolute_goal": goal.astype(np.float32),
        "T_goal": target, "solution": solution,
        "current_transform": current, "grip_raw": float(goal[9]),
        "grip_command": grip,
    }


def _gc_abs_equivalence_check(samples: list[dict[str, Any]], norm: dict[str, np.ndarray],
                              calib: str, model: ConditionalFlowVectorField,
                              device: torch.device, kinematics: G1Dex1Model,
                              hand: dict) -> dict[str, Any]:
    sample = samples[0]
    mapping = hand["mapping"]
    ours = _gc_abs_prediction(
        sample["observation"], norm, calib, model, device, kinematics,
        sample["q_now29"], sample["zhat_raw"], sample["mprev"],
        float(mapping["q_closed"]), float(mapping["q_open"]),
    )
    reference = gc_abs_act(
        sample["observation"], {
            "q_now29": sample["q_now29"], "zhat_raw": sample["zhat_raw"],
            "current_command_arm": sample["current_command_arm"], "mprev": sample["mprev"],
        }, calibration=calib, policy_model=model, device=device,
    )
    difference = float(np.max(np.abs(ours["T_goal"] - reference["T_goal"])))
    if difference > 1e-6:
        raise RuntimeError(f"gray gc_abs T_goal differs from v2_runtime by {difference:.9g}")
    return {
        "pass": True, "row_index": sample["row_index"],
        "max_abs_T_goal_difference": difference, "tolerance": 1e-6,
    }


class GrayClient:
    def __init__(self, endpoint: str, *, policy: str, checkpoint_path: Path,
                 calib: str, v3_bundle_path: Path = V3_BUNDLE_ROOT,
                 output_root: Path = OUTPUT_ROOT, head_cam_calib: str = "auto",
                 record_shadow: bool = False, readout_every: int = 1,
                 readout_noise: bool = True, flow_noise: str = "zero", flow_seed: int = 0):
        if policy not in ("bc", "gc_abs", "bc_v3", "gc_v3", "gc_v4"):
            raise ValueError("gray policy must be bc, gc_abs, bc_v3, gc_v3, or gc_v4")
        if record_shadow and policy != "bc_v3":
            raise ValueError("--record-shadow is allowed only with --policy bc_v3")
        if calib not in ("mean_shift", "raw", "hybrid"):
            raise ValueError("calib must be mean_shift, raw, or hybrid")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if not torch.cuda.is_available():
            raise RuntimeError("gray policy inference requires CUDA")
        self.policy_name = policy
        self.record_shadow = bool(record_shadow)
        if readout_every < 0 or flow_noise not in ("zero", "gauss"):
            raise ValueError("invalid decision readout or flow-noise option")
        if (readout_every or flow_noise != "zero") and not policy in ("bc_v3", "gc_v3"):
            raise ValueError("decision readout and flow noise are available only for v3 policies")
        self.readout_every = int(readout_every)
        self.readout_noise = bool(readout_noise)
        self.flow_noise = flow_noise
        self.flow_seed = int(flow_seed)
        self.head_cam_calib_request = head_cam_calib
        self.is_v3 = policy in ("bc_v3", "gc_v3")
        self.is_v4 = policy == "gc_v4"
        self.calib = calib
        self.decision_interval = DECISION_CYCLES if policy in ("gc_abs", "gc_v3", "gc_v4") else 1
        self.checkpoint = checkpoint_path.expanduser().resolve()
        self.gc_reference_path = None
        if policy == "gc_v3":
            match = re.fullmatch(r"ema_(\d+)\.pt", self.checkpoint.name)
            if match:
                candidate = self.checkpoint.with_name(f"real_ref_h_gc_{match.group(1)}.npz")
                if candidate.is_file():
                    self.gc_reference_path = candidate
        self.v3_bundle = v3_bundle_path.expanduser().resolve()
        self.v3_bundle_grip_threshold = verify_bundle(self.v3_bundle) if self.is_v3 else None
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(0.5, device=self.device)
        self.gpu = preflight_gpu_and_kernel()
        memory_max = int(os.environ.get("BOOST_SIM_EVAL_MEMORY_MAX_BYTES", "0"))
        if memory_max <= 0:
            raise RuntimeError("BOOST_SIM_EVAL_MEMORY_MAX_BYTES must be set by run_gc_walk_eval.sh")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.run_dir = output_root.expanduser().resolve() / timestamp
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.run_index = 0
        self.monitor = GpuHealthMonitor(self.run_dir / "health.csv", memory_max,
                                        self.gpu["baseline_kernel_lines"], interval_s=30.0)
        self.monitor.start()
        self.endpoint = endpoint
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, 5000)
        self.socket.setsockopt(zmq.SNDTIMEO, 5000)
        self.socket.connect(endpoint)
        hello, _ = self.request("hello")
        if hello.get("scene") != "gray":
            raise RuntimeError(f"connected simulator is not gray: scene={hello.get('scene')}")
        self.model, self.contact, self.table_dz_m = _compile_walk_model_from_hello(hello)
        self.model.opt.timestep = 0.002
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, width=640, height=480)
        self.head_camera_renderer = HeadCameraRenderer(
            self.model, head_cam_calib, HEAD_CAM_CALIB_PATH,
            legacy_renderer=self.renderer,
        )
        self.gray_flex_id = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_FLEX, "parcel_gray"))
        if self.gray_flex_id < 0:
            raise RuntimeError("client gray model has no parcel_gray flex")
        self.finger_body_ids, self.finger_geoms = _finger_geom_ids(self.model)
        self.norm = _load_norm()
        self.kinematics = G1Dex1Model()
        self.hand = load_yaml(HAND_CONFIG_PATH)
        self.sim = load_yaml(SIM_CONFIG_PATH)
        self.mapping = self.hand["mapping"]
        stroke_config = self.sim["dex1_stroke"]
        self.stroke = Dex1Stroke(
            float(self.mapping["q_closed"]), float(self.mapping["q_open"]),
            float(stroke_config["closed_m"]), float(stroke_config["open_m"]),
        )
        self.grasp_threshold = _right_threshold()
        self.input_equality, self.input_samples = _gray_input_equality_check()
        self.v3_policy = None
        self.v4_policy = None
        self.v3_startup_checks = None
        if self.is_v3:
            self.v3_policy = PolicyInference(
                input_dir=self.v3_bundle, encoder_dir=None, checkpoint=self.checkpoint,
                policy=policy, device=self.device,
                head_encoder_dir=self.v3_bundle / "models/theia-base",
            )
            self.theia = self.v3_policy.encoder
            self.policy_model = None
            self.v3_startup_checks = _v3_startup_checks(
                self.v3_policy, self.v3_bundle, self.norm, self.input_samples,
            )
            self.gc_abs_check = None
            self.decision_readout = (DecisionReadout(
                V3_POLICY_ROOT / "readout", self.checkpoint, policy, self.device,
            ) if self.readout_every else None)
        elif self.is_v4:
            self.v4_policy = PolicyInference(
                input_dir=self.v3_bundle, encoder_dir=None, checkpoint=self.checkpoint,
                policy=policy, device=self.device,
                phase_rules_dir=V3_POLICY_ROOT / "phase_v4/rules", phase_domain="sim",
            )
            self.theia = self.v4_policy.encoder
            self.policy_model = None
            self.gc_abs_check = None
            self.decision_readout = None
        else:
            self.theia = load_theia_model()
            self.policy_model = _strict_load(self.checkpoint, policy, self.device)
            self.decision_readout = None
        if policy == "gc_abs":
            self.gc_abs_check = _gc_abs_equivalence_check(
                self.input_samples, self.norm, calib, self.policy_model, self.device,
                self.kinematics, self.hand,
            )
        elif not self.is_v3:
            self.gc_abs_check = None
        self.seed = int(hello.get("episode", -1))
        self.signature = model_signature(self.model)
        if hello.get("model_signature") != self.signature:
            raise RuntimeError(
                "gray sim/client model_signature mismatch: "
                f"server={hello.get('model_signature')} client={self.signature}"
            )
        self.run_record = {
            "stage": "gray_policy_walk", "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "scene": "gray", "policy": policy, "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": _sha256(self.checkpoint), "checkpoint_step": self._checkpoint_step(),
            "calib": calib, "seed": self.seed, "endpoint": endpoint,
            "table_dz_m": self.table_dz_m,
            "grasp_assist": hello.get("grasp_assist", {"enabled": False}),
            "finger_center_def": "pad_geom_mid",
            "model_signature": self.signature, "contact_configuration": hello.get("contact_configuration", self.contact),
            "norm_path": str(NORM_PATH), "norm_sha256": _sha256(NORM_PATH),
            "sim_calib_path": str(self._sim_calib_path()),
            "sim_calib_sha256": _sha256(self._sim_calib_path()),
            "input_equality": self.input_equality,
            "gc_abs_equivalence": self.gc_abs_check,
            "v3_bundle": ({
                "path": str(self.v3_bundle), "verified": True,
                "grip_close_threshold_rad": self.v3_bundle_grip_threshold,
            } if self.is_v3 else None),
            "phase_rules": (str(V3_POLICY_ROOT / "phase_v4/rules") if self.is_v4 else None),
            "phase_domain": ("sim" if self.is_v4 else None),
            "head_calib": "none" if self.is_v3 else None,
            "head_cam_calib": self.head_camera_renderer.metadata,
            "v3_startup_checks": self.v3_startup_checks,
            "grasp_rule_closed_threshold": self.grasp_threshold,
            "decision_readout": ({
                "enabled": bool(self.decision_readout),
                "pack": str(V3_POLICY_ROOT / "readout") if self.decision_readout else None,
                "every": self.readout_every, "noise": self.readout_noise,
            }),
            "flow_noise": {"mode": self.flow_noise, "seed": self.flow_seed},
            "gpu_preflight": {key: value for key, value in self.gpu.items()
                              if key != "baseline_kernel_lines"},
            "memory_max_bytes": memory_max,
        }
        write_json_atomic(self.run_dir / "run.json", self.run_record)
        self.active = False
        self.closed = False
        self.stdin_closed = False
        self.pending_console_commands: list[str] = []
        print(
            f"[gray walk client] run_dir={self.run_dir} scene=gray seed={self.seed} "
            f"policy={policy} checkpoint={self.checkpoint} calib={calib} "
            f"head-cam={self.head_camera_renderer.metadata['mode']} "
            f"input-check=pass signature=match",
            flush=True,
        )

    @staticmethod
    def _sim_calib_path() -> Path:
        return NORM_PATH.parent / "sim_calib/params.npz"

    def _checkpoint_step(self) -> int | None:
        match = re.search(r"ema_(\d+)", self.checkpoint.name)
        return int(match.group(1)) if match else None

    def request(self, command: str, *, arrays=None, **fields):
        self.socket.send_multipart(encode_message({"command": command, **fields}, arrays))
        payload, received = decode_message(self.socket.recv_multipart())
        if payload.get("ok") and "qpos" in received:
            self.data.qpos[:] = received["qpos"]
            self.data.qvel[:] = received["qvel"]
            self.data.time = float(payload["sim_time"])
            mj.mj_forward(self.model, self.data)
        return payload, received

    def _observation(self) -> dict[str, np.ndarray]:
        head = _render_rgb(self.renderer, self.data, CAMERA_NAMES[0])
        wrist = _render_rgb(self.renderer, self.data, CAMERA_NAMES[1])
        pooled = _encode_theia_pair(self.theia, head, wrist)
        proprio = _proprio_from_sim(self.model, self.data, self.hand, self.sim)
        return {**pooled, "proprio": proprio}

    def _v3_condition(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.v3_policy is None:
            raise RuntimeError("v3 observation requested for a non-v3 policy")
        head = self.head_camera_renderer.render(self.data)
        head_view_rgb = head_view_from_rgb(head)
        wrist = _render_rgb(self.renderer, self.data, "right_wrist_camera")
        head_feature = self.v3_policy.head_feature_v3(head_view_rgb)
        pooled = _encode_theia_pair(self.theia, head, wrist)
        proprio = _proprio_from_sim(self.model, self.data, self.hand, self.sim)
        observation = {**pooled, "proprio": proprio}
        normalized_rest = _state_from_pooled(observation, self.norm, self.calib)[64:156]
        base = np.concatenate((head_feature, normalized_rest)).astype(np.float32)
        if base.shape != (220,) or not np.all(np.isfinite(base)):
            raise RuntimeError(f"gray v3 condition is invalid: shape={base.shape}")
        pooled_pair = np.stack((
            transform_pooled(pooled["head_pooled"], "head", self.calib),
            transform_pooled(pooled["right_wrist_pooled"], "right_wrist", self.calib),
        )).astype(np.float32)
        return base, head_view_rgb, pooled_pair

    def _v4_condition(self, closed: bool) -> tuple[np.ndarray | None, dict, np.ndarray]:
        if self.v4_policy is None:
            raise RuntimeError("v4 observation requested for a non-v4 policy")
        head = self.head_camera_renderer.render(self.data)
        head_view_rgb = head_view_from_rgb(head)
        wrist_full = _render_rgb(self.renderer, self.data, "right_wrist_camera")
        wrist_rgb = _prepare_image(cv2.cvtColor(wrist_full, cv2.COLOR_RGB2BGR), "right_wrist")
        if wrist_rgb is None:
            raise RuntimeError("gray v4 right-wrist image did not satisfy client preprocessing")
        reading = self.v4_policy.observe_phase(head_view_rgb, wrist_rgb, closed)
        pooled = _encode_theia_pair(self.theia, head, wrist_full)
        proprio = _proprio_from_sim(self.model, self.data, self.hand, self.sim)
        observation = {**pooled, "proprio": proprio}
        normalized_state = _state_from_pooled(observation, self.norm, self.calib)
        base = (None if reading["P4"] < 0
                else self.v4_policy.base_v4(reading["P4"], normalized_state[64:156]))
        return base, reading, normalized_state

    def _record_shadow_sample(self, records: list[dict[str, Any]], previous,
                              *, cycle: int, started: float, head_view_rgb: np.ndarray,
                              rest92: np.ndarray, wp1: np.ndarray, grip_command: float,
                              assist_attached: bool) -> tuple[np.ndarray, np.ndarray]:
        hand_p, hand_R = self._hand_pose_pelvis()
        if previous is None:
            zhat = np.zeros(7, dtype=np.float32)
            mprev = 0
        else:
            prev_p, prev_R = previous
            zhat = np.r_[
                prev_R.T @ (hand_p - prev_p),
                Rotation.from_matrix(prev_R.T @ hand_R).as_rotvec(),
                grip_command,
            ].astype(np.float32)
            mprev = 1
        pad_world = _finger_pad_center_world(self.model, self.data)
        parcel_world = _gray_center(self.model, self.data, self.gray_flex_id)
        records.append({
            "cycle": int(cycle), "sim_time": float(self.data.time - started),
            "head_view": np.asarray(head_view_rgb, dtype=np.uint8).copy(),
            "rest92": np.asarray(rest92, dtype=np.float32).copy(),
            "hand_p": np.asarray(hand_p, dtype=np.float32),
            "hand_R": np.asarray(hand_R, dtype=np.float32),
            "zhat": zhat, "mprev": int(mprev),
            "pad_now": _pelvis_position_from_world(self.model, self.data, pad_world).astype(np.float32),
            "parcel": _pelvis_position_from_world(self.model, self.data, parcel_world).astype(np.float32),
            "bc_wp1": np.asarray(wp1, dtype=np.float32).copy(),
            "bc_grip": float(grip_command), "assist_attached": bool(assist_attached),
        })
        return np.asarray(hand_p, dtype=np.float64).copy(), np.asarray(hand_R, dtype=np.float64).copy()

    def _save_shadow_samples(self, records: list[dict[str, Any]], *, status: str,
                             failure: str | None, run_number: int) -> None:
        arrays = {
            "cycle": np.asarray([item["cycle"] for item in records], dtype=np.int64),
            "sim_time": np.asarray([item["sim_time"] for item in records], dtype=np.float64),
            "head_view": np.stack([item["head_view"] for item in records])
            if records else np.empty((0, 192, 256, 3), dtype=np.uint8),
            "rest92": np.stack([item["rest92"] for item in records]).astype(np.float32)
            if records else np.empty((0, 92), dtype=np.float32),
            "hand_p": np.stack([item["hand_p"] for item in records]).astype(np.float32)
            if records else np.empty((0, 3), dtype=np.float32),
            "hand_R": np.stack([item["hand_R"] for item in records]).astype(np.float32)
            if records else np.empty((0, 3, 3), dtype=np.float32),
            "zhat": np.stack([item["zhat"] for item in records]).astype(np.float32)
            if records else np.empty((0, 7), dtype=np.float32),
            "mprev": np.asarray([item["mprev"] for item in records], dtype=np.uint8),
            "pad_now": np.stack([item["pad_now"] for item in records]).astype(np.float32)
            if records else np.empty((0, 3), dtype=np.float32),
            "parcel": np.stack([item["parcel"] for item in records]).astype(np.float32)
            if records else np.empty((0, 3), dtype=np.float32),
            "bc_wp1": np.stack([item["bc_wp1"] for item in records]).astype(np.float32)
            if records else np.empty((0, 10), dtype=np.float32),
            "bc_grip": np.asarray([item["bc_grip"] for item in records], dtype=np.float32),
            "assist_attached": np.asarray([item["assist_attached"] for item in records], dtype=bool),
        }
        shadow_name = "shadow_inputs.npz" if run_number == 1 else f"shadow_inputs_r{run_number:02d}.npz"
        destination = self.run_dir / shadow_name
        _atomic_npz(destination, **arrays)
        print(f"[shadow] saved {len(records)} samples to {destination} ({status}; failure={failure})",
              flush=True)
        try:
            from boost.sim.mujoco.gc_shadow_report import run_shadow_report

            run_shadow_report(destination.parent, input_path=destination,
                              shared_head_encoder=self.v3_policy.head_encoder)
        except Exception as exc:
            # Preserve the BC run result even if offline report dependencies or
            # input files are unavailable; shadow_inputs.npz remains reusable.
            print(f"[shadow] report failed after saving inputs: {type(exc).__name__}: {exc}", flush=True)

    def _bc_action(self, observation: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        state = _state_from_pooled(observation, self.norm, self.calib)
        condition = torch.as_tensor(state[None], dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            normalized = flow_sample(self.policy_model, condition, steps=10)[0].cpu().numpy()
        mean = np.asarray(self.norm["action_mean"], dtype=np.float32)
        std = np.asarray(self.norm["action_std"], dtype=np.float32)
        if mean.shape != (8,) or std.shape != (8,) or np.any(std <= 0):
            raise RuntimeError("gray BC action normalization must contain 8 positive-scale values")
        action = normalized * std + mean
        if action.shape != (8,) or not np.all(np.isfinite(action)):
            raise RuntimeError("gray BC predicted a non-finite or malformed action")
        action[:7] = np.clip(action[:7], self.kinematics.arm_lower, self.kinematics.arm_upper)
        action[7] = np.clip(action[7], min(self.stroke.closed_rad, self.stroke.open_rad),
                            max(self.stroke.closed_rad, self.stroke.open_rad))
        return action.astype(np.float32), state

    def _hand_pose_pelvis(self):
        return _hand_pose_pelvis(self.model, self.data)

    def check(self) -> None:
        payload, arrays = self.request("snapshot")
        if not payload.get("ok"):
            print(payload.get("reason", "snapshot failed"), flush=True)
            return
        finger_center, center = _finger_center_and_gray_center(self.model, self.data, self.gray_flex_id)
        distance = _gray_surface_distance(self.model, self.data, self.finger_geoms, self.gray_flex_id)
        print(
            f"scene=gray seed={self.seed} pelvis={self.data.qpos[:3].round(4).tolist()} "
            f"parcel_center={center.round(4).tolist()} finger_center={finger_center.round(4).tolist()} "
            f"finger_surface_distance={distance * 1000:.2f} mm",
            flush=True,
        )
        contacts = _contact_names(payload, arrays)
        print("robot-object contacts:")
        for contact in contacts:
            print(f"  {contact['geom1']} / {contact['geom2']}: "
                  f"dist={contact['distance_mm']:+.2f} mm force={contact['normal_force_n']:.3f} N")
        if not contacts:
            print("  none")

    def diagnose_snapshot(self, label: str = "sample", k: int = 20) -> None:
        if not self.is_v3 or self.v3_policy is None:
            raise RuntimeError("diag is available only for BC v3 or GC v3 clients")
        if self.active:
            raise RuntimeError("diag is unavailable while a policy run is active")
        from boost.perception.policy_learning import v3_gap_diag

        payload, _arrays = self.request("snapshot")
        if not payload.get("ok") or payload.get("scene") != "gray":
            raise RuntimeError(f"gray diagnostic snapshot failed: {payload}")
        other_name = "gc_v3" if self.policy_name == "bc_v3" else "bc_v3"
        other_policy = v3_gap_diag._load_diagnostic_policy(other_name, device=self.device)
        sample = v3_gap_diag._render_sample_features(
            self.model, self.data, self.renderer, self.v3_policy, other_policy,
            self.hand, self.sim, self.norm, calib=self.calib, snapshot=payload,
            head_rgb=self.head_camera_renderer.render(self.data),
            head_cam_calib=self.head_camera_renderer.metadata,
        )
        sample["theta_rad"] = float(self.v3_bundle_grip_threshold)
        diagnostic = v3_gap_diag._finish_diagnostic(
            sample, label=label, k=k, device=self.device,
            inferences={self.policy_name: self.v3_policy, other_name: other_policy},
            kinematics=self.kinematics,
        )
        output_dir = v3_gap_diag._write_diagnostic_artifact(sample, diagnostic)
        v3_gap_diag._print_diagnostic_summary(diagnostic)
        print(f"diag output: {output_dir}", flush=True)
        del other_policy
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def diagnose_phase_snapshot(self, label: str = "current") -> None:
        if not self.is_v3 or self.v3_policy is None:
            raise RuntimeError("diag-phase is available only for BC v3 or GC v3 clients")
        if self.active:
            raise RuntimeError("diag-phase is unavailable while a policy run is active")
        run_phase_diag_only(endpoint=self.endpoint, label=label,
                            policy_name=self.policy_name, client=self,
                            head_cam_calib=self.head_cam_calib_request)

    def diagnose_region_snapshot(self, label: str = "current") -> None:
        if not self.is_v3 or self.v3_policy is None:
            raise RuntimeError("diag-region is available only for BC v3 or GC v3 clients")
        if self.active:
            raise RuntimeError("diag-region is unavailable while a policy run is active")
        from boost.sim.mujoco.gc_walk_gray_region import run_region_diag_only

        run_region_diag_only(endpoint=self.endpoint, label=label,
                             policy_name=self.policy_name, client=self,
                             head_cam_calib=self.head_cam_calib_request)

    def _run_episode(self, yes: bool, max_cycles: int | None) -> None:
        before, arrays = self.request("snapshot")
        if not before.get("ok"):
            print(before.get("reason", "snapshot failed"), flush=True)
            return
        penetrating = [item for item in _contact_names(before, arrays) if item["distance_mm"] < 0.0]
        if penetrating and not yes:
            print("penetrating gray-scene contacts:")
            for item in penetrating:
                print(f"  {item['geom1']} / {item['geom2']} {item['distance_mm']:.2f} mm")
            if input("Start despite penetration? [y/N] ").strip().lower() != "y":
                print("run rejected by user", flush=True)
                return
        begun, _ = self.request("begin")
        if not begun.get("ok"):
            print(f"begin rejected: {begun.get('reason')}", flush=True)
            return
        self.run_index += 1
        run_number = self.run_index
        self.active = True
        if self.v4_policy is not None:
            self.v4_policy.reset_phase_estimator()
        started = float(begun["sim_time"])
        telemetry = GrayEpisodeTelemetry.from_reply(begun)
        assist_attached_current = bool(begun.get("assist_attached", False))
        begin_pelvis_xyz = self.data.qpos[:3].astype(float).copy()
        wall_started = time.perf_counter()
        center0 = _gray_center(self.model, self.data, self.gray_flex_id)
        initial_grip = float(self.stroke.open_rad)
        grip_command = initial_grip
        last_closed = grip_command <= float(self.grasp_threshold["theta_median_rad"])
        close_record = None
        close_relative = None
        close_time = None
        slip_max_m = 0.0
        finger_contacts_max = 0
        finger_force_max = 0.0
        other_force_max = 0.0
        other_force_pair = None
        assist_force_max = 0.0
        min_surface = _gray_surface_distance(self.model, self.data, self.finger_geoms, self.gray_flex_id)
        events = {"grasp": None, "transport": None, "success": None}
        success_open_cycles = 0
        transitions = 0
        closed_cycles = 0
        decisions: list[dict[str, Any]] = []
        readout_records: list[dict[str, Any]] = []
        readout_file = (self.run_dir / f"readout_r{run_number:02d}.jsonl"
                        if self.decision_readout is not None else None)
        readout_stream = (readout_file.open("x", encoding="utf-8", buffering=1)
                          if readout_file is not None else None)
        readout_schedule_count = 0
        geo_reference = None
        if (self.decision_readout is not None
                and int(begun.get("parcel_place_seq", 0)) > 0):
            pelvis_id = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
            pelvis_rotation = np.asarray(self.data.xmat[pelvis_id], dtype=np.float64).reshape(3, 3)
            pelvis_position = np.asarray(self.data.xpos[pelvis_id], dtype=np.float64)
            geo_reference = {
                "g_ref_world": pelvis_position + pelvis_rotation @ self.decision_readout.data["g_median"],
                "parcel_place_world": center0.copy(),
            }
        cycle_values: dict[str, list[Any]] = {key: [] for key in (
            "sim_time", "root_qpos7", "q29", "right_arm_command7", "grip_command",
            "right_jaw_q", "gray_center_xyz", "step_stats", "parcel_place_seq",
            "assist_attached", "assist_attach_seq",
        )}
        grip_values: list[float] = []
        ik_failed_count = 0
        ik_errors_mm: list[float] = []
        ik_errors_deg: list[float] = []
        target_movement_mm: list[float] = []
        target_movement_deg: list[float] = []
        decision_latency_ms: list[float] = []
        grip_raw_values: list[float] = []
        grip_sent_values: list[float] = []
        prior_hand_pose = None
        shadow_records: list[dict[str, Any]] = []
        shadow_previous = None
        active_arm_command = None
        v4_missing_active = False
        cycle = 0
        stop_status = "complete"
        failure = None
        try:
            while True:
                readout_pending = None
                if self.monitor.stop_episode.is_set():
                    stop_status = "discarded"
                    failure = self.monitor.stop_reason
                    break
                if not self.stdin_closed and sys_stdin_ready():
                    try:
                        console_command = input().strip()
                    except EOFError:
                        self.stdin_closed = True
                        console_command = ""
                    if console_command == "stop":
                        stop_status = "operator_stopped"
                        failure = "operator_stopped"
                        break
                    if console_command:
                        if shlex.split(console_command)[:1] == ["diag"]:
                            print("diag is unavailable while a policy run is active", flush=True)
                        else:
                            self.pending_console_commands.append(console_command)
                if max_cycles is not None and cycle >= max_cycles:
                    stop_status = "cycle_limit"
                    break
                if cycle % self.decision_interval == 0:
                    if self.is_v3:
                        decision_started = time.perf_counter()
                        base, shadow_head_view, pooled_pair = self._v3_condition()
                        q29 = _q29_from_sim(self.model, self.data).astype(np.float64)
                        if self.policy_name == "gc_v3" and prior_hand_pose is not None:
                            p_prev, R_prev = prior_hand_pose
                            p_now, R_now = self._hand_pose_pelvis()
                            zhat = np.r_[
                                R_prev.T @ (p_now - p_prev),
                                Rotation.from_matrix(R_prev.T @ R_now).as_rotvec(),
                                grip_command,
                            ].astype(np.float32)
                            mprev = 1
                        else:
                            zhat = np.zeros(7, dtype=np.float32)
                            mprev = 0
                        decision_index = len(decisions)
                        if self.flow_noise == "gauss":
                            generator = torch.Generator(device=self.device)
                            generator.manual_seed(self.flow_seed + decision_index)
                            initial = torch.randn((1, 50), generator=generator,
                                                  device=self.device, dtype=torch.float32)
                            chunk = self.v3_policy.sample_v3(base, zhat, mprev, initial=initial)
                        else:
                            chunk = self.v3_policy.predict_v3(base, zhat, mprev)
                        if chunk.shape != (5, 10) or not np.all(np.isfinite(chunk)):
                            raise RuntimeError(f"gray v3 action chunk is invalid: {chunk.shape}")
                        wp1 = chunk[0]
                        target = transform_from_absolute(wp1)
                        solution = self.kinematics.ik_right_arm(q29, target)
                        latency = float((time.perf_counter() - decision_started) * 1000.0)
                        decision_latency_ms.append(latency)
                        active_arm_command = np.clip(
                            solution.q_arm7, self.kinematics.arm_lower, self.kinematics.arm_upper,
                        ).astype(np.float64)
                        grip_raw = float(wp1[9])
                        grip_command = float(np.clip(
                            grip_raw, min(self.stroke.closed_rad, self.stroke.open_rad),
                            max(self.stroke.closed_rad, self.stroke.open_rad),
                        ))
                        grip_raw_values.append(grip_raw)
                        grip_sent_values.append(grip_command)
                        grip_values.append(grip_raw)
                        current_transform = self.kinematics.forward(q29)
                        movement_mm = float(np.linalg.norm(
                            target[:3, 3] - current_transform[:3, 3],
                        ) * 1000.0)
                        movement_deg = float(np.degrees(Rotation.from_matrix(
                            current_transform[:3, :3].T @ target[:3, :3],
                        ).magnitude()))
                        target_movement_mm.append(movement_mm)
                        target_movement_deg.append(movement_deg)
                        ik_errors_mm.append(float(solution.position_error_m * 1000.0))
                        ik_errors_deg.append(float(np.degrees(solution.rotation_error_rad)))
                        ik_failed_count += int(bool(solution.failed))
                        decisions.append({
                            "time_s": float(self.data.time - started),
                            "chunk_50": chunk.astype(float).tolist(),
                            "waypoint1": wp1.astype(float).tolist(),
                            "T_goal": target.astype(float).tolist(),
                            "ik_failed": bool(solution.failed),
                            "ik_iterations": int(solution.iterations),
                            "ik_position_error_mm": float(solution.position_error_m * 1000.0),
                            "ik_rotation_error_deg": float(np.degrees(solution.rotation_error_rad)),
                            "target_movement_mm": movement_mm,
                            "target_movement_deg": movement_deg,
                            "grip_raw_rad": grip_raw,
                            "grip_command_sent_rad": grip_command,
                            "diagnostic_closed": grip_raw < float(self.v3_bundle_grip_threshold),
                            "zhat": zhat.astype(float).tolist(), "mprev": mprev,
                            "decision_latency_ms": latency,
                        })
                        readout_boundary = (self.policy_name == "gc_v3" or cycle % 5 == 0)
                        if self.decision_readout is not None and readout_boundary:
                            schedule_index = readout_schedule_count
                            readout_schedule_count += 1
                            if schedule_index % self.readout_every == 0:
                                hand_position, hand_rotation = self._hand_pose_pelvis()
                                hand_pose = np.eye(4, dtype=np.float64)
                                hand_pose[:3, :3] = hand_rotation
                                hand_pose[:3, 3] = hand_position
                                readout_pending = {
                                    "decision_index": len(decisions) - 1,
                                    "decision_number": decision_index,
                                    "time_s": float(self.data.time - started),
                                    "base": base.copy(), "zhat": zhat.copy(), "mprev": int(mprev),
                                    "chunk": chunk.copy(), "hand_pose": hand_pose,
                                    "pooled_pair": pooled_pair.copy(),
                                }
                        if self.record_shadow and cycle % 5 == 0:
                            shadow_previous = self._record_shadow_sample(
                                shadow_records, shadow_previous, cycle=cycle, started=started,
                                head_view_rgb=shadow_head_view, rest92=base[128:220], wp1=wp1,
                                grip_command=grip_command,
                                assist_attached=assist_attached_current,
                            )
                        if self.policy_name == "gc_v3":
                            prior_hand_pose = self._hand_pose_pelvis()
                    elif self.is_v4:
                        decision_started = time.perf_counter()
                        q29 = _q29_from_sim(self.model, self.data).astype(np.float64)
                        base, phase_reading, _normalized_state = self._v4_condition(
                            grip_command < self.v4_policy.phase_theta,
                        )
                        if prior_hand_pose is not None:
                            p_prev, R_prev = prior_hand_pose
                            p_now, R_now = self._hand_pose_pelvis()
                            zhat = np.r_[
                                R_prev.T @ (p_now - p_prev),
                                Rotation.from_matrix(R_prev.T @ R_now).as_rotvec(),
                                grip_command,
                            ].astype(np.float32)
                            mprev = 1
                        else:
                            zhat = np.zeros(7, dtype=np.float32)
                            mprev = 0
                        print(
                            f"H={phase_reading['H']}(fR {phase_reading['f_R']:.3f}) "
                            f"W={int(phase_reading['W'])}(fW {phase_reading['f_W']:.3f}) "
                            f"P4={phase_reading['phase_name']}", flush=True,
                        )
                        decision_index = len(decisions)
                        if phase_reading["P4"] < 0:
                            if not v4_missing_active:
                                print("[gc_v4] warning: P4=MISSING; holding arm and opening Dex1", flush=True)
                            v4_missing_active = True
                            if active_arm_command is None:
                                active_arm_command = q29[self.kinematics.arm_positions].copy()
                            grip_command = float(self.stroke.open_rad)
                            chunk = np.zeros((5, 10), dtype=np.float32)
                            decisions.append({
                                "time_s": float(self.data.time - started), "chunk_50": None,
                                "waypoint1": None, "phase": phase_reading,
                                "missing_hold": True, "ik_failed": None,
                                "grip_command_sent_rad": grip_command,
                                "zhat": zhat.astype(float).tolist(), "mprev": mprev,
                            })
                            prior_hand_pose = self._hand_pose_pelvis()
                        else:
                            v4_missing_active = False
                            chunk = self.v4_policy.predict_v4(base, zhat, mprev)
                            if chunk.shape != (5, 10) or not np.isfinite(chunk).all():
                                raise RuntimeError(f"gray gc_v4 action chunk is invalid: {chunk.shape}")
                            wp1 = chunk[0]
                            target = transform_from_absolute(wp1)
                            solution = self.kinematics.ik_right_arm(q29, target)
                            active_arm_command = np.clip(
                                solution.q_arm7, self.kinematics.arm_lower, self.kinematics.arm_upper,
                            ).astype(np.float64)
                            grip_raw = float(wp1[9])
                            grip_command = float(np.clip(
                                grip_raw, min(self.stroke.closed_rad, self.stroke.open_rad),
                                max(self.stroke.closed_rad, self.stroke.open_rad),
                            ))
                            current_transform = self.kinematics.forward(q29)
                            movement_mm = float(np.linalg.norm(
                                target[:3, 3] - current_transform[:3, 3],
                            ) * 1000.0)
                            movement_deg = float(np.degrees(Rotation.from_matrix(
                                current_transform[:3, :3].T @ target[:3, :3],
                            ).magnitude()))
                            latency = float((time.perf_counter() - decision_started) * 1000.0)
                            decision_latency_ms.append(latency)
                            target_movement_mm.append(movement_mm)
                            target_movement_deg.append(movement_deg)
                            ik_errors_mm.append(float(solution.position_error_m * 1000.0))
                            ik_errors_deg.append(float(np.degrees(solution.rotation_error_rad)))
                            ik_failed_count += int(bool(solution.failed))
                            grip_raw_values.append(grip_raw)
                            grip_sent_values.append(grip_command)
                            grip_values.append(grip_raw)
                            decisions.append({
                                "time_s": float(self.data.time - started),
                                "chunk_50": chunk.astype(float).tolist(),
                                "waypoint1": wp1.astype(float).tolist(),
                                "T_goal": target.astype(float).tolist(),
                                "phase": phase_reading, "missing_hold": False,
                                "ik_failed": bool(solution.failed),
                                "ik_iterations": int(solution.iterations),
                                "ik_position_error_mm": float(solution.position_error_m * 1000.0),
                                "ik_rotation_error_deg": float(np.degrees(solution.rotation_error_rad)),
                                "target_movement_mm": movement_mm, "target_movement_deg": movement_deg,
                                "grip_raw_rad": grip_raw, "grip_command_sent_rad": grip_command,
                                "diagnostic_closed": grip_raw < self.v4_policy.phase_theta,
                                "zhat": zhat.astype(float).tolist(), "mprev": mprev,
                                "decision_latency_ms": latency,
                            })
                            prior_hand_pose = self._hand_pose_pelvis()
                    else:
                        observation = self._observation()
                        q29 = _q29_from_sim(self.model, self.data).astype(np.float64)
                    if not self.is_v3 and not self.is_v4 and self.policy_name == "bc":
                        action, _state = self._bc_action(observation)
                        active_arm_command = action[:7].copy()
                        grip_command = float(action[7])
                        grip_values.append(grip_command)
                        decisions.append({
                            "time_s": float(self.data.time - started),
                            "action_abs_joint7_grip": action.astype(float).tolist(),
                            "grip_command_sent_rad": grip_command,
                            "diagnostic_closed": grip_command <= self.grasp_threshold["theta_median_rad"],
                        })
                    elif not self.is_v3 and not self.is_v4:
                        if prior_hand_pose is None:
                            zhat = np.zeros(7, dtype=np.float32)
                            mprev = 0
                        else:
                            p_prev, R_prev = prior_hand_pose
                            p_now, R_now = self._hand_pose_pelvis()
                            zhat = np.r_[
                                R_prev.T @ (p_now - p_prev),
                                Rotation.from_matrix(R_prev.T @ R_now).as_rotvec(),
                                grip_command,
                            ].astype(np.float32)
                            mprev = 1
                        prediction = _gc_abs_prediction(
                            observation, self.norm, self.calib, self.policy_model, self.device,
                            self.kinematics, q29, zhat, mprev,
                            self.stroke.closed_rad, self.stroke.open_rad,
                        )
                        solution = prediction["solution"]
                        active_arm_command = solution.q_arm7.astype(np.float64).copy()
                        grip_command = float(prediction["grip_command"])
                        current_transform = prediction["current_transform"]
                        target_movement = float(np.linalg.norm(
                            prediction["T_goal"][:3, 3] - current_transform[:3, 3]
                        ) * 1000.0)
                        target_movement_mm.append(target_movement)
                        ik_errors_mm.append(float(solution.position_error_m * 1000.0))
                        ik_errors_deg.append(float(np.degrees(solution.rotation_error_rad)))
                        ik_failed_count += int(bool(solution.failed))
                        grip_values.append(float(prediction["grip_raw"]))
                        decisions.append({
                            "time_s": float(self.data.time - started),
                            "absolute_goal_10": prediction["absolute_goal"].astype(float).tolist(),
                            "T_goal": prediction["T_goal"].astype(float).tolist(),
                            "ik_failed": bool(solution.failed), "ik_iterations": int(solution.iterations),
                            "ik_position_error_mm": float(solution.position_error_m * 1000.0),
                            "ik_rotation_error_deg": float(np.degrees(solution.rotation_error_rad)),
                            "target_movement_mm": target_movement,
                            "zhat": zhat.astype(float).tolist(), "mprev": mprev,
                            "grip_command_sent_rad": grip_command,
                        })
                        prior_hand_pose = self._hand_pose_pelvis()
                    if active_arm_command is None:
                        raise RuntimeError("gray policy did not produce the initial arm command")

                if cycle % self.decision_interval == 0 and decisions:
                    decisions[-1].setdefault("parcel_replaced", False)
                closed = grip_command <= float(self.grasp_threshold["theta_median_rad"])
                transitions += int(closed != last_closed)
                last_closed = closed
                closed_cycles += int(closed)
                elapsed = float(self.data.time - started)
                if closed and close_record is None:
                    finger_center, parcel_center = _finger_center_and_gray_center(
                        self.model, self.data, self.gray_flex_id,
                    )
                    distance = _gray_surface_distance(
                        self.model, self.data, self.finger_geoms, self.gray_flex_id,
                    )
                    close_record = {
                        "time_s": elapsed,
                        "hand_to_parcel_surface_mm": float(distance * 1000.0),
                        "finger_center_to_parcel_center_mm": float(np.linalg.norm(
                            finger_center - parcel_center,
                        ) * 1000.0),
                        "grip_command_rad": grip_command,
                        "diagnostic_threshold_rad": self.grasp_threshold["theta_median_rad"],
                    }
                    close_relative = _gray_relative_position(self.model, self.data, self.gray_flex_id)
                    close_time = float(self.data.time)
                reply, arrays = self.request(
                    "step", arrays={"right_arm_q7": active_arm_command},
                    right_grip_q=grip_command, physics_steps=PHYSICS_STEPS_PER_CYCLE,
                )
                if not reply.get("ok"):
                    if reply.get("reason") == "nan":
                        stop_status, failure = "discarded", "nan"
                        break
                    raise RuntimeError(f"gray step rejected: {reply.get('reason')}")
                assist_attached_current = bool(reply.get("assist_attached", assist_attached_current))
                parcel_center = _gray_center(self.model, self.data, self.gray_flex_id)
                center0, parcel_replaced = _apply_gray_episode_reply(
                    reply, telemetry, started=started, center0=center0,
                    parcel_center=parcel_center, decisions=decisions, events=events,
                )
                if parcel_replaced:
                    success_open_cycles = 0
                    if geo_reference is None and self.decision_readout is not None:
                        pelvis_id = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
                        pelvis_rotation = np.asarray(self.data.xmat[pelvis_id], dtype=np.float64).reshape(3, 3)
                        pelvis_position = np.asarray(self.data.xpos[pelvis_id], dtype=np.float64)
                        g_ref_world = pelvis_position + pelvis_rotation @ self.decision_readout.data["g_median"]
                        geo_reference = {
                            "g_ref_world": g_ref_world,
                            "parcel_place_world": parcel_center.copy(),
                        }
                if readout_pending is not None and readout_stream is not None:
                    try:
                        pelvis_id = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
                        pelvis_rotation = np.asarray(self.data.xmat[pelvis_id], dtype=np.float64).reshape(3, 3)
                        pelvis_position = np.asarray(self.data.xpos[pelvis_id], dtype=np.float64)
                        pad_world = _finger_pad_center_world(self.model, self.data)
                        pad_pelvis = pelvis_rotation.T @ (pad_world - pelvis_position)
                        parcel_pelvis = pelvis_rotation.T @ (parcel_center - pelvis_position)
                        d_vector = pad_pelvis - parcel_pelvis
                        geo_close = None
                        if geo_reference is not None:
                            reference_world = (geo_reference["g_ref_world"]
                                               + parcel_center - geo_reference["parcel_place_world"])
                            pad_relative = pelvis_rotation.T @ (pad_world - reference_world)
                            geo_close = self.decision_readout.geo_close(pad_relative)

                        noise_sampler = None
                        if self.readout_noise:
                            def noise_sampler(seed: int, count: int) -> np.ndarray:
                                generator = torch.Generator(device=self.device)
                                generator.manual_seed(int(seed))
                                initial = torch.randn((count, 50), generator=generator,
                                                      device=self.device, dtype=torch.float32)
                                states = np.repeat(readout_pending["base"][None, :], count, axis=0)
                                previous = np.repeat(readout_pending["zhat"][None, :], count, axis=0)
                                valid = np.full(count, readout_pending["mprev"], dtype=np.float32)
                                return self.v3_policy.sample_v3(
                                    states, previous, valid, initial=initial,
                                )

                        readout_value, readout_line = self.decision_readout.step(
                            t_s=readout_pending["time_s"],
                            action_chunk=readout_pending["chunk"],
                            current_hand_pose=readout_pending["hand_pose"],
                            h=readout_pending["base"][:128],
                            pooled_pair=readout_pending["pooled_pair"],
                            noise_sampler=noise_sampler,
                        )
                        readout_value.update({
                            "d_parcel": {
                                "distance_mm": float(np.linalg.norm(d_vector) * 1000.0),
                                "height_delta_mm": float(d_vector[2] * 1000.0),
                            },
                            "assist_attached": assist_attached_current,
                            "geo_close": geo_close,
                        })
                        if geo_close is None:
                            geo_text = "기준 없음"
                        else:
                            geo_text = (f"{100 * geo_close['close_wp0_ratio']:.0f}%/"
                                        f"{100 * geo_close['close_wp1_ratio']:.0f}% "
                                        f"d={geo_close['nearest_distance_mm']:.1f}mm")
                        readout_line += (
                            f" | d_parcel={readout_value['d_parcel']['distance_mm']:.1f}mm "
                            f"Δz={readout_value['d_parcel']['height_delta_mm']:+.1f}mm "
                            f"assist={'on' if assist_attached_current else 'off'} geo_close={geo_text}"
                        )
                        readout_value["console_line"] = readout_line
                        readout_value["decision_number"] = readout_pending["decision_number"]
                        decisions[readout_pending["decision_index"]]["readout"] = readout_value
                        readout_records.append(readout_value)
                        readout_stream.write(json.dumps(readout_value, ensure_ascii=False,
                                                        allow_nan=False) + "\n")
                        print(readout_line, flush=True)
                    except Exception as exc:
                        readout_failure = {
                            "decision_number": readout_pending["decision_number"],
                            "time_s": readout_pending["time_s"],
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                        decisions[readout_pending["decision_index"]]["readout_error"] = readout_failure["error"]
                        readout_stream.write(json.dumps(readout_failure, ensure_ascii=False,
                                                        allow_nan=False) + "\n")
                        print(f"[decision readout] {readout_failure['error']}", flush=True)
                stats = reply.get("step_stats", {})
                if closed:
                    finger_contacts_max = max(finger_contacts_max, int(
                        stats.get("right_finger_parcel_contact_count_max", 0),
                    ))
                    finger_force_max = max(finger_force_max, float(
                        stats.get("right_finger_parcel_normal_force_max_n", 0.0),
                    ))
                    if close_time is not None and float(reply["sim_time"]) - close_time <= 1.0:
                        relative = _gray_relative_position(self.model, self.data, self.gray_flex_id)
                        slip_max_m = max(slip_max_m, float(np.linalg.norm(relative - close_relative)))
                other_force = float(stats.get("nonfinger_robot_object_normal_force_max_n", 0.0))
                assist_force_max = max(
                    assist_force_max,
                    float(stats.get("grasp_assist_nonpad_contact_normal_force_max_n", 0.0)),
                )
                if other_force > other_force_max:
                    other_force_max = other_force
                    other_force_pair = stats.get("nonfinger_robot_object_geom_pair")
                min_surface = min(min_surface, _gray_surface_distance(
                    self.model, self.data, self.finger_geoms, self.gray_flex_id,
                ))
                if closed and float(parcel_center[2] - center0[2]) >= LIFT_THRESHOLD_M:
                    if events["grasp"] is None:
                        events["grasp"] = float(reply["sim_time"] - started)
                above, inside, _ = _box_classification_v2(self.model, self.data, parcel_center)
                if above and events["transport"] is None:
                    events["transport"] = float(reply["sim_time"] - started)
                if inside and not closed:
                    success_open_cycles += 1
                    if events["success"] is None and success_open_cycles >= round(
                        SUCCESS_OPEN_SECONDS / 0.04,
                    ):
                        events["success"] = float(reply["sim_time"] - started)
                else:
                    success_open_cycles = 0
                q29_after = _q29_from_sim(self.model, self.data)
                jaw_id = int(mj.mj_name2id(
                    self.model, mj.mjtObj.mjOBJ_JOINT, "right_dex1_finger_joint_1",
                ))
                jaw_q = float(self.data.qpos[int(self.model.jnt_qposadr[jaw_id])])
                cycle_values["sim_time"].append(float(reply["sim_time"]))
                cycle_values["root_qpos7"].append(self.data.qpos[:7].copy())
                cycle_values["q29"].append(q29_after.copy())
                cycle_values["right_arm_command7"].append(np.asarray(active_arm_command).copy())
                cycle_values["grip_command"].append(grip_command)
                cycle_values["right_jaw_q"].append(jaw_q)
                cycle_values["gray_center_xyz"].append(parcel_center.copy())
                cycle_values["parcel_place_seq"].append(int(reply.get("parcel_place_seq", 0)))
                cycle_values["assist_attached"].append(bool(reply.get("assist_attached", False)))
                cycle_values["assist_attach_seq"].append(int(reply.get("assist_attach_seq", 0)))
                cycle_values["step_stats"].append([
                    float(stats.get("right_finger_parcel_contact_count_max", 0)),
                    float(stats.get("right_finger_parcel_normal_force_max_n", 0.0)),
                    other_force, float(stats.get("pelvis_z_min_m", self.data.qpos[2])),
                    float(stats.get("pelvis_z_max_m", self.data.qpos[2])),
                    float(stats.get("grasp_assist_nonpad_contact_normal_force_max_n", 0.0)),
                    float(stats.get("grasp_assist_tracking_error_max_mm", 0.0)),
                ])
                cycle += 1
                if events["success"] is not None:
                    break
        except KeyboardInterrupt:
            stop_status, failure = "operator_stopped", "operator_stopped"
        except Exception as exc:
            stop_status, failure = "error", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if readout_stream is not None:
                readout_stream.close()
            if self.active:
                try:
                    self.request("end")
                except (zmq.ZMQError, OSError):
                    pass
                self.active = False
            if self.record_shadow:
                try:
                    self._save_shadow_samples(
                        shadow_records, status=stop_status, failure=failure, run_number=run_number,
                    )
                except Exception as exc:
                    print(f"[shadow] could not save/report shadow inputs: {type(exc).__name__}: {exc}",
                          flush=True)
        if failure is None and events["success"] is None and stop_status == "complete":
            if events["grasp"] is None:
                failure = "no_grasp"
            elif events["transport"] is None:
                failure = "no_transport"
        readout_summary = None
        if readout_records:
            def maximum_record(path: tuple[str, ...]) -> dict | None:
                selected = []
                for record in readout_records:
                    value: Any = record
                    for key in path:
                        if not isinstance(value, dict):
                            value = None
                            break
                        value = value.get(key)
                    if value is not None and np.isfinite(float(value)):
                        selected.append((float(value), record))
                if not selected:
                    return None
                value, record = max(selected, key=lambda item: item[0])
                return {"value": value, "time_s": record["t_s"],
                        "console_line": record["console_line"]}

            closest = min(readout_records, key=lambda item: item["d_parcel"]["distance_mm"])
            theta = float(self.decision_readout.data["theta"])
            first_planned_close = next((item for item in readout_records if item["close_k"] >= 0), None)
            first_chunk0_close = next((item for item in readout_records
                                       if item["wp_grip"][0] < theta), None)
            delayed = sum(1 for item in readout_records if 1 <= item["close_k"] <= 4)
            deterministic_open_with_noise_close = sum(
                1 for item in readout_records
                if item["noise_close"] is not None
                and item["noise_close"]["closed_count"] > 0
                and item["wp_grip"][0] >= theta
            )
            geo_ready_but_open = sum(
                1 for item in readout_records
                if item["geo_close"] is not None
                and item["geo_close"]["close_wp0_ratio"] >= 0.5
                and item["wp_grip"][0] >= theta
            )
            geo_far = sum(
                1 for item in readout_records
                if item["geo_close"] is not None
                and item["geo_close"]["close_wp0_ratio"] < 0.2
            )
            interpretations = []
            if geo_ready_but_open:
                interpretations.append("잡기 위치인데 정책이 닫지 않음(입력 인식)")
            if geo_far:
                interpretations.append("아직 시연이 닫던 위치까지 오지 않음")
            if delayed and first_chunk0_close is None:
                interpretations.append("닫기를 계획만 하고 미룸")
            if deterministic_open_with_noise_close:
                interpretations.append("섞인 분포에서 결정적 샘플이 중간값을 냄")
            readout_summary = {
                "count": len(readout_records),
                "jsonl": str(readout_file),
                "minimum_d_parcel": {
                    "distance_mm": closest["d_parcel"]["distance_mm"],
                    "time_s": closest["t_s"], "console_line": closest["console_line"],
                },
                "demo_close_max": {
                    name: maximum_record(("demo_close", name)) for name in
                    ("now_wp0_ratio", "now_wp1_ratio")
                } | {"target_wp0_ratio": maximum_record(("target_graph", "close_wp0_ratio"))},
                "geo_close_max": {
                    name: maximum_record(("geo_close", name)) for name in
                    ("close_wp0_ratio", "close_wp1_ratio")
                },
                "noise_close_max": maximum_record(("noise_close", "closed_count")),
                "first_close_k_time_s": None if first_planned_close is None else first_planned_close["t_s"],
                "first_chunk0_close_time_s": None if first_chunk0_close is None else first_chunk0_close["t_s"],
                "close_at_waypoint_1_to_4_count": delayed,
                "geo_ready_but_chunk0_open_count": geo_ready_but_open,
                "geo_below_20_percent_count": geo_far,
                "noise_closed_but_deterministic_chunk0_open_count": deterministic_open_with_noise_close,
                "fixed_readings": interpretations,
            }
        result = {
            "stage": "gray_policy_walk", "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "scene": "gray", "policy": self.policy_name,
            "checkpoint": str(self.checkpoint), "calib": self.calib, "seed": self.seed,
            "grasp_assist": self.run_record.get("grasp_assist", {"enabled": False}),
            "status": stop_status, "episode_index": self.seed,
            "cycles": len(cycle_values["sim_time"]), "physics_steps": len(cycle_values["sim_time"]) * PHYSICS_STEPS_PER_CYCLE,
            "simulated_seconds": float(self.data.time - started), "event_times_s": events,
            "grasp_reached": events["grasp"] is not None,
            "transport_reached": events["transport"] is not None,
            "success": events["success"] is not None, "failure_cause": failure,
            "closed_threshold_rad": self.grasp_threshold["theta_median_rad"],
            "first_close": close_record, "right_finger_parcel_contact_count_max": finger_contacts_max,
            "right_finger_parcel_normal_force_max_n": finger_force_max,
            "closed_relative_slip_1s_mm": float(slip_max_m * 1000.0),
            "episode_min_hand_parcel_surface_distance_mm": float(min_surface * 1000.0),
            "nonfinger_robot_object_normal_force_max_n": other_force_max,
            "nonfinger_robot_object_geom_pair": other_force_pair,
            "parcel_replacement_count": telemetry.place_count,
            "grasp_assist_attach_count": telemetry.attach_count,
            "grasp_assist_attached_duration_s": telemetry.attached_duration_s,
            "grasp_assist_first_attach_time_s": telemetry.first_attach_time_s,
            "grasp_assist_nonpad_contact_normal_force_max_n": assist_force_max,
            "policy_grip_output_p50_rad": _finite_percentiles(grip_values, (50,))["p50"],
            "policy_grip_output_min_rad": min(grip_values) if grip_values else None,
            "closed_decision_fraction": closed_cycles / max(1, len(cycle_values["sim_time"])),
            "gripper_open_close_transition_count": transitions,
            "ik_failure_count": ik_failed_count if self.is_v3 or self.is_v4 or self.policy_name == "gc_abs" else None,
            "ik_failure_rate": (ik_failed_count / len(decisions)
                                if (self.is_v3 or self.is_v4 or self.policy_name == "gc_abs") and decisions else None),
            "ik_position_error_mm_p50": _finite_percentiles(ik_errors_mm)["p50"] if self.is_v3 or self.is_v4 else None,
            "ik_position_error_mm_p90": _finite_percentiles(ik_errors_mm)["p90"] if self.is_v3 or self.is_v4 else None,
            "ik_rotation_error_deg_p50": _finite_percentiles(ik_errors_deg)["p50"] if self.is_v3 or self.is_v4 else None,
            "ik_rotation_error_deg_p90": _finite_percentiles(ik_errors_deg)["p90"] if self.is_v3 or self.is_v4 else None,
            "target_movement_mm_p50": _finite_percentiles(target_movement_mm)["p50"] if self.is_v3 or self.is_v4 else None,
            "target_movement_mm_p90": _finite_percentiles(target_movement_mm)["p90"] if self.is_v3 or self.is_v4 else None,
            "target_movement_deg_p50": _finite_percentiles(target_movement_deg)["p50"] if self.is_v3 or self.is_v4 else None,
            "target_movement_deg_p90": _finite_percentiles(target_movement_deg)["p90"] if self.is_v3 or self.is_v4 else None,
            "decision_latency_ms_p50": _finite_percentiles(decision_latency_ms)["p50"] if self.is_v3 or self.is_v4 else None,
            "decision_latency_ms_p90": _finite_percentiles(decision_latency_ms)["p90"] if self.is_v3 or self.is_v4 else None,
            "grip_raw_min_rad": min(grip_raw_values) if grip_raw_values else None,
            "grip_raw_max_rad": max(grip_raw_values) if grip_raw_values else None,
            "grip_sent_min_rad": min(grip_sent_values) if grip_sent_values else None,
            "grip_sent_max_rad": max(grip_sent_values) if grip_sent_values else None,
            "gc_ik_failure_count": ik_failed_count if self.policy_name in ("gc_abs", "gc_v3", "gc_v4") else None,
            "gc_ik_failure_rate": (ik_failed_count / len(decisions)
                                   if self.policy_name in ("gc_abs", "gc_v3", "gc_v4") and decisions else None),
            "gc_ik_position_error_mm_p50": _finite_percentiles(ik_errors_mm)["p50"]
            if self.policy_name in ("gc_abs", "gc_v3", "gc_v4") else None,
            "gc_ik_position_error_mm_p90": _finite_percentiles(ik_errors_mm)["p90"]
            if self.policy_name in ("gc_abs", "gc_v3", "gc_v4") else None,
            "gc_ik_rotation_error_deg_p50": _finite_percentiles(ik_errors_deg)["p50"]
            if self.policy_name in ("gc_abs", "gc_v3", "gc_v4") else None,
            "gc_ik_rotation_error_deg_p90": _finite_percentiles(ik_errors_deg)["p90"]
            if self.policy_name in ("gc_abs", "gc_v3", "gc_v4") else None,
            "gc_target_movement_mm_p50": _finite_percentiles(target_movement_mm)["p50"]
            if self.policy_name in ("gc_abs", "gc_v3", "gc_v4") else None,
            "gc_decision_count": len(decisions),
            "decision_count": len(decisions),
            "decision_readout": readout_summary,
            "begin_pelvis_xyz_m": begin_pelvis_xyz.tolist(),
            "begin_contacts": _contact_names(before, arrays),
            "wall_time_s": float(time.perf_counter() - wall_started),
        }
        stem = f"episode_{self.seed}_r{run_number:02d}"
        write_json_atomic(self.run_dir / f"{stem}_decisions.json", {
            "scene": "gray", "policy": self.policy_name, "checkpoint": str(self.checkpoint),
            "calib": self.calib, "seed": self.seed,
            "head_calib": "none" if self.is_v3 else None,
            "head_cam_calib": self.head_camera_renderer.metadata,
            "v3_bundle": str(self.v3_bundle) if self.is_v3 else None,
            "phase_rules": str(V3_POLICY_ROOT / "phase_v4/rules") if self.is_v4 else None,
            "decisions": decisions,
        })
        _atomic_npz(self.run_dir / f"{stem}_cycles.npz", **{
            key: np.asarray(value) for key, value in cycle_values.items()
        })
        write_json_atomic(self.run_dir / f"{stem}.json", result)
        print(
            f"gray seed={self.seed} policy={self.policy_name} status={stop_status} "
            f"cycles={result['cycles']} grasp={result['grasp_reached']} "
            f"transport={result['transport_reached']} success={result['success']} "
            f"failure={failure}", flush=True,
        )
        torch.cuda.empty_cache()

    def release(self) -> None:
        payload, _ = self.request("release", duration_s=3.0)
        print("release started" if payload.get("ok") else f"release rejected: {payload.get('reason')}", flush=True)

    def close(self) -> None:
        if self.closed:
            return
        if self.active:
            try:
                self.request("end")
            except (zmq.ZMQError, OSError):
                pass
        self.monitor.close()
        try:
            self.head_camera_renderer.close()
            self.renderer.close()
            self.socket.close(0)
            torch.cuda.empty_cache()
        finally:
            self.closed = True


def sys_stdin_ready() -> bool:
    import sys

    try:
        return bool(select.select([sys.stdin], [], [], 0)[0])
    except (OSError, ValueError):
        return False


def _report(root: Path, out: Path) -> None:
    episodes = []
    runs = []
    for path in sorted(root.rglob("run.json")):
        runs.append(json.loads(path.read_text(encoding="utf-8")))
    for path in sorted(root.rglob("episode_*_r*.json")):
        if path.name.endswith("_decisions.json"):
            continue
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("scene") == "gray":
            episodes.append(value)
    episodes.sort(key=lambda item: (str(item.get("created_at", "")), int(item.get("seed", -1))))
    headers = (
        "seed", "policy", "checkpoint", "calib", "status", "cycles", "grasp", "transport",
        "success", "failure", "close surface mm", "close center mm", "finger contacts max",
        "finger force max N", "closed slip 1s mm", "min hand surface mm", "IK fail rate",
        "target movement p50 mm", "decision latency p50 ms", "decision latency p90 ms",
        "gripper transitions", "F5 re-places", "assist attachments", "assist attached s",
        "first assist s", "assist nonpad force N", "wall s",
    )
    lines = ["# BOOST sim 평가 — gray parcel walk 추론", "", f"결과 root: `{root}`", "",
             "| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for item in episodes:
        close = item.get("first_close") or {}
        values = (
            item.get("seed"), item.get("policy"), item.get("checkpoint"), item.get("calib"),
            item.get("status"), item.get("cycles"), item.get("grasp_reached"),
            item.get("transport_reached"), item.get("success"), item.get("failure_cause"),
            close.get("hand_to_parcel_surface_mm"), close.get("finger_center_to_parcel_center_mm"),
            item.get("right_finger_parcel_contact_count_max"),
            item.get("right_finger_parcel_normal_force_max_n"),
            item.get("closed_relative_slip_1s_mm"),
            item.get("episode_min_hand_parcel_surface_distance_mm"),
            item.get("ik_failure_rate", item.get("gc_ik_failure_rate")),
            item.get("target_movement_mm_p50", item.get("gc_target_movement_mm_p50")),
            item.get("decision_latency_ms_p50"), item.get("decision_latency_ms_p90"),
            item.get("gripper_open_close_transition_count"), item.get("parcel_replacement_count"),
            item.get("grasp_assist_attach_count"), item.get("grasp_assist_attached_duration_s"),
            item.get("grasp_assist_first_attach_time_s"),
            item.get("grasp_assist_nonpad_contact_normal_force_max_n"), item.get("wall_time_s"),
        )
        lines.append("| " + " | ".join("—" if value is None else str(value) for value in values) + " |")
    lines += ["", "## 정책별 결과", "", "| policy | runs | grasp | transport | success | failure causes |", "|---|---:|---:|---:|---:|---|"]
    for policy in ("bc", "gc_abs", "bc_v3", "gc_v3"):
        selected = [item for item in episodes if item.get("policy") == policy]
        causes: dict[str, int] = {}
        for item in selected:
            cause = item.get("failure_cause")
            if cause:
                causes[str(cause)] = causes.get(str(cause), 0) + 1
        lines.append(
            f"| {policy} | {len(selected)} | {sum(bool(x.get('grasp_reached')) for x in selected)} "
            f"| {sum(bool(x.get('transport_reached')) for x in selected)} "
            f"| {sum(bool(x.get('success')) for x in selected)} "
            f"| `{json.dumps(causes, sort_keys=True)}` |"
        )
    metrics = (
        ("first close surface distance mm", lambda x: (x.get("first_close") or {}).get("hand_to_parcel_surface_mm")),
        ("first close center distance mm", lambda x: (x.get("first_close") or {}).get("finger_center_to_parcel_center_mm")),
        ("finger contact max", lambda x: x.get("right_finger_parcel_contact_count_max")),
        ("finger normal force max N", lambda x: x.get("right_finger_parcel_normal_force_max_n")),
        ("closed relative slip 1s mm", lambda x: x.get("closed_relative_slip_1s_mm")),
        ("episode minimum surface distance mm", lambda x: x.get("episode_min_hand_parcel_surface_distance_mm")),
        ("GC IK failure rate", lambda x: x.get("gc_ik_failure_rate")),
        ("GC target movement p50 mm", lambda x: x.get("gc_target_movement_mm_p50")),
        ("v3 target movement p50 mm", lambda x: x.get("target_movement_mm_p50")),
        ("v3 decision latency ms", lambda x: x.get("decision_latency_ms_p50")),
        ("wall time s", lambda x: x.get("wall_time_s")),
    )
    lines += ["", "## 요약 p50 / p90", "", "| metric | p50 | p90 | n |", "|---|---:|---:|---:|"]
    for name, getter in metrics:
        values = [float(value) for item in episodes if (value := getter(item)) is not None]
        result = _finite_percentiles(values)
        lines.append(f"| {name} | {result['p50']} | {result['p90']} | {result['count']} |")
    lines += ["", "## 접촉·입력 설정", ""]
    for record in runs:
        config = record.get("contact_configuration", {})
        lines.append(
            f"- seed={record.get('seed')}; policy={record.get('policy')}; checkpoint=`{record.get('checkpoint')}`; "
            f"calib={record.get('calib')}; model_signature=`{record.get('model_signature')}`; "
            f"input equality={record.get('input_equality', {}).get('pass')}; "
            f"GC abs equality={(record.get('gc_abs_equivalence') or {}).get('pass')}; "
            f"v3 checks={(record.get('v3_startup_checks') or {}).get('pass')}; "
            f"head calib={record.get('head_calib')}; "
            f"grasp_assist=`{json.dumps(record.get('grasp_assist', {}), sort_keys=True)}`; "
            f"contact profile={config.get('profile')}; mutated={config.get('mutated')}; "
            f"contact config=`{json.dumps(config, sort_keys=True)}`"
        )
    lines += [
        "", "## v3 시작 점검", "",
        "| policy | V1 byte-equal rows | V1 max diff | V2 position max mm | V2 rotation max deg | V2 grip max rad | V3 max diff | V4 max diff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    v3_runs = [record for record in runs if record.get("policy") in ("bc_v3", "gc_v3")]
    for record in v3_runs:
        checks = record.get("v3_startup_checks") or {}
        v1_rows = (checks.get("V1_head_view") or {}).get("rows", [])
        v1_equal = sum(bool(row.get("byte_equal")) for row in v1_rows)
        v1_diff = max((int(row.get("max_abs_difference", 0)) for row in v1_rows), default=None)
        v2 = checks.get("V2_real_path") or {}
        v3 = checks.get("V3_sim_rest") or {}
        v4 = checks.get("V4_condition") or {}
        lines.append(
            f"| {record.get('policy')} | {v1_equal}/{len(v1_rows)} | {v1_diff} "
            f"| {v2.get('max_position_mm')} | {v2.get('max_rotation_deg')} "
            f"| {v2.get('max_grip_error_rad')} | {v3.get('max_abs_difference')} "
            f"| {v4.get('max_abs_difference')} |"
        )
    lines += ["", "## v3 smoke 진단", "", "| policy | decisions | IK failures | target movement p50 mm | latency p50 ms | latency p90 ms | grip raw min rad | grip raw max rad |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    v3_episodes = [item for item in episodes if item.get("policy") in ("bc_v3", "gc_v3")]
    for item in v3_episodes:
        lines.append(
            f"| {item.get('policy')} | {item.get('decision_count')} | {item.get('ik_failure_count')} "
            f"| {item.get('target_movement_mm_p50')} | {item.get('decision_latency_ms_p50')} "
            f"| {item.get('decision_latency_ms_p90')} | {item.get('grip_raw_min_rad')} "
            f"| {item.get('grip_raw_max_rad')} |"
        )
    if not v3_episodes:
        lines.append("| smoke 미실행 | — | — | — | — | — | — | — |")
    lines += [
        "", "## 부록: 수정한 오류", "",
        "- V4 첫 검사에서 임베딩 cache 대신 원본 wrist JPEG를 다시 인코딩해 비교하여 max 차이 0.00561773777이 발생했다. 같은 train 행의 저장된 emb pooled 값을 사용하도록 고친 뒤 BC v3와 GC v3 모두 max 차이 9.53674316e-7로 통과했다.",
        "- 첫 standalone 검사 실행이 v3 번들의 HF dynamic-module 경로에 Python bytecode를 생성해 bundle manifest를 불일치시켰다. 이번 실행에서 생성된 두 `.pyc`만 제거했고 `client-gray`에 `PYTHONDONTWRITEBYTECODE=1`을 설정했다. 이후 `verify_bundle` 통과를 확인했다.",
    ]
    lines += ["", "## Health samples", "", "| run | samples | GPU max °C | GPU memory max MiB | RSS max bytes | auto-stop |", "|---|---:|---:|---:|---:|---|"]
    for record in runs:
        run_path = next((path for path in root.rglob("run.json")
                         if json.loads(path.read_text(encoding="utf-8")).get("created_at") == record.get("created_at")), None)
        health_path = run_path.parent / "health.csv" if run_path else None
        rows = []
        if health_path is not None and health_path.is_file():
            with health_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        def maximum(field: str):
            values = [int(row[field]) for row in rows if row.get(field, "").isdigit()]
            return max(values) if values else None
        stops = any(row.get("auto_stop") == "1" for row in rows)
        lines.append(
            f"| {record.get('created_at')} | {len(rows)} | {maximum('gpu_temperature_c')} "
            f"| {maximum('gpu_memory_used_mib')} | {maximum('rss_bytes')} | {stops} |"
        )
    lines.append("")
    report_text = "\n".join(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_text, encoding="utf-8")
    GRAY_V3_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    GRAY_V3_REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(out)


def main(args) -> int:
    record_shadow = bool(getattr(args, "record_shadow", False))
    if record_shadow and args.policy != "bc_v3":
        raise ValueError("--record-shadow is allowed only with --policy bc_v3")
    if getattr(args, "diag_only", False):
        if args.policy not in ("bc_v3", "gc_v3"):
            raise ValueError("--diag-only requires --policy bc_v3 or gc_v3")
        diag_kind = getattr(args, "diag_kind", None)
        if diag_kind == "region":
            from boost.sim.mujoco.gc_walk_gray_region import run_region_diag_only

            run_region_diag_only(
                endpoint=args.endpoint, policy_name=args.policy,
                label=getattr(args, "label", None) or "current",
                head_cam_calib=getattr(args, "head_cam_calib", "auto"),
            )
        elif diag_kind == "phase":
            if args.calib != "mean_shift":
                raise ValueError("--diag-kind phase uses the specified mean_shift state")
            run_phase_diag_only(
                endpoint=args.endpoint, policy_name=args.policy,
                label=getattr(args, "label", None) or "current",
                head_cam_calib=getattr(args, "head_cam_calib", "auto"),
            )
        else:
            from boost.perception.policy_learning.v3_gap_diag import run_diag_only

            run_diag_only(
                endpoint=args.endpoint, policy_name=args.policy, calib=args.calib,
                label=getattr(args, "label", None) or "current_pose",
                k=int(getattr(args, "k", 20)),
                head_cam_calib=getattr(args, "head_cam_calib", "auto"),
            )
        return 0
    checkpoint = args.checkpoint
    if checkpoint is None:
        if args.policy == "bc_v3":
            checkpoint = V3_POLICY_ROOT / "bc/ema_100000.pt"
        elif args.policy == "gc_v3":
            checkpoint = V3_POLICY_ROOT / "gc/ema_100000.pt"
        elif args.policy == "gc_v4":
            checkpoint = V3_POLICY_ROOT / "phase_v4/gc/ema_100000.pt"
        elif args.policy == "bc":
            checkpoint = NORM_PATH.parent / "bc/ema_100000.pt"
        else:
            gc_dir = NORM_PATH.parent / "gc_abs"
            candidates = sorted(gc_dir.glob("ema_100000.pt"))
            if not candidates:
                candidates = sorted(gc_dir.glob("*100000*.pt"))
            if not candidates:
                raise FileNotFoundError(f"no 100k EMA checkpoint in {gc_dir}")
            checkpoint = candidates[0]
    client = GrayClient(
        args.endpoint, policy=args.policy, checkpoint_path=checkpoint,
        calib=args.calib, v3_bundle_path=getattr(args, "v3_bundle", None) or V3_BUNDLE_ROOT,
        head_cam_calib=getattr(args, "head_cam_calib", "auto"),
        record_shadow=record_shadow,
        readout_every=(args.readout_every if args.policy in ("bc_v3", "gc_v3") else 0),
        readout_noise=(args.readout_noise == "on"),
        flow_noise=args.flow_noise, flow_seed=args.flow_seed,
    )
    try:
        commands = "check | run [--yes] [--max-cycles N] | release | quit"
        if client.is_v3:
            commands = ("check | diag [--label NAME] [--k 20] | diag-phase [--label NAME] | "
                        "diag-region [--label NAME] | "
                        "run [--yes] [--max-cycles N] | release | quit")
        print(f"Commands: {commands}", flush=True)
        print("The run command has no default duration limit; type stop to end it.", flush=True)
        while True:
            if client.pending_console_commands:
                line = client.pending_console_commands.pop(0)
            else:
                try:
                    line = input("gray-walk> ")
                except EOFError:
                    break
            command = shlex.split(line)
            if not command:
                continue
            if command[0] == "check":
                client.check()
            elif command[0] == "diag":
                if not client.is_v3:
                    print("diag is available only for BC v3 or GC v3 clients", flush=True)
                    continue
                import argparse

                parser = argparse.ArgumentParser(prog="diag", add_help=False)
                parser.add_argument("--label", default="sample")
                parser.add_argument("--k", type=int, default=20)
                options = parser.parse_args(command[1:])
                if options.k <= 0:
                    raise ValueError("--k must be positive")
                client.diagnose_snapshot(options.label, options.k)
            elif command[0] == "diag-phase":
                if not client.is_v3:
                    print("diag-phase is available only for BC v3 or GC v3 clients", flush=True)
                    continue
                import argparse

                parser = argparse.ArgumentParser(prog="diag-phase", add_help=False)
                parser.add_argument("--label", default="current")
                options = parser.parse_args(command[1:])
                client.diagnose_phase_snapshot(options.label)
            elif command[0] == "diag-region":
                if not client.is_v3:
                    print("diag-region is available only for BC v3 or GC v3 clients", flush=True)
                    continue
                import argparse

                parser = argparse.ArgumentParser(prog="diag-region", add_help=False)
                parser.add_argument("--label", default="current")
                options = parser.parse_args(command[1:])
                client.diagnose_region_snapshot(options.label)
            elif command[0] == "release":
                client.release()
            elif command[0] == "quit":
                if client.active:
                    client.request("end")
                    client.active = False
                break
            elif command[0] == "run":
                import argparse

                parser = argparse.ArgumentParser(prog="run", add_help=False)
                parser.add_argument("--yes", action="store_true")
                parser.add_argument("--max-cycles", type=int, default=None)
                options = parser.parse_args(command[1:])
                if options.max_cycles is not None and options.max_cycles <= 0:
                    raise ValueError("--max-cycles must be positive")
                client._run_episode(options.yes, options.max_cycles)
                if client.monitor.stop_episode.is_set():
                    print(f"GPU health monitor requested stop: {client.monitor.stop_reason}", flush=True)
                    break
            else:
                print(f"Commands: {commands}", flush=True)
    finally:
        client.close()
    return 0
