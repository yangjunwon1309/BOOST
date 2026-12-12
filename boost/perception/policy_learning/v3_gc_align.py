"""Pair sim and real gray head views, then align the GC head to the real view."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import torch
from torch.nn import functional as F

from boost.perception.dataset_config import ANALYSIS_ROOT
from boost.perception.policy_learning import v3_stages as stages
from boost.perception.policy_learning.common import PolicyLearningError, read_json
from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField
from boost.perception.policy_learning.ik import G1Dex1Model
from boost.perception.policy_learning.v3_common import MODEL_ROOT, finish_stage, json_once, stage_start
from boost.perception.policy_learning.v3_head import HeadTokenPool, head_view_from_rgb, token_grid_affine_crop, tokens_from_views


V3_ROOT = stages.V3_ROOT
ROWS = stages.ROWS
V2_ROOT = stages.V2_ROOT
V1_ROOT = stages.V1_ROOT
HEAD_VIEWS = stages.HEAD_VIEWS
HEAD_FRAMES = stages.HEAD_FRAMES
HEAD_ROW_FRAME = stages.HEAD_ROW_FRAME
REAL_TOKEN_SUMMARY = stages.HEAD_TOKENS_SUMMARY
CALIBRATION = V3_ROOT / "head_cam_calib.json"
ALIGN_REF = V3_ROOT / "align_ref_v2.json"
ORIG_CKPT = V3_ROOT / "gc/ema_100000.pt"
SPLIT_PATH = V1_ROOT / "split.json"
CHECK_BASELINE = V3_ROOT / "check_v3/summary.json"
SIM_VIEWS_DIR = V3_ROOT / "head_cache_sim"
SIM_TOKENS_DIR = V3_ROOT / "head_tokens_sim"
GC_ALIGN_DIR = V3_ROOT / "gc_align"
CHECK_DIR = V3_ROOT / "check_gc_align"
CONTACT_SHEET = ANALYSIS_ROOT / "sim_pair_v3/contact_sheet.png"
REPORT = Path(__file__).resolve().parents[3] / "docs/reports/boost_gray_v3_gc_align.md"
CONTACT_PREVIEW = ANALYSIS_ROOT / "sim_pair_v3/contact_sheet_preview.png"
TABLE_DZ = 0.00997
STEPS = 25_000
BATCH = 256
ALIGN_BATCH = 64
CHECKPOINTS = (5_000, 10_000, 15_000, 20_000, 25_000)
cv2.setNumThreads(1)
IMPLEMENTATION_ERRORS = [
    "Before stage execution, matched GC alignment label shape to the existing 65-slot labels (64 candidates plus the existing MAP slot); no prior artifacts were modified.",
    "sim_views publish attempt 1: the SSD contact-sheet parent was missing; added parent creation and recovered the completed local frame cache without rerendering.",
    "sim_views publish attempt 2: os.replace cannot cross the internal and SSD filesystems; added SSD-local temporary copy plus atomic rename and completed recovery without rerendering.",
]
IMPLEMENTATION_ERRORS_V2: list[str] = [
    "G1 preflight initially recomputed robot FK for phase-0/phase-2 targets, which depend only on the fixed root pose; narrowed FK to phase 1 and resumed before any v2 outputs were published.",
    "G1 first reported 100% phase-0 outside-table because parcel half extents were measured from the box origin; changed v2 extents to be centered on the parcel spawn center and kept world-XY/table-frame and box-frame extents separate.",
    "sim_tokens_v2 initially labeled its summary stage as sim_tokens; corrected the metadata and done-marker hash without rerunning token encoding.",
    "gc_align_v2 attempt 1 was systemd-oomd killed after loading both 5.82 GB token caches into pinned host memory; v2 now reads both caches through read-only memmaps and gathers only each batch, preserving token values and training loss.",
    "gc_align_v2 training completed 15,000 steps and wrote all five checkpoints, but finalization initially targeted the v1 summary path; corrected it to use the active settings train directory and recovered v2 bookkeeping without rerunning training.",
]


@dataclass(frozen=True)
class GCAlignSettings:
    version: str
    views_dir: Path
    tokens_dir: Path
    train_dir: Path
    check_dir: Path
    contact_sheet: Path
    contact_preview: Path
    report: Path
    views_stage: str
    tokens_stage: str
    train_stage: str
    check_stage: str
    start_checkpoint: Path
    steps: int
    checkpoints: tuple[int, ...]
    root_qpos7: tuple[float, ...] | None = None
    root_source: dict | None = None


V1_SETTINGS = GCAlignSettings(
    version="v1", views_dir=SIM_VIEWS_DIR, tokens_dir=SIM_TOKENS_DIR,
    train_dir=GC_ALIGN_DIR, check_dir=CHECK_DIR, contact_sheet=CONTACT_SHEET,
    contact_preview=CONTACT_PREVIEW, report=REPORT,
    views_stage="sim_views", tokens_stage="sim_tokens", train_stage="gc_align",
    check_stage="check_gc_align", start_checkpoint=ORIG_CKPT,
    steps=STEPS, checkpoints=CHECKPOINTS,
)


V2_SETTINGS = GCAlignSettings(
    version="v2", views_dir=V3_ROOT / "head_cache_sim_v2",
    tokens_dir=V3_ROOT / "head_tokens_sim_v2", train_dir=V3_ROOT / "gc_align_v2",
    check_dir=V3_ROOT / "check_gc_align_v2",
    contact_sheet=ANALYSIS_ROOT / "sim_pair_v3/contact_sheet_v2.png",
    contact_preview=ANALYSIS_ROOT / "sim_pair_v3/contact_sheet_v2_preview.png",
    report=Path(__file__).resolve().parents[3] / "docs/reports/boost_gray_v3_gc_align_v2.md",
    views_stage="sim_views_v2", tokens_stage="sim_tokens_v2",
    train_stage="gc_align_v2", check_stage="check_gc_align_v2",
    start_checkpoint=ORIG_CKPT, steps=15_000,
    checkpoints=(5_000, 7_500, 10_000, 12_500, 15_000),
)


def _latest_root_pose_source() -> tuple[tuple[float, ...], dict, list[Path]]:
    root = ANALYSIS_ROOT / "gc_walk_gray"
    candidates = []
    if not root.is_dir():
        raise PolicyLearningError(f"gray walk analysis directory is missing: {root}")
    for run_path in root.glob("*/run.json"):
        try:
            run = read_json(run_path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if str(run.get("scene", "")).lower() != "gray":
            continue
        run_dir = run_path.parent
        for cycles_path in run_dir.glob("*_cycles.npz"):
            try:
                with np.load(cycles_path, allow_pickle=False) as values:
                    if "root_qpos7" not in values.files:
                        continue
                    qpos = np.asarray(values["root_qpos7"], dtype=np.float64)
                if qpos.ndim != 2 or qpos.shape[1] != 7 or not len(qpos):
                    continue
                first = qpos[0]
                if not np.isfinite(first).all() or np.linalg.norm(first[3:]) < 1e-8:
                    continue
            except (OSError, ValueError, KeyError):
                continue
            # Folder mtime matches the run recency when names are not sortable timestamps.
            candidates.append((run_dir.stat().st_mtime_ns, run_path, cycles_path, first.copy(), run))
    if not candidates:
        raise PolicyLearningError(f"no gray run with a valid root_qpos7 cycle was found under {root}")
    _mtime, run_path, cycles_path, qpos, run = max(candidates, key=lambda item: (item[0], str(item[1])))
    source = {"run_json": str(run_path), "cycles_npz": str(cycles_path),
              "run_created_at": run.get("created_at"), "root_qpos7": qpos.tolist()}
    return tuple(float(value) for value in qpos), source, [run_path, cycles_path]


def _settings_v2_with_latest_root() -> GCAlignSettings:
    qpos, source, _paths = _latest_root_pose_source()
    return replace(V2_SETTINGS, root_qpos7=qpos, root_source=source)


def _apply_root_qpos7(model, data, qpos7: tuple[float, ...] | np.ndarray) -> None:
    free_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "floating_base_joint"))
    if free_id < 0:
        raise PolicyLearningError("gray scene lacks floating_base_joint")
    address = int(model.jnt_qposadr[free_id])
    qpos = np.asarray(qpos7, dtype=np.float64)
    if qpos.shape != (7,) or not np.isfinite(qpos).all():
        raise PolicyLearningError(f"root_qpos7 must be finite shape (7,), got {qpos.shape}")
    data.qpos[address:address + 7] = qpos
    mj.mj_forward(model, data)


def _root_qpos7_is(model, data, qpos7: tuple[float, ...] | np.ndarray) -> bool:
    free_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "floating_base_joint"))
    if free_id < 0:
        raise PolicyLearningError("gray scene lacks floating_base_joint")
    address = int(model.jnt_qposadr[free_id])
    return bool(np.array_equal(np.asarray(data.qpos[address:address + 7]), np.asarray(qpos7)))


def _pelvis_yaw(model, data) -> tuple[np.ndarray, float]:
    pelvis_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    if pelvis_id < 0:
        raise PolicyLearningError("gray scene has no pelvis body")
    rotation = np.asarray(data.xmat[pelvis_id], dtype=np.float64).reshape(3, 3)
    yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return np.asarray(data.xpos[pelvis_id], dtype=np.float64).copy(), yaw


def _pelvis_xy_to_world(pelvis_position: np.ndarray, yaw: float, value: np.ndarray) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([[c, -s], [s, c]], dtype=np.float64)
    return np.asarray(pelvis_position[:2]) + rotation @ np.asarray(value, dtype=np.float64)[:2]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temp, path)


def _publish_file(source: Path, destination: Path) -> None:
    """Publish one artifact atomically, including across the SSD mount boundary."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if source.exists() and _sha256(source) != _sha256(destination):
            raise PolicyLearningError(f"refusing to replace different existing output: {destination}")
        if source.exists():
            source.unlink()
        return
    if not source.is_file():
        raise PolicyLearningError(f"publish source is missing: {source}")
    if source.stat().st_dev == destination.parent.stat().st_dev:
        os.replace(source, destination)
        return
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    source.unlink()


def _root_xyz(model, pelvis_xyz: np.ndarray) -> np.ndarray:
    pelvis_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    free_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "floating_base_joint"))
    if pelvis_id < 0 or free_id < 0:
        raise PolicyLearningError("gray scene lacks pelvis or floating_base_joint")
    base = mj.MjData(model)
    base.qpos[:] = model.qpos0
    mj.mj_forward(model, base)
    address = int(model.jnt_qposadr[free_id])
    offset = np.asarray(model.qpos0[address:address + 3]) - np.asarray(base.xpos[pelvis_id])
    return np.asarray(pelvis_xyz, dtype=np.float64) + offset


def _set_identity_root(model, data, free_xyz: np.ndarray) -> None:
    free_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "floating_base_joint"))
    if free_id < 0:
        raise PolicyLearningError("gray scene lacks floating_base_joint")
    address = int(model.jnt_qposadr[free_id])
    data.qpos[address:address + 3] = free_xyz
    data.qpos[address + 3:address + 7] = [1.0, 0.0, 0.0, 0.0]
    mj.mj_forward(model, data)


def _parcel_parts(model, data, flex_id: int):
    start = int(model.flex_vertadr[flex_id])
    stop = start + int(model.flex_vertnum[flex_id])
    bodies = np.asarray(model.flex_vertbodyid[start:stop], dtype=np.int64)
    if not len(bodies) or np.any(model.body_jntnum[bodies] < 3):
        raise PolicyLearningError("parcel_gray nodes must each have three slide joints")
    joints = model.body_jntadr[bodies, None] + np.arange(3)
    qpos = model.jnt_qposadr[joints]
    qvel = model.jnt_dofadr[joints]
    return start, stop, bodies, qpos, qvel


def _move_parcel_center(model, data, flex: tuple, target: np.ndarray) -> None:
    start, stop, bodies, qpos, qvel = flex
    center = np.asarray(data.flexvert_xpos[start:stop], dtype=np.float64).mean(axis=0)
    delta = np.asarray(target, dtype=np.float64) - center
    data.qpos[qpos] += delta
    data.qvel[qvel] = 0.0
    data.qacc_warmstart[qvel] = 0.0
    mj.mj_forward(model, data)


def _table_contains_parcel(model, data, target: np.ndarray, half_xy: np.ndarray) -> bool:
    geom_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "tabletop"))
    center = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    local = rotation.T @ (np.asarray(target) - center)
    half = np.asarray(model.geom_size[geom_id], dtype=np.float64)
    # The parcel dimensions are expressed in world XY; use the projected half width
    # for the tabletop axes so rotated table frames are handled without a new pose.
    projected = np.abs(rotation[:2, :2]) @ np.asarray(half_xy, dtype=np.float64)
    return bool(np.all(np.abs(local[:2]) + projected <= half[:2] + 1e-9))


def _robot_masks_iou(scene_renderer, scene_camera, scene_data, scene_geom_ids,
                     robot_renderer, robot_camera, robot_data, robot_geom_ids) -> tuple[np.ndarray, np.ndarray]:
    from boost.sim.mujoco import head_cam_calib as calib
    from boost.sim.mujoco.head_camera_model import remap_mask

    scene_wide = calib._segmentation(scene_renderer.wide_renderer, scene_renderer.model,
                                     scene_data, scene_camera, scene_geom_ids)
    robot_wide = calib._segmentation(robot_renderer.wide_renderer, robot_renderer.model,
                                     robot_data, robot_camera, robot_geom_ids)
    return remap_mask(scene_wide, scene_renderer.map_x, scene_renderer.map_y), \
        remap_mask(robot_wide, robot_renderer.map_x, robot_renderer.map_y)


def _write_contact_sheet(real_views, sim_views, rendered, row_frame, rows, frames,
                         output_path: Path, preview_path: Path | None = None) -> dict:
    train = np.asarray(rows["train_mask"], dtype=bool)
    trial_names = rows["trial_names"].astype(str)
    row_trial = np.asarray(rows["row_trial"], dtype=np.int64)
    phase = np.asarray(rows["phase"], dtype=np.int32)
    sequences = np.asarray(frames["sequence"], dtype=np.int64)
    frame_to_row = np.full(len(real_views), -1, dtype=np.int64)
    for row, frame in enumerate(np.asarray(row_frame, dtype=np.int64)):
        if frame >= 0 and frame_to_row[frame] < 0:
            frame_to_row[frame] = row
    tile_w, tile_h, label_h = 512, 192, 28
    canvas = np.full((3 * (tile_h + label_h), 8 * tile_w, 3), 245, dtype=np.uint8)
    selections = []
    for phase_id in (0, 1, 2):
        candidates = np.flatnonzero(rendered & (frame_to_row >= 0))
        candidates = np.asarray([frame for frame in candidates
                                 if train[frame_to_row[frame]] and phase[frame_to_row[frame]] == phase_id],
                                dtype=np.int64)
        if len(candidates) < 8:
            raise PolicyLearningError(f"contact sheet phase {phase_id} has only {len(candidates)} train frames")
        candidates = candidates[np.argsort(sequences[candidates], kind="stable")]
        chosen = candidates[np.rint(np.linspace(0, len(candidates) - 1, 8)).astype(np.int64)]
        row_items = []
        for col, frame in enumerate(chosen):
            row = int(frame_to_row[frame])
            x0, y0 = col * tile_w, phase_id * (tile_h + label_h)
            canvas[y0:y0 + tile_h, x0:x0 + 256] = real_views[frame]
            canvas[y0:y0 + tile_h, x0 + 256:x0 + tile_w] = sim_views[frame]
            label = f"{trial_names[row_trial[row]]} row={int(rows['row_ids'][row])} phase={phase_id}"
            cv2.putText(canvas, label, (x0 + 5, y0 + tile_h + 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.46, (20, 20, 20), 1, cv2.LINE_AA)
            row_items.append({"frame": int(frame), "trial": str(trial_names[row_trial[row]]),
                              "row": int(rows["row_ids"][row]), "phase": phase_id})
        selections.append(row_items)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() or not cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not publish contact sheet: {output_path}")
    if preview_path is None:
        preview_path = output_path.with_name("contact_sheet_preview.png")
    preview = np.full((3 * (tile_h + label_h), tile_w, 3), 245, dtype=np.uint8)
    preview[:, :] = canvas[:, :tile_w]
    if preview_path.exists() or not cv2.imwrite(str(preview_path), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not publish contact sheet preview: {preview_path}")
    return {"path": str(output_path), "preview_path": str(preview_path),
            "phase_rows": selections, "shape": list(canvas.shape),
            "preview_shape": list(preview.shape)}


def _inputs_sim_views(settings: GCAlignSettings = V1_SETTINGS) -> list[Path]:
    from boost.sim.mujoco.sim_eval_v2_common import GRAY_SCENE_PATH, ROBOT_XML_PATH, HAND_CONFIG_PATH, SIM_CONFIG_PATH
    from boost.sim.mujoco import head_cam_calib

    inputs = [ROWS, HEAD_VIEWS, HEAD_FRAMES, HEAD_ROW_FRAME, V3_ROOT / "head_cache/summary.json",
            V3_ROOT / "head_cache.done.json", CALIBRATION, ALIGN_REF, SPLIT_PATH,
            V2_ROOT / "data/rows.npz", ROBOT_XML_PATH, GRAY_SCENE_PATH, HAND_CONFIG_PATH,
            SIM_CONFIG_PATH, head_cam_calib.ROBOT_XML_PATH]
    if settings.version == "v2":
        if not settings.root_source:
            raise PolicyLearningError("sim_views_v2 settings lack a selected root-pose source")
        inputs.extend([Path(settings.root_source["run_json"]), Path(settings.root_source["cycles_npz"])])
    return inputs


def _recover_completed_sim_views(outputs: list[Path], config: dict) -> dict:
    """Finish publishing frame arrays from a render completed before a publish error."""
    from boost.sim.mujoco import head_cam_calib
    from boost.sim.mujoco.episode_objects import EpisodeObjects
    from boost.sim.mujoco.gray_alignment import _box_inner_bounds, _table_top, select_reference
    from boost.sim.mujoco.head_camera_model import HeadCameraRenderer
    from boost.sim.mujoco.sim_eval_v2_common import compile_walk_model, model_signature

    marker = V3_ROOT / "sim_views.done.json"
    if marker.exists() or not (SIM_VIEWS_DIR / "views.npy").is_file() or not (SIM_VIEWS_DIR / "rendered.npy").is_file():
        raise PolicyLearningError("no complete unpublished sim_views cache is available to recover")
    if (SIM_VIEWS_DIR / "summary.json").exists():
        raise PolicyLearningError("sim_views summary exists without its marker; refusing to replace it")
    temp_dirs = sorted(V3_ROOT.glob("head_cache_sim.building.*"), key=lambda path: path.stat().st_mtime)
    temp_dir = next((path for path in reversed(temp_dirs)
                     if ((path / "contact_sheet.png").is_file() or CONTACT_SHEET.is_file())
                     and ((path / "contact_sheet_preview.png").is_file() or CONTACT_PREVIEW.is_file())), None)
    if temp_dir is None:
        raise PolicyLearningError("completed sim_views cache has no temporary contact sheet")

    started = time.perf_counter()
    input_paths = _inputs_sim_views()
    _input_hashes, input_sha = stages.stage_hash(input_paths)
    config_sha = stages.sha256_json(config)
    rows = stages._load_npz(ROWS)
    real_views = np.load(HEAD_VIEWS, mmap_mode="r", allow_pickle=False)
    row_frame = np.asarray(np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False), dtype=np.int64)
    with np.load(HEAD_FRAMES, allow_pickle=False) as saved:
        frames = {key: saved[key].copy() for key in saved.files}
    sim_views = np.load(SIM_VIEWS_DIR / "views.npy", mmap_mode="r", allow_pickle=False)
    rendered = np.load(SIM_VIEWS_DIR / "rendered.npy", mmap_mode="r", allow_pickle=False)
    if (sim_views.shape != real_views.shape or sim_views.dtype != np.uint8
            or rendered.shape != (len(real_views),) or rendered.dtype != np.bool_
            or not bool(np.all(rendered[np.unique(row_frame)]))):
        raise PolicyLearningError("unpublished sim_views arrays are incomplete or misaligned")
    frame_to_row = np.full(len(real_views), -1, dtype=np.int64)
    for row, frame in enumerate(row_frame):
        if frame < 0 or frame >= len(real_views):
            raise PolicyLearningError(f"row_frame[{row}] is out of range during recovery: {frame}")
        if frame_to_row[frame] < 0:
            frame_to_row[frame] = row

    align = read_json(ALIGN_REF)
    trials_ref = {str(item["trial"]): item for item in align["trials"]}
    median_ref = select_reference(align, "median")
    model, _contact = compile_walk_model("gray", table_dz=TABLE_DZ)
    model.opt.timestep = 0.002
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    table_top, _ = _table_top(model, data)
    pelvis_z = float(table_top[2] - float(align["h_table_real_m"]))
    pelvis_xyz = np.asarray([0.0, 0.0, pelvis_z], dtype=np.float64)
    root_xyz = _root_xyz(model, pelvis_xyz)
    flex_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "parcel_gray"))
    if flex_id < 0:
        raise PolicyLearningError("compiled gray model has no parcel_gray flex during recovery")
    objects = EpisodeObjects(model, data, None, gray_flex_id=flex_id,
                             gray_rng=np.random.default_rng(0))
    objects.reset(model, data)
    start_vertex = int(model.flex_vertadr[flex_id])
    stop_vertex = start_vertex + int(model.flex_vertnum[flex_id])
    spawn_vertices = np.asarray(data.flexvert_xpos[start_vertex:stop_vertex], dtype=np.float64).copy()
    spawn_center = spawn_vertices.mean(axis=0)
    box_pos, box_rot, _, _ = _box_inner_bounds(model, data)
    parcel_half_xy = np.max(np.abs((spawn_vertices - box_pos) @ box_rot)[:, :2], axis=0)
    renderer = HeadCameraRenderer(model, "auto", CALIBRATION)
    robot_model, _, _, _ = head_cam_calib._temporary_robot_model()
    robot_data = mj.MjData(robot_model)
    robot_renderer = HeadCameraRenderer(robot_model, "auto", CALIBRATION)
    scene_geoms = head_cam_calib._robot_geom_ids(model)
    robot_geoms = head_cam_calib._robot_geom_ids(robot_model)
    selection = read_json(CALIBRATION)["selection"]
    validation = [selection["frames"][int(index)] for index in selection["validation_frame_indices"]]
    intersection = union = 0
    p1_per_frame = []
    p1_started = time.perf_counter()
    renderer.wide_renderer.enable_segmentation_rendering()
    robot_renderer.wide_renderer.enable_segmentation_rendering()
    try:
        for item in validation:
            row = int(item["global_row"])
            q29 = np.asarray(rows["q29"][row], dtype=np.float64)
            grip = float(rows["state_raw"][row, 145])
            head_cam_calib._set_robot_configuration(model, data, q29, grip, root_xyz=root_xyz)
            _set_identity_root(model, data, root_xyz)
            objects.reset(model, data)
            robot_root = _root_xyz(robot_model, pelvis_xyz)
            head_cam_calib._set_robot_configuration(robot_model, robot_data, q29, grip, root_xyz=robot_root)
            _set_identity_root(robot_model, robot_data, robot_root)
            scene_mask, robot_mask = _robot_masks_iou(renderer, renderer.camera, data, scene_geoms,
                                                      robot_renderer, robot_renderer.camera,
                                                      robot_data, robot_geoms)
            hit = int(np.count_nonzero((scene_mask > 0) & (robot_mask > 0)))
            total = int(np.count_nonzero((scene_mask > 0) | (robot_mask > 0)))
            intersection += hit
            union += total
            p1_per_frame.append({"trial": str(item["trial"]), "row": int(item["row"]),
                                 "intersection": hit, "union": total,
                                 "iou": float(hit / total) if total else 1.0})
    finally:
        renderer.close()
        robot_renderer.close()
    p1_iou = float(intersection / union) if union else 1.0
    if p1_iou < 0.95:
        raise PolicyLearningError(f"recovered sim_views P1 robot-mask IoU {p1_iou:.6f} < 0.95")

    phases = np.asarray(rows["phase"], dtype=np.int32)
    names = rows["trial_names"].astype(str)
    row_trial = np.asarray(rows["row_trial"], dtype=np.int64)
    trial_phase_counts: dict[str, dict[int, int]] = {}
    for frame in np.flatnonzero(rendered & (frame_to_row >= 0)):
        row = int(frame_to_row[frame])
        trial = str(names[row_trial[row]])
        phase = int(phases[row])
        trial_phase_counts.setdefault(trial, {0: 0, 1: 0, 2: 0})[phase] += 1
    phase_counts = {str(phase): int(sum(counts[phase] for counts in trial_phase_counts.values()))
                    for phase in (0, 1, 2)}
    outside_count = clamp_count = 0
    fallback_trials = []
    for trial, counts in trial_phase_counts.items():
        reference = trials_ref.get(trial)
        if reference is None:
            fallback_trials.append(trial)
            reference = {"g_tip": median_ref["g"], "b_tip": median_ref["b"]}
        if counts[0]:
            target = pelvis_xyz + np.asarray(reference["g_tip"], dtype=np.float64)
            target[2] = spawn_center[2]
            if not _table_contains_parcel(model, data, target, parcel_half_xy):
                outside_count += counts[0]
        if counts[2]:
            target = pelvis_xyz + np.asarray(reference["b_tip"], dtype=np.float64)
            target[2] = spawn_center[2]
            box_pos, box_rot, lower, upper = _box_inner_bounds(model, data)
            local = box_rot.T @ (target - box_pos)
            clamped = np.clip(local[:2], lower + parcel_half_xy, upper - parcel_half_xy)
            if not np.array_equal(clamped, local[:2]):
                clamp_count += counts[2]
    contact_path = temp_dir / "contact_sheet.png"
    preview_path = temp_dir / "contact_sheet_preview.png"
    contact = cv2.imread(str(contact_path if contact_path.is_file() else CONTACT_SHEET), cv2.IMREAD_COLOR)
    preview = cv2.imread(str(preview_path if preview_path.is_file() else CONTACT_PREVIEW), cv2.IMREAD_COLOR)
    if contact is None or preview is None:
        raise PolicyLearningError("recovered contact sheet images could not be read")
    stat_output = subprocess.check_output(["stat", "-c", "%W %Y", str(SIM_VIEWS_DIR / "views.npy")], text=True).split()
    birth_time, modify_time = int(stat_output[0]), int(stat_output[1])
    render_seconds = float(max(0, modify_time - birth_time)) if birth_time > 0 else None
    recovery_seconds = time.perf_counter() - started
    summary = {
        "stage": "sim_views", "root_pose": {"pelvis_xyz_world_m": pelvis_xyz.tolist(),
                                              "pelvis_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                                              "free_joint_qpos_xyz": root_xyz.tolist()},
        "table_dz_m": TABLE_DZ, "h_table_real_m": float(align["h_table_real_m"]),
        "calibration_sha256": _sha256(CALIBRATION), "model_signature": model_signature(model),
        "phase_frame_counts": phase_counts, "rendered_frame_count": int(np.count_nonzero(rendered)),
        "unlinked_frame_count": int(len(rendered) - np.count_nonzero(rendered)),
        "phase0_target_outside_table_count": outside_count, "phase2_clamped_count": clamp_count,
        "median_fallback_trial_count": len(fallback_trials), "median_fallback_trials": sorted(fallback_trials),
        "p1": {"pass": True, "validation_frame_count": len(validation), "aggregate_iou": p1_iou,
               "per_frame": p1_per_frame, "rechecked_after_publish_error": True},
        "contact_sheet": {"path": str(CONTACT_SHEET), "preview_path": str(CONTACT_PREVIEW),
                          "shape": list(cv2.cvtColor(contact, cv2.COLOR_BGR2RGB).shape),
                          "preview_shape": list(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB).shape)},
        "render_seconds": render_seconds, "publish_recovery_seconds": recovery_seconds,
        "seconds": (render_seconds + recovery_seconds) if render_seconds is not None else None,
        "recovered_completed_render": True,
    }
    if render_seconds is None:
        raise PolicyLearningError("could not recover sim_views render duration from filesystem timestamps")
    _publish_file(contact_path, CONTACT_SHEET)
    _publish_file(preview_path, CONTACT_PREVIEW)
    shutil.rmtree(temp_dir)
    json_once(SIM_VIEWS_DIR / "summary.json", summary)
    return finish_stage("sim_views", input_sha, config_sha, outputs, summary)


def _run_sim_views_v1() -> dict:
    from boost.sim.mujoco import head_cam_calib
    from boost.sim.mujoco.episode_objects import EpisodeObjects
    from boost.sim.mujoco.gray_alignment import _box_inner_bounds, _finger_pad_center_world, _table_top, select_reference
    from boost.sim.mujoco.head_camera_model import HeadCameraRenderer
    from boost.sim.mujoco.sim_eval_v2_common import compile_walk_model, model_signature

    outputs = [SIM_VIEWS_DIR / "views.npy", SIM_VIEWS_DIR / "rendered.npy",
               SIM_VIEWS_DIR / "summary.json", CONTACT_SHEET, CONTACT_PREVIEW]
    config = {"scene": "gray", "table_dz": TABLE_DZ, "camera": "head_cam_calib.json; client HeadCameraRenderer path",
              "view": [192, 256], "frames": "smallest global row linked to frame", "physics": "mj_forward only",
              "parcel_phase": {"0": "g_tip; spawn z", "1": "Dex1 finger pad center", "2": "clamped b_tip; spawn z"},
              "p1": "15 saved validation frames; aggregate robot segmentation IoU >= 0.95"}
    if ((V3_ROOT / "sim_views.done.json").is_file()):
        started, input_sha, config_sha, done = stage_start("sim_views", _inputs_sim_views(), config, outputs)
    elif ((SIM_VIEWS_DIR / "views.npy").is_file() and (SIM_VIEWS_DIR / "rendered.npy").is_file()
          and not (SIM_VIEWS_DIR / "summary.json").exists()):
        return _recover_completed_sim_views(outputs, config)
    else:
        started, input_sha, config_sha, done = stage_start("sim_views", _inputs_sim_views(), config, outputs)
    if done is not None:
        return {"stage": "sim_views", "skipped": True, **done["result"]}
    for path in outputs:
        if path.exists():
            raise PolicyLearningError(f"sim_views output exists without done marker: {path}")

    rows = stages._load_npz(ROWS)
    real_views = np.load(HEAD_VIEWS, mmap_mode="r", allow_pickle=False)
    row_frame = np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False)
    with np.load(HEAD_FRAMES, allow_pickle=False) as saved:
        frames = {key: saved[key].copy() for key in saved.files}
    if real_views.ndim != 4 or real_views.shape[1:] != (192, 256, 3) or len(row_frame) != len(rows["row_ids"]):
        raise PolicyLearningError("real head views and row_frame have invalid dimensions")
    frame_to_row = np.full(len(real_views), -1, dtype=np.int64)
    for row, frame in enumerate(np.asarray(row_frame, dtype=np.int64)):
        if frame < 0 or frame >= len(real_views):
            raise PolicyLearningError(f"row_frame[{row}] is out of range: {frame}")
        if frame_to_row[frame] < 0:
            frame_to_row[frame] = row
    align = read_json(ALIGN_REF)
    trials_ref = {str(item["trial"]): item for item in align["trials"]}
    median_ref = select_reference(align, "median")
    model, _contact = compile_walk_model("gray", table_dz=TABLE_DZ)
    model.opt.timestep = 0.002
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    table_top, _ = _table_top(model, data)
    pelvis_z = float(table_top[2] - float(align["h_table_real_m"]))
    pelvis_xyz = np.asarray([0.0, 0.0, pelvis_z], dtype=np.float64)
    root_xyz = _root_xyz(model, pelvis_xyz)
    flex_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "parcel_gray"))
    if flex_id < 0:
        raise PolicyLearningError("compiled gray model has no parcel_gray flex")
    objects = EpisodeObjects(model, data, None, gray_flex_id=flex_id,
                             gray_rng=np.random.default_rng(0))
    objects.reset(model, data)
    start, stop, node_bodies, node_qpos, node_qvel = _parcel_parts(model, data, flex_id)
    spawn_vertices = np.asarray(data.flexvert_xpos[start:stop], dtype=np.float64).copy()
    spawn_center = spawn_vertices.mean(axis=0)
    box_position, box_rotation, _, _ = _box_inner_bounds(model, data)
    spawn_box = (spawn_vertices - box_position) @ box_rotation
    parcel_half_xy = np.max(np.abs(spawn_box[:, :2]), axis=0)
    table_geom = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "tabletop"))
    if table_geom < 0:
        raise PolicyLearningError("compiled gray model has no tabletop")
    renderer = HeadCameraRenderer(model, "auto", CALIBRATION)
    if renderer.wide_renderer is None:
        raise PolicyLearningError("calibrated head renderer did not create a wide camera")

    # P1 compares the scene-visible robot silhouette against the same calibrated robot alone.
    robot_model, _, _, _ = head_cam_calib._temporary_robot_model()
    robot_data = mj.MjData(robot_model)
    robot_renderer = HeadCameraRenderer(robot_model, "auto", CALIBRATION)
    if robot_renderer.wide_renderer is None:
        raise PolicyLearningError("robot-only calibrated renderer did not create a wide camera")
    scene_geom_ids = head_cam_calib._robot_geom_ids(model)
    robot_geom_ids = head_cam_calib._robot_geom_ids(robot_model)
    selection = read_json(CALIBRATION)["selection"]
    validation_indices = [int(index) for index in selection["validation_frame_indices"]]
    selected_frames = selection["frames"]
    validation = [selected_frames[index] for index in validation_indices]
    intersection = union = 0
    p1_per_frame = []
    try:
        renderer.wide_renderer.enable_segmentation_rendering()
        robot_renderer.wide_renderer.enable_segmentation_rendering()
        for item in validation:
            row = int(item["global_row"])
            q29 = np.asarray(rows["q29"][row], dtype=np.float64)
            grip_q = float(rows["state_raw"][row, 145])
            head_cam_calib._set_robot_configuration(model, data, q29, grip_q, root_xyz=root_xyz)
            _set_identity_root(model, data, root_xyz)
            objects.reset(model, data)
            head_cam_calib._set_robot_configuration(robot_model, robot_data, q29, grip_q,
                                                    root_xyz=_root_xyz(robot_model, pelvis_xyz))
            _set_identity_root(robot_model, robot_data, _root_xyz(robot_model, pelvis_xyz))
            scene_mask, robot_mask = _robot_masks_iou(renderer, renderer.camera, data, scene_geom_ids,
                                                      robot_renderer, robot_renderer.camera, robot_data,
                                                      robot_geom_ids)
            hit = int(np.count_nonzero((scene_mask > 0) & (robot_mask > 0)))
            total = int(np.count_nonzero((scene_mask > 0) | (robot_mask > 0)))
            intersection += hit
            union += total
            p1_per_frame.append({"trial": str(item["trial"]), "row": int(item["row"]),
                                 "intersection": hit, "union": total,
                                 "iou": float(hit / total) if total else 1.0})
        p1_iou = float(intersection / union) if union else 1.0
        if p1_iou < 0.95:
            raise PolicyLearningError(f"sim_views P1 robot-mask IoU {p1_iou:.6f} < 0.95")
    except Exception:
        renderer.close()
        robot_renderer.close()
        raise

    temp_dir = V3_ROOT / f"head_cache_sim.building.{os.getpid()}"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    output_views = np.lib.format.open_memmap(temp_dir / "views.npy", mode="w+", dtype=np.uint8,
                                             shape=(len(real_views), 192, 256, 3))
    rendered = np.lib.format.open_memmap(temp_dir / "rendered.npy", mode="w+", dtype=np.bool_,
                                         shape=(len(real_views),))
    rendered[:] = False
    phases = np.asarray(rows["phase"], dtype=np.int32)
    names = rows["trial_names"].astype(str)
    row_trial = np.asarray(rows["row_trial"], dtype=np.int64)
    target_outside = clamp_count = 0
    fallback_names = set()
    started_render = time.perf_counter()
    try:
        for frame, row_value in enumerate(frame_to_row):
            if row_value < 0:
                continue
            row = int(row_value)
            trial = str(names[row_trial[row]])
            reference = trials_ref.get(trial)
            if reference is None:
                reference = {"g_tip": median_ref["g"], "b_tip": median_ref["b"]}
                fallback_names.add(trial)
            head_cam_calib._set_robot_configuration(model, data, rows["q29"][row].astype(np.float64),
                                                    float(rows["state_raw"][row, 145]), root_xyz=root_xyz)
            _set_identity_root(model, data, root_xyz)
            objects.reset(model, data)
            if int(phases[row]) == 0:
                target = pelvis_xyz + np.asarray(reference["g_tip"], dtype=np.float64)
                target[2] = spawn_center[2]
                if not _table_contains_parcel(model, data, target, parcel_half_xy):
                    target_outside += 1
            elif int(phases[row]) == 1:
                from boost.sim.mujoco.gray_alignment import _finger_pad_center_world
                target = _finger_pad_center_world(model, data)
            elif int(phases[row]) == 2:
                target = pelvis_xyz + np.asarray(reference["b_tip"], dtype=np.float64)
                target[2] = spawn_center[2]
                box_position, box_rotation, lower, upper = _box_inner_bounds(model, data)
                local = box_rotation.T @ (target - box_position)
                lo, hi = lower + parcel_half_xy, upper - parcel_half_xy
                clipped = np.clip(local[:2], lo, hi)
                if not np.array_equal(clipped, local[:2]):
                    clamp_count += 1
                local[:2] = clipped
                target = box_position + box_rotation @ local
            else:
                raise PolicyLearningError(f"unexpected phase at row {row}: {phases[row]}")
            _move_parcel_center(model, data, (start, stop, node_bodies, node_qpos, node_qvel), target)
            renderer.wide_renderer.disable_segmentation_rendering()
            rgb = renderer.render(data)
            output_views[frame] = head_view_from_rgb(rgb)
            rendered[frame] = True
            if frame % 256 == 0:
                output_views.flush()
                rendered.flush()
        output_views.flush()
        rendered.flush()
    except Exception:
        del output_views, rendered
        renderer.close()
        robot_renderer.close()
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    render_seconds = time.perf_counter() - started_render
    del output_views, rendered
    renderer.close()
    robot_renderer.close()
    rendered_check = np.load(temp_dir / "rendered.npy", mmap_mode="r", allow_pickle=False)
    sim_views_check = np.load(temp_dir / "views.npy", mmap_mode="r", allow_pickle=False)
    counts = {str(phase): int(sum(1 for frame, row in enumerate(frame_to_row)
                                  if row >= 0 and rendered_check[frame] and phases[row] == phase))
              for phase in (0, 1, 2)}
    contact_temp = temp_dir / "contact_sheet.png"
    sheet_summary = _write_contact_sheet(real_views, sim_views_check, rendered_check,
                                         row_frame, rows, frames, contact_temp)
    sheet_summary["path"] = str(CONTACT_SHEET)
    sheet_summary["preview_path"] = str(CONTACT_PREVIEW)
    summary = {
        "stage": "sim_views", "root_pose": {"pelvis_xyz_world_m": pelvis_xyz.tolist(),
                                              "pelvis_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                                              "free_joint_qpos_xyz": root_xyz.tolist()},
        "table_dz_m": TABLE_DZ, "h_table_real_m": float(align["h_table_real_m"]),
        "calibration_sha256": _sha256(CALIBRATION), "model_signature": model_signature(model),
        "phase_frame_counts": counts, "rendered_frame_count": int(np.count_nonzero(rendered_check)),
        "unlinked_frame_count": int(len(rendered_check) - np.count_nonzero(rendered_check)),
        "phase0_target_outside_table_count": target_outside,
        "phase2_clamped_count": clamp_count,
        "median_fallback_trial_count": len(fallback_names),
        "median_fallback_trials": sorted(fallback_names),
        "p1": {"pass": True, "validation_frame_count": len(validation), "aggregate_iou": p1_iou,
               "per_frame": p1_per_frame},
        "contact_sheet": sheet_summary, "render_seconds": render_seconds,
        "seconds": time.perf_counter() - started,
    }
    # Publish files only after P1 has passed. The marker is written by finish_stage afterwards.
    SIM_VIEWS_DIR.mkdir(parents=True, exist_ok=False)
    os.replace(temp_dir / "views.npy", outputs[0])
    os.replace(temp_dir / "rendered.npy", outputs[1])
    _publish_file(temp_dir / "contact_sheet.png", CONTACT_SHEET)
    _publish_file(temp_dir / "contact_sheet_preview.png", CONTACT_PREVIEW)
    shutil.rmtree(temp_dir)
    json_once(outputs[2], summary)
    return finish_stage("sim_views", input_sha, config_sha, outputs, summary)


def _run_sim_views_v2(settings: GCAlignSettings) -> dict:
    from boost.sim.mujoco import head_cam_calib
    from boost.sim.mujoco.episode_objects import EpisodeObjects
    from boost.sim.mujoco.gray_alignment import (
        _box_inner_bounds, _finger_pad_center_world, _table_top, select_reference,
    )
    from boost.sim.mujoco.head_camera_model import HeadCameraRenderer
    from boost.sim.mujoco.sim_eval_v2_common import compile_walk_model, model_signature

    if settings.version != "v2" or settings.root_qpos7 is None or settings.root_source is None:
        raise PolicyLearningError("sim_views_v2 requires the selected full root qpos and source paths")
    root_qpos7 = np.asarray(settings.root_qpos7, dtype=np.float64)
    outputs = [settings.views_dir / "views.npy", settings.views_dir / "rendered.npy",
               settings.views_dir / "summary.json", settings.contact_sheet, settings.contact_preview]
    config = {
        "scene": "gray", "table_dz": TABLE_DZ,
        "camera": "head_cam_calib.json; client HeadCameraRenderer path",
        "view": [192, 256], "frames": "smallest global row linked to frame",
        "physics": "mj_forward only", "root_pose": settings.root_source,
        "root_qpos7": root_qpos7.tolist(),
        "pelvis_xy_transform": "pelvis world xy plus yaw rotation of pelvis-relative xy",
        "parcel_phase": {"0": "transformed g_tip; spawn z", "1": "Dex1 finger pad center",
                          "2": "transformed and clamped b_tip; spawn z"},
        "G1": "phase 0 outside-table ratio <= 0.10 before rendering",
        "P1": "15 saved validation frames at v2 root; aggregate robot segmentation IoU >= 0.95",
    }
    started, input_sha, config_sha, done = stage_start(
        settings.views_stage, _inputs_sim_views(settings), config, outputs,
    )
    if done is not None:
        return {"stage": settings.views_stage, "skipped": True, **done["result"]}
    for path in outputs:
        if path.exists():
            raise PolicyLearningError(f"sim_views_v2 output exists without done marker: {path}")

    rows = stages._load_npz(ROWS)
    real_views = np.load(HEAD_VIEWS, mmap_mode="r", allow_pickle=False)
    row_frame = np.asarray(np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False), dtype=np.int64)
    with np.load(HEAD_FRAMES, allow_pickle=False) as saved:
        frames = {key: saved[key].copy() for key in saved.files}
    if (real_views.ndim != 4 or real_views.shape[1:] != (192, 256, 3)
            or len(row_frame) != len(rows["row_ids"])):
        raise PolicyLearningError("real head views and row_frame have invalid dimensions")
    frame_to_row = np.full(len(real_views), -1, dtype=np.int64)
    for row, frame in enumerate(row_frame):
        if frame < 0 or frame >= len(real_views):
            raise PolicyLearningError(f"row_frame[{row}] is out of range: {frame}")
        if frame_to_row[frame] < 0:
            frame_to_row[frame] = row

    align = read_json(ALIGN_REF)
    trials_ref = {str(item["trial"]): item for item in align["trials"]}
    median_ref = select_reference(align, "median")
    model, _contact = compile_walk_model("gray", table_dz=TABLE_DZ)
    model.opt.timestep = 0.002
    data = mj.MjData(model)
    _apply_root_qpos7(model, data, root_qpos7)
    pelvis_position, pelvis_yaw = _pelvis_yaw(model, data)
    flex_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "parcel_gray"))
    if flex_id < 0:
        raise PolicyLearningError("compiled gray model has no parcel_gray flex")
    objects = EpisodeObjects(model, data, None, gray_flex_id=flex_id,
                             gray_rng=np.random.default_rng(0))
    objects.reset(model, data)
    if not _root_qpos7_is(model, data, root_qpos7):
        raise PolicyLearningError("root_qpos7 changed while resetting parcel objects")
    start, stop, node_bodies, node_qpos, node_qvel = _parcel_parts(model, data, flex_id)
    spawn_vertices = np.asarray(data.flexvert_xpos[start:stop], dtype=np.float64).copy()
    spawn_center = spawn_vertices.mean(axis=0)
    box_position, box_rotation, _, _ = _box_inner_bounds(model, data)
    spawn_centered_box = (spawn_vertices - spawn_center) @ box_rotation
    parcel_half_box_xy = np.max(np.abs(spawn_centered_box[:, :2]), axis=0)
    parcel_half_world_xy = np.max(np.abs(spawn_vertices - spawn_center)[:, :2], axis=0)

    # Calculate every selected frame's parcel target before initializing any renderer.
    target_by_frame: dict[int, np.ndarray] = {}
    phase_counts = {str(phase): 0 for phase in (0, 1, 2)}
    phase0_outside: list[dict] = []
    phase2_clamp_distances: list[float] = []
    phase0_f5_xy_distances: dict[str, float] = {}
    fallback_trials: set[str] = set()
    trial_names = rows["trial_names"].astype(str)
    row_trials = np.asarray(rows["row_trial"], dtype=np.int64)
    phases = np.asarray(rows["phase"], dtype=np.int32)
    for frame in np.flatnonzero(frame_to_row >= 0):
        row = int(frame_to_row[frame])
        phase = int(phases[row])
        trial = str(trial_names[row_trials[row]])
        reference = trials_ref.get(trial)
        if reference is None:
            reference = {"g_tip": median_ref["g"], "b_tip": median_ref["b"]}
            fallback_trials.add(trial)
        if phase == 0:
            target = np.r_[_pelvis_xy_to_world(pelvis_position, pelvis_yaw, reference["g_tip"]), spawn_center[2]]
            if not _table_contains_parcel(model, data, target, parcel_half_world_xy):
                phase0_outside.append({"frame": int(frame), "trial": trial, "row": int(rows["row_ids"][row]),
                                       "target_world_xyz_m": target.tolist()})
            median_xy = _pelvis_xy_to_world(pelvis_position, pelvis_yaw, median_ref["g"])
            phase0_f5_xy_distances[trial] = float(np.linalg.norm(target[:2] - median_xy))
        elif phase == 1:
            head_cam_calib._set_robot_configuration(
                model, data, rows["q29"][row].astype(np.float64),
                float(rows["state_raw"][row, 145]), root_xyz=root_qpos7[:3],
            )
            _apply_root_qpos7(model, data, root_qpos7)
            if not _root_qpos7_is(model, data, root_qpos7):
                raise PolicyLearningError(f"recorded free root pose changed after setting row {row}")
            target = _finger_pad_center_world(model, data)
        elif phase == 2:
            target_xy = _pelvis_xy_to_world(pelvis_position, pelvis_yaw, reference["b_tip"])
            target = np.r_[target_xy, spawn_center[2]]
            box_position, box_rotation, lower, upper = _box_inner_bounds(model, data)
            local = box_rotation.T @ (target - box_position)
            lower_center, upper_center = lower + parcel_half_box_xy, upper - parcel_half_box_xy
            clipped = np.clip(local[:2], lower_center, upper_center)
            phase2_clamp_distances.append(float(np.linalg.norm(clipped - local[:2])))
            local[:2] = clipped
            target = box_position + box_rotation @ local
        else:
            raise PolicyLearningError(f"unexpected phase at row {row}: {phase}")
        target_by_frame[int(frame)] = np.asarray(target, dtype=np.float64)
        phase_counts[str(phase)] += 1

    outside_ratio = len(phase0_outside) / phase_counts["0"] if phase_counts["0"] else 1.0
    g1 = {"phase0_frame_count": phase_counts["0"], "outside_table_count": len(phase0_outside),
          "outside_table_ratio": float(outside_ratio), "examples": phase0_outside[:5],
          "pass": bool(outside_ratio <= 0.10)}
    if outside_ratio > 0.10:
        raise PolicyLearningError(
            f"sim_views_v2 G1 failed: phase-0 outside-table ratio={outside_ratio:.6%} "
            f"({len(phase0_outside)}/{phase_counts['0']}); examples={phase0_outside[:5]}"
        )
    clamp_stats = {"count": int(sum(distance > 1e-12 for distance in phase2_clamp_distances)),
                   "distance_m_p50_p90": _pctl(np.asarray(phase2_clamp_distances))}
    f5_stats = {"trial_count": len(phase0_f5_xy_distances),
                "xy_distance_m_p50_p90": _pctl(np.asarray(list(phase0_f5_xy_distances.values()))),
                "per_trial_xy_distance_m": phase0_f5_xy_distances}

    renderer = HeadCameraRenderer(model, "auto", CALIBRATION)
    if renderer.wide_renderer is None:
        raise PolicyLearningError("calibrated head renderer did not create a wide camera")
    robot_model, _, _, _ = head_cam_calib._temporary_robot_model()
    robot_data = mj.MjData(robot_model)
    robot_renderer = HeadCameraRenderer(robot_model, "auto", CALIBRATION)
    if robot_renderer.wide_renderer is None:
        renderer.close()
        raise PolicyLearningError("robot-only calibrated renderer did not create a wide camera")
    scene_geom_ids = head_cam_calib._robot_geom_ids(model)
    robot_geom_ids = head_cam_calib._robot_geom_ids(robot_model)
    selection = read_json(CALIBRATION)["selection"]
    validation = [selection["frames"][int(index)] for index in selection["validation_frame_indices"]]
    intersection = union = 0
    p1_per_frame = []
    temp_dir = V3_ROOT / f"head_cache_sim_v2.building.{os.getpid()}"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    try:
        renderer.wide_renderer.enable_segmentation_rendering()
        robot_renderer.wide_renderer.enable_segmentation_rendering()
        for item in validation:
            row = int(item["global_row"])
            q29 = np.asarray(rows["q29"][row], dtype=np.float64)
            grip_q = float(rows["state_raw"][row, 145])
            head_cam_calib._set_robot_configuration(model, data, q29, grip_q, root_xyz=root_qpos7[:3])
            _apply_root_qpos7(model, data, root_qpos7)
            if not _root_qpos7_is(model, data, root_qpos7):
                raise PolicyLearningError(f"root_qpos7 changed in v2 P1 scene at row {row}")
            objects.reset(model, data)
            head_cam_calib._set_robot_configuration(robot_model, robot_data, q29, grip_q,
                                                    root_xyz=root_qpos7[:3])
            _apply_root_qpos7(robot_model, robot_data, root_qpos7)
            if not _root_qpos7_is(robot_model, robot_data, root_qpos7):
                raise PolicyLearningError("temporary robot model cannot preserve the recorded root_qpos7")
            scene_mask, robot_mask = _robot_masks_iou(renderer, renderer.camera, data, scene_geom_ids,
                                                      robot_renderer, robot_renderer.camera, robot_data,
                                                      robot_geom_ids)
            hit = int(np.count_nonzero((scene_mask > 0) & (robot_mask > 0)))
            total = int(np.count_nonzero((scene_mask > 0) | (robot_mask > 0)))
            intersection += hit
            union += total
            p1_per_frame.append({"trial": str(item["trial"]), "row": int(item["row"]),
                                 "intersection": hit, "union": total,
                                 "iou": float(hit / total) if total else 1.0})
        p1_iou = float(intersection / union) if union else 1.0
        if p1_iou < 0.95:
            raise PolicyLearningError(f"sim_views_v2 P1 robot-mask IoU {p1_iou:.6f} < 0.95")

        output_views = np.lib.format.open_memmap(temp_dir / "views.npy", mode="w+", dtype=np.uint8,
                                                 shape=(len(real_views), 192, 256, 3))
        rendered = np.lib.format.open_memmap(temp_dir / "rendered.npy", mode="w+", dtype=np.bool_,
                                             shape=(len(real_views),))
        rendered[:] = False
        render_started = time.perf_counter()
        try:
            for frame, row_value in enumerate(frame_to_row):
                if row_value < 0:
                    continue
                row = int(row_value)
                head_cam_calib._set_robot_configuration(
                    model, data, rows["q29"][row].astype(np.float64),
                    float(rows["state_raw"][row, 145]), root_xyz=root_qpos7[:3],
                )
                _apply_root_qpos7(model, data, root_qpos7)
                if not _root_qpos7_is(model, data, root_qpos7):
                    raise PolicyLearningError(f"recorded free root pose changed before rendering row {row}")
                objects.reset(model, data)
                _move_parcel_center(model, data, (start, stop, node_bodies, node_qpos, node_qvel),
                                    target_by_frame[frame])
                renderer.wide_renderer.disable_segmentation_rendering()
                output_views[frame] = head_view_from_rgb(renderer.render(data))
                rendered[frame] = True
                if frame % 256 == 0:
                    output_views.flush()
                    rendered.flush()
            output_views.flush()
            rendered.flush()
        except Exception:
            del output_views, rendered
            raise
        render_seconds = time.perf_counter() - render_started
        del output_views, rendered
        rendered_check = np.load(temp_dir / "rendered.npy", mmap_mode="r", allow_pickle=False)
        sim_views_check = np.load(temp_dir / "views.npy", mmap_mode="r", allow_pickle=False)
        contact = _write_contact_sheet(real_views, sim_views_check, rendered_check, row_frame, rows, frames,
                                       temp_dir / "contact_sheet_v2.png",
                                       temp_dir / "contact_sheet_v2_preview.png")
        contact["path"] = str(settings.contact_sheet)
        contact["preview_path"] = str(settings.contact_preview)
        summary = {
            "stage": settings.views_stage, "root_pose_source": settings.root_source,
            "root_pose": {"free_joint_qpos7_xyz_quat_wxyz": root_qpos7.tolist(),
                          "pelvis_position_world_m": pelvis_position.tolist(), "pelvis_yaw_rad": pelvis_yaw},
            "table_dz_m": TABLE_DZ, "h_table_real_m": float(align["h_table_real_m"]),
            "calibration_sha256": _sha256(CALIBRATION), "model_signature": model_signature(model),
            "phase_frame_counts": phase_counts, "rendered_frame_count": int(np.count_nonzero(rendered_check)),
            "unlinked_frame_count": int(len(rendered_check) - np.count_nonzero(rendered_check)),
            "G1": g1, "phase0_target_outside_table_count": len(phase0_outside),
            "phase2_clamped_count": clamp_stats["count"], "phase2_clamp_distance_m": clamp_stats,
            "phase0_vs_F5_median_reference": f5_stats,
            "median_fallback_trials": sorted(fallback_trials), "median_fallback_trial_count": len(fallback_trials),
            "p1": {"pass": True, "validation_frame_count": len(validation), "aggregate_iou": p1_iou,
                   "per_frame": p1_per_frame},
            "contact_sheet": contact, "render_seconds": render_seconds,
            "seconds": time.perf_counter() - started,
        }
    except Exception:
        renderer.close()
        robot_renderer.close()
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    renderer.close()
    robot_renderer.close()
    settings.views_dir.mkdir(parents=True, exist_ok=False)
    os.replace(temp_dir / "views.npy", outputs[0])
    os.replace(temp_dir / "rendered.npy", outputs[1])
    _publish_file(temp_dir / "contact_sheet_v2.png", settings.contact_sheet)
    _publish_file(temp_dir / "contact_sheet_v2_preview.png", settings.contact_preview)
    shutil.rmtree(temp_dir)
    json_once(outputs[2], summary)
    return finish_stage(settings.views_stage, input_sha, config_sha, outputs, summary)


def _sim_token_cache_path(frame_count: int, settings: GCAlignSettings = V1_SETTINGS) -> Path:
    marker = V3_ROOT / f"{settings.tokens_stage}.done.json"
    if marker.is_file():
        saved = read_json(marker)
        cache = Path(saved["result"]["cache_path"])
        return cache
    shape = (frame_count, 196, 768)
    expected = int(np.prod(shape, dtype=np.int64) * np.dtype(np.float16).itemsize)
    if stages._disk_free_for(V3_ROOT.parent) >= expected + 2 * 1024**3:
        return settings.tokens_dir / "tokens.npy"
    fallback = ANALYSIS_ROOT / f"v3_head_tokens_sim{'_v2' if settings.version == 'v2' else ''}/tokens.npy"
    if stages._disk_free_for(fallback) < expected + 2 * 1024**3:
        raise PolicyLearningError(f"sim token cache needs {expected + 2 * 1024**3} bytes; fallback lacks space")
    return fallback


def run_sim_tokens(settings: GCAlignSettings = V1_SETTINGS) -> dict:
    cache_views = np.load(settings.views_dir / "views.npy", mmap_mode="r", allow_pickle=False)
    rendered = np.load(settings.views_dir / "rendered.npy", mmap_mode="r", allow_pickle=False)
    if cache_views.ndim != 4 or cache_views.shape[1:] != (192, 256, 3) or rendered.shape != (len(cache_views),):
        raise PolicyLearningError("sim head view cache shape/dtype is invalid")
    if cache_views.dtype != np.uint8 or rendered.dtype != np.bool_:
        raise PolicyLearningError("sim head view cache has invalid dtype")
    shape = (len(cache_views), 196, 768)
    expected = int(np.prod(shape, dtype=np.int64) * np.dtype(np.float16).itemsize)
    cache_path = _sim_token_cache_path(len(cache_views), settings)
    summary_path = settings.tokens_dir / "summary.json"
    outputs = [cache_path, summary_path]
    inputs = [settings.views_dir / "views.npy", settings.views_dir / "rendered.npy", settings.views_dir / "summary.json",
              CALIBRATION, MODEL_ROOT / "config.json", MODEL_ROOT / "model.safetensors",
              V3_ROOT / "theia_base.done.json", stages.HEAD_TOKENS_SUMMARY]
    config = {"encoder": "theia-base-patch16-224-cdiv", "box": [0, 0, 256, 192],
              "batch": 256, "dtype": "float16", "shape": list(shape), "rendered_false": "zero tokens",
              "forward": "tokens_from_views; fp16 autocast; no_grad", "space_threshold": "bytes + 2 GiB"}
    if settings.version != "v1":
        config["stage"] = settings.tokens_stage
    started, input_sha, config_sha, done = stage_start(settings.tokens_stage, inputs, config, outputs)
    if done is not None:
        return {"stage": settings.tokens_stage, "skipped": True, **done["result"]}
    if cache_path.exists() or summary_path.exists():
        raise PolicyLearningError(f"sim_tokens output exists without matching marker: {cache_path}")
    if not torch.cuda.is_available():
        raise PolicyLearningError("sim token encoding requires CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    partial = cache_path.with_name(cache_path.name + f".partial.{os.getpid()}")
    if partial.exists():
        partial.unlink()
    model = stages._load_base_model(device=device)
    token_out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=shape)
    token_out[:] = 0
    started_encoder = time.perf_counter()
    try:
        with torch.no_grad():
            for lo in range(0, len(cache_views), 256):
                hi = min(len(cache_views), lo + 256)
                selected = np.flatnonzero(rendered[lo:hi]) + lo
                if len(selected):
                    batch_views = torch.from_numpy(np.array(cache_views[selected], copy=True)).to(device=device)
                    token_batch = tokens_from_views(model, batch_views, (0, 0, 256, 192), device=device)
                    token_out[selected] = token_batch.to(dtype=torch.float16).cpu().numpy()
                if hi == len(cache_views) or hi % 4096 == 0:
                    token_out.flush()
                    print(f"sim_tokens frames={hi}/{len(cache_views)}", flush=True)
        token_out.flush()
    except Exception:
        del token_out
        partial.unlink(missing_ok=True)
        raise
    del token_out
    verify_ids = np.random.default_rng(0).choice(np.flatnonzero(rendered), size=8, replace=False)
    verify_views = np.asarray(cache_views[verify_ids])
    verify_stored = np.asarray(np.load(partial, mmap_mode="r", allow_pickle=False)[verify_ids])
    original = torch.load(ORIG_CKPT, map_location=device, weights_only=True)
    pool = HeadTokenPool().to(device).eval()
    pool.load_state_dict(original["pool"], strict=True)
    diffs = []
    for index, frame in enumerate(verify_ids):
        view = torch.from_numpy(verify_views[index:index + 1].copy()).to(device=device)
        with torch.inference_mode():
            recalc = tokens_from_views(model, view, (0, 0, 256, 192), device=device)
            recalc16 = recalc.to(dtype=torch.float16)
            cached_tensor = torch.from_numpy(verify_stored[index:index + 1].copy()).to(device=device, dtype=torch.float32)
            recalc_tensor = recalc16.to(dtype=torch.float32)
            diff = torch.max(torch.abs(pool(cached_tensor) - pool(recalc_tensor))).item()
        diffs.append(float(diff))
    os.replace(partial, cache_path)
    summary = {"stage": settings.tokens_stage, "cache_path": str(cache_path), "shape": list(shape),
               "dtype": "float16", "cache_bytes": expected,
               "used_ssd_fallback": cache_path.parent == (ANALYSIS_ROOT / f"v3_head_tokens_sim{'_v2' if settings.version == 'v2' else ''}"),
               "verification": {"frame_ids": [int(value) for value in verify_ids],
                                "pool_max_abs_diff": max(diffs), "batch_size": 1},
               "seconds": time.perf_counter() - started,
               "encoder_seconds": time.perf_counter() - started_encoder,
               "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
               "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device))}
    json_once(summary_path, summary)
    del model, pool
    torch.cuda.empty_cache()
    return finish_stage(settings.tokens_stage, input_sha, config_sha, outputs, summary)


def _gather_token_batch(storage, mode: str, frame_indices: torch.Tensor, device,
                        pinned: torch.Tensor | None = None) -> torch.Tensor:
    if mode == "gpu_fp16":
        return storage.index_select(0, frame_indices).to(dtype=torch.float32)
    if mode == "pinned_cpu_fp16":
        cpu_indices = frame_indices.to(device="cpu")
        if pinned is None or len(pinned) < len(cpu_indices):
            raise ValueError("pinned token transfer buffer is too small")
        selected = pinned[:len(cpu_indices)]
        torch.index_select(storage, 0, cpu_indices, out=selected)
        return selected.to(device=device, dtype=torch.float16, non_blocking=True).to(dtype=torch.float32)
    cpu_indices = frame_indices.to(device="cpu").numpy()
    values = stages._read_cached_tokens_sorted(storage, cpu_indices).astype(np.float16, copy=False)
    return torch.from_numpy(np.array(values, copy=True)).to(device=device, dtype=torch.float16).to(dtype=torch.float32)


def _open_head_tokens_memmap(path: Path, device: torch.device) -> tuple[np.ndarray, str, dict]:
    started = time.perf_counter()
    cache = np.load(path, mmap_mode="r", allow_pickle=False)
    if cache.ndim != 3 or tuple(cache.shape[1:]) != (196, 768) or cache.dtype != np.float16:
        raise PolicyLearningError(f"head token cache has invalid shape/dtype: {cache.shape}/{cache.dtype}")
    cuda_free, cuda_total = torch.cuda.mem_get_info(device)
    host_available = stages._mem_available_bytes()
    info = {"mode": "memmap_fp16", "token_bytes": int(cache.nbytes),
            "cuda_free_bytes_before": int(cuda_free), "cuda_total_bytes": int(cuda_total),
            "mem_available_bytes_before": int(host_available), "load_seconds": time.perf_counter() - started,
            "storage_reason": "v2 batch-gather memmap to avoid simultaneous pinned copies of real and sim tokens"}
    return cache, "memmap_fp16", info


def _align_lr(step: int, total_steps: int = STEPS) -> float:
    if step < 500:
        return 1e-4 * step / 500.0
    progress = min(1.0, (step - 500) / (total_steps - 500))
    return 1e-4 * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_gc_align(settings: GCAlignSettings = V1_SETTINGS) -> dict:
    real_cache_path = stages._head_tokens_path()
    sim_cache_path = Path(read_json(settings.tokens_dir / "summary.json")["cache_path"])
    label_files = [stages.LABEL_DIR / name for name in ("row_index.npy", "zhat.npy", "mprev.npy", "goals.npy", "weights.npy", "summary.json")]
    inputs = [ROWS, stages.V2_NORM, stages.CMD_FILE, stages.CMD_MEAN_STD, HEAD_ROW_FRAME,
              stages.HEAD_SUMMARY, real_cache_path, REAL_TOKEN_SUMMARY, sim_cache_path,
              settings.tokens_dir / "summary.json", V3_ROOT / f"{settings.tokens_stage}.done.json",
              V3_ROOT / f"{settings.views_stage}.done.json", settings.start_checkpoint, *label_files,
              V3_ROOT / "labels_cmd.done.json", V3_ROOT / "gc_v3.done.json"]
    config = {"stage": settings.train_stage, "continue_from": str(settings.start_checkpoint), "steps": settings.steps,
              "batch": BATCH, "align_batch": ALIGN_BATCH, "lambda_align": 1.0,
              "align_loss": "mean_i(||h_sim-h_real.detach||^2)/(mean_i||h_ref_i-mean(h_ref)||^2+1e-6)",
              "pool": "HeadTokenPool; strict GC v3 initialization", "flow": "ConditionalFlowVectorField(228,50); strict GC v3 initialization",
              "sampling": "GC v3 labels and crop unchanged; flow loss on real tokens only",
              "optimizer": "Adam betas=(0.9,0.999), eps=1e-8, wd=0",
              "lr": {"peak": 1e-4, "warmup": 500, "cosine_end": settings.steps},
              "ema": "_ema_decay(100000 + local_step)", "seed": 0,
              "checkpoints": list(settings.checkpoints)}
    if settings.version == "v2":
        config["token_storage"] = "read-only fp16 memmaps; batch gather to GPU"
    out_paths = [settings.train_dir / f"ema_{step}.pt" for step in settings.checkpoints] + [settings.train_dir / "summary.json"]
    started, input_sha, config_sha, done = stage_start(settings.train_stage, inputs, config, out_paths)
    if done is not None:
        return {"stage": settings.train_stage, "skipped": True, **done["result"]}
    if not torch.cuda.is_available():
        raise PolicyLearningError("gc_align training requires CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    initial = torch.load(settings.start_checkpoint, map_location=device, weights_only=True)
    pool = HeadTokenPool().to(device)
    flow = ConditionalFlowVectorField(228, 50).to(device)
    pool.load_state_dict(initial["pool"], strict=True)
    flow.load_state_dict(initial["flow"], strict=True)
    ema_pool = {key: value.detach().clone() for key, value in pool.state_dict().items()}
    ema_flow = {key: value.detach().clone() for key, value in flow.state_dict().items()}
    optimizer = torch.optim.Adam([*pool.parameters(), *flow.parameters()], lr=0.0,
                                 betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    beta_dist = torch.distributions.Beta(torch.tensor(1.5, device=device), torch.tensor(1.0, device=device))
    sample_gen = torch.Generator(device=device).manual_seed(0)
    rows = stages._load_npz(ROWS, ("states", "train_mask", "row_trial", "row_ids", "trial_names", "zhat_raw", "mprev"))
    row_frame_np = np.asarray(np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False), dtype=np.int64)
    if settings.version == "v2":
        real_storage, real_mode, real_info = _open_head_tokens_memmap(real_cache_path, device)
        sim_storage, sim_mode, sim_info = _open_head_tokens_memmap(sim_cache_path, device)
    else:
        real_storage, real_mode, real_info = stages._preload_head_tokens(real_cache_path, device)
        sim_storage, sim_mode, sim_info = stages._preload_head_tokens(sim_cache_path, device)
    if len(row_frame_np) != len(rows["states"]) or np.any(row_frame_np < 0):
        raise PolicyLearningError("row_frame contains an invalid GC training frame")
    rendered = np.load(settings.views_dir / "rendered.npy", mmap_mode="r", allow_pickle=False)
    row_frame_gpu = torch.as_tensor(row_frame_np.copy(), dtype=torch.long, device=device)
    rendered_gpu = torch.as_tensor(np.asarray(rendered, dtype=bool).copy(), dtype=torch.bool, device=device)
    rest_gpu = torch.as_tensor(rows["states"][:, 64:156].copy(), dtype=torch.float32, device=device)
    label_index = np.asarray(np.load(stages.LABEL_DIR / "row_index.npy", mmap_mode="r", allow_pickle=False), dtype=np.int64)
    goals = np.load(stages.LABEL_DIR / "goals.npy", mmap_mode="r", allow_pickle=False)
    weights = np.load(stages.LABEL_DIR / "weights.npy", mmap_mode="r", allow_pickle=False)
    zhat = np.load(stages.LABEL_DIR / "zhat.npy", mmap_mode="r", allow_pickle=False)
    mprev = np.load(stages.LABEL_DIR / "mprev.npy", mmap_mode="r", allow_pickle=False)
    if len(label_index) == 0 or np.any(label_index < 0) or np.any(label_index >= len(rows["states"])):
        raise PolicyLearningError("GC label row_index contains invalid global data rows")
    if np.any(row_frame_np[label_index] >= len(rendered)):
        raise PolicyLearningError("GC training row points outside sim token cache")
    label_row_gpu = torch.as_tensor(label_index, dtype=torch.long, device=device)
    goals_gpu = torch.as_tensor(np.array(goals, copy=True), dtype=torch.float32, device=device)
    weights_gpu = torch.as_tensor(np.array(weights, copy=True), dtype=torch.float32, device=device)
    zhat_gpu = torch.as_tensor(np.array(zhat, copy=True), dtype=torch.float32, device=device)
    mprev_gpu = torch.as_tensor(np.array(mprev, copy=True), dtype=torch.float32, device=device)
    if goals_gpu.shape[1:] != (65, 50) or weights_gpu.shape != goals_gpu.shape[:2]:
        raise PolicyLearningError(f"GC command labels have invalid shapes: {tuple(goals_gpu.shape)}, {tuple(weights_gpu.shape)}")
    count = len(label_index)
    real_pinned = torch.empty((BATCH, 196, 768), dtype=torch.float16, pin_memory=True) if real_mode == "pinned_cpu_fp16" else None
    sim_pinned = torch.empty((ALIGN_BATCH, 196, 768), dtype=torch.float16, pin_memory=True) if sim_mode == "pinned_cpu_fp16" else None
    loss_curve = []
    checkpoint_states = {}
    training_started = time.perf_counter()
    interval_started = training_started
    last_log = 0
    last_align = None
    transfer_events: list[torch.cuda.Event] = []
    for step in range(settings.steps):
        for event in transfer_events:
            event.synchronize()
        transfer_events.clear()
        chosen_local = torch.randint(count, (BATCH,), generator=sample_gen, device=device)
        chosen_rows = label_row_gpu[chosen_local]
        frame_indices = row_frame_gpu[chosen_rows]
        real_tokens = _gather_token_batch(real_storage, real_mode, frame_indices, device, real_pinned)
        if real_mode == "pinned_cpu_fp16":
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
            transfer_events.append(event)
        scale = 0.85 + 0.15 * torch.rand(BATCH, device=device, generator=sample_gen)
        span = 1.0 - scale
        cx = (2.0 * torch.rand(BATCH, device=device, generator=sample_gen) - 1.0) * span
        cy = (2.0 * torch.rand(BATCH, device=device, generator=sample_gen) - 1.0) * span
        crop_params = torch.stack((scale, cx, cy), dim=1)
        h = pool(token_grid_affine_crop(real_tokens, crop_params))
        probabilities = weights_gpu[chosen_local]
        cumulative = torch.cumsum(probabilities, dim=1)
        uniforms = torch.rand((BATCH, 1), device=device, generator=sample_gen) * cumulative[:, -1:]
        slots = torch.sum(cumulative <= uniforms, dim=1)
        goal_batch = goals_gpu[chosen_local, slots]
        z_batch = zhat_gpu[chosen_local]
        m_batch = mprev_gpu[chosen_local, None]
        condition = torch.cat((h, rest_gpu[chosen_rows], z_batch * m_batch, m_batch), dim=1)
        noise = torch.randn(goal_batch.shape, dtype=torch.float32, device=device)
        beta = beta_dist.sample((BATCH, 1))
        times = 0.999 * (1.0 - beta)
        mixed = (1.0 - times) * noise + times * goal_batch
        prediction = flow(condition, mixed, times)
        flow_loss = torch.mean((prediction - (goal_batch - noise)) ** 2)
        align_rows = frame_indices[:ALIGN_BATCH]
        valid_align = rendered_gpu[align_rows]
        if torch.any(valid_align):
            selected_frames = align_rows[valid_align]
            sim_tokens = _gather_token_batch(sim_storage, sim_mode, selected_frames, device,
                                             sim_pinned[:int(valid_align.sum())] if sim_pinned is not None else None)
            if sim_mode == "pinned_cpu_fp16":
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(device))
                transfer_events.append(event)
            sim_crop = token_grid_affine_crop(sim_tokens, crop_params[:ALIGN_BATCH][valid_align])
            h_sim = pool(sim_crop)
            h_ref = h[:ALIGN_BATCH][valid_align].detach()
            numerator = torch.sum((h_sim - h_ref) ** 2, dim=1).mean()
            centered = h_ref - h_ref.mean(dim=0, keepdim=True)
            denominator = torch.sum(centered ** 2, dim=1).mean().detach() + 1e-6
            align_loss = numerator / denominator
        else:
            align_loss = torch.zeros((), device=device)
        loss = flow_loss + align_loss
        if not torch.isfinite(loss) or not torch.isfinite(align_loss):
            raise PolicyLearningError(f"gc_align loss became non-finite at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        learning_rate = _align_lr(step, settings.steps)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.step()
        decay = stages._ema_decay(100_000 + step)
        with torch.no_grad():
            for key, value in pool.state_dict().items():
                ema_pool[key].mul_(decay).add_(value, alpha=1.0 - decay)
            for key, value in flow.state_dict().items():
                ema_flow[key].mul_(decay).add_(value, alpha=1.0 - decay)
        completed = step + 1
        last_align = float(align_loss.detach().cpu())
        if completed == 1000 or completed % 2500 == 0 or completed == settings.steps:
            torch.cuda.synchronize(device)
            interval = time.perf_counter() - interval_started
            elapsed = time.perf_counter() - training_started
            item = {"step": completed, "flow_mse": float(flow_loss.detach().cpu()),
                    "l_align": last_align, "step_seconds": interval / (completed - last_log),
                    "eta_seconds": elapsed / completed * (settings.steps - completed),
                    "learning_rate": learning_rate}
            loss_curve.append(item)
            print(f"{settings.train_stage} step={completed}/{settings.steps} flow_mse={item['flow_mse']:.8g} "
                  f"L_align={last_align:.8g} step_seconds={item['step_seconds']:.6f} "
                  f"eta_seconds={item['eta_seconds']:.1f}", flush=True)
            last_log, interval_started = completed, time.perf_counter()
        if completed in settings.checkpoints:
            checkpoint_states[completed] = {
                "pool": {key: value.detach().cpu().clone() for key, value in ema_pool.items()},
                "flow": {key: value.detach().cpu().clone() for key, value in ema_flow.items()},
            }
    torch.cuda.synchronize(device)
    settings.train_dir.mkdir(parents=True, exist_ok=False)
    hashes = {str(step): stages._write_checkpoint_once(settings.train_dir / f"ema_{step}.pt", checkpoint_states[step])
              for step in settings.checkpoints}
    result = {"stage": settings.train_stage, "start_checkpoint": str(settings.start_checkpoint), "steps": settings.steps,
              "batch": BATCH, "alignment_batch": ALIGN_BATCH, "loss_and_timing": loss_curve,
              "l_align_start": loss_curve[0]["l_align"] if loss_curve else None,
              "l_align_end": last_align, "checkpoint_sha256": hashes,
              "token_storage": {"real": real_info, "sim": sim_info},
              "device": torch.cuda.get_device_name(device),
              "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
              "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
              "seconds": time.perf_counter() - started, "training_seconds": time.perf_counter() - training_started,
              "config": config}
    json_once(settings.train_dir / "summary.json", result)
    del real_storage, sim_storage, pool, flow, real_tokens, sim_tokens
    torch.cuda.empty_cache()
    return finish_stage(settings.train_stage, input_sha, config_sha, out_paths, result)


def _pool_cached(pool, cache_path: Path, frames: np.ndarray, device, *, batch: int = 64) -> np.ndarray:
    cache = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    result = np.empty((len(frames), 128), dtype=np.float32)
    for lo in range(0, len(frames), batch):
        hi = min(len(frames), lo + batch)
        frame_ids = np.asarray(frames[lo:hi], dtype=np.int64)
        tokens = torch.from_numpy(stages._read_cached_tokens_sorted(cache, frame_ids)).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            result[lo:hi] = pool(tokens).float().cpu().numpy()
    return result


def _pctl(values: np.ndarray, points=(50, 90)) -> list[float | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return [float(np.percentile(array, p)) if len(array) else None for p in points]


def _phase_embedding_metrics(query_features: np.ndarray, ref_features: np.ndarray,
                             data: dict, query_rows_v1: np.ndarray, device) -> dict:
    from boost.perception.policy_learning.tcn_variant_report import _progress_rows

    ref = torch.as_tensor(np.asarray(ref_features, dtype=np.float32), device=device)
    queries = torch.as_tensor(np.asarray(query_features, dtype=np.float32), device=device)
    trial = np.asarray(data["trial_by_row"]).astype(str)
    row_ids = np.asarray(data["v1"]["row_ids"], dtype=np.int64)
    u = np.asarray(data["u"], dtype=np.float64)
    unique_trials = np.unique(trial)
    by_trial = {name: np.flatnonzero(trial == name) for name in unique_trials}
    nearest_u_error, start_correct = [], []
    for lo in range(0, len(queries), 16):
        hi = min(len(queries), lo + 16)
        dist = torch.cdist(queries[lo:hi], ref).cpu().numpy()
        for local, query_idx in enumerate(range(lo, hi)):
            global_v1 = int(query_rows_v1[query_idx])
            own = trial[global_v1]
            distances = dist[local]
            best = []
            for name, indices in by_trial.items():
                if name == own:
                    continue
                i = int(indices[np.argmin(distances[indices])])
                best.append((float(distances[i]), float(u[i])))
            if len(best) < 20:
                raise PolicyLearningError(f"only {len(best)} other real trials for C3")
            best.sort(key=lambda pair: pair[0])
            predicted_u = float(np.median([item[1] for item in best[:20]]))
            true_u = float(u[global_v1])
            nearest_u_error.append(abs(predicted_u - true_u))
            if true_u <= 0.3:
                start_correct.append(predicted_u <= 0.3)
    return {"count": len(nearest_u_error), "abs_u_error_p50_p90": _pctl(np.asarray(nearest_u_error)),
            "u_true_le_0_3_classified_le_0_3_fraction": float(np.mean(start_correct)) if start_correct else None,
            "u_true_le_0_3_count": len(start_correct)}


def _row_key_lookup(rows: dict) -> dict[tuple[str, int], int]:
    names = rows["trial_names"].astype(str)
    return {(str(names[int(tid)]), int(row)): index for index, (tid, row) in
            enumerate(zip(rows["row_trial"], rows["row_ids"], strict=True))}


def _checkpoint_eval(step: int | str, checkpoint: Path, rows: dict, selected: np.ndarray,
                     future: np.ndarray, all_eval_rows: np.ndarray, decision_positions: np.ndarray,
                     phase_data: dict, v1_for_v2: np.ndarray, v1_keys: list[tuple[str, int]],
                     diag_keys: list[tuple[str, int]], row_frame: np.ndarray,
                     real_cache: Path, sim_cache: Path, device, theta: float, kin,
                     *, checkpoint_ref_dir: Path, compute_action: bool = True,
                     write_reference: bool = True) -> dict:
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    pool = HeadTokenPool().to(device).eval()
    pool.load_state_dict(state["pool"], strict=True)
    names = rows["trial_names"].astype(str)
    v2_keys = [(str(names[int(tid)]), int(row)) for tid, row in zip(rows["row_trial"], rows["row_ids"], strict=True)]
    v2_lookup = {key: index for index, key in enumerate(v2_keys)}
    try:
        ref_indices = np.asarray([v2_lookup[key] for key in v1_keys], dtype=np.int64)
    except KeyError as exc:
        raise PolicyLearningError(f"V1 reference row does not align to V2 rows: {exc}") from exc
    real_ref_frames = row_frame[ref_indices]
    h_real_all = _pool_cached(pool, real_cache, real_ref_frames, device)
    sim_frames = row_frame[selected]
    h_sim = _pool_cached(pool, sim_cache, sim_frames, device)
    h_real_selected_lookup = {key: value for key, value in zip(v1_keys, h_real_all, strict=True)}
    selected_keys = [(str(names[int(rows["row_trial"][row])]), int(rows["row_ids"][row])) for row in selected]
    h_real_selected = np.asarray([h_real_selected_lookup[key] for key in selected_keys], dtype=np.float32)
    dist_num = np.mean(np.sum((h_sim - h_real_selected) ** 2, axis=1))
    dist_den = float(np.var(h_real_selected)) + 1e-12
    c2 = {"count": len(selected), "mean_squared_distance_over_var": float(dist_num / dist_den),
          "mean_squared_distance": float(dist_num), "var_h_real": float(dist_den - 1e-12)}
    c3_sim = _phase_embedding_metrics(h_sim, h_real_all, phase_data, v1_for_v2[selected], device)
    c3_real = _phase_embedding_metrics(h_real_selected, h_real_all, phase_data, v1_for_v2[selected], device)

    metrics = None
    if compute_action:
        prediction = stages._predict_training_rows("gc", rows, all_eval_rows, step=100_000,
                                                    checkpoint_path=checkpoint)
        metrics = stages._decision_metrics(rows, selected, future,
                                           prediction[decision_positions], theta, kin)
    ref_path = None
    if write_reference:
        diag_lookup = {key: index for index, key in enumerate(v1_keys)}
        try:
            diag_order = np.asarray([diag_lookup[key] for key in diag_keys], dtype=np.int64)
        except KeyError as exc:
            raise PolicyLearningError(f"diag/real_ref key is absent from V1 rows: {exc}") from exc
        ref_path = checkpoint_ref_dir / f"real_ref_h_gc_{step}.npz"
        if ref_path.exists():
            raise PolicyLearningError(f"C4 temporary output already exists: {ref_path}")
        with ref_path.open("xb") as stream:
            np.savez_compressed(stream, trial=np.asarray([key[0] for key in diag_keys]),
                                row=np.asarray([key[1] for key in diag_keys], dtype=np.int64),
                                h_gc=h_real_all[diag_order].astype(np.float32))
    if compute_action:
        del prediction
    del pool
    torch.cuda.empty_cache()
    return {"checkpoint": str(checkpoint), "step": step, "C1_real_action": metrics,
            "C2_sim_real_h": c2, "C3_sim_query": c3_sim, "C3_real_query_upper_bound": c3_real,
            "C4_real_reference": str(ref_path) if ref_path is not None else None}


def run_check_gc_align(settings: GCAlignSettings = V1_SETTINGS) -> dict:
    from boost.perception.policy_learning.tcn_variant_report import _progress_rows

    real_cache = stages._head_tokens_path()
    sim_cache = Path(read_json(settings.tokens_dir / "summary.json")["cache_path"])
    checkpoint_paths = [settings.train_dir / f"ema_{step}.pt" for step in settings.checkpoints]
    reference_outputs = [settings.train_dir / f"real_ref_h_gc_{step}.npz" for step in settings.checkpoints]
    outputs = [settings.check_dir / "summary.json", settings.check_dir / "checkpoints.json", *reference_outputs]
    from boost.perception.policy_learning.common import GRAPH_ROOT
    hand_pose_files = sorted((GRAPH_ROOT / "hand_pose").glob("*.npz"))
    if not hand_pose_files:
        raise PolicyLearningError(f"phase hand_pose inputs are missing under {GRAPH_ROOT / 'hand_pose'}")
    inputs = [ROWS, stages.CMD_FILE, stages.CMD_MEAN_STD, stages.LABEL_DIR / "summary.json",
              real_cache, sim_cache, settings.views_dir / "rendered.npy", HEAD_ROW_FRAME,
              V3_ROOT / f"{settings.train_stage}.done.json", settings.train_dir / "summary.json", *checkpoint_paths, CHECK_BASELINE,
              V3_ROOT / "diag/real_ref.npz", SPLIT_PATH, stages.THETA_SUMMARY,
              V1_ROOT / "data/rows.npz", *hand_pose_files]
    if settings.version == "v2":
        inputs.extend([V3_ROOT / f"{settings.tokens_stage}.done.json",
                       V3_ROOT / f"{settings.views_stage}.done.json",
                       CHECK_DIR / "summary.json"])
    config = {"stage": settings.check_stage,
              "checkpoints": (["gc/ema_100000.pt", *[f"gc_align/ema_{step}.pt" for step in CHECKPOINTS]]
                              if settings.version == "v1" else
                              ["gc/ema_100000.pt", "gc_align/ema_10000.pt",
                               *[f"gc_align_v2/ema_{step}.pt" for step in settings.checkpoints]]),
              "C1": "heldout row_id%5==0, same _heldout_decisions/_decision_metrics", "C2": "mean ||h_sim-h_real||^2 / var(h_real), no crop",
              "C3": "heldout sim and real query; real references all V1 rows; leave own trial out; 20 distinct nearest trials",
              "C4": "real pool output uncropped in diag/real_ref.npz key order"}
    started, input_sha, config_sha, done = stage_start(settings.check_stage, inputs, config, outputs)
    if done is not None:
        return {"stage": settings.check_stage, "skipped": True, **done["result"]}
    for output in outputs:
        if output.exists():
            raise PolicyLearningError(f"check_gc_align output exists without marker: {output}")
    if not torch.cuda.is_available():
        raise PolicyLearningError("check_gc_align requires CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    rows = stages._load_npz(ROWS)
    selected, future, identities = stages._heldout_decisions(rows)
    all_eval = np.unique(np.concatenate((selected, identities))).astype(np.int64)
    eval_lookup = {int(row): i for i, row in enumerate(all_eval)}
    decision_positions = np.asarray([eval_lookup[int(row)] for row in selected], dtype=np.int64)
    phase_data = _phase_load_reference_data()
    phase_v1_keys = [(str(name), int(row)) for name, row in zip(
        phase_data["v1"]["trial_names"][phase_data["v1"]["row_trial"]].astype(str),
        phase_data["v1"]["row_ids"], strict=True)]
    phase_v1_lookup = {key: index for index, key in enumerate(phase_v1_keys)}
    v2_names = rows["trial_names"].astype(str)
    v2_keys = [(str(v2_names[int(tid)]), int(row)) for tid, row in zip(rows["row_trial"], rows["row_ids"], strict=True)]
    try:
        v1_for_v2 = np.asarray([phase_v1_lookup[key] for key in v2_keys], dtype=np.int64)
    except KeyError as exc:
        raise PolicyLearningError(f"v2 row absent from V1 progress data: {exc}") from exc
    row_frame = np.asarray(np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False), dtype=np.int64)
    with np.load(V3_ROOT / "diag/real_ref.npz", allow_pickle=False) as ref:
        diag_keys = [(str(t), int(r)) for t, r in zip(ref["trial"], ref["row"], strict=True)]
    if len(phase_v1_keys) != len(set(phase_v1_keys)) or set(phase_v1_keys) != set(diag_keys):
        raise PolicyLearningError("diag/real_ref keys do not exactly match V1 progress rows")
    theta_doc = read_json(stages.THETA_SUMMARY)
    theta_values = [float(item["arms"]["right"]["theta"]) for item in theta_doc["per_trial"].values()
                    if item["arms"]["right"]["theta"] is not None]
    theta = float(np.median(theta_values))
    kin = G1Dex1Model()
    baseline = read_json(CHECK_BASELINE)["by_policy"]["gc_v3"]
    temp_ref_dir = settings.train_dir / f"check_refs.building.{os.getpid()}"
    if temp_ref_dir.exists():
        shutil.rmtree(temp_ref_dir)
    temp_ref_dir.mkdir(parents=True)
    smoke_indices = selected[:2]
    smoke_result = _checkpoint_eval(
        "smoke_5000", checkpoint_paths[0], rows, smoke_indices, future[:2], smoke_indices,
        np.arange(len(smoke_indices), dtype=np.int64), phase_data, v1_for_v2,
        phase_v1_keys, diag_keys, row_frame, real_cache, sim_cache, device, theta, kin,
        checkpoint_ref_dir=temp_ref_dir, compute_action=True, write_reference=False,
    )
    if (smoke_result["C1_real_action"]["count"] != len(smoke_indices)
            or smoke_result["C2_sim_real_h"]["count"] != len(smoke_indices)
            or smoke_result["C3_sim_query"]["count"] != len(smoke_indices)
            or smoke_result["C3_real_query_upper_bound"]["count"] != len(smoke_indices)):
        raise PolicyLearningError("small-input C1-C3 verification did not cover both rows")
    small_input_precheck = {"pass": True, "row_count": len(smoke_indices),
                            "checkpoint": str(checkpoint_paths[0]),
                            "C1_count": smoke_result["C1_real_action"]["count"],
                            "C2_count": smoke_result["C2_sim_real_h"]["count"],
                            "C3_sim_count": smoke_result["C3_sim_query"]["count"],
                            "C3_real_count": smoke_result["C3_real_query_upper_bound"]["count"]}
    if settings.version == "v1":
        original = _checkpoint_eval("orig", ORIG_CKPT, rows, selected, future, all_eval,
                                    decision_positions, phase_data, v1_for_v2, phase_v1_keys,
                                    diag_keys, row_frame, real_cache, sim_cache, device, theta, kin,
                                    checkpoint_ref_dir=temp_ref_dir, compute_action=False,
                                    write_reference=False)
        results = [{"checkpoint": str(ORIG_CKPT), "step": "orig", "C1_real_action": baseline,
                    "C2_sim_real_h": original["C2_sim_real_h"],
                    "C3_sim_query": original["C3_sim_query"],
                    "C3_real_query_upper_bound": original["C3_real_query_upper_bound"],
                    "C4_real_reference": None}]
    else:
        prior = read_json(CHECK_DIR / "summary.json")["checkpoints"]
        by_step = {str(item["step"]): item for item in prior}
        if "orig" not in by_step or "10000" not in by_step:
            raise PolicyLearningError("v1 check summary lacks orig or 10k checkpoint rows")
        results = [dict(by_step["orig"]), dict(by_step["10000"])]
        results[1]["step"] = "v1_10000"
    for step, checkpoint in zip(settings.checkpoints, checkpoint_paths, strict=True):
        results.append(_checkpoint_eval(step, checkpoint, rows, selected, future, all_eval,
                                        decision_positions, phase_data, v1_for_v2, phase_v1_keys,
                                        diag_keys, row_frame, real_cache, sim_cache, device, theta, kin,
                                        checkpoint_ref_dir=temp_ref_dir))
    for step in settings.checkpoints:
        os.replace(temp_ref_dir / f"real_ref_h_gc_{step}.npz",
                   settings.train_dir / f"real_ref_h_gc_{step}.npz")
    shutil.rmtree(temp_ref_dir)
    summary = {"stage": settings.check_stage, "baseline": str(CHECK_BASELINE),
               "heldout_decision_count": int(len(selected)), "checkpoints": results,
               "small_input_precheck": small_input_precheck,
               "sim_views": read_json(settings.views_dir / "summary.json"),
               "sim_tokens": read_json(settings.tokens_dir / "summary.json"),
               "gc_align_training": read_json(settings.train_dir / "summary.json"),
               "seconds": time.perf_counter() - started}
    settings.check_dir.mkdir(parents=True, exist_ok=False)
    json_once(settings.check_dir / "checkpoints.json", {"checkpoints": results})
    json_once(settings.check_dir / "summary.json", summary)
    return finish_stage(settings.check_stage, input_sha, config_sha, outputs, summary)


def _phase_load_reference_data():
    from boost.sim.mujoco.gc_walk_gray_client import _phase_load_real_data
    return _phase_load_real_data()


def write_report() -> Path:
    views = read_json(SIM_VIEWS_DIR / "summary.json")
    tokens = read_json(SIM_TOKENS_DIR / "summary.json")
    training = read_json(GC_ALIGN_DIR / "summary.json")
    checks = read_json(CHECK_DIR / "summary.json")
    lines = ["# BOOST gray v3 — GC head sim-paired alignment (gc_align)", "",
             "## Stage time and render checks", "",
             "| Stage | seconds | Details |", "|---|---:|---|",
             f"| sim_views | {views['seconds']:.3f} | {views['rendered_frame_count']}/{views['rendered_frame_count'] + views['unlinked_frame_count']} rendered; P1 aggregate IoU {views['p1']['aggregate_iou']:.6f} |",
             f"| sim_tokens | {tokens['seconds']:.3f} | cache `{tokens['cache_path']}`; {tokens['cache_bytes']} bytes; P2 pool max abs {tokens['verification']['pool_max_abs_diff']:.8g} |",
             f"| gc_align | {training['seconds']:.3f} | train {training['training_seconds']:.3f}s; peak GPU allocated {training['gpu_peak_allocated_bytes']} bytes |",
             f"| check_gc_align | {checks['seconds']:.3f} | {checks['heldout_decision_count']} held-out decisions |",
             "", "## sim_views", "",
             f"- pelvis world xyz: `{views['root_pose']['pelvis_xyz_world_m']}` m; quaternion wxyz `{views['root_pose']['pelvis_quat_wxyz']}`",
             f"- table dz: {views['table_dz_m']} m; real table height: {views['h_table_real_m']} m",
             f"- phase frames: {views['phase_frame_counts']}; rendered: {views['rendered_frame_count']}; unlinked: {views['unlinked_frame_count']}",
             f"- phase 0 outside table: {views['phase0_target_outside_table_count']}; phase 2 clamped: {views['phase2_clamped_count']}; median fallback trials: {views['median_fallback_trial_count']}",
             f"- calibration SHA256: `{views['calibration_sha256']}`; model signature: `{views['model_signature']}`",
             f"- P1 validation frames: {views['p1']['validation_frame_count']}; aggregate IoU: {views['p1']['aggregate_iou']:.6f}",
             "", "## sim_tokens P2", "",
             f"- cache: `{tokens['cache_path']}`; shape `{tokens['shape']}`; dtype `{tokens['dtype']}`; bytes {tokens['cache_bytes']}; SSD fallback {tokens['used_ssd_fallback']}",
             f"- 8-frame pool max absolute difference: {tokens['verification']['pool_max_abs_diff']:.8g}",
             "", "## GC alignment training", "",
             "| Step | Flow MSE | L_align | Step seconds | ETA seconds |", "|---:|---:|---:|---:|---:|"]
    for item in training["loss_and_timing"]:
        lines.append(f"| {item['step']} | {item['flow_mse']:.8g} | {item['l_align']:.8g} | {item['step_seconds']:.6f} | {item['eta_seconds']:.1f} |")
    lines.extend(("", f"L_align start/end: {training['l_align_start']} / {training['l_align_end']}",
                  f"Token preload modes: real `{training['token_storage']['real']['mode']}`, sim `{training['token_storage']['sim']['mode']}`.",
                  "", "## C1–C3 checkpoint evaluation", "",
                  "| Checkpoint | C1 held-out WP1 pos p50/p90 by phase (mm) | C1 IK failure | C1 grip-close | C2 sim/real h²/var | C3 sim | C3 real upper bound |",
                  "|---|---|---:|---|---:|---|---|") )
    for item in checks["checkpoints"]:
        c1 = item["C1_real_action"]
        c2 = f"{item['C2_sim_real_h']['mean_squared_distance_over_var']:.6g}"
        c3s = f"{item['C3_sim_query']['abs_u_error_p50_p90']} / start={item['C3_sim_query']['u_true_le_0_3_classified_le_0_3_fraction']}"
        c3r = f"{item['C3_real_query_upper_bound']['abs_u_error_p50_p90']} / start={item['C3_real_query_upper_bound']['u_true_le_0_3_classified_le_0_3_fraction']}"
        pos = ", ".join(f"{phase}:{c1['by_phase'][phase]['waypoint1_position_error_mm']['p50']:.2f}/{c1['by_phase'][phase]['waypoint1_position_error_mm']['p90']:.2f}"
                         for phase in ("0", "1", "2"))
        lines.append(f"| {item['step']} | {pos} | {c1['ik_failure_rate']:.6f} | "
                     f"{[c1['by_phase'][phase]['grip_close_ratio'] for phase in ('0','1','2')]} | {c2} | {c3s} | {c3r} |")
    lines.extend(("", "## Contact sheet", "",
                  f"Path: `{CONTACT_SHEET}`.",
                  "", "### Three-cell preview", "",
                  f"![Three phase representative real/sim paired tiles]({CONTACT_PREVIEW})",
                  "", "## Implementation error appendix", ""))
    lines.extend(f"- {item}" for item in IMPLEMENTATION_ERRORS)
    lines.append("")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if REPORT.exists():
        previous = REPORT.read_text(encoding="utf-8")
        if "gc_align" in previous:
            raise PolicyLearningError(f"refusing to overwrite existing gc_align report: {REPORT}")
        content = "\n".join(lines) + "\n\n---\n\n" + previous
    else:
        content = "\n".join(lines)
    REPORT.write_text(content, encoding="utf-8")
    return REPORT


def run_sim_views(settings: GCAlignSettings = V1_SETTINGS) -> dict:
    """Run the unchanged v1 stage or the root-aligned v2 stage via settings."""
    if settings.version == "v1":
        return _run_sim_views_v1()
    if settings.version == "v2":
        selected = settings if settings.root_qpos7 is not None else _settings_v2_with_latest_root()
        return _run_sim_views_v2(selected)
    raise ValueError(f"unsupported GC alignment settings version: {settings.version}")


def run_sim_views_v2() -> dict:
    return run_sim_views(_settings_v2_with_latest_root())


def run_sim_tokens_v2() -> dict:
    return run_sim_tokens(V2_SETTINGS)


def run_gc_align_v2() -> dict:
    return run_gc_align(V2_SETTINGS)


def run_check_gc_align_v2() -> dict:
    result = run_check_gc_align(V2_SETTINGS)
    report = V2_SETTINGS.report if V2_SETTINGS.report.exists() else write_report_v2()
    return {**result, "report_path": str(report)}


def write_report_v2() -> Path:
    views = read_json(V2_SETTINGS.views_dir / "summary.json")
    tokens = read_json(V2_SETTINGS.tokens_dir / "summary.json")
    training = read_json(V2_SETTINGS.train_dir / "summary.json")
    checks = read_json(V2_SETTINGS.check_dir / "summary.json")
    if training.get("gpu_peak_allocated_bytes") is None:
        training_gpu = (f"nvidia-smi memory.used sampled max "
                        f"{training['gpu_memory_observed_nvidia_smi_peak_mib']} MiB; "
                        "torch allocator peak unavailable")
    else:
        training_gpu = (f"torch allocated {training['gpu_peak_allocated_bytes']} bytes; "
                        f"reserved {training['gpu_peak_reserved_bytes']} bytes")
    v1 = read_json(CHECK_DIR / "summary.json")["checkpoints"]
    v1_by_step = {str(item["step"]): item for item in v1}
    if "orig" not in v1_by_step or "10000" not in v1_by_step:
        raise PolicyLearningError("existing v1 check summary must contain orig and 10k checkpoint rows")
    result_by_step = {str(item["step"]): item for item in checks["checkpoints"]}
    original_c1 = result_by_step["orig"]["C1_real_action"]
    origin_p50 = original_c1["by_phase"]["0"]["waypoint1_position_error_mm"]["p50"]
    recommendation_candidates = []
    for step in V2_SETTINGS.checkpoints:
        item = result_by_step[str(step)]
        c1_p50 = item["C1_real_action"]["by_phase"]["0"]["waypoint1_position_error_mm"]["p50"]
        if c1_p50 <= origin_p50 + 3.0:
            c3 = item["C3_sim_query"]
            start_fraction = c3["u_true_le_0_3_classified_le_0_3_fraction"]
            abs_u_p50 = c3["abs_u_error_p50_p90"][0]
            recommendation_candidates.append((float(start_fraction), -float(abs_u_p50), step))
    if not recommendation_candidates:
        recommendation = None
    else:
        recommendation = max(recommendation_candidates)[2]

    lines = ["# BOOST gray v3 — GC head sim-paired alignment v2", "",
             "## Input root pose and scene placement", "",
             f"- run.json: `{views['root_pose_source']['run_json']}`",
             f"- cycles NPZ: `{views['root_pose_source']['cycles_npz']}`",
             f"- created_at: `{views['root_pose_source']['run_created_at']}`",
             f"- root_qpos7 xyz + quat wxyz: `{views['root_pose_source']['root_qpos7']}`",
             f"- pelvis world xyz: `{views['root_pose']['pelvis_position_world_m']}`; yaw {views['root_pose']['pelvis_yaw_rad']:.8f} rad",
             f"- G1 phase-0 outside-table: {views['G1']['outside_table_count']}/{views['G1']['phase0_frame_count']} = {views['G1']['outside_table_ratio']:.8%}; pass={views['G1']['pass']}",
             f"- phase-2 clamped frames: {views['phase2_clamp_distance_m']['count']}; clamp distance p50/p90 {views['phase2_clamp_distance_m']['distance_m_p50_p90']} m",
             f"- phase-0 vs F5 median reference trial xy distance p50/p90: {views['phase0_vs_F5_median_reference']['xy_distance_m_p50_p90']} m",
             f"- phase frame counts: {views['phase_frame_counts']}",
             f"- P1 robot-mask IoU: {views['p1']['aggregate_iou']:.8f} across {views['p1']['validation_frame_count']} frames; pass={views['p1']['pass']}",
             f"- P2 token pool max absolute difference: {tokens['verification']['pool_max_abs_diff']:.8g}; pass={tokens['verification']['pool_max_abs_diff'] <= 1e-2}",
             "", "## Stage time and resources", "",
             "| Stage | seconds | details |", "|---|---:|---|",
             f"| sim_views_v2 | {views['seconds']:.3f} | render {views['render_seconds']:.3f}s; {views['rendered_frame_count']} rendered |",
             f"| sim_tokens_v2 | {tokens['seconds']:.3f} | cache `{tokens['cache_path']}`; {tokens['cache_bytes']} bytes; GPU peak {tokens['gpu_peak_allocated_bytes']} bytes |",
             f"| gc_align_v2 | {training['seconds']:.3f} | train {training['training_seconds']:.3f}s; GPU {training_gpu} |",
             f"| check_gc_align_v2 | {checks['seconds']:.3f} | {checks['heldout_decision_count']} held-out decisions |",
             "", "## GC checkpoint metrics", "",
             "| Checkpoint | C1 WP1 position error p50/p90 mm (phase 0,1,2) | C1 IK failure rate | C1 grip-close ratio (phase 0,1,2) | C2 sim/real h²/var | C3 sim start fraction | C3 sim | C3 real upper bound |",
             "|---|---|---:|---|---:|---:|---|---|"]

    selected_rows = [result_by_step["orig"], {**v1_by_step["10000"], "step": "v1_10000"}]
    selected_rows.extend(result_by_step[str(step)] for step in V2_SETTINGS.checkpoints)
    for item in selected_rows:
        c1, c2, c3s, c3r = (item["C1_real_action"], item["C2_sim_real_h"],
                            item["C3_sim_query"], item["C3_real_query_upper_bound"])
        c1p = ", ".join(
            f"{phase}:{c1['by_phase'][phase]['waypoint1_position_error_mm']['p50']:.2f}/"
            f"{c1['by_phase'][phase]['waypoint1_position_error_mm']['p90']:.2f}"
            for phase in ("0", "1", "2")
        )
        grip_close = ", ".join(str(c1["by_phase"][phase]["grip_close_ratio"])
                                for phase in ("0", "1", "2"))
        lines.append(
            f"| {item['step']} | {c1p} | {c1['ik_failure_rate']:.6f} | {grip_close} | "
            f"{c2['mean_squared_distance_over_var']:.6g} | "
            f"{c3s['u_true_le_0_3_classified_le_0_3_fraction']} | "
            f"{c3s['abs_u_error_p50_p90']} | {c3r['abs_u_error_p50_p90']} |"
        )
    lines.extend(("", "## Training curve", "",
                  "| Step | Flow MSE | L_align | Step seconds | ETA seconds | LR |",
                  "|---:|---:|---:|---:|---:|---:|"))
    for item in training["loss_and_timing"]:
        lines.append(f"| {item['step']} | {item['flow_mse']:.8g} | {item['l_align']:.8g} | "
                     f"{item['step_seconds']:.6f} | {item['eta_seconds']:.1f} | {item['learning_rate']:.8g} |")
    lines.extend(("", f"Recommended checkpoint: `{recommendation}`" if recommendation is not None
                  else "Recommended checkpoint: none meets the C1 phase-0 criterion.",
                  f"Recommendation rule input: orig phase-0 C1 WP1 p50 {origin_p50:.3f} mm; maximum allowed {origin_p50 + 3.0:.3f} mm.",
                  f"- Training: {training['steps']} steps, batch {training['batch']}, alignment batch {training['alignment_batch']}, lambda {training['config']['lambda_align']}; checkpoints {V2_SETTINGS.checkpoints}.",
                  "", "## Contact sheet", "",
                  f"![v2 sim/real contact sheet preview]({V2_SETTINGS.contact_preview})",
                  f"Full contact sheet: `{V2_SETTINGS.contact_sheet}`.",
                  "", "## Implementation errors", ""))
    lines.extend(f"- {item}" for item in IMPLEMENTATION_ERRORS_V2)
    if not IMPLEMENTATION_ERRORS_V2:
        lines.append("- None.")
    lines.append("")
    V2_SETTINGS.report.parent.mkdir(parents=True, exist_ok=True)
    if V2_SETTINGS.report.exists():
        raise PolicyLearningError(f"refusing to overwrite existing v2 report: {V2_SETTINGS.report}")
    V2_SETTINGS.report.write_text("\n".join(lines), encoding="utf-8")
    return V2_SETTINGS.report
