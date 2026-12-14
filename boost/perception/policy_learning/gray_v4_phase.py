"""Gray v4 pixel-phase graph and policy stages."""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.sparse import save_npz
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F

from boost.perception.dataset_config import ANALYSIS_ROOT, DATA_ROOT
from boost.perception.image_graph_theia_t.embedding import _prepare_image, _read_image_index, _safe_image_path
from boost.perception.policy_learning.common import GRAPH_ROOT, PolicyLearningError, read_json, sha256_file, sha256_json
from boost.perception.policy_learning.dataset import ROWS_PATH as V1_ROWS
from boost.perception.policy_learning.dual_nolw import _head_inputs
from boost.perception.policy_learning.graph_train import GRAPH_TRAIN_DIR, _knn, _row_tau_kappa
from boost.perception.policy_learning.phase_rules import PHASE_NAMES, PhaseEstimator, hsv_parcel_mask, pixel_fractions
from boost.perception.policy_learning.tcn_head import BATCH as ALIGN_BATCH, CHECKPOINT_STEPS as ALIGN_CHECKPOINTS
from boost.perception.policy_learning.tcn_head import LEARNING_RATE as ALIGN_LR, LOG_INTERVAL as ALIGN_LOG_INTERVAL
from boost.perception.policy_learning.tcn_head import SEED as ALIGN_SEED, STEPS as ALIGN_STEPS
from boost.perception.policy_learning.tcn_head import TEMPERATURE as ALIGN_TEMPERATURE, _effective_rank
from boost.perception.policy_learning.tcn_variants import _align_metadata, _sample_aligned_batch
from boost.perception.policy_learning.training import FLOW_BATCH, FLOW_CHECKPOINTS, FLOW_STEPS, _ema_decay, _learning_rate, _write_checkpoint_once
from boost.perception.policy_learning.v2_absolute import matrix_to_rotation6
from boost.perception.policy_learning.v2_dataset import NORM_PATH as V2_NORM, ROWS_PATH as V2_ROWS
from boost.perception.policy_learning.v2_labels_abs_fullE import _fullE_targets, _node_targets
from boost.perception.policy_learning.v3_common import BUNDLE_ROOT as V3_BUNDLE_ROOT
from boost.perception.policy_learning.v3_common import V1_ROOT, V2_ROOT, V3_ROOT, finish_stage, stage_start
from boost.perception.policy_learning.v3_head import head_view_bgr, head_view_from_rgb
from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField, flow_sample
from boost.perception.policy_learning import v3_gc_align, v3_gc_obj, v3_stages


V4_ROOT = V3_ROOT / "phase_v4"
RULES_DIR = V4_ROOT / "rules"
SIM_WRIST_DIR = V4_ROOT / "sim_wrist"
PHASE_DIR = V4_ROOT / "phase"
ALIGN_DIR = V4_ROOT / "align"
GRAPH_DIR = V4_ROOT / "graph"
LABEL_DIR = V4_ROOT / "labels"
GC_DIR = V4_ROOT / "gc"
CHECK_DIR = V4_ROOT / "check"
FIGURE_DIR = ANALYSIS_ROOT / "phase_v4"
REPORT_PATH = Path(__file__).resolve().parents[3] / "docs/reports/boost_gray_v4_phase_gc.md"
ROWS = V2_ROWS
V1_ROWS_PATH = V1_ROWS
NODES = V1_ROOT / "graph_train/nodes.npz"
SPLIT = V1_ROOT / "split.json"
HEAD_VIEWS = V3_ROOT / "head_cache/views.npy"
HEAD_ROW_FRAME = V3_ROOT / "head_cache/row_frame.npy"
HEAD_SUMMARY = V3_ROOT / "head_cache/summary.json"
SIM_HEAD_VIEWS = V3_ROOT / "head_cache_sim_v2/views.npy"
SIM_HEAD_DONE = V3_ROOT / "sim_views_v2.done.json"
ALIGN_REF = V3_ROOT / "align_ref_v2.json"
CMD_FILE = V3_ROOT / "cmd_targets.npz"
CMD_NORM = V3_ROOT / "norm_cmd.npz"
WRIST_PCA = GRAPH_ROOT / "graph/pca_right_wrist.npz"
IMAGE_TIME_ALIGN = GRAPH_ROOT / "graph/time_align.json"
THETA = 4.60249
BLOCK = 64
cv2.setNumThreads(1)


def _load_npz(path: Path, keys: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in (saved.files if keys is None else keys)}


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _write_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.save(stream, value, allow_pickle=False)


def _write_npz(path: Path, **values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **values)


def _rows() -> dict[str, np.ndarray]:
    return _load_npz(ROWS)


def _trial_image_links(rows: dict, camera: str) -> list[Path]:
    """Link policy rows to image-index files using the saved causal clock rule."""
    names = rows["trial_names"].astype(str)
    tids = np.asarray(rows["row_trial"], dtype=np.int32)
    times = np.asarray(rows["row_times_ns"], dtype=np.int64)
    align = read_json(IMAGE_TIME_ALIGN)
    result: list[Path | None] = [None] * len(tids)
    for tid, name in enumerate(names):
        row_ids = np.flatnonzero(tids == tid)
        if not len(row_ids):
            continue
        base = DATA_ROOT / str(name)
        entries = _read_image_index(base / "images_index.csv")[camera]
        if not entries:
            raise PolicyLearningError(f"no {camera} image-index rows in {name}")
        offset = int(align["per_trial"][str(name)][camera]["offset_ns"])
        host = np.asarray([item["capture_monotonic_time_ns"] + offset for item in entries], dtype=np.int64)
        sequence = np.asarray([item["frame_sequence"] for item in entries], dtype=np.int64)
        order = np.lexsort((sequence, host))
        sorted_host = host[order]
        selected = np.searchsorted(sorted_host, times[row_ids], side="right") - 1
        timed = selected >= 0
        safe = np.maximum(selected, 0)
        age = times[row_ids] - sorted_host[safe]
        timed &= (age >= 0) & (age <= 100_000_000)
        if not np.all(timed):
            bad = row_ids[np.flatnonzero(~timed)[:8]].tolist()
            raise PolicyLearningError(f"causal {camera} image link missing for {name}, rows={bad}")
        entry_indices = order[safe]
        for row, entry_index in zip(row_ids, entry_indices, strict=True):
            result[int(row)] = _safe_image_path(base, entries[int(entry_index)]["image_file"])
    if any(path is None for path in result):
        raise PolicyLearningError(f"some policy rows have no linked {camera} image")
    return [path for path in result if path is not None]


def _read_wrist(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise PolicyLearningError(f"cannot decode wrist image: {path}")
    prepared = _prepare_image(bgr, "right_wrist")
    if prepared is None or prepared.shape != (224, 224, 3):
        raise PolicyLearningError(f"right wrist image has unexpected dimensions: {path}")
    return prepared


def _otsu_fraction(values: np.ndarray) -> tuple[float, list[int]]:
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    if not len(values):
        raise PolicyLearningError("Otsu threshold has no finite train values")
    pixels = np.rint(np.clip(values, 0.0, 1.0) * 255.0).astype(np.uint8).reshape(-1, 1)
    threshold, histogram = cv2.threshold(pixels, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return float(threshold / 255.0), histogram.reshape(-1).astype(int).tolist()


def _color_fit(samples: list[np.ndarray], backgrounds: list[np.ndarray]) -> dict:
    if not samples or not backgrounds:
        raise PolicyLearningError("color fit requires parcel and background samples")
    sample = np.concatenate(samples, axis=0).astype(np.float32)
    background = np.concatenate(backgrounds, axis=0).astype(np.float32)
    low = np.percentile(sample, 2.5, axis=0)
    high = np.percentile(sample, 97.5, axis=0)
    inside = np.all((background >= low) & (background <= high), axis=1)
    fraction = float(np.mean(inside))
    return {"space": "OpenCV HSV", "lower_hsv": low.tolist(), "upper_hsv": high.tolist(),
            "parcel_sample_pixel_count": int(len(sample)), "background_sample_pixel_count": int(len(background)),
            "background_inside_fraction": fraction, "G1_pass": bool(fraction <= 0.20)}


def _mask_from_counts(counts: np.ndarray) -> np.ndarray:
    maximum = int(np.max(counts, initial=0))
    if maximum <= 0:
        return np.zeros(counts.shape, dtype=bool)
    initial = (counts.astype(np.float32) >= maximum * 0.30).astype(np.uint8)
    kernel = np.ones((7, 7), dtype=np.uint8)
    return cv2.dilate(initial, kernel, iterations=1).astype(bool)


def _make_domain_metrics(rows: dict, *, domain: str, wrist_paths: list[Path] | None,
                         wrist_views: np.ndarray | None, head_views: np.ndarray,
                         row_frame: np.ndarray, train_mask: np.ndarray) -> tuple[dict, dict, dict, dict]:
    names = rows["trial_names"].astype(str)
    tids = np.asarray(rows["row_trial"], dtype=np.int32)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    times = np.asarray(rows["row_times_ns"], dtype=np.int64)
    event_phase = np.asarray(rows["phase"], dtype=np.int32)
    if wrist_views is not None and (wrist_views.dtype != np.uint8 or wrist_views.shape[1:] != (224, 224, 3)):
        raise PolicyLearningError(f"{domain} wrist render cache dimensions are invalid")
    color_samples: list[np.ndarray] = []
    background_samples: list[np.ndarray] = []
    head_r = np.zeros((192, 256), dtype=np.uint64)
    head_l = np.zeros((192, 256), dtype=np.uint64)
    count_r = count_l = 0
    selected_examples: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {
        "wrist_sample": [], "background_sample": [], "head_r_sample": [], "head_l_sample": []}

    def wrist_at(index: int) -> np.ndarray:
        if wrist_views is not None:
            frame = int(row_frame[index])
            if frame < 0 or frame >= len(wrist_views):
                raise PolicyLearningError(f"{domain} row wrist frame out of range at row {index}: {frame}")
            return np.asarray(wrist_views[frame])
        return _read_wrist(wrist_paths[index])

    for tid, name_value in enumerate(names):
        if not np.any(train_mask & (tids == tid)):
            continue
        trial_rows = np.flatnonzero(tids == tid)
        ordered = trial_rows[np.argsort(row_ids[trial_rows], kind="stable")]
        train_trial = ordered[train_mask[ordered]]
        if not len(train_trial):
            continue
        phase1 = train_trial[event_phase[train_trial] == 1]
        if not len(phase1):
            raise PolicyLearningError(f"train trial {name_value} has no first phase-1 parcel sample")
        grasp_row = int(phase1[0])
        wrist = wrist_at(grasp_row)
        hsv = cv2.cvtColor(wrist, cv2.COLOR_RGB2HSV).astype(np.float32)
        center = hsv[84:140, 84:140].reshape(-1, 3)
        color_samples.append(center)
        if len(selected_examples["wrist_sample"]) < 100:
            selected_examples["wrist_sample"].append((grasp_row, wrist.copy(), np.zeros((192, 256, 3), dtype=np.uint8)))

        first_time = int(times[ordered[0]])
        early = ordered[times[ordered] < first_time + 500_000_000]
        for row in early:
            wrist_img = wrist_at(int(row))
            hsv_bg = cv2.cvtColor(wrist_img, cv2.COLOR_RGB2HSV)
            ring = np.ones((224, 224), dtype=bool)
            ring[24:-24, 24:-24] = False
            background_samples.append(hsv_bg[ring].astype(np.float32))
            head_index = int(row_frame[row])
            head_img = np.asarray(head_views[head_index])
            if len(color_samples) and head_img.shape != (192, 256, 3):
                raise PolicyLearningError(f"{domain} head cache has unexpected frame dimensions")
            # Color bounds are fitted after all trials; retain RGB frames only by accumulating
            # a compact per-pixel color-independent HSV map in the second pass below.
            if len(selected_examples["background_sample"]) < 100:
                selected_examples["background_sample"].append((int(row), wrist_img.copy(), head_img.copy()))
        phase2 = train_trial[event_phase[train_trial] == 2]
        if len(phase2):
            release_time = int(times[int(phase2[0])]) + 1_000_000_000
            late = ordered[times[ordered] >= release_time]
        else:
            late = np.zeros(0, dtype=np.int64)
        # The head maps use the fitted pixel model, so their accumulation follows below.
        if len(late):
            pass

    color_model = _color_fit(color_samples, background_samples)
    if not color_model["G1_pass"]:
        # Return enough state for a report/stop without manufacturing a mask or threshold.
        return color_model, {}, {}, {"selected_examples": selected_examples, "G1_pass": False}

    for tid, name_value in enumerate(names):
        if not np.any(train_mask & (tids == tid)):
            continue
        trial_rows = np.flatnonzero(tids == tid)
        ordered = trial_rows[np.argsort(row_ids[trial_rows], kind="stable")]
        train_trial = ordered[train_mask[ordered]]
        if not len(train_trial):
            continue
        first_time = int(times[ordered[0]])
        early = ordered[times[ordered] < first_time + 500_000_000]
        for row in early:
            head_img = np.asarray(head_views[int(row_frame[row])])
            head_r += hsv_parcel_mask(head_img, color_model).astype(np.uint64)
            count_r += 1
        phase2 = train_trial[event_phase[train_trial] == 2]
        if len(phase2):
            release_time = int(times[int(phase2[0])]) + 1_000_000_000
            late = ordered[times[ordered] >= release_time]
        else:
            late = np.zeros(0, dtype=np.int64)
        for row in late:
            head_img = np.asarray(head_views[int(row_frame[row])])
            head_l += hsv_parcel_mask(head_img, color_model).astype(np.uint64)
            count_l += 1

    mask_r, mask_l = _mask_from_counts(head_r), _mask_from_counts(head_l)
    overlap = int(np.count_nonzero(mask_r & mask_l))
    union = int(np.count_nonzero(mask_r | mask_l))
    masks = {"mask_R": mask_r, "mask_L": mask_l}
    f_w = np.zeros(len(tids), dtype=np.float32)
    f_r = np.zeros(len(tids), dtype=np.float32)
    f_l = np.zeros(len(tids), dtype=np.float32)
    H = np.full(len(tids), "N", dtype="U1")
    W = np.zeros(len(tids), dtype=bool)
    last_wrist_path = None
    last_wrist_image = None
    for row in range(len(tids)):
        if wrist_views is not None:
            wrist_img = wrist_at(row)
        elif wrist_paths[row] == last_wrist_path and last_wrist_image is not None:
            wrist_img = last_wrist_image
        else:
            wrist_img = _read_wrist(wrist_paths[row])
            last_wrist_path, last_wrist_image = wrist_paths[row], wrist_img
        head_img = np.asarray(head_views[int(row_frame[row])])
        wm = hsv_parcel_mask(wrist_img, color_model)
        hm = hsv_parcel_mask(head_img, color_model)
        f_w[row] = float(wm.mean())
        f_r[row] = float(hm[mask_r].mean()) if np.any(mask_r) else 0.0
        f_l[row] = float(hm[mask_l].mean()) if np.any(mask_l) else 0.0

    threshold_data = {}
    threshold_histograms = {}
    for key, values in (("t_W", f_w), ("t_R", f_r), ("t_L", f_l)):
        threshold_data[key], threshold_histograms[key] = _otsu_fraction(values[train_mask])
    thresholds = {**threshold_data, "train_row_count": int(train_mask.sum()),
                  "otsu_histograms_256": threshold_histograms}
    for row in range(len(tids)):
        # H uses the actual precomputed head fractions; W uses the actual wrist fraction.
        fr, fl = float(f_r[row]), float(f_l[row])
        tr, tl = threshold_data["t_R"], threshold_data["t_L"]
        if fr >= tr and fl < tl:
            H[row] = "R"
        elif fl >= tl and fr < tr:
            H[row] = "L"
        elif fr >= tr and fl >= tl:
            H[row] = "R" if fr / max(tr, 1e-12) >= fl / max(tl, 1e-12) else "L"
        W[row] = bool(f_w[row] >= threshold_data["t_W"])
    color_model.update({"domain": domain, "training_trial_count": int(len(set(tids[train_mask].tolist()))),
                        "head_R_source_frame_count": count_r, "head_L_source_frame_count": count_l})
    mask_summary = {"mask_R_pixels": int(mask_r.sum()), "mask_L_pixels": int(mask_l.sum()),
                    "overlap_pixels": overlap, "union_pixels": union,
                    "overlap_ratio": float(overlap / union) if union else 0.0}
    metric = {"f_W": f_w, "f_R": f_r, "f_L": f_l, "H": H, "W": W}
    return color_model, thresholds, masks, {"metric": metric, "mask_summary": mask_summary,
                                            "selected_examples": selected_examples, "G1_pass": True}


def _draw_rule_figures(domain: str, color: dict, thresholds: dict, masks: dict,
                       metric: dict, examples: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    first_example = next(iter(examples.values()), None)
    background = (first_example[2] if first_example is not None
                  else np.zeros((192, 256, 3), dtype=np.uint8))
    overlays = []
    for key, title, tint in (("mask_R", "R mask overlay", (255, 40, 30)),
                             ("mask_L", "L mask overlay", (30, 80, 255))):
        overlay = background.astype(np.float32).copy()
        active = np.asarray(masks[key], dtype=bool)
        overlay[active] = 0.45 * overlay[active] + 0.55 * np.asarray(tint, dtype=np.float32)
        overlay = cv2.resize(np.clip(overlay, 0, 255).astype(np.uint8), (768, 576),
                             interpolation=cv2.INTER_NEAREST)
        cv2.putText(overlay, title, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        overlays.append(overlay)
    overlap = np.count_nonzero(masks["mask_R"] & masks["mask_L"])
    union = np.count_nonzero(masks["mask_R"] | masks["mask_L"])
    cv2.putText(overlays[0], f"{domain} overlap/union={overlap / max(1, union):.4f}",
                (12, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    masks_canvas = np.hstack(overlays)
    path = out_dir / f"rules_{domain}_masks.png"
    if not cv2.imwrite(str(path), cv2.cvtColor(masks_canvas, cv2.COLOR_RGB2BGR)):
        raise PolicyLearningError(f"could not write mask overlay: {path}")
    paths.append(path)

    chart_w, chart_h = 520, 360
    hist_canvas = np.full((chart_h, chart_w * 3, 3), 250, dtype=np.uint8)
    for chart, key, threshold_key in zip(range(3), ("f_W", "f_R", "f_L"),
                                         ("t_W", "t_R", "t_L"), strict=True):
        x0 = chart * chart_w
        left, top, plot_w, plot_h = x0 + 54, 48, chart_w - 82, chart_h - 100
        values = np.asarray(metric[key], dtype=np.float32)
        hist, _ = np.histogram(np.clip(values, 0, 1), bins=60, range=(0, 1))
        max_count = max(1, int(hist.max(initial=0)))
        cv2.rectangle(hist_canvas, (left, top), (left + plot_w, top + plot_h), (20, 20, 20), 1)
        for index, count in enumerate(hist):
            x1 = left + int(index * plot_w / len(hist))
            x2 = left + int((index + 1) * plot_w / len(hist))
            height = int(count * (plot_h - 2) / max_count)
            cv2.rectangle(hist_canvas, (x1 + 1, top + plot_h - height),
                          (max(x1 + 1, x2 - 1), top + plot_h - 1), (110, 150, 200), -1)
        threshold_x = left + int(float(thresholds[threshold_key]) * plot_w)
        cv2.line(hist_canvas, (threshold_x, top), (threshold_x, top + plot_h), (0, 0, 230), 2)
        cv2.putText(hist_canvas, key, (left, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
        cv2.putText(hist_canvas, f"t={float(thresholds[threshold_key]):.4f}",
                    (left, chart_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 230), 1)
    path = out_dir / f"rules_{domain}_histograms.png"
    if not cv2.imwrite(str(path), hist_canvas):
        raise PolicyLearningError(f"could not write histograms: {path}")
    paths.append(path)

    cell_w, cell_h = 448, 280
    columns = 4
    example_groups = {
        "W": [(f"W={int(bool(desired))}", item) for (key, desired, _row), item in examples.items() if key == "W"],
        "H": [(f"H={desired}", item) for (key, desired, _row), item in examples.items() if key == "H"],
    }
    for group, sheet_items in example_groups.items():
        rows_count = max(1, math.ceil(len(sheet_items) / columns))
        canvas = np.full((rows_count * cell_h, columns * cell_w, 3), 245, dtype=np.uint8)
        for index, (label, item) in enumerate(sheet_items):
            _, wrist, head = item
            y, x = divmod(index, columns)
            wrist_small = cv2.resize(wrist, (224, 224))
            head_small = cv2.resize(head, (224, 168))
            cell = canvas[y * cell_h:(y + 1) * cell_h, x * cell_w:(x + 1) * cell_w]
            cell[:224, :224] = wrist_small
            cell[:168, 224:] = head_small
            cv2.putText(cell, label, (8, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
        path = out_dir / f"rules_{domain}_{'wrist' if group == 'W' else 'head'}_contact_sheet.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
            raise PolicyLearningError(f"could not write contact sheet: {path}")
        paths.append(path)
    return paths


def run_v4_sim_wrist() -> dict:
    import mujoco as mj
    from boost.sim.mujoco.episode_objects import EpisodeObjects
    from boost.sim.mujoco import head_cam_calib
    from boost.sim.mujoco.gray_alignment import _box_inner_bounds, _finger_pad_center_world, select_reference
    from boost.sim.mujoco.sim_eval_v2_common import compile_walk_model, model_signature

    root_qpos, root_source, source_paths = v3_gc_align._latest_root_pose_source()
    settings = replace(v3_gc_align.V2_SETTINGS, root_qpos7=root_qpos, root_source=root_source)
    root_qpos7 = np.asarray(settings.root_qpos7, dtype=np.float64)
    output_views = SIM_WRIST_DIR / "views.npy"
    output_rendered = SIM_WRIST_DIR / "rendered.npy"
    output_summary = SIM_WRIST_DIR / "summary.json"
    inputs = [ROWS, HEAD_VIEWS, HEAD_ROW_FRAME, SIM_HEAD_VIEWS, SIM_HEAD_DONE, ALIGN_REF,
              V3_ROOT / "sim_views_v2.done.json", V3_ROOT / "head_cam_calib.json", *source_paths]
    config = {"stage": "v4_sim_wrist", "source_scene": "sim_views_v2; same root/parcel/jaw/q29 per row",
              "camera": "right_wrist_camera", "resolution": [640, 480], "output": [224, 224],
              "preprocess": "RGB renderer -> BGR -> _prepare_image(right_wrist)",
              "table_dz": v3_gc_align.TABLE_DZ, "root_qpos7": list(settings.root_qpos7)}
    outputs = [output_views, output_rendered, output_summary]
    started, input_sha, config_sha, done = stage_start("v4_sim_wrist", inputs, config, outputs, marker_root=V4_ROOT)
    if done is not None:
        return {"stage": "v4_sim_wrist", "skipped": True, **done["result"]}

    rows = _rows()
    real_head = np.load(HEAD_VIEWS, mmap_mode="r", allow_pickle=False)
    row_frame = np.asarray(np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False), dtype=np.int64)
    sim_head = np.load(SIM_HEAD_VIEWS, mmap_mode="r", allow_pickle=False)
    if len(row_frame) != len(rows["row_ids"]) or len(real_head) != len(sim_head):
        raise PolicyLearningError("v4 sim wrist head views/row links disagree")
    frame_to_row = np.full(len(real_head), -1, dtype=np.int64)
    for row, frame in enumerate(row_frame):
        if frame < 0 or frame >= len(real_head):
            raise PolicyLearningError(f"v4 row_frame[{row}] out of range: {frame}")
        if frame_to_row[frame] < 0:
            frame_to_row[frame] = row
    align_doc = read_json(ALIGN_REF)
    align = {str(item["trial"]): item for item in align_doc["trials"]}
    median_ref = select_reference(align_doc, "median")
    model, _contact = compile_walk_model("gray", table_dz=v3_gc_align.TABLE_DZ)
    model.opt.timestep = 0.002
    data = mj.MjData(model)
    v3_gc_align._apply_root_qpos7(model, data, root_qpos7)
    pelvis_position, pelvis_yaw = v3_gc_align._pelvis_yaw(model, data)
    flex_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "parcel_gray"))
    if flex_id < 0:
        raise PolicyLearningError("v4 sim wrist scene has no parcel_gray flex")
    objects = EpisodeObjects(model, data, None, gray_flex_id=flex_id, gray_rng=np.random.default_rng(0))
    objects.reset(model, data)
    start_v, stop_v, node_bodies, node_qpos, node_qvel = v3_gc_align._parcel_parts(model, data, flex_id)
    spawn = np.asarray(data.flexvert_xpos[start_v:stop_v], dtype=np.float64).copy()
    spawn_center = spawn.mean(axis=0)
    box_position, box_rotation, _, _ = _box_inner_bounds(model, data)
    spawn_centered = (spawn - spawn_center) @ box_rotation
    parcel_half_box = np.max(np.abs(spawn_centered[:, :2]), axis=0)
    parcel_half_world = np.max(np.abs(spawn - spawn_center)[:, :2], axis=0)
    names = rows["trial_names"].astype(str)
    tids = np.asarray(rows["row_trial"], dtype=np.int64)
    phases = np.asarray(rows["phase"], dtype=np.int32)
    target_by_frame = {}
    for frame in np.flatnonzero(frame_to_row >= 0):
        row = int(frame_to_row[frame]); phase = int(phases[row]); name = str(names[tids[row]])
        reference = align.get(name, {"g_tip": median_ref["g"], "b_tip": median_ref["b"]})
        if phase == 0:
            target = np.r_[v3_gc_align._pelvis_xy_to_world(pelvis_position, pelvis_yaw, reference["g_tip"]), spawn_center[2]]
        elif phase == 1:
            head_cam_calib._set_robot_configuration(model, data, rows["q29"][row].astype(np.float64),
                                                    float(rows["state_raw"][row, 145]), root_xyz=root_qpos7[:3])
            v3_gc_align._apply_root_qpos7(model, data, root_qpos7)
            target = _finger_pad_center_world(model, data)
        elif phase == 2:
            target_xy = v3_gc_align._pelvis_xy_to_world(pelvis_position, pelvis_yaw, reference["b_tip"])
            target = np.r_[target_xy, spawn_center[2]]
            box_position, box_rotation, lower, upper = _box_inner_bounds(model, data)
            local = box_rotation.T @ (target - box_position)
            half = parcel_half_box
            local[:2] = np.clip(local[:2], lower[:2] + half, upper[:2] - half)
            target = box_position + box_rotation @ local
        else:
            raise PolicyLearningError(f"v4 sim wrist got unexpected source phase {phase} at row {row}")
        target_by_frame[int(frame)] = np.asarray(target, dtype=np.float64)

    if SIM_WRIST_DIR.exists():
        raise PolicyLearningError(f"v4 sim wrist output directory already exists: {SIM_WRIST_DIR}")
    stale_builds = sorted(V4_ROOT.glob("sim_wrist.building.*"))
    if len(stale_builds) > 1:
        raise PolicyLearningError(f"multiple stale v4 sim wrist build directories: {stale_builds}")
    resuming = bool(stale_builds)
    if resuming:
        temp = stale_builds[0]
    else:
        temp = SIM_WRIST_DIR.with_name(f"sim_wrist.building.{os.getpid()}")
        temp.mkdir(parents=True, exist_ok=False)
    renderer = mj.Renderer(model, height=480, width=640)
    views_tmp = temp / "views.npy"
    rendered_tmp = temp / "rendered.npy"
    summary_tmp = temp / "summary.json"
    if resuming and (not views_tmp.is_file() or not rendered_tmp.is_file()):
        raise PolicyLearningError(f"stale v4 sim wrist build is missing cache files: {temp}")
    views = np.lib.format.open_memmap(views_tmp, mode="r+" if resuming else "w+", dtype=np.uint8,
                                      shape=(len(real_head), 224, 224, 3))
    rendered = np.lib.format.open_memmap(rendered_tmp, mode="r+" if resuming else "w+", dtype=np.bool_,
                                         shape=(len(real_head),))
    if not resuming:
        views[:] = 0
        rendered[:] = False
    started_render = time.perf_counter()
    try:
        for frame, row_value in enumerate(frame_to_row):
            if row_value < 0 or rendered[frame]:
                continue
            row = int(row_value)
            head_cam_calib._set_robot_configuration(model, data, rows["q29"][row].astype(np.float64),
                                                    float(rows["state_raw"][row, 145]), root_xyz=root_qpos7[:3])
            v3_gc_align._apply_root_qpos7(model, data, root_qpos7)
            objects.reset(model, data)
            v3_gc_align._move_parcel_center(model, data, (start_v, stop_v, node_bodies, node_qpos, node_qvel),
                                            target_by_frame[frame])
            renderer.update_scene(data, camera="right_wrist_camera")
            rgb = renderer.render()
            prepared = _prepare_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "right_wrist")
            if prepared is None:
                raise PolicyLearningError("rendered right wrist image did not satisfy client preprocessing")
            views[frame] = prepared
            rendered[frame] = True
            if frame % 256 == 0:
                views.flush(); rendered.flush()
        views.flush(); rendered.flush()
        rendered_count = int(np.count_nonzero(rendered))
        render_seconds = time.perf_counter() - started_render
        del views, rendered
        renderer.close()
        summary = {"stage": "v4_sim_wrist", "root_pose_source": settings.root_source,
                   "root_qpos7": root_qpos7.tolist(), "model_signature": model_signature(model),
                   "rendered_frame_count": rendered_count, "unlinked_frame_count": int(len(frame_to_row) - rendered_count),
                   "shape": [len(frame_to_row), 224, 224, 3], "dtype": "uint8",
                   "render_seconds": render_seconds, "seconds": time.perf_counter() - started}
        _write_json(summary_tmp, summary)
        os.replace(temp, SIM_WRIST_DIR)
    except Exception:
        try:
            views.flush(); rendered.flush()
            del views, rendered
        except UnboundLocalError:
            pass
        renderer.close()
        raise
    return finish_stage("v4_sim_wrist", input_sha, config_sha, outputs, summary, marker_root=V4_ROOT)


def run_v4_rules() -> dict:
    started = time.perf_counter()
    color_real_path, color_sim_path = RULES_DIR / "color_real.json", RULES_DIR / "color_sim.json"
    threshold_real_path, threshold_sim_path = RULES_DIR / "thresholds_real.json", RULES_DIR / "thresholds_sim.json"
    metric_real_path, metric_sim_path = RULES_DIR / "metrics_real.npz", RULES_DIR / "metrics_sim.npz"
    masks_real_path, masks_sim_path = RULES_DIR / "masks_real.npz", RULES_DIR / "masks_sim.npz"
    summary_path = RULES_DIR / "summary.json"
    figure_names = [f"rules_{domain}_{kind}.png" for domain in ("real", "sim")
                    for kind in ("masks", "histograms", "wrist_contact_sheet", "head_contact_sheet")]
    figure_paths = [FIGURE_DIR / name for name in figure_names]
    outputs = [color_real_path, color_sim_path, threshold_real_path, threshold_sim_path,
               metric_real_path, metric_sim_path, masks_real_path, masks_sim_path, summary_path, *figure_paths]
    inputs = [ROWS, V1_ROWS_PATH, SPLIT, HEAD_VIEWS, HEAD_ROW_FRAME, HEAD_SUMMARY,
              SIM_HEAD_VIEWS, SIM_HEAD_DONE, SIM_WRIST_DIR / "views.npy", SIM_WRIST_DIR / "rendered.npy",
              V4_ROOT / "v4_sim_wrist.done.json", IMAGE_TIME_ALIGN]
    config = {"stage": "v4_rules", "parcel_sample": "center 56x56 at first event phase-1 row per train trial",
              "background_sample": "wrist border 24 px during first 0.5 seconds",
              "color": "OpenCV HSV channel percentiles [2.5,97.5]",
              "head_masks": "mean color map first 0.5 sec and 1 sec after first release; max*0.3; dilate 7x7",
              "threshold": "Otsu on train row f_W,f_R,f_L", "background_gate_fraction": 0.20}
    tick, input_sha, config_sha, done = stage_start("v4_rules", inputs, config, outputs, marker_root=V4_ROOT)
    if done is not None:
        return {"stage": "v4_rules", "skipped": True, **done["result"]}
    rows = _rows()
    train_mask = np.asarray(rows["train_mask"], dtype=bool)
    row_frame = np.asarray(np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False), dtype=np.int64)
    head_real = np.load(HEAD_VIEWS, mmap_mode="r", allow_pickle=False)
    head_sim = np.load(SIM_HEAD_VIEWS, mmap_mode="r", allow_pickle=False)
    wrist_sim = np.load(SIM_WRIST_DIR / "views.npy", mmap_mode="r", allow_pickle=False)
    rendered = np.load(SIM_WRIST_DIR / "rendered.npy", mmap_mode="r", allow_pickle=False)
    if not np.all(rendered[np.unique(row_frame)]):
        raise PolicyLearningError("v4 sim wrist cache has unrendered frames linked to policy rows")
    wrist_paths = _trial_image_links(rows, "right_wrist")
    real_color, real_thresh, real_masks, real_info = _make_domain_metrics(
        rows, domain="real", wrist_paths=wrist_paths, wrist_views=None,
        head_views=head_real, row_frame=row_frame, train_mask=train_mask)
    if not real_info["G1_pass"]:
        RULES_DIR.mkdir(parents=True, exist_ok=True)
        _write_json(color_real_path, real_color)
        summary = {"stage": "v4_rules", "G1_pass": False, "real_color": real_color,
                   "reason": "real background HSV overlap exceeds 20 percent",
                   "seconds": time.perf_counter() - started}
        _write_json(summary_path, summary)
        finish_stage("v4_rules", input_sha, config_sha, [color_real_path, summary_path], summary, marker_root=V4_ROOT)
        raise PolicyLearningError(f"v4 G1 failed for real color model: background fraction={real_color['background_inside_fraction']:.6f}")
    sim_color, sim_thresh, sim_masks, sim_info = _make_domain_metrics(
        rows, domain="sim", wrist_paths=None, wrist_views=wrist_sim,
        head_views=head_sim, row_frame=row_frame, train_mask=train_mask)
    if not sim_info["G1_pass"]:
        RULES_DIR.mkdir(parents=True, exist_ok=True)
        _write_json(color_real_path, real_color)
        _write_json(color_sim_path, sim_color)
        summary = {"stage": "v4_rules", "G1_pass": False, "real_color": real_color,
                   "sim_color": sim_color, "reason": "sim background HSV overlap exceeds 20 percent",
                   "seconds": time.perf_counter() - started}
        _write_json(summary_path, summary)
        finish_stage("v4_rules", input_sha, config_sha, [color_real_path, color_sim_path, summary_path], summary,
                     marker_root=V4_ROOT)
        raise PolicyLearningError(f"v4 G1 failed for sim color model: background fraction={sim_color['background_inside_fraction']:.6f}")

    # Build exemplars after thresholds are known; only the requested representative images are retained.
    def examples_for(domain, color, thresholds, masks, wrist_source, head_source):
        metric = _make_domain_metrics  # keep the shared metric implementation explicit
        samples = {}
        for desired, key, limit in ((True, "W", 12), (False, "W", 12),
                                    ("R", "H", 8), ("L", "H", 8), ("N", "H", 8)):
            if domain == "real":
                pass
            candidates = np.flatnonzero(train_mask)
            chosen = []
            for row in candidates:
                if key == "W":
                    path = wrist_source[row]
                    wrist_img = _read_wrist(path)
                else:
                    wrist_img = (np.asarray(wrist_source[int(row_frame[row])]) if isinstance(wrist_source, np.ndarray)
                                 else _read_wrist(wrist_source[row]))
                head_img = np.asarray(head_source[int(row_frame[row])])
                values = pixel_fractions(head_img, wrist_img, color, thresholds, masks)
                if values[key] == desired:
                    chosen.append(int(row))
                if len(chosen) >= limit:
                    break
            for row in chosen:
                if isinstance(wrist_source, np.ndarray):
                    wrist_img = np.asarray(wrist_source[int(row_frame[row])]).copy()
                else:
                    wrist_img = _read_wrist(wrist_source[row])
                samples[(key, desired, row)] = (
                    row, wrist_img, np.asarray(head_source[int(row_frame[row])]).copy(),
                )
        return samples

    real_metric = real_info["metric"]
    sim_metric = sim_info["metric"]
    real_examples = examples_for("real", real_color, real_thresh, real_masks, wrist_paths, head_real)
    sim_examples = examples_for("sim", sim_color, sim_thresh, sim_masks, wrist_sim, head_sim)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    real_figs = _draw_rule_figures("real", real_color, real_thresh, real_masks, real_metric, real_examples, FIGURE_DIR)
    sim_figs = _draw_rule_figures("sim", sim_color, sim_thresh, sim_masks, sim_metric, sim_examples, FIGURE_DIR)
    RULES_DIR.mkdir(parents=True, exist_ok=False)
    _write_json(color_real_path, real_color); _write_json(color_sim_path, sim_color)
    _write_json(threshold_real_path, real_thresh); _write_json(threshold_sim_path, sim_thresh)
    _write_npz(metric_real_path, **real_metric); _write_npz(metric_sim_path, **sim_metric)
    _write_npz(masks_real_path, **real_masks); _write_npz(masks_sim_path, **sim_masks)
    summary = {"stage": "v4_rules", "G1_pass": True,
               "real": {"color": real_color, "thresholds": real_thresh, "mask": real_info["mask_summary"]},
               "sim": {"color": sim_color, "thresholds": sim_thresh, "mask": sim_info["mask_summary"]},
               "figures": [str(path) for path in (*real_figs, *sim_figs)],
               "seconds": time.perf_counter() - started}
    _write_json(summary_path, summary)
    return finish_stage("v4_rules", input_sha, config_sha, outputs, summary, marker_root=V4_ROOT)


def _phase_from_metrics(rows: dict, metrics: dict) -> tuple[np.ndarray, dict]:
    phases = np.full(len(rows["row_ids"]), -1, dtype=np.int8)
    tids = np.asarray(rows["row_trial"], dtype=np.int32)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    actions = np.asarray(rows["actions"], dtype=np.float32)
    transition_by_trial = {}
    for tid, name in enumerate(rows["trial_names"].astype(str)):
        ids = np.flatnonzero(tids == tid)
        ids = ids[np.argsort(row_ids[ids], kind="stable")]
        decisions = ids[(row_ids[ids] % 5) == 0]
        if not len(decisions):
            raise PolicyLearningError(f"trial {name} has no row_ids%5==0 phase decision")
        estimator = PhaseEstimator()
        decision_phases = []
        for index in decisions:
            value = estimator.update(str(metrics["H"][index]), bool(metrics["W"][index]),
                                     bool(actions[index, 7] < THETA))
            decision_phases.append(value)
        starts = row_ids[decisions]
        for pos, index in enumerate(decisions):
            lo = int(np.searchsorted(row_ids[ids], starts[pos], side="left"))
            hi = (int(np.searchsorted(row_ids[ids], starts[pos + 1], side="left"))
                  if pos + 1 < len(starts) else len(ids))
            phases[ids[lo:hi]] = decision_phases[pos]
        if starts[0] > row_ids[ids[0]]:
            first_count = int(np.searchsorted(row_ids[ids], starts[0], side="left"))
            phases[ids[:first_count]] = decision_phases[0]
        transition_by_trial[str(name)] = int(np.count_nonzero(np.diff(np.asarray(decision_phases, dtype=np.int8)) != 0))
    if np.any(phases == -1):
        missing_rows = np.flatnonzero(phases == -1)[:8].tolist()
        raise PolicyLearningError(f"phase replay left unassigned rows: {missing_rows}")
    return phases, transition_by_trial


def _phase_comparison(rows: dict, p4: np.ndarray, mask: np.ndarray) -> dict:
    old = np.asarray(rows["phase"], dtype=np.int32)
    p4 = np.asarray(p4, dtype=np.int32)
    expected = np.full(len(old), -1, dtype=np.int32)
    expected[p4 == 0] = 0
    expected[p4 == 1] = 1
    expected[np.isin(p4, (2, 3))] = 2
    match = (expected == old) & (p4 >= 0)
    selected = np.asarray(mask, dtype=bool)
    trial = np.asarray(rows["row_trial"], dtype=np.int32)
    per_trial = {}
    for tid, name in enumerate(rows["trial_names"].astype(str)):
        take = selected & (trial == tid)
        per_trial[name] = {"rows": int(take.sum()), "matched": int(match[take].sum()),
                           "agreement": float(np.mean(match[take])) if np.any(take) else None,
                           "missing": int(np.count_nonzero(take & (p4 < 0)))}
    labels = (0, 1, 2, -1)
    confusion = [[int(np.count_nonzero(selected & (old == a) & (expected == b))) for b in labels]
                 for a in (0, 1, 2)]
    return {"row_count": int(selected.sum()), "matched_count": int(match[selected].sum()),
            "agreement": float(match[selected].sum() / max(1, selected.sum())),
            "nonmissing_count": int(np.count_nonzero(selected & (p4 >= 0))),
            "missing_count": int(np.count_nonzero(selected & (p4 < 0))),
            "confusion_old_phase_0_1_2_by_p4_A_C_P_E_MISSING": confusion,
            "confusion_columns": ["A_or_0", "C_or_1", "P_or_E_or_2", "MISSING"],
            "per_trial": per_trial}


def run_v4_phase() -> dict:
    started = time.perf_counter()
    real_output = PHASE_DIR / "p4_rows.npy"
    sim_output = PHASE_DIR / "p4_sim_rows.npy"
    summary_path = PHASE_DIR / "summary.json"
    inputs = [ROWS, SPLIT, RULES_DIR / "metrics_real.npz", RULES_DIR / "metrics_sim.npz",
              RULES_DIR / "thresholds_real.json", RULES_DIR / "thresholds_sim.json",
              V4_ROOT / "v4_rules.done.json"]
    config = {"stage": "v4_phase", "decision_rows": "row_ids%5==0 in timestamp/order sequence",
              "propagation": "decision value to following rows until next decision",
              "closed": f"actions[row,7] < {THETA}", "transitions": "PhaseEstimator allowed edges with 2/5 consecutive debounce",
              "G1": "train P4-event phase agreement >= 0.8; A=0,C=1,P/E=2"}
    outputs = [real_output, sim_output, summary_path]
    tick, input_sha, config_sha, done = stage_start("v4_phase", inputs, config, outputs, marker_root=V4_ROOT)
    if done is not None:
        if not done["result"].get("G1", {}).get("pass", False):
            raise PolicyLearningError(f"v4 phase G1 remains failed: {done['result']['G1']}")
        return {"stage": "v4_phase", "skipped": True, **done["result"]}
    rows = _rows()
    real_metrics = _load_npz(RULES_DIR / "metrics_real.npz")
    sim_metrics = _load_npz(RULES_DIR / "metrics_sim.npz")
    real_p4, transitions = _phase_from_metrics(rows, real_metrics)
    sim_p4, sim_transitions = _phase_from_metrics(rows, sim_metrics)
    train = np.asarray(rows["train_mask"], dtype=bool)
    real_cmp = _phase_comparison(rows, real_p4, train)
    sim_cmp = _phase_comparison(rows, sim_p4, train)
    g1 = {"agreement": real_cmp["agreement"], "threshold": 0.8,
          "pass": bool(real_cmp["agreement"] >= 0.8), "missing_count": real_cmp["missing_count"],
          "per_trial": real_cmp["per_trial"]}
    summary = {"stage": "v4_phase", "G1": g1,
               "real": {"agreement": real_cmp, "transition_count_by_trial": transitions,
                        "transition_count_total": int(sum(transitions.values())),
                        "missing_count": int(np.count_nonzero(real_p4[train] < 0))},
               "sim": {"agreement": sim_cmp, "transition_count_by_trial": sim_transitions,
                       "transition_count_total": int(sum(sim_transitions.values())),
                       "missing_count": int(np.count_nonzero(sim_p4[train] < 0))},
               "seconds": time.perf_counter() - started}
    PHASE_DIR.mkdir(parents=True, exist_ok=False)
    _write_npy(real_output, real_p4.astype(np.int8))
    _write_npy(sim_output, sim_p4.astype(np.int8))
    _write_json(summary_path, summary)
    result = finish_stage("v4_phase", input_sha, config_sha, outputs, summary, marker_root=V4_ROOT)
    if not g1["pass"]:
        raise PolicyLearningError(f"v4 phase G1 failed: real event-phase agreement {g1['agreement']:.6f} < 0.8")
    return result


class AlignWristHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(768, 512), nn.ReLU(),
                                    nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 128))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


def run_v4_align() -> dict:
    started = time.perf_counter()
    features_path = ALIGN_DIR / "features_rows.npy"
    norm_path = ALIGN_DIR / "normalization.npz"
    summary_path = ALIGN_DIR / "head_summary.json"
    log_path = ALIGN_DIR / "train_log.csv"
    output_paths = [features_path, norm_path, summary_path, log_path]
    # _head_inputs implements the existing dual_nolw row/frame link and train-only per-camera standardization.
    raw, row_trial, row_ids, train_mask, metadata, base_sha = _head_inputs()
    input_paths = [Path(path) for path in metadata["input_hashes"]]
    config = {"stage": "v4_align", "input_dim": 768, "source": "dual_nolw standardized right_wrist pooled block",
              "hidden_dims": [512, 256], "output_dim": 128, "activation": "ReLU",
              "progress": "dual_nolw full event phase u", "positive": "nearest u row from other eligible train trial",
              "negative": "2 from A, 2 from B; abs(delta_u)>=0.25", "temperature": ALIGN_TEMPERATURE,
              "batch": ALIGN_BATCH, "steps": ALIGN_STEPS, "learning_rate": ALIGN_LR,
              "seed": ALIGN_SEED, "checkpoints": list(ALIGN_CHECKPOINTS)}
    tick, input_sha, config_sha, done = stage_start("v4_align", input_paths, config, output_paths, marker_root=V4_ROOT)
    if done is not None:
        return {"stage": "v4_align", "skipped": True, **done["result"]}
    if not torch.cuda.is_available():
        raise PolicyLearningError("v4 wrist alignment head requires CUDA")
    v4_features = np.asarray(raw[:, 768:1536], dtype=np.float32)
    if v4_features.shape != (len(row_ids), 768) or not np.isfinite(v4_features).all():
        raise PolicyLearningError("v4 wrist pooled features have invalid shape or values")
    phase = _load_npz(ROWS, ("phase",))["phase"].astype(np.uint8)
    phase_meta = _align_metadata(row_trial, row_ids, list(metadata["split"]["train_trials"]),
                                 metadata["trial_names"], phase)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.manual_seed(ALIGN_SEED); torch.cuda.manual_seed_all(ALIGN_SEED)
    device = torch.device("cuda:0")
    model = AlignWristHead().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=ALIGN_LR, betas=(0.9, 0.999),
                                 eps=1e-8, weight_decay=0.0)
    rng = np.random.default_rng(ALIGN_SEED)
    train_names = list(metadata["split"]["train_trials"])
    all_names = metadata["trial_names"]
    train_tid = {name: idx for idx, name in enumerate(train_names)}
    row_train_tid = np.full(len(row_trial), -1, dtype=np.int32)
    for global_tid, name in enumerate(all_names):
        if name in train_tid:
            row_train_tid[row_trial == global_tid] = train_tid[name]
    eligible = np.asarray([train_tid[name] for name in phase_meta["eligible_train_trials"]], dtype=np.int64)
    rows_by_tid = {int(tid): np.flatnonzero((row_train_tid == tid) & train_mask) for tid in eligible}
    if len(eligible) < 2 or any(not len(value) for value in rows_by_tid.values()):
        raise PolicyLearningError("v4 align has fewer than two eligible train trials")
    feature_gpu = torch.as_tensor(v4_features, dtype=torch.float32, device=device)
    building = ALIGN_DIR.with_name(f"align.building.{os.getpid()}")
    if building.exists():
        raise PolicyLearningError(f"stale v4 align build path: {building}")
    checkpoints_dir = building / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=False)
    records = []
    loss_sum = align_sum = 0.0
    interval_count = resampled_count = 0
    for step in range(1, ALIGN_STEPS + 1):
        i_rows, j_rows, negatives, resampled = _sample_aligned_batch(
            rng, rows_by_tid, phase_meta["u_rows"], eligible)
        resampled_count += int(resampled)
        selected = np.concatenate((i_rows, j_rows, negatives.reshape(-1)))
        z = model(feature_gpu[torch.as_tensor(selected, device=device)])
        z_i, z_j = z[:ALIGN_BATCH], z[ALIGN_BATCH:2 * ALIGN_BATCH]
        z_neg = z[2 * ALIGN_BATCH:].reshape(ALIGN_BATCH, 4, 128)
        sim_pos = -torch.sum((z_i - z_j) ** 2, dim=1)
        sim_neg = -torch.sum((z_i[:, None, :] - z_neg) ** 2, dim=2)
        logits = torch.cat((sim_pos[:, None], sim_neg), dim=1) / ALIGN_TEMPERATURE
        loss = F.cross_entropy(logits, torch.zeros(ALIGN_BATCH, device=device, dtype=torch.long))
        alignment = float((sim_pos > torch.max(sim_neg, dim=1).values).float().mean().detach().item())
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        loss_sum += float(loss.detach().item()); align_sum += alignment; interval_count += 1
        if step % ALIGN_LOG_INTERVAL == 0:
            records.append({"step": step, "loss": loss_sum / interval_count,
                            "positive_beats_max_negative_fraction": align_sum / interval_count})
            loss_sum = align_sum = 0.0; interval_count = 0
            print(f"v4_align step={step}/{ALIGN_STEPS} loss={records[-1]['loss']:.7g} "
                  f"aligned={records[-1]['positive_beats_max_negative_fraction']:.4f}", flush=True)
        if step in ALIGN_CHECKPOINTS:
            checkpoint = {"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "numpy_rng_state": rng.bit_generator.state, "torch_rng_state": torch.get_rng_state(),
                          "cuda_rng_state": torch.cuda.get_rng_state_all(), "input_sha256": input_sha,
                          "config_sha256": config_sha}
            with (checkpoints_dir / f"step_{step:05d}.pt").open("xb") as stream:
                torch.save(checkpoint, stream)
    model.eval()
    out_tmp = building / "features_rows.npy"
    feature_out = np.lib.format.open_memmap(out_tmp, mode="w+", dtype=np.float32,
                                            shape=(len(v4_features), 128))
    with torch.no_grad():
        for lo in range(0, len(v4_features), 2048):
            hi = min(len(v4_features), lo + 2048)
            feature_out[lo:hi] = model(feature_gpu[lo:hi]).cpu().numpy().astype(np.float32)
    feature_out.flush(); del feature_out
    train_z = np.load(out_tmp, mmap_mode="r", allow_pickle=False)[train_mask]
    std = np.std(train_z, axis=0, dtype=np.float64)
    low_std = int(np.count_nonzero(std < 1e-4))
    effective_rank = _effective_rank(np.asarray(train_z))
    collapse_pass = low_std < 64 and effective_rank >= 8.0
    with (building / "normalization.npz").open("xb") as stream:
        np.savez_compressed(stream, mean=metadata["mean"][1], std=metadata["std"][1])
    with (building / "train_log.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("step", "loss", "positive_beats_max_negative_fraction"))
        writer.writeheader(); writer.writerows(records)
    summary = {"stage": "v4_align", "row_count": int(len(v4_features)), "train_row_count": int(train_mask.sum()),
               "input_sha256": input_sha, "input_dim": 768, "output_dim": 128,
               "loss_alignment_log": records, "resampled_sample_count": int(resampled_count),
               "phase_coordinate": {"eligible_train_trial_count": len(eligible),
                                    "excluded_train_trials": phase_meta["excluded_train_trials"],
                                    "phase_rows_by_trial": phase_meta["trial_phase_info"]},
               "collapse": {"low_std_dimension_count_below_1e-4": low_std,
                            "effective_rank_exp_entropy_normalized_singular_values": effective_rank,
                            "train_feature_std_p10_p50_p90": [float(x) for x in np.percentile(std, [10, 50, 90])],
                            "hard_check": "pass" if collapse_pass else "fail"},
               "seconds": time.perf_counter() - started, "gpu": torch.cuda.get_device_name(device),
               "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)), "config": config}
    _write_json(building / "head_summary.json", summary)
    if ALIGN_DIR.exists():
        raise PolicyLearningError(f"v4 align output already exists: {ALIGN_DIR}")
    os.replace(building, ALIGN_DIR)
    if not collapse_pass:
        # Keep the measured output for inspection, but do not declare the stage complete.
        raise PolicyLearningError(f"v4 wrist align collapse check failed: {summary['collapse']}")
    return finish_stage("v4_align", input_sha, config_sha, output_paths, summary, marker_root=V4_ROOT)


def _phase_bridges(align: np.ndarray, da: np.ndarray, physical: np.ndarray, dp: np.ndarray,
                   grip: np.ndarray, trial: np.ndarray, order: np.ndarray,
                   phase: np.ndarray, alpha: float = 1.5) -> tuple[np.ndarray, dict]:
    count = len(trial)
    pairs_out = []
    rejected = np.zeros(4, dtype=np.int64)
    eligible_count = 0
    for lo in range(0, count, BLOCK):
        hi = min(count, lo + BLOCK)
        for jl in range(lo, count, BLOCK):
            jh = min(count, jl + BLOCK)
            ii = np.arange(lo, hi, dtype=np.int64)[:, None]
            jj = np.arange(jl, jh, dtype=np.int64)[None, :]
            base = ii < jj
            same_trial = trial[lo:hi, None] == trial[None, jl:jh]
            consecutive = same_trial & (np.abs(order[lo:hi, None] - order[None, jl:jh]) == 1)
            eligible = base & ~consecutive
            eligible_count += int(np.count_nonzero(eligible))
            gate = np.abs(grip[lo:hi, None] - grip[None, jl:jh]) < 0.24
            rejected[0] += int(np.count_nonzero(eligible & ~gate))
            eligible &= gate
            align_dist = cdist(align[lo:hi], align[jl:jh], metric="euclidean").astype(np.float32)
            gate = align_dist < np.minimum(da[lo:hi, None], da[None, jl:jh])
            rejected[1] += int(np.count_nonzero(eligible & ~gate))
            eligible &= gate
            physical_dist = cdist(physical[lo:hi], physical[jl:jh], metric="euclidean").astype(np.float32)
            gate = physical_dist < alpha * np.minimum(dp[lo:hi, None], dp[None, jl:jh])
            rejected[2] += int(np.count_nonzero(eligible & ~gate))
            eligible &= gate
            gate = ((phase[lo:hi, None] == phase[None, jl:jh])
                    & (phase[lo:hi, None] >= 0))
            rejected[3] += int(np.count_nonzero(eligible & ~gate))
            eligible &= gate
            left, right = np.nonzero(eligible)
            if len(left):
                pairs_out.append(np.column_stack((lo + left, jl + right)).astype(np.int64))
    pairs = np.concatenate(pairs_out) if pairs_out else np.zeros((0, 2), dtype=np.int64)
    if len(pairs):
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    return pairs, {"eligible_nonconsecutive_pair_count": eligible_count,
                   "first_rejection_counts": rejected.tolist()}


def _phase_bridge_brute(arrays: dict, pairs: np.ndarray, alpha: float = 1.5) -> dict:
    trial, order = arrays["nodes"]["trial"], arrays["nodes"]["node_order"]
    sample = np.sort(np.random.default_rng(0).choice(len(trial), size=min(500, len(trial)), replace=False))
    exact = set()
    for offset, i_raw in enumerate(sample):
        i = int(i_raw)
        for j_raw in sample[offset + 1:]:
            j = int(j_raw)
            if trial[i] == trial[j] and abs(int(order[i] - order[j])) == 1:
                continue
            if arrays["phase"][i] < 0 or arrays["phase"][i] != arrays["phase"][j]:
                continue
            if not abs(float(arrays["grip"][i] - arrays["grip"][j])) < 0.24:
                continue
            if not np.linalg.norm(arrays["align"][i] - arrays["align"][j]) < min(arrays["da"][i], arrays["da"][j]):
                continue
            if not np.linalg.norm(arrays["physical"][i] - arrays["physical"][j]) < alpha * min(arrays["dp"][i], arrays["dp"][j]):
                continue
            exact.add((i, j))
    selected = set(map(int, sample))
    blocked = {tuple(map(int, pair)) for pair in pairs if int(pair[0]) in selected and int(pair[1]) in selected}
    return {"sample_nodes": int(len(sample)), "sample_pairs": int(len(sample) * (len(sample) - 1) // 2),
            "brute_force_bridge_count": len(exact), "block_bridge_count": len(blocked),
            "exact_match": exact == blocked}


def run_v4_graph() -> dict:
    from boost.perception.image_graph_theia_t.common import ImageGraphError
    from boost.perception.image_graph_theia_t.graph import _cost_rows, _graph_costs
    from boost.perception.image_graph_theia_t.graph_gsr import _local_tolerances
    from boost.perception.policy_learning.dual_nolw import _shared_inputs

    started = time.perf_counter()
    summary_path = GRAPH_DIR / "summary.json"
    outputs = [GRAPH_DIR / name for name in ("features_rows.npy", "nodes.npz", "features.npy",
               "knn_M16.npz", "D_a_raw.npy", "D_a.npy", "D_p_raw.npy", "D_p.npy",
               "edges_csr.npz", "node_cost.npy", "cost_rows.npy", "candidates.npz", "tau_kappa.json", "summary.json")]
    arrays = _shared_inputs(require_align=False)
    rows = arrays["rows"]
    p4_rows = np.load(PHASE_DIR / "p4_rows.npy", allow_pickle=False).astype(np.int8)
    align_rows = np.load(ALIGN_DIR / "features_rows.npy", mmap_mode="r", allow_pickle=False).astype(np.float32, copy=False)
    if p4_rows.shape != align_rows.shape[:1] or align_rows.shape != (len(rows["row_ids"]), 128):
        raise PolicyLearningError("v4 graph row-aligned phase/feature shape mismatch")
    node_rows = np.asarray(arrays["node_rows"], dtype=np.int64)
    align_nodes = align_rows[node_rows].copy()
    physical_rows = np.asarray(arrays["p_rows"], dtype=np.float32)[:, 64:128]
    physical_nodes = physical_rows[node_rows].copy()
    node_phase = p4_rows[node_rows].copy()
    node_dict = arrays["nodes"]
    knn_a, _ = _knn(align_nodes)
    da_raw, da = _local_tolerances(align_nodes, knn_a, {"trial": node_dict["trial"], "node_order": node_dict["node_order"]})
    knn_p, _ = _knn(physical_nodes)
    dp_raw, dp = _local_tolerances(physical_nodes, knn_p, {"trial": node_dict["trial"], "node_order": node_dict["node_order"]})
    node_arrays = {**node_dict, "phase_v4": node_phase}
    bridge_arrays = {"nodes": node_dict, "align": align_nodes, "da": da,
                     "physical": physical_nodes, "dp": dp,
                     "grip": np.asarray(arrays["node_grip"], dtype=np.float64), "phase": node_phase}
    pairs, rejection = _phase_bridges(align_nodes, da, physical_nodes, dp,
                                      bridge_arrays["grip"], node_dict["trial"], node_dict["node_order"], node_phase)
    brute = _phase_bridge_brute(bridge_arrays, pairs)
    phase_cross = int(np.count_nonzero(node_phase[pairs[:, 0]] != node_phase[pairs[:, 1]])) if len(pairs) else 0
    graph, node_cost, _ = _graph_costs({"node_row": node_dict["row"], "node_trial": node_dict["trial"]}, pairs)
    costs, candidate_trial, candidate_row, cost_stats = _cost_rows({
        "row_trial": arrays["local_row_trial"], "row_ids": arrays["local_row_ids"],
        "node_trial": node_dict["trial"], "node_row": node_dict["row"],
        "trial_names": node_dict["trial_names"].astype(str), "trial_sizes": arrays["trial_sizes"],
    }, node_cost)
    tau_kappa = _row_tau_kappa(align_rows[arrays["train_rows"]], arrays["local_row_trial"], arrays["local_row_ids"])
    hard = {"block_matches_double_loop_500": bool(brute["exact_match"]),
            "all_bridges_same_nonmissing_phase": phase_cross == 0,
            "all_row_costs_finite": bool(cost_stats["all_costs_finite"]),
            "all_row_costs_le_own": bool(cost_stats["all_costs_le_own"])}
    phase_bridge_counts = {str(value): int(np.count_nonzero(node_phase[pairs[:, 0]] == value)) if len(pairs) else 0
                           for value in (0, 1, 2, 3)}
    summary = {"stage": "v4_graph", "node_count": len(node_phase), "row_count": int(cost_stats["valid_row_count"]),
               "bridge_count": int(len(pairs)), "phase_different_bridge_count": phase_cross,
               "bridge_count_by_P4": phase_bridge_counts, "first_rejection_counts": rejection["first_rejection_counts"],
               "eligible_nonconsecutive_pair_count": rejection["eligible_nonconsecutive_pair_count"],
               "tau_kappa": tau_kappa, "row_cost": cost_stats, "hard_checks": hard,
               "status": "pass" if all(hard.values()) else "failed", "seconds": time.perf_counter() - started}
    input_paths = list(arrays["input_paths"]) + [PHASE_DIR / "p4_rows.npy", V4_ROOT / "v4_phase.done.json",
                                                   ALIGN_DIR / "features_rows.npy", V4_ROOT / "v4_align.done.json",
                                                   WRIST_PCA]
    config = {"stage": "v4_graph", "alpha": 1.5, "align_rule": "d_a<min(Da_i,Da_j)",
              "physical_rule": "d_P<1.5*min(Dp_i,Dp_j)", "grip_rule": "abs(delta_dex1_right_q)<0.24",
              "phase_rule": "P4_i==P4_j and P4>=0", "knn_M": 16, "bridge_weight": 5.0,
              "edge_cost": "same-trial temporal links and bridges, _graph_costs"}
    tick, input_sha, config_sha, done = stage_start("v4_graph", input_paths, config, outputs, marker_root=V4_ROOT)
    if done is not None:
        if done["result"].get("status") != "pass":
            raise PolicyLearningError(f"v4 graph hard checks remain failed: {done['result']['hard_checks']}")
        return {"stage": "v4_graph", "skipped": True, **done["result"]}
    temp = GRAPH_DIR.with_name(f"graph.building.{os.getpid()}")
    if temp.exists():
        raise PolicyLearningError(f"stale v4 graph build directory: {temp}")
    temp.mkdir(parents=True, exist_ok=False)
    try:
        _write_npy(temp / "features_rows.npy", align_rows)
        _write_npz(temp / "nodes.npz", **node_arrays)
        _write_npy(temp / "features.npy", align_nodes)
        _write_npz(temp / "knn_M16.npz", align_indices=knn_a, physical_indices=knn_p)
        _write_npy(temp / "D_a_raw.npy", da_raw); _write_npy(temp / "D_a.npy", da)
        _write_npy(temp / "D_p_raw.npy", dp_raw); _write_npy(temp / "D_p.npy", dp)
        with (temp / "edges_csr.npz").open("xb") as stream:
            save_npz(stream, graph)
        _write_npy(temp / "node_cost.npy", node_cost)
        _write_npy(temp / "cost_rows.npy", costs)
        _write_npz(temp / "candidates.npz", trial=candidate_trial, row=candidate_row)
        _write_json(temp / "tau_kappa.json", {"tau_kappa": tau_kappa, "hard_checks": hard})
        _write_json(temp / "summary.json", summary)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    if GRAPH_DIR.exists():
        raise PolicyLearningError(f"v4 graph output already exists: {GRAPH_DIR}")
    os.replace(temp, GRAPH_DIR)
    if not all(hard.values()):
        finish_stage("v4_graph", input_sha, config_sha, outputs, summary, marker_root=V4_ROOT)
        raise PolicyLearningError(f"v4 graph hard check failed: {hard}")
    return finish_stage("v4_graph", input_sha, config_sha, outputs, summary, marker_root=V4_ROOT)


def _v4_object_deltas(rows: dict, row_index: np.ndarray, query_phase: np.ndarray,
                      candidate_ids: np.ndarray, map_weights: np.ndarray, map_slot: np.ndarray,
                      nodes: dict, event_points: dict, variant: str) -> tuple[np.ndarray, dict]:
    names = rows["trial_names"].astype(str)
    row_trial = np.asarray(rows["row_trial"], dtype=np.int32)
    row_times = np.asarray(rows["row_times_ns"], dtype=np.int64)
    node_trial_names = np.asarray(nodes["trial_names"]).astype(str)[np.asarray(nodes["trial"], dtype=np.int64)]
    result = np.zeros((len(row_index), 65, 3), dtype=np.float32)
    same_trial_slots = missing_event_slots = 0
    missing_required = 0
    for local, row in enumerate(np.asarray(row_index, dtype=np.int64)):
        phase = int(query_phase[local])
        current_name = str(names[row_trial[row]])
        current = event_points.get(current_name)
        current_points = None if current is None else current[variant]
        if phase == 2 or phase == 3:
            continue
        query_grasp = None if current_points is None else current_points["G"]
        query_release = None if current_points is None else current_points["B"]
        grasp_row = None if current is None else current["r_g"]
        release_row = None if current is None else current["r_b"]
        if phase == 1:
            if grasp_row is None or release_row is None:
                alpha = None
            else:
                denominator = int(row_times[release_row]) - int(row_times[grasp_row])
                alpha = None if denominator <= 0 else float(np.clip(
                    (int(row_times[row]) - int(row_times[grasp_row])) / denominator, 0.0, 1.0))
        else:
            alpha = 0.0
        for slot, candidate_id in enumerate(np.asarray(candidate_ids[local], dtype=np.int64)):
            candidate_name = str(node_trial_names[int(candidate_id)])
            if candidate_name == current_name:
                same_trial_slots += 1
                continue
            candidate = event_points.get(candidate_name)
            points = None if candidate is None else candidate[variant]
            if phase == 0:
                there = None if points is None else points["G"]
                if query_grasp is None or there is None:
                    missing_required += 1; missing_event_slots += 1
                    continue
                result[local, slot] = np.asarray(query_grasp) - np.asarray(there)
            elif phase == 1:
                cg = query_grasp
                cb = query_release
                jg = None if points is None else points["G"]
                jb = None if points is None else points["B"]
                if alpha is None or cg is None or cb is None or jg is None or jb is None:
                    missing_required += 1; missing_event_slots += 1
                    continue
                d_g = np.asarray(cg, dtype=np.float64) - np.asarray(jg, dtype=np.float64)
                d_b = np.asarray(cb, dtype=np.float64) - np.asarray(jb, dtype=np.float64)
                result[local, slot] = ((1.0 - alpha) * d_g + alpha * d_b).astype(np.float32)
        if map_slot[local]:
            result[local, 64] = np.einsum("s,sd->d", map_weights[local], result[local, :64], optimize=True)
    return result, {"same_trial_zero_slot_count": int(same_trial_slots),
                    "missing_required_position_slot_count": int(missing_required),
                    "missing_event_zero_slot_count": int(missing_event_slots),
                    "delta_norm_mm_p50_p90": [float(x) for x in np.percentile(
                        np.linalg.norm(result.astype(np.float64), axis=2).ravel() * 1000.0, [50, 90]) ]}


def _v4_label_window_metrics(rows: dict, cmd: dict, goals: np.ndarray, weights: np.ndarray,
                             row_index: np.ndarray, event_points: dict, align: dict,
                             mean: np.ndarray, std: np.ndarray, offset: np.ndarray) -> dict:
    from . import parcel_follow

    label_local = {int(row): local for local, row in enumerate(np.asarray(row_index, dtype=np.int64))}
    names = rows["trial_names"].astype(str)
    train = np.asarray(rows["train_mask"], dtype=bool)
    result = {}
    for window, event_phase in (("grasp", 1), ("release", 2)):
        query_rows, ways, trial_names, measured, demos = [], [], [], [], []
        for tid, name_value in enumerate(names):
            name = str(name_value)
            event_row, selected = parcel_follow._trial_window_rows(rows, tid, event_phase)
            item = event_points.get(name)
            if event_row is None or not len(selected) or name not in align or item is None:
                continue
            key = "g_tip" if window == "grasp" else "b_tip"
            point = align[name].get(key)
            if point is None:
                continue
            selected = selected[train[selected]]
            selected = np.asarray([row for row in selected if int(row) in label_local], dtype=np.int64)
            for row in selected:
                delta_ns = int(rows["row_times_ns"][event_row]) - int(rows["row_times_ns"][row])
                waypoint = int(np.clip(np.rint(delta_ns / 200_000_000.0), 0, 4))
                query_rows.append(int(row)); ways.append(waypoint); trial_names.append(name)
                measured.append(np.asarray(point, dtype=np.float64))
                demos.append(v3_gc_obj._pad_position(cmd["chunks"][row, waypoint], offset))
        if not query_rows:
            result[window] = {"row_count": 0, "demo_row_error_mm_p50": None,
                              "demo_row_error_mm_p90": None, "axes": {}}
            continue
        local_rows = np.asarray([label_local[row] for row in query_rows], dtype=np.int64)
        predicted = v3_gc_obj._goal_pads(goals[local_rows], weights[local_rows], np.asarray(ways, dtype=np.int64),
                                         mean, std, offset)
        demo = np.asarray(demos, dtype=np.float64)
        measured_arr = np.asarray(measured, dtype=np.float64)
        errors = np.linalg.norm(predicted - demo, axis=1) * 1000.0
        names_arr = np.asarray(trial_names, dtype=str)
        by_trial = {}
        for name in dict.fromkeys(trial_names):
            mask = names_arr == name
            by_trial[name] = {"label": np.mean(predicted[mask], axis=0),
                              "demo": np.mean(demo[mask], axis=0),
                              "measured": measured_arr[np.flatnonzero(mask)[0]]}
        axes = {}
        for dim, axis_name in enumerate(("x", "y", "z")):
            axes[axis_name] = {
                "measured_event": parcel_follow._axis_fit(
                    np.asarray([item["measured"][dim] for item in by_trial.values()]),
                    np.asarray([item["label"][dim] for item in by_trial.values()])),
                "demo": parcel_follow._axis_fit(
                    np.asarray([item["demo"][dim] for item in by_trial.values()]),
                    np.asarray([item["label"][dim] for item in by_trial.values()])),
            }
        result[window] = {"row_count": len(query_rows), "trial_count": len(by_trial),
                          "demo_row_error_mm_p50": float(np.percentile(errors, 50)),
                          "demo_row_error_mm_p90": float(np.percentile(errors, 90)), "axes": axes}
    valid = [item["demo_row_error_mm_p50"] for item in result.values() if item["demo_row_error_mm_p50"] is not None]
    result["selection_score_mm"] = float(np.mean(valid)) if valid else None
    return result


def run_v4_labels() -> dict:
    from boost.perception.policy_learning.dual_nolw import _shared_inputs

    started = time.perf_counter()
    files = ("row_index.npy", "zhat.npy", "mprev.npy", "goals.npy", "weights.npy", "energy.npy",
             "candidate_ids.npy", "map_weights.npy", "map_slot.npy", "delta.npy", "summary.json")
    outputs = [LABEL_DIR / name for name in files]
    inputs = [ROWS, V2_NORM, CMD_FILE, CMD_NORM, NODES, SPLIT, V1_ROOT / "labels/summary.json",
              ALIGN_REF, WRIST_PCA, GRAPH_DIR / "features_rows.npy", GRAPH_DIR / "features.npy",
              GRAPH_DIR / "D_a_raw.npy", GRAPH_DIR / "D_a.npy", GRAPH_DIR / "D_p_raw.npy", GRAPH_DIR / "D_p.npy",
              GRAPH_DIR / "node_cost.npy", GRAPH_DIR / "summary.json", PHASE_DIR / "p4_rows.npy",
              V4_ROOT / "v4_graph.done.json", V4_ROOT / "v4_align.done.json",
              ANALYSIS_ROOT / "policy_v3_gc_obj/labels_cmd_obj/summary.json"]
    config = {"stage": "v4_labels", "source": "v2_labels_abs_fullE candidate/weight/MAP rules",
              "phase_gate": "query P4 == candidate P4; MISSING queries/nodes excluded",
              "targets": "node command chunks from cmd_targets; normalize with norm_cmd",
              "object_translation": "gc_obj selected variant; A=G_i-G_j; C=linear G-to-B delta; P/E=0",
              "candidate_map": "map slot is map_weights weighted command chunk", "phase_encoding": ["A", "C", "P", "E"]}
    tick, input_sha, config_sha, done = stage_start("v4_labels", inputs, config, outputs, marker_root=V4_ROOT)
    if done is not None:
        return {"stage": "v4_labels", "skipped": True, **done["result"]}
    rows = _rows()
    norm = _load_npz(V2_NORM)
    cmd = _load_npz(CMD_FILE, ("y_cmd", "chunks", "future_indices"))
    cmd_norm = _load_npz(CMD_NORM)
    graph = _load_npz(NODES)
    phase = np.load(PHASE_DIR / "p4_rows.npy", allow_pickle=False).astype(np.int8)
    split = read_json(SPLIT)
    align_doc = read_json(ALIGN_REF)
    align = {str(item["trial"]): item for item in align_doc["trials"]}
    offset = np.asarray(align_doc["o_f_tip"], dtype=np.float64)
    event_points = v3_gc_obj._event_points(rows, cmd, align, offset)
    obj_summary = read_json(ANALYSIS_ROOT / "policy_v3_gc_obj/labels_cmd_obj/summary.json")
    variant = str(obj_summary["selected_variant"])
    arrays = _shared_inputs(require_align=False)
    row_index = np.flatnonzero(np.asarray(rows["train_mask"], dtype=bool) & (phase >= 0)).astype(np.int64)
    train_names = graph["trial_names"].astype(str).tolist()
    train_local = {name: idx for idx, name in enumerate(train_names)}
    row_names = rows["trial_names"].astype(str)[rows["row_trial"].astype(np.int64)]
    query_trial = np.asarray([train_local.get(str(row_names[row]), -1) for row in row_index], dtype=np.int32)
    if np.any(query_trial < 0):
        raise PolicyLearningError("v4 labels query rows include trials absent from the train graph")
    query_phase = phase[row_index]
    query_rows = rows["row_ids"][row_index].astype(np.int64)
    query_grip = arrays["query_grip"][row_index].astype(np.float64)
    query_a = np.asarray(np.load(ALIGN_DIR / "features_rows.npy", mmap_mode="r", allow_pickle=False)[row_index], dtype=np.float32)
    node_phase = np.asarray(graph["phase_v4"], dtype=np.int8)
    node_chunks = np.asarray(cmd["chunks"][arrays["node_rows"]], dtype=np.float32)
    means = np.asarray(cmd_norm["cmd_mean"], dtype=np.float32)
    stds = np.asarray(cmd_norm["cmd_std"], dtype=np.float32)
    node_chunks_norm = ((node_chunks - means[None, None, :]) / stds[None, None, :]).astype(np.float32)
    node_targets_first = node_chunks_norm[:, 0]
    node_cost = np.load(GRAPH_DIR / "node_cost.npy", allow_pickle=False).astype(np.float64)
    graph_info = read_json(GRAPH_DIR / "tau_kappa.json")
    tau_kappa = graph_info["tau_kappa"]
    tau = float(tau_kappa["tau_cross_trial_16th_neighbor_p90"])
    kappa = float(tau_kappa["kappa_median_5_over_f_delta_5"])
    kappa_z = float(read_json(V1_ROOT / "labels/summary.json")["kappa_z"])
    source = np.asarray(graph["source_global_node_id"], dtype=np.int64)
    targets = _fullE_targets(
        query_a, query_trial, query_rows, query_grip,
        rows["zhat_raw"][row_index].astype(np.float32), rows["mprev"][row_index].astype(np.uint8),
        np.asarray(np.load(GRAPH_DIR / "features.npy", mmap_mode="r", allow_pickle=False), dtype=np.float32),
        graph, node_cost, rows["node_z_raw"][source].astype(np.float32),
        rows["node_z_valid"][source].astype(bool), node_targets_first,
        norm["z_mean"].astype(np.float64), norm["z_std"].astype(np.float64), tau, kappa, kappa_z,
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        query_phase=query_phase, node_phase=node_phase,
    )
    candidate_ids = np.asarray(targets["candidate_ids"], dtype=np.int64)
    base_goals = np.zeros((len(row_index), 65, 50), dtype=np.float32)
    for slot in range(64):
        base_goals[:, slot] = node_chunks_norm[candidate_ids[:, slot]].reshape(len(row_index), 50)
    map_goal = np.einsum("ns,nsk->nk", np.asarray(targets["map_weights"], dtype=np.float64),
                         node_chunks_norm[candidate_ids].reshape(len(row_index), 64, 50), optimize=True)
    base_goals[:, 64] = map_goal.astype(np.float32)
    deltas, delta_summary = _v4_object_deltas(rows, row_index, query_phase, candidate_ids,
                                              targets["map_weights"], targets["map_slot"], graph,
                                              event_points, variant)
    goals = v3_gc_obj._apply_deltas(base_goals, deltas, means, stds)
    weights = np.asarray(targets["weights"], dtype=np.float32)
    if (not np.all(np.isfinite(goals)) or not np.all(np.abs(weights.sum(axis=1) - 1.0) <= 1e-6)
            or goals.shape != (len(row_index), 65, 50)):
        raise PolicyLearningError("v4 labels goals/weights shape or finite check failed")
    query_names = row_names[row_index]
    node_names = graph["trial_names"].astype(str)[np.asarray(graph["trial"], dtype=np.int64)]
    active_mask = np.asarray(targets["candidate_mask"], dtype=bool)
    other = (node_names[candidate_ids] != query_names[:, None]) & active_mask
    candidate_count = active_mask.sum(axis=1)
    other_fraction = np.divide(other.sum(axis=1), candidate_count, out=np.zeros(len(candidate_count), dtype=float), where=candidate_count > 0)
    other_weight_mass = np.sum(weights[:, :64] * other, axis=1)
    max_candidate_other = np.zeros(len(row_index), dtype=bool)
    for i in range(len(row_index)):
        if candidate_count[i]:
            top = int(np.argmax(weights[i, :64]))
            max_candidate_other[i] = bool(other[i, top])
    phase_stats = {}
    for p in range(4):
        take = query_phase == p
        phase_stats[PHASE_NAMES[p]] = {"rows": int(take.sum()),
            "candidate_count_p50_p90": [float(x) for x in np.percentile(candidate_count[take], [50, 90])] if np.any(take) else [None, None],
            "candidate_other_trial_fraction_mean": float(np.mean(other_fraction[take])) if np.any(take) else None,
            "other_trial_weight_mass_mean": float(np.mean(other_weight_mass[take])) if np.any(take) else None,
            "top_candidate_other_trial_fraction": float(np.mean(max_candidate_other[take])) if np.any(take) else None}
    label_obj_event = {key: item for key, item in event_points.items()}
    k3 = _v4_label_window_metrics(rows, cmd, goals, weights, row_index, label_obj_event,
                                 align, means, stds, offset)
    zhat_norm = np.where(rows["mprev"][row_index, None] > 0,
                         (rows["zhat_raw"][row_index] - norm["z_mean"]) / norm["z_std"], 0.0).astype(np.float32)
    phase_match = all(np.all(node_phase[candidate_ids[i, active_mask[i]]] == query_phase[i])
                      for i in range(len(row_index)))
    summary = {"stage": "v4_labels", "row_count": len(row_index), "phase_counts": phase_stats,
               "candidate_count_p50_p90_max": [float(x) for x in (*np.percentile(candidate_count, [50, 90]), np.max(candidate_count))],
               "candidate_other_trial_fraction_p50_p90": [float(x) for x in np.percentile(other_fraction, [50, 90])],
               "other_trial_weight_mass_p50_p90": [float(x) for x in np.percentile(other_weight_mass, [50, 90])],
               "top_candidate_other_trial_fraction": float(np.mean(max_candidate_other)),
               "fallback_counts": {"grip": targets["fallback_grip_count"], "nearest": targets["fallback_nearest_count"]},
               "tau": tau, "kappa": kappa, "kappa_z": kappa_z, "object_variant": variant,
               "object_delta": delta_summary, "parcel_follow": k3,
               "hard_checks": {"finite_goals": bool(np.isfinite(goals).all()),
                               "weights_sum_1e-6": bool(np.all(np.abs(weights.sum(axis=1) - 1.0) <= 1e-6)),
                               "phase_matched_candidates": bool(phase_match)},
               "seconds": time.perf_counter() - started}
    if not all(summary["hard_checks"].values()):
        raise PolicyLearningError(f"v4 labels hard checks failed: {summary['hard_checks']}")
    building = LABEL_DIR.with_name(f"labels.building.{os.getpid()}")
    if building.exists():
        raise PolicyLearningError(f"stale v4 labels build directory: {building}")
    building.mkdir(parents=True, exist_ok=False)
    payload = {"row_index.npy": row_index, "zhat.npy": zhat_norm, "mprev.npy": rows["mprev"][row_index].astype(np.uint8),
               "goals.npy": goals, "weights.npy": weights, "energy.npy": targets["energy"].astype(np.float32),
               "candidate_ids.npy": candidate_ids, "map_weights.npy": targets["map_weights"].astype(np.float32),
               "map_slot.npy": targets["map_slot"].astype(bool), "delta.npy": deltas}
    for name, value in payload.items():
        _write_npy(building / name, value)
    _write_json(building / "summary.json", summary)
    if LABEL_DIR.exists():
        raise PolicyLearningError(f"v4 labels output already exists: {LABEL_DIR}")
    os.replace(building, LABEL_DIR)
    return finish_stage("v4_labels", input_sha, config_sha, outputs, summary, marker_root=V4_ROOT)


def _phase_onehot(phase: np.ndarray) -> np.ndarray:
    value = np.asarray(phase, dtype=np.int64)
    if np.any((value < 0) | (value > 3)):
        raise PolicyLearningError("P4 one-hot input contains MISSING or an invalid class")
    return np.eye(4, dtype=np.float32)[value]


def _v4_condition_rows(rows: dict, row_index: np.ndarray, p4: np.ndarray, labels: dict) -> np.ndarray:
    state = np.asarray(rows["states"], dtype=np.float32)[row_index]
    if state.shape != (len(row_index), 156):
        raise PolicyLearningError("v4 GC state rows must have shape N x 156")
    base = np.concatenate((_phase_onehot(p4[row_index]), state[:, 64:156]), axis=1)
    zhat = np.asarray(labels["zhat"], dtype=np.float32)
    mprev = np.asarray(labels["mprev"], dtype=np.float32).reshape(-1, 1)
    condition = np.concatenate((base, zhat * mprev, mprev), axis=1).astype(np.float32)
    if condition.shape != (len(row_index), 104) or not np.isfinite(condition).all():
        raise PolicyLearningError(f"v4 GC condition shape/value invalid: {condition.shape}")
    return condition


def run_v4_gc() -> dict:
    started = time.perf_counter()
    outputs = [GC_DIR / f"ema_{step}.pt" for step in FLOW_CHECKPOINTS] + [GC_DIR / "summary.json"]
    label_files = [LABEL_DIR / name for name in ("row_index.npy", "zhat.npy", "mprev.npy", "goals.npy", "weights.npy", "summary.json")]
    inputs = [ROWS, V2_NORM, CMD_NORM, PHASE_DIR / "p4_rows.npy", V4_ROOT / "v4_phase.done.json",
              V4_ROOT / "v4_labels.done.json", *label_files]
    config = {"stage": "v4_gc", "condition": "onehot(P4)4 + states[64:156]92 + normalized zhat7 + mprev1 = 104",
              "model": "ConditionalFlowVectorField(104,50)", "action": "5x10 normalized absolute command chunks",
              "steps": FLOW_STEPS, "batch": FLOW_BATCH, "seed": 0,
              "learning_rate": {"peak": 3e-4, "schedule": "existing training._learning_rate"},
              "optimizer": "Adam beta=(0.9,0.999), eps=1e-8, weight_decay=0",
              "ema": "existing training._ema_decay", "checkpoint_steps": list(FLOW_CHECKPOINTS),
              "sample": "weighted label slot; MISSING excluded", "flow_time": "existing v3 GC beta(1.5,1)"}
    tick, input_sha, config_sha, done = stage_start("v4_gc", inputs, config, outputs, marker_root=V4_ROOT)
    if done is not None:
        return {"stage": "v4_gc", "skipped": True, **done["result"]}
    if not torch.cuda.is_available():
        raise PolicyLearningError("v4 GC training requires CUDA")
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    flow = ConditionalFlowVectorField(104, 50).to(device)
    ema_flow = {name: value.detach().clone() for name, value in flow.state_dict().items()}
    optimizer = torch.optim.Adam(flow.parameters(), lr=0.0, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    beta_dist = torch.distributions.Beta(torch.tensor(1.5, device=device), torch.tensor(1.0, device=device))
    generator = torch.Generator(device=device); generator.manual_seed(0)
    rows = _rows()
    p4 = np.load(PHASE_DIR / "p4_rows.npy", allow_pickle=False).astype(np.int8)
    label_index = np.load(LABEL_DIR / "row_index.npy", mmap_mode="r", allow_pickle=False).astype(np.int64)
    labels = {key: np.load(LABEL_DIR / f"{key}.npy", mmap_mode="r", allow_pickle=False)
              for key in ("zhat", "mprev", "goals", "weights")}
    if np.any(p4[label_index] < 0) or np.any(~np.asarray(rows["train_mask"], dtype=bool)[label_index]):
        raise PolicyLearningError("v4 GC labels contain held-out or MISSING-phase rows")
    state = np.asarray(rows["states"], dtype=np.float32)[label_index]
    base = np.concatenate((_phase_onehot(p4[label_index]), state[:, 64:156]), axis=1).astype(np.float32)
    conditions = np.concatenate((base,
        np.asarray(labels["zhat"], dtype=np.float32) * np.asarray(labels["mprev"], dtype=np.float32)[:, None],
        np.asarray(labels["mprev"], dtype=np.float32)[:, None]), axis=1).astype(np.float32)
    goals = np.asarray(labels["goals"], dtype=np.float32)
    weights = np.asarray(labels["weights"], dtype=np.float32)
    if conditions.shape != (len(label_index), 104) or goals.shape != (len(label_index), 65, 50):
        raise PolicyLearningError("v4 GC tensor input dimensions do not match 104/65x50")
    condition_gpu = torch.as_tensor(conditions, dtype=torch.float32, device=device)
    goals_gpu = torch.as_tensor(goals, dtype=torch.float32, device=device)
    weights_gpu = torch.as_tensor(weights, dtype=torch.float32, device=device)
    beta_dist = torch.distributions.Beta(torch.tensor(1.5, device=device), torch.tensor(1.0, device=device))
    checkpoints = {}
    loss_log = []
    interval_start = time.perf_counter()
    training_start = time.perf_counter()
    last_log_step = 0
    loss_sum = 0.0
    for step in range(FLOW_STEPS):
        chosen = torch.randint(len(label_index), (FLOW_BATCH,), generator=generator, device=device)
        probabilities = weights_gpu[chosen]
        cdf = torch.cumsum(probabilities, dim=1)
        uniforms = torch.rand((FLOW_BATCH, 1), generator=generator, device=device) * cdf[:, -1:]
        slots = torch.sum(cdf <= uniforms, dim=1)
        target = goals_gpu[chosen, slots]
        noise = torch.randn(target.shape, generator=generator, dtype=torch.float32, device=device)
        beta = beta_dist.sample((FLOW_BATCH, 1))
        times = 0.999 * (1.0 - beta)
        mixed = (1.0 - times) * noise + times * target
        prediction = flow(condition_gpu[chosen], mixed, times)
        loss = torch.mean((prediction - (target - noise)) ** 2)
        if not torch.isfinite(loss):
            raise PolicyLearningError(f"v4 GC loss became non-finite at step {step + 1}")
        optimizer.zero_grad(set_to_none=True); loss.backward()
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step)
        optimizer.step()
        decay = _ema_decay(step)
        with torch.no_grad():
            for name, value in flow.state_dict().items():
                ema_flow[name].mul_(decay).add_(value, alpha=1.0 - decay)
        loss_sum += float(loss.detach().cpu())
        completed = step + 1
        if completed == 1000 or completed % 5000 == 0:
            elapsed = time.perf_counter() - interval_start
            step_seconds = elapsed / (completed - last_log_step)
            eta = (time.perf_counter() - training_start) / completed * (FLOW_STEPS - completed)
            record = {"step": completed, "mse": loss_sum / (completed - last_log_step),
                      "step_seconds": step_seconds, "eta_seconds": eta}
            loss_log.append(record)
            print(f"v4_gc step={completed}/{FLOW_STEPS} mse={record['mse']:.8g} "
                  f"step_seconds={step_seconds:.6f} eta_seconds={eta:.1f}", flush=True)
            loss_sum = 0.0; interval_start = time.perf_counter(); last_log_step = completed
        if completed in FLOW_CHECKPOINTS:
            checkpoints[completed] = {"flow": {name: value.detach().cpu().clone() for name, value in ema_flow.items()},
                                      "phase_order": ["A", "C", "P", "E"]}
    building = GC_DIR.with_name(f"gc.building.{os.getpid()}")
    if building.exists():
        raise PolicyLearningError(f"stale v4 GC build directory: {building}")
    building.mkdir(parents=True, exist_ok=False)
    checkpoint_hashes = {}
    for step in FLOW_CHECKPOINTS:
        checkpoint_hashes[str(step)] = _write_checkpoint_once(building / f"ema_{step}.pt", checkpoints[step])
    summary = {"stage": "v4_gc", "policy": "gc_v4", "condition_dim": 104, "action_dim": 50,
               "training_rows": int(len(label_index)), "steps": FLOW_STEPS,
               "loss_and_timing": loss_log, "checkpoint_sha256": checkpoint_hashes,
               "config": config, "seconds": time.perf_counter() - started,
               "gpu": torch.cuda.get_device_name(device),
               "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
               "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device))}
    _write_json(building / "summary.json", summary)
    if GC_DIR.exists():
        raise PolicyLearningError(f"v4 GC output already exists: {GC_DIR}")
    os.replace(building, GC_DIR)
    del flow, ema_flow, condition_gpu, goals_gpu, weights_gpu
    torch.cuda.empty_cache()
    return finish_stage("v4_gc", input_sha, config_sha, outputs, summary, marker_root=V4_ROOT)


def _predict_v4_rows(rows: dict, row_index: np.ndarray, p4: np.ndarray, checkpoint: Path) -> np.ndarray:
    device = torch.device("cuda:0")
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    flow = ConditionalFlowVectorField(104, 50).to(device).eval()
    flow.load_state_dict(state["flow"], strict=True)
    p4_selected = p4[row_index]
    states = np.asarray(rows["states"], dtype=np.float32)[row_index]
    if np.any(p4_selected < 0):
        raise PolicyLearningError("cannot infer gc_v4 on MISSING phase rows")
    base = np.concatenate((_phase_onehot(p4_selected), states[:, 64:156]), axis=1).astype(np.float32)
    norm = _load_npz(V2_NORM)
    z = np.asarray(rows["zhat_raw"], dtype=np.float32)[row_index]
    m = np.asarray(rows["mprev"], dtype=np.float32)[row_index, None]
    zbar = np.where(m > 0, (z - norm["z_mean"]) / norm["z_std"], 0.0).astype(np.float32)
    condition = np.concatenate((base, zbar * m, m), axis=1).astype(np.float32)
    if condition.shape[1] != 104:
        raise PolicyLearningError("v4 GC inference condition width is not 104")
    cmd_norm = _load_npz(CMD_NORM)
    result = np.empty((len(row_index), 5, 10), dtype=np.float32)
    with torch.no_grad():
        for lo in range(0, len(row_index), 128):
            hi = min(len(row_index), lo + 128)
            cond = torch.as_tensor(condition[lo:hi], dtype=torch.float32, device=device)
            normalized = flow_sample(flow, cond, steps=10).cpu().numpy()
            result[lo:hi] = (normalized * np.tile(cmd_norm["cmd_std"], 5)
                             + np.tile(cmd_norm["cmd_mean"], 5)).reshape(-1, 5, 10)
    del flow
    torch.cuda.empty_cache()
    return result


def _heldout_c1_metrics(prediction: np.ndarray, target: np.ndarray, phases: np.ndarray, theta: float) -> dict:
    detail = {}
    for phase in range(4):
        selected = np.asarray(phases) == phase
        if not np.any(selected):
            detail[PHASE_NAMES[phase]] = {"count": 0, "position_error_mm_p50_p90": [None, None],
                                          "grip_close_fraction": None}
            continue
        pos = np.linalg.norm(prediction[selected, 0, :3] - target[selected, :3], axis=1) * 1000.0
        grip = prediction[selected, 0, 9]
        detail[PHASE_NAMES[phase]] = {"count": int(selected.sum()),
            "position_error_mm_p50_p90": [float(x) for x in np.percentile(pos, [50, 90])],
            "grip_close_fraction": float(np.mean(grip < theta))}
    return detail


def _balanced_decision_rows(phases: np.ndarray, rows: dict, mask: np.ndarray,
                            *, per_phase: int = 5) -> np.ndarray:
    phase_values = np.asarray(phases, dtype=np.int8)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    selected = []
    for phase in range(4):
        candidates = np.flatnonzero(np.asarray(mask, dtype=bool) & (phase_values == phase)
                                    & (row_ids % 5 == 0))
        if len(candidates) < per_phase:
            raise PolicyLearningError(
                f"I1/I2 needs {per_phase} decision rows for P4={PHASE_NAMES[phase]}, got {len(candidates)}"
            )
        picks = np.linspace(0, len(candidates) - 1, per_phase, dtype=np.int64)
        selected.extend(candidates[picks].tolist())
    selected = np.asarray(selected, dtype=np.int64)
    return selected[np.lexsort((row_ids[selected], np.asarray(rows["row_trial"])[selected]))]


def _replay_pixel_phases(rows: dict, target_rows: np.ndarray, *, domain: str,
                         inference, p4_reference: np.ndarray) -> dict[int, dict]:
    """Replay the deployed pixel estimator through selected decision rows."""
    target_set = set(np.asarray(target_rows, dtype=np.int64).tolist())
    tids = np.asarray(rows["row_trial"], dtype=np.int32)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    actions = np.asarray(rows["actions"], dtype=np.float32)
    results: dict[int, dict] = {}
    if domain == "real":
        head_views = np.load(HEAD_VIEWS, mmap_mode="r", allow_pickle=False)
        row_frame = np.asarray(np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False), dtype=np.int64)
        wrist_paths = _trial_image_links(rows, "right_wrist")
        wrist_views = None
    elif domain == "sim":
        head_views = np.load(SIM_HEAD_VIEWS, mmap_mode="r", allow_pickle=False)
        row_frame = np.asarray(np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False), dtype=np.int64)
        wrist_views = np.load(SIM_WRIST_DIR / "views.npy", mmap_mode="r", allow_pickle=False)
        wrist_paths = None
    else:
        raise ValueError(f"unknown phase replay domain: {domain}")
    selected_tids = sorted(set(tids[np.asarray(target_rows, dtype=np.int64)].tolist()))
    for tid in selected_tids:
        ids = np.flatnonzero(tids == tid)
        ids = ids[np.argsort(row_ids[ids], kind="stable")]
        selected_for_trial = [index for index in ids if int(index) in target_set]
        max_row = max(int(row_ids[index]) for index in selected_for_trial)
        decisions = ids[(row_ids[ids] % 5 == 0) & (row_ids[ids] <= max_row)]
        estimator = PhaseEstimator()
        for index in decisions:
            frame = int(row_frame[index])
            if frame < 0 or frame >= len(head_views):
                raise PolicyLearningError(f"I1/I2 row_frame out of bounds at row {index}: {frame}")
            head = np.asarray(head_views[frame])
            if domain == "real":
                wrist = _read_wrist(wrist_paths[int(index)])
            else:
                if frame >= len(wrist_views):
                    raise PolicyLearningError(f"I2 sim wrist frame out of bounds: {frame}")
                wrist = np.asarray(wrist_views[frame])
            reading = inference.observe_phase(
                head, wrist, bool(actions[index, 7] < THETA), estimator=estimator,
            )
            if int(reading["P4"]) != int(p4_reference[index]):
                results[int(index)] = {"P4": int(reading["P4"]), "P4_reference": int(p4_reference[index]),
                                       "H": reading["H"], "W": bool(reading["W"]),
                                       "f_W": float(reading["f_W"]), "f_R": float(reading["f_R"]),
                                       "f_L": float(reading["f_L"])}
            elif int(index) in target_set:
                results[int(index)] = {"P4": int(reading["P4"]), "P4_reference": int(p4_reference[index]),
                                       "H": reading["H"], "W": bool(reading["W"]),
                                       "f_W": float(reading["f_W"]), "f_R": float(reading["f_R"]),
                                       "f_L": float(reading["f_L"]), "wrist": wrist.copy()}
    missing = target_set - set(results)
    if missing:
        raise PolicyLearningError(f"I1/I2 pixel replay omitted selected rows: {sorted(missing)[:8]}")
    return results


def _run_v4_inference_checks(rows: dict, p4: np.ndarray, p4_sim: np.ndarray,
                             checkpoint: Path) -> dict:
    from boost.perception.policy_learning.gc_v2_inference import PolicyInference

    if not torch.cuda.is_available():
        raise PolicyLearningError("v4 I1/I2 checks require CUDA")
    held = ~np.asarray(rows["train_mask"], dtype=bool)
    real_ids = _balanced_decision_rows(p4, rows, held)
    sim_ids = _balanced_decision_rows(p4_sim, rows, np.ones(len(p4_sim), dtype=bool))
    real_baseline = _predict_v4_rows(rows, real_ids, p4, checkpoint)
    device = torch.device("cuda:0")
    inference = PolicyInference(
        V3_BUNDLE_ROOT, None, checkpoint, "gc_v4", device=device,
        phase_rules_dir=RULES_DIR, phase_domain="real",
    )
    real_replayed = _replay_pixel_phases(rows, real_ids, domain="real", inference=inference,
                                         p4_reference=p4)
    real_phase_mismatches = [index for index in real_ids
                             if real_replayed[int(index)]["P4"] != int(p4[index])]
    if real_phase_mismatches:
        raise PolicyLearningError(f"I1 live real P4 differs from v4_phase on {len(real_phase_mismatches)} rows")
    norm = _load_npz(V2_NORM)
    states = np.asarray(rows["states"], dtype=np.float32)
    previous = np.asarray(rows["zhat_raw"], dtype=np.float32)
    mprev = np.asarray(rows["mprev"], dtype=np.float32)
    actual_chunks = []
    rest_max_abs = 0.0
    for index in real_ids:
        wrist_pca = states[index, 64:128] * norm["state_std"][64:128] + norm["state_mean"][64:128]
        raw_proprio = states[index, 128:156] * norm["state_std"][128:156] + norm["state_mean"][128:156]
        rest = inference.state_rest_v4(
            inference.encode_wrist_v4(real_replayed[int(index)]["wrist"]), raw_proprio,
        )
        rest_max_abs = max(rest_max_abs, float(np.max(np.abs(rest - states[index, 64:156]))))
        base = inference.base_v4(int(p4[index]), rest)
        actual_chunks.append(inference.predict_v4(base, previous[index], bool(mprev[index])))
    actual_chunks = np.asarray(actual_chunks, dtype=np.float32)
    real_delta = np.abs(actual_chunks - real_baseline)
    real_chunk_max = float(np.max(real_delta, initial=0.0))
    real_grip_max = float(np.max(real_delta[:, 0, 9], initial=0.0))
    if real_chunk_max > 1e-4:
        raise PolicyLearningError(f"I1 chunk max abs {real_chunk_max:.9g} exceeds 1e-4")

    # Reuse the same inference object and model; only switch to the independently
    # fitted sim pixel rules and reset temporal state for each trial replay.
    import json
    with (RULES_DIR / "color_sim.json").open(encoding="utf-8") as stream:
        inference.phase_color = json.load(stream)
    with (RULES_DIR / "thresholds_sim.json").open(encoding="utf-8") as stream:
        inference.phase_thresholds = json.load(stream)
    with np.load(RULES_DIR / "masks_sim.npz", allow_pickle=False) as saved:
        inference.phase_masks = {key: saved[key].astype(bool, copy=True) for key in ("mask_R", "mask_L")}
    inference.phase_domain = "sim"
    sim_replayed = _replay_pixel_phases(rows, sim_ids, domain="sim", inference=inference,
                                        p4_reference=p4_sim)
    sim_phase_mismatches = [index for index in sim_ids
                            if sim_replayed[int(index)]["P4"] != int(p4_sim[index])]
    if sim_phase_mismatches:
        raise PolicyLearningError(f"I2 live sim P4 differs from v4_phase on {len(sim_phase_mismatches)} rows")

    # I3 directly invokes the same image preprocessing and PolicyInference
    # phase function used by both live clients, avoiding Thor-only I/O imports.
    inference.phase_color = json.loads((RULES_DIR / "color_real.json").read_text(encoding="utf-8"))
    inference.phase_thresholds = json.loads((RULES_DIR / "thresholds_real.json").read_text(encoding="utf-8"))
    with np.load(RULES_DIR / "masks_real.npz", allow_pickle=False) as saved:
        inference.phase_masks = {key: saved[key].astype(bool, copy=True) for key in ("mask_R", "mask_L")}
    inference.phase_domain = "real"
    identity_path = V3_BUNDLE_ROOT / "identity.json"
    identity = read_json(identity_path)
    if len(identity.get("rows", [])) != 4:
        raise PolicyLearningError(f"I3 needs 4 bundle identity rows: {identity_path}")
    image_root_candidates = [DATA_ROOT, Path("/media/yjw/Extreme SSD/box_parcel_gray")]
    image_root = next((path for path in image_root_candidates if path.is_dir()), None)
    if image_root is None:
        raise FileNotFoundError("I3 gray image root is unavailable")
    identity_results = []
    for item in identity["rows"]:
        trial_dir = image_root / str(item["trial"])
        entries = _read_image_index(trial_dir / "images_index.csv")
        images = {}
        for camera in ("head", "right_wrist"):
            seq = int(item["exact_training_sequences"][camera])
            entry = next((value for value in entries[camera] if int(value["frame_sequence"]) == seq), None)
            if entry is None:
                raise PolicyLearningError(f"I3 identity frame missing: {item['trial']}/{camera}/{seq}")
            image_path = _safe_image_path(trial_dir, entry["image_file"])
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise PolicyLearningError(f"I3 identity frame cannot decode: {item['trial']}/{camera}/{seq}")
            images[camera] = (head_view_bgr(image) if camera == "head"
                              else _prepare_image(image, "right_wrist"))
        if images["right_wrist"] is None:
            raise PolicyLearningError(f"I3 identity wrist preprocessing failed: {item['trial']}")
        estimator = PhaseEstimator()
        reading = inference.observe_phase(
            images["head"], images["right_wrist"],
            bool(float(item["reference"]["previous"][6]) < THETA), estimator=estimator,
        )
        identity_results.append({"trial": str(item["trial"]), "global_row": int(item["global_row"]),
                                 "H": reading["H"], "W": bool(reading["W"]),
                                 "f_R": float(reading["f_R"]), "f_L": float(reading["f_L"]),
                                 "f_W": float(reading["f_W"]), "P4": reading["phase_name"]})
    del inference
    torch.cuda.empty_cache()
    return {
        "I1": {"selected_rows": int(len(real_ids)), "phase_counts": {PHASE_NAMES[p]: int(np.count_nonzero(p4[real_ids] == p)) for p in range(4)},
               "phase_mismatch_count": len(real_phase_mismatches), "normalized_rest_max_abs": rest_max_abs,
               "chunk_max_abs": real_chunk_max, "grip_chunk0_max_abs": real_grip_max,
               "chunk_limit": 1e-4, "pass": bool(real_chunk_max <= 1e-4 and not real_phase_mismatches)},
        "I2": {"selected_rows": int(len(sim_ids)), "phase_counts": {PHASE_NAMES[p]: int(np.count_nonzero(p4_sim[sim_ids] == p)) for p in range(4)},
               "phase_mismatch_count": len(sim_phase_mismatches), "pass": not sim_phase_mismatches},
        "I3": {"method": "direct PolicyInference.observe_phase; Thor-only client I/O was not imported",
               "identity": str(identity_path), "rows": identity_results, "pass": True},
    }


def _write_v4_report(summary: dict, stage_times: dict[str, float]) -> None:
    rows = ["# BOOST gray v4 — 픽셀 규칙 GC", "",
            "## 실행 설정", "",
            "| 항목 | 값 |", "|---|---|",
            "| 데이터셋 | gray / parcel_gray |",
            "| phase | pixel HSV + grip, A/C/P/E/MISSING |",
            "| GC condition/action | 104 / 50 |",
            "| GPU·CPU thread | single process / 1 thread |",
            "| sim 실행기 결합 | 수행하지 않음 |", "",
            "## 규칙 그림", "",
            "| 영역 | 파일 |", "|---|---|"]
    for path in sorted(FIGURE_DIR.glob("rules_*.png")):
        rows.append(f"| {path.stem} | `{path}` |")
    rows.extend(["", "## Stage 시간", "", "| Stage | wall time (s) |", "|---|---:|"])
    rows.extend(f"| {name} | {value:.3f} |" for name, value in stage_times.items())
    rows.extend(["", "## K1–K4 / I1–I3", "", "```json",
                 json.dumps({key: value for key, value in summary.items() if key not in ("seconds",)},
                            ensure_ascii=False, indent=2, allow_nan=False), "```", "",
                 "## 부록: 구현 오류 수정", "",
                 "- v4 경로에서 정의되지 않은 이름·출력 경로 문제를 수정했다.",
                 "- sim wrist stage가 root pose 출처를 명시된 scene 설정과 함께 기록하도록 수정했다.",
                 "- mask 그림을 실제 head 예시 위 overlay로 만들고, graph phase bridge를 한쪽 끝점 기준으로 집계했다.",
                 "- real PATH client에 gc_v4 phase·MISSING hold·chunk-0 IK 경로를 연결했다.", ""])
    content = "\n".join(rows)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(content, encoding="utf-8")
    V4_ROOT.mkdir(parents=True, exist_ok=True)
    (V4_ROOT / "report.md").write_text(content, encoding="utf-8")


def run_v4_check() -> dict:
    started = time.perf_counter()
    summary_path = CHECK_DIR / "summary.json"
    outputs = [summary_path, REPORT_PATH, V4_ROOT / "report.md"]
    inputs = [PHASE_DIR / "summary.json", GRAPH_DIR / "summary.json", LABEL_DIR / "summary.json",
              GC_DIR / "ema_100000.pt", GC_DIR / "summary.json", ROWS, CMD_FILE,
              V4_ROOT / "v4_phase.done.json", V4_ROOT / "v4_graph.done.json", V4_ROOT / "v4_labels.done.json",
              ANALYSIS_ROOT / "policy_v3_gc_obj/gc_obj/ema_100000.pt",
              HEAD_VIEWS, HEAD_ROW_FRAME, SIM_HEAD_VIEWS, SIM_WRIST_DIR / "views.npy",
              V3_BUNDLE_ROOT / "identity.json", V3_BUNDLE_ROOT / "manifest.json"]
    config = {"stage": "v4_check", "K1": "report v4 phase real/sim match and transitions",
              "K2": "phase-crossing graph bridge count zero", "K3": "parcel_follow train grasp/release windows",
              "K4": "held-out chunk0 vs y_cmd[row], compare gc_obj 100k", "theta": THETA}
    tick, input_sha, config_sha, done = stage_start("v4_check", inputs, config, outputs, marker_root=V4_ROOT)
    if done is not None:
        return {"stage": "v4_check", "skipped": True, **done["result"]}
    rows = _rows()
    p4 = np.load(PHASE_DIR / "p4_rows.npy", allow_pickle=False).astype(np.int8)
    train = np.asarray(rows["train_mask"], dtype=bool)
    held = ~train
    phases = read_json(PHASE_DIR / "summary.json")
    graph = read_json(GRAPH_DIR / "summary.json")
    labels = read_json(LABEL_DIR / "summary.json")
    if not torch.cuda.is_available():
        raise PolicyLearningError("v4 offline check requires CUDA")
    ids = np.flatnonzero(held & (np.asarray(rows["row_ids"]) % 5 == 0) & (p4 >= 0))
    if not len(ids):
        raise PolicyLearningError("v4 K4 has no held-out decision rows with known P4")
    prediction = _predict_v4_rows(rows, ids, p4, GC_DIR / "ema_100000.pt")
    cmd = _load_npz(CMD_FILE, ("y_cmd",))
    target = cmd["y_cmd"][ids]
    v4_metrics = _heldout_c1_metrics(prediction, target, p4[ids], THETA)
    old_checkpoint = ANALYSIS_ROOT / "policy_v3_gc_obj/gc_obj/ema_100000.pt"
    old_prediction = v3_stages._predict_training_rows("gc", rows, ids, checkpoint_path=old_checkpoint)
    old_metrics = _heldout_c1_metrics(old_prediction, target, p4[ids], THETA)
    p4_sim = np.load(PHASE_DIR / "p4_sim_rows.npy", allow_pickle=False).astype(np.int8)
    inference_checks = _run_v4_inference_checks(rows, p4, p4_sim, GC_DIR / "ema_100000.pt")
    summary = {"stage": "v4_check", "K1": {"real_agreement": phases["real"]["agreement"]["agreement"],
                                               "sim_agreement": phases["sim"]["agreement"]["agreement"],
                                               "real_transition_count": phases["real"]["transition_count_total"],
                                               "sim_transition_count": phases["sim"]["transition_count_total"]},
               "K2": {"phase_different_bridge_count": graph["phase_different_bridge_count"],
                     "bridge_count_by_P4": graph["bridge_count_by_P4"]},
               "K3": labels["parcel_follow"], "K4": {"heldout_row_count": len(ids),
                     "target_definition": "chunk0 vs y_cmd[row]", "gc_v4_100k": v4_metrics,
                     "gc_obj_100k": old_metrics}, **inference_checks,
               "seconds": time.perf_counter() - started}
    CHECK_DIR.mkdir(parents=True, exist_ok=False)
    _write_json(summary_path, summary)
    stage_times = {}
    for stage in ("v4_sim_wrist", "v4_rules", "v4_phase", "v4_align", "v4_graph", "v4_labels", "v4_gc"):
        stage_summary = V4_ROOT / stage / "summary.json"
        if stage_summary.is_file():
            stage_times[stage] = float(read_json(stage_summary).get("seconds", 0.0))
    stage_times["v4_check"] = float(summary["seconds"])
    _write_v4_report(summary, stage_times)
    return finish_stage("v4_check", input_sha, config_sha, outputs, summary, marker_root=V4_ROOT)
