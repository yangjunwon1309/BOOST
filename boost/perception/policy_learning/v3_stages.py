from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from boost.perception.dataset_config import ANALYSIS_ROOT, DATA_ROOT
from boost.perception.image_graph_theia_t.common import OUTPUT_ROOT as IMAGE_ROOT
from boost.perception.image_graph_theia_t.embedding import _read_image_index, _safe_image_path
from boost.perception.image_graph_theia_t.graph_right import _link_rows, _project_pca
from .common import PolicyLearningError, read_json, sha256_file, sha256_json
from .flow_model import ConditionalFlowVectorField, flow_sample
from .ik import G1Dex1Model
from .training import (FLOW_BATCH, FLOW_CHECKPOINTS, FLOW_STEPS, _checkpoint_write_preflight,
                       _ema_decay, _learning_rate, _write_checkpoint_once)
from .v2_absolute import absolute_pose_errors, matrix_to_rotation6, percentile_summary, transform_from_absolute
from .v2_dataset import NORM_PATH as V2_NORM, ROWS_PATH as V2_ROWS
from .v2_labels_abs_fullE import (
    ALIGN_DIR, GRAPH_DIR, KAPPA_Z_PATH, NODE_COST_PATH, _fullE_targets,
)
from .v3_common import (
    BUNDLE_ROOT, HF_HUB_CACHE, HF_MODULES_CACHE, MODEL_ROOT, REPORT_PATH,
    V1_ROOT, V2_ROOT, V3_ROOT, finish_stage, json_once, stage_hash,
    stage_start, validate_stage,
)
from .v3_head import (HeadTokenPool, head_view, head_view_bgr, token_grid_affine_crop,
                      tokens_from_views)


ROWS = V2_ROWS
NORM = V2_NORM
NODES = V1_ROOT / "graph_train/nodes.npz"
TIME_ALIGN = IMAGE_ROOT / "graph/time_align.json"
EMB_ROOT = IMAGE_ROOT / "emb"
SPLIT = V1_ROOT / "split.json"
THETA_SUMMARY = ANALYSIS_ROOT / "grasp_rule/summary.json"
CMD_FILE = V3_ROOT / "cmd_targets.npz"
CMD_MEAN_STD = V3_ROOT / "norm_cmd.npz"
HEAD_DIR = V3_ROOT / "head_cache"
HEAD_VIEWS = HEAD_DIR / "views.npy"
HEAD_FRAMES = HEAD_DIR / "frames.npz"
HEAD_ROW_FRAME = HEAD_DIR / "row_frame.npy"
HEAD_SUMMARY = HEAD_DIR / "summary.json"
HEAD_TOKENS_DIR = V3_ROOT / "head_tokens"
HEAD_TOKENS_SUMMARY = HEAD_TOKENS_DIR / "summary.json"
HEAD_TOKENS_FALLBACK = ANALYSIS_ROOT / "v3_head_tokens/tokens.npy"
ALIGN_FEATURES = ALIGN_DIR / "features_rows.npy"
ALIGN_NODE_FEATURES = GRAPH_DIR / "features.npy"
ALIGN_INFO = GRAPH_DIR / "tau_kappa.json"
NODE_COST = NODE_COST_PATH
LABEL_DIR = V3_ROOT / "labels_cmd"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMPLEMENTATION_ERRORS = [
    "compile check: corrected an indentation error in gc_v2_policy_source.py:369",
    "head_cache first run: added row_ids to the selected row inputs after a KeyError; no stage artifacts were written",
    "head_cache second run: corrected access to the already-unwrapped per_trial time alignment map; no stage artifacts were written",
    "theia_base first run: moved HF cache environment setup before transformer imports and added recovery for the already-saved model files",
    "head_tokens first verification: compare the recomputed and cached values at FP16 storage precision; the initial FP32-to-FP16 comparison exceeded the tolerance due to rounding",
    "head_tokens second verification: recalculate selected frames in their original 256-frame encoder batches so the verification follows the cache-generation path",
    "gc_v3 data indexing: use the label file's global row_index for cached head tokens and state; 19,870 of 20,474 label-local indices differ from global row indices",
]


def _write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def _head_tokens_path() -> Path:
    summary = read_json(HEAD_TOKENS_SUMMARY)
    path = Path(summary["cache_path"])
    if not path.is_file():
        raise PolicyLearningError(f"head token cache is missing: {path}")
    return path


def _disk_free_for(path: Path) -> int:
    current = path if path.is_dir() else path.parent
    while not current.exists() and current != current.parent:
        current = current.parent
    return int(shutil.disk_usage(current).free)


def _load_npz(path: Path, keys: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        selected = saved.files if keys is None else keys
        return {key: saved[key].copy() for key in selected}


def _write_npy_once(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.save(stream, value, allow_pickle=False)


def _write_npz_once(path: Path, **values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **values)


def _phase_percentiles(values: np.ndarray, phases: np.ndarray, *, unit: str) -> dict:
    result = {"unit": unit, "by_phase": {}}
    for phase in (0, 1, 2):
        selected = np.asarray(values)[np.asarray(phases) == phase]
        result["by_phase"][str(phase)] = {
            "count": int(len(selected)),
            "p50": float(np.percentile(selected, 50)) if len(selected) else None,
            "p90": float(np.percentile(selected, 90)) if len(selected) else None,
            "max": float(np.max(selected)) if len(selected) else None,
        }
    return result


def _row_lookup(rows: dict) -> dict[tuple[int, int], int]:
    return {(int(tid), int(row)): idx for idx, (tid, row) in
            enumerate(zip(rows["row_trial"], rows["row_ids"], strict=True))}


def _build_row_chunks(rows: dict, y_cmd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lookup = _row_lookup(rows)
    trial_ids = np.asarray(rows["row_trial"], dtype=np.int32)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    chunks = np.empty((len(row_ids), 5, 10), dtype=np.float32)
    for tid in np.unique(trial_ids):
        ids = np.flatnonzero(trial_ids == tid)
        ordered = ids[np.argsort(row_ids[ids], kind="stable")]
        last_id = int(row_ids[ordered[-1]])
        for index in ordered:
            base = int(row_ids[index])
            for waypoint, delta in enumerate((0, 5, 10, 15, 20)):
                requested = base + delta
                if requested > last_id:
                    source = int(ordered[-1])
                else:
                    source = lookup.get((int(tid), requested), -1)
                    if source < 0:
                        raise PolicyLearningError(f"missing same-trial command row {tid}/{requested}")
                chunks[index, waypoint] = y_cmd[source]
    future = np.asarray([lookup.get((int(tid), int(row) + 5), -1)
                         for tid, row in zip(trial_ids, row_ids, strict=True)], dtype=np.int64)
    return chunks, future


def run_cmd_targets() -> dict:
    started, input_sha, config_sha, done = stage_start(
        "cmd_targets", [ROWS, NORM, V2_ROOT / "state.done.json", Path(__file__).resolve().parents[3] / "assets/robot/g1_29dof_with_dex1.urdf"],
        {"definition": "replace q29 right arm seven with arm_command; FK; append actions[:,7]",
         "arm_indices": [22, 29], "chunk_rows": [0, 5, 10, 15, 20], "pad": "same-trial last row",
         "std_floor": 1e-6, "fk_tolerance": 1e-6},
        [CMD_FILE, CMD_MEAN_STD, V3_ROOT / "cmd_targets_summary.json"],
    )
    if done is not None:
        return {"stage": "cmd_targets", "skipped": True, **done["result"]}
    rows = _load_npz(ROWS)
    kin = G1Dex1Model()
    n = len(rows["row_ids"])
    y_cmd = np.empty((n, 10), dtype=np.float32)
    pos_fk_err, rot_fk_err = [], []
    for i in range(n):
        measured = kin.forward(rows["q29"][i].astype(np.float64))
        measured_r6 = matrix_to_rotation6(measured[:3, :3])
        pos_fk_err.append(float(np.max(np.abs(measured[:3, 3] - rows["hand_p"][i]))))
        rot_fk_err.append(float(np.max(np.abs(measured_r6 - rows["hand_r6"][i]))))
        command_q = rows["q29"][i].astype(np.float64).copy()
        command_q[kin.arm_positions] = rows["arm_command"][i]
        command = kin.forward(command_q)
        y_cmd[i, :3] = command[:3, 3]
        y_cmd[i, 3:9] = matrix_to_rotation6(command[:3, :3])
        y_cmd[i, 9] = rows["actions"][i, 7]
    max_fk_pos = float(max(pos_fk_err, default=0.0))
    max_fk_rot = float(max(rot_fk_err, default=0.0))
    if max(max_fk_pos, max_fk_rot) > 1e-6:
        raise PolicyLearningError(f"measured FK check exceeded 1e-6: pos={max_fk_pos}, R6={max_fk_rot}")
    train = np.asarray(rows["train_mask"], dtype=bool)
    mean = np.mean(y_cmd[train], axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(y_cmd[train], axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    chunks, future = _build_row_chunks(rows, y_cmd)
    pos_mm, rot_deg = absolute_pose_errors(y_cmd, rows["hand_p"], rows["hand_r6"])
    summary = {
        "stage": "cmd_targets", "rows": n, "train_rows": int(train.sum()),
        "fk_measured_max_abs_position_m": max_fk_pos, "fk_measured_max_abs_rotation6": max_fk_rot,
        "command_vs_measured": {
            "position_mm": _phase_percentiles(pos_mm, rows["phase"], unit="mm"),
            "rotation_deg": _phase_percentiles(rot_deg, rows["phase"], unit="deg"),
        },
        "future_row_plus_5_count": int(np.count_nonzero(future >= 0)),
        "chunk_shape": list(chunks.shape), "cmd_mean": mean.tolist(), "cmd_std": std.tolist(),
        "seconds": time.perf_counter() - started,
    }
    V3_ROOT.mkdir(parents=True, exist_ok=True)
    _write_npz_once(CMD_FILE, y_cmd=y_cmd, chunks=chunks, future_indices=future)
    _write_npz_once(CMD_MEAN_STD, cmd_mean=mean, cmd_std=std)
    json_once(V3_ROOT / "cmd_targets_summary.json", summary)
    return finish_stage("cmd_targets", input_sha, config_sha,
                        [CMD_FILE, CMD_MEAN_STD, V3_ROOT / "cmd_targets_summary.json"], summary)


def _head_cache_rows(rows: dict, time_align: dict):
    row_frame_sequences = np.full(len(rows["row_ids"]), -1, dtype=np.int64)
    row_valid = np.zeros(len(rows["row_ids"]), dtype=bool)
    indices: dict[str, dict[int, dict]] = {}
    used: set[tuple[str, int]] = set()
    names = np.asarray(rows["trial_names"]).astype(str)
    for tid, trial in enumerate(names):
        global_rows = np.flatnonzero(rows["row_trial"] == tid)
        if not len(global_rows):
            continue
        source = DATA_ROOT / trial
        entries = _read_image_index(source / "images_index.csv")["head"]
        indices[trial] = {int(item["frame_sequence"]): item for item in entries}
        with np.load(EMB_ROOT / f"{trial}.npz", allow_pickle=False) as saved:
            sequences = saved["head_frame_sequence"].astype(np.int64, copy=False)
            pooled = saved["head_pooled"]
            linked, valid = _link_rows(
                source, rows["row_times_ns"][global_rows].astype(np.int64), "head",
                int(time_align[trial]["head"]["offset_ns"]),
                {"sequence": sequences, "features": pooled},
            )
        row_frame_sequences[global_rows] = linked
        row_valid[global_rows] = valid
        used.update((trial, int(sequence)) for sequence in linked[valid])
    if not np.all(row_valid):
        bad = int(np.flatnonzero(~row_valid)[0])
        raise PolicyLearningError(f"head training frame link is missing at global row {bad}")
    ordered = sorted(used)
    mapping = {key: idx for idx, key in enumerate(ordered)}
    row_frame = np.asarray([mapping[(str(names[int(rows["row_trial"][i])]), int(seq))]
                            for i, seq in enumerate(row_frame_sequences)], dtype=np.int64)
    image_paths = []
    for trial, sequence in ordered:
        try:
            image_paths.append(_safe_image_path(DATA_ROOT / trial, indices[trial][sequence]["image_file"]))
        except KeyError as exc:
            raise PolicyLearningError(f"head sequence absent from images_index.csv: {trial}/{sequence}") from exc
    return ordered, image_paths, row_frame


def run_head_cache() -> dict:
    _require_inputs = [ROWS, V2_ROOT / "state.done.json", TIME_ALIGN,
                       *(IMAGE_ROOT / "graph" / f"pca_{cam}.npz" for cam in ("head", "right_wrist")),
                       IMAGE_ROOT / "graph/nodes.npz"]
    with np.load(ROWS, allow_pickle=False) as saved:
        rows = {k: saved[k].copy() for k in ("row_trial", "row_ids", "row_times_ns", "trial_names", "states")}
    time_align_doc = read_json(TIME_ALIGN)
    time_align = time_align_doc["per_trial"]
    ordered, image_paths, row_frame = _head_cache_rows(rows, time_align)
    # Hash the exact source JPEGs before checking resume; changed source frames invalidate this cache.
    source_hashes = {str(path): sha256_file(path) for path in image_paths}
    input_paths = [*_require_inputs, *(EMB_ROOT / f"{trial}.npz" for trial in sorted(set(k[0] for k in ordered))),
                   *(DATA_ROOT / trial / "images_index.csv" for trial in sorted(set(k[0] for k in ordered)))]
    input_hashes, _ = stage_hash(input_paths)
    input_hashes.update(source_hashes)
    input_sha = sha256_json(input_hashes)
    config = {"view": "decode BGR 1280x480; crop right 640; resize 256x192 INTER_AREA; RGB uint8",
              "max_frame_age_ns": 100_000_000, "shared_head_view": "v3_head.head_view", "rows": len(row_frame)}
    config_sha = sha256_json(config)
    outputs = [HEAD_VIEWS, HEAD_FRAMES, HEAD_ROW_FRAME, HEAD_SUMMARY]
    done = validate_stage("head_cache", input_sha, config_sha, outputs)
    if done is not None:
        return {"stage": "head_cache", "skipped": True, **done["result"]}
    if any(path.exists() for path in outputs):
        raise PolicyLearningError("head_cache has partial outputs without a matching done marker; refusing overwrite")
    HEAD_DIR.mkdir(parents=True, exist_ok=False)
    views = np.lib.format.open_memmap(HEAD_VIEWS, mode="w+", dtype=np.uint8,
                                     shape=(len(ordered), 192, 256, 3))
    frame_trials = np.empty(len(ordered), dtype="<U64")
    frame_sequences = np.empty(len(ordered), dtype=np.int64)
    frame_sha = np.empty(len(ordered), dtype="<U64")
    for i, ((trial, sequence), path) in enumerate(zip(ordered, image_paths, strict=True)):
        payload = path.read_bytes()
        view = head_view(payload)
        views[i] = view
        frame_trials[i] = trial
        frame_sequences[i] = sequence
        frame_sha[i] = hashlib.sha256(payload).hexdigest()
        if i and i % 1000 == 0:
            print(f"head_cache {i}/{len(ordered)}", flush=True)
    views.flush()
    rng = np.random.default_rng(0)
    random_ids = np.sort(rng.choice(len(ordered), size=min(8, len(ordered)), replace=False))
    byte_differences = []
    for index in random_ids:
        recreated = head_view(image_paths[int(index)].read_bytes())
        byte_differences.append(int(np.max(np.abs(recreated.astype(np.int16) - views[int(index)].astype(np.int16)))))
    if max(byte_differences, default=0) != 0:
        raise PolicyLearningError(f"head_view jpeg re-decode differs from cache: {byte_differences}")
    # Reproduce the stored raw state head block from each linked Theia-tiny pooled row.
    from . import v2_runtime
    norm = _load_npz(NORM)
    computed = np.empty((len(row_frame), 64), dtype=np.float32)
    for tid, trial in enumerate(rows["trial_names"].astype(str)):
        global_rows = np.flatnonzero(rows["row_trial"] == tid)
        if not len(global_rows):
            continue
        with np.load(EMB_ROOT / f"{trial}.npz", allow_pickle=False) as saved:
            seq = saved["head_frame_sequence"].astype(np.int64, copy=False)
            lookup = {int(v): j for j, v in enumerate(seq)}
            positions = np.asarray([lookup[int(v)] for v in
                                    np.asarray([ordered[row_frame[i]][1] for i in global_rows], dtype=np.int64)], dtype=np.int64)
            pooled = np.asarray(saved["head_pooled"][positions], dtype=np.float32)
        projected = _project_pca(pooled, v2_runtime._pca_stats()["head"]) - v2_runtime._projection_centers()["head"]
        computed[global_rows] = (projected - norm["state_mean"][:64]) / norm["state_std"][:64]
    hard_diff = float(np.max(np.abs(computed - rows["states"][:, :64])))
    if hard_diff > 1e-5:
        raise PolicyLearningError(f"head state block differs from stored rows: {hard_diff} > 1e-5")
    _write_npz_once(HEAD_FRAMES, trial=frame_trials, sequence=frame_sequences, image_sha256=frame_sha)
    _write_npy_once(HEAD_ROW_FRAME, row_frame)
    del views
    summary = {"stage": "head_cache", "frame_count": len(ordered), "row_count": len(row_frame),
               "rows_linked": int(len(row_frame)), "source_jpeg_sha256_count": len(source_hashes),
               "jpeg_redecode_max_byte_diff": max(byte_differences, default=0),
               "state_head_max_abs_diff": hard_diff, "state_head_tolerance": 1e-5,
               "random_redecode_frame_ids": random_ids.astype(int).tolist()}
    json_once(HEAD_SUMMARY, summary)
    return finish_stage("head_cache", input_sha, config_sha, outputs, summary)


def run_theia_base() -> dict:
    output_files = [MODEL_ROOT / "config.json", MODEL_ROOT / "model.safetensors", MODEL_ROOT / "revision.json"]
    input_paths = [HEAD_SUMMARY]
    config = {"model_id": "theaiinstitute/theia-base-patch16-224-cdiv", "trust_remote_code": True,
              "feature_reduce_method": None, "save_pretrained": "safe_serialization", "output_tokens": [196, 768]}
    started = time.perf_counter()
    input_hashes, input_sha = stage_hash(input_paths)
    config_sha = sha256_json(config)
    marker = V3_ROOT / "theia_base.done.json"
    if marker.is_file():
        done = validate_stage("theia_base", input_sha, config_sha, output_files)
        if done is not None:
            return {"stage": "theia_base", "skipped": True, **done["result"]}
    elif MODEL_ROOT.exists() and not all(path.is_file() for path in output_files):
        raise PolicyLearningError(f"Theia-base model directory is incomplete; refusing to overwrite: {MODEL_ROOT}")
    recovering = MODEL_ROOT.exists()
    HF_HUB_CACHE.mkdir(parents=True, exist_ok=True)
    HF_MODULES_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = str(HF_HUB_CACHE)
    os.environ["HF_MODULES_CACHE"] = str(HF_MODULES_CACHE)
    from transformers import AutoModel

    model_id = config["model_id"]
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True, feature_reduce_method=None)
    revision = getattr(model.config, "_commit_hash", None)
    if not revision:
        raise PolicyLearningError("Theia-base Hugging Face config did not provide a pinned commit revision")
    if recovering:
        saved_revision = read_json(MODEL_ROOT / "revision.json")
        if saved_revision.get("model_id") != model_id or saved_revision.get("revision") != revision:
            raise PolicyLearningError("saved Theia-base files have a different model revision")
    else:
        MODEL_ROOT.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(MODEL_ROOT, safe_serialization=True)
        json_once(MODEL_ROOT / "revision.json", {"model_id": model_id, "revision": revision})
    model.eval()
    del model
    env = os.environ.copy()
    env.update({"HF_HUB_CACHE": str(HF_HUB_CACHE), "HF_MODULES_CACHE": str(HF_MODULES_CACHE), "HF_HUB_OFFLINE": "1"})
    check_script = (
        "import torch; from transformers import AutoModel; "
        f"m=AutoModel.from_pretrained({str(MODEL_ROOT)!r}, local_files_only=True, trust_remote_code=True, "
        "feature_reduce_method=None, use_safetensors=True).eval(); "
        "x=torch.zeros((2,224,224,3),dtype=torch.uint8); "
        "y=m.forward_feature(x); print(tuple(y.shape)); "
        "assert tuple(y.shape)==(2,196,768)"
    )
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run([sys.executable, "-c", check_script], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        # One online retry populates dynamic module/weight caches, then the offline proof is repeated.
        env.pop("HF_HUB_OFFLINE", None)
        retry = subprocess.run([sys.executable, "-c", check_script], env=env, capture_output=True, text=True)
        if retry.returncode != 0:
            raise PolicyLearningError(f"Theia-base offline load failed twice: {proc.stderr[-2000:]} {retry.stderr[-2000:]}")
        proc = subprocess.run([sys.executable, "-c", check_script], env={**env, "HF_HUB_OFFLINE": "1"},
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise PolicyLearningError(f"Theia-base offline retry failed: {proc.stderr[-2000:]}")
    result = {"stage": "theia_base", "model_id": model_id, "revision": revision,
              "offline_forward_shape": proc.stdout.strip().splitlines()[-1],
              "model_files": {str(p.relative_to(MODEL_ROOT)): sha256_file(p)
                              for p in sorted(MODEL_ROOT.rglob("*")) if p.is_file()},
              "seconds": time.perf_counter() - started}
    return finish_stage("theia_base", input_sha, config_sha, output_files, result)


def run_head_tokens() -> dict:
    marker = V3_ROOT / "head_tokens.done.json"
    views = np.load(HEAD_VIEWS, mmap_mode="r", allow_pickle=False)
    if views.ndim != 4 or tuple(views.shape[1:]) != (192, 256, 3) or views.dtype != np.uint8:
        raise PolicyLearningError(f"head view cache has invalid shape/dtype: {views.shape}/{views.dtype}")
    frame_count = int(len(views))
    if frame_count == 0:
        raise PolicyLearningError("head view cache contains no frames")
    shape = (frame_count, 196, 768)
    expected_bytes = int(np.prod(shape, dtype=np.int64) * np.dtype(np.float16).itemsize)
    internal_free = _disk_free_for(V3_ROOT.parent)
    minimum_free = int(math.ceil(expected_bytes * 1.2))
    if marker.is_file():
        saved_marker = read_json(marker)
        cache_path = Path(saved_marker["result"]["cache_path"])
    elif internal_free >= minimum_free:
        cache_path = HEAD_TOKENS_DIR / "tokens.npy"
    else:
        cache_path = HEAD_TOKENS_FALLBACK
        fallback_free = _disk_free_for(cache_path)
        if fallback_free < minimum_free:
            raise PolicyLearningError(
                f"head token cache needs {minimum_free} free bytes on the SSD fallback, "
                f"but {fallback_free} are available")
    summary_path = HEAD_TOKENS_SUMMARY
    outputs = [cache_path, summary_path]
    config = {"encoder": "theia-base-patch16-224-cdiv", "box": [0, 0, 256, 192],
              "batch": 256, "dtype": "float16", "shape": list(shape),
              "forward": "tokens_from_views; fp16 autocast; no_grad",
              "space_threshold": "expected cache bytes * 1.2"}
    inputs = [HEAD_VIEWS, HEAD_SUMMARY, V3_ROOT / "theia_base.done.json",
              MODEL_ROOT / "config.json", MODEL_ROOT / "model.safetensors", MODEL_ROOT / "revision.json"]
    started, input_sha, config_sha, done = stage_start("head_tokens", inputs, config, outputs)
    if done is not None:
        return {"stage": "head_tokens", "skipped": True, **done["result"]}
    if cache_path.exists() or summary_path.exists():
        raise PolicyLearningError(f"head token outputs exist without a valid done marker: {cache_path}")

    partial = cache_path.with_name(cache_path.name + ".partial")
    progress = cache_path.with_name(cache_path.name + ".progress.json")
    progress_base = {"input_sha256": input_sha, "config_sha256": config_sha,
                     "cache_path": str(cache_path), "shape": list(shape), "dtype": "float16"}
    if progress.exists():
        saved_progress = read_json(progress)
        if any(saved_progress.get(key) != value for key, value in progress_base.items()):
            raise PolicyLearningError(f"head token partial progress does not match inputs/config: {progress}")
        next_frame = int(saved_progress["next_frame"])
        if not 0 <= next_frame <= frame_count:
            raise PolicyLearningError(f"invalid head token partial frame offset {next_frame}")
        if not partial.exists() and next_frame != 0:
            raise PolicyLearningError(f"head token partial cache is missing at frame {next_frame}: {partial}")
        if partial.exists():
            cache = np.lib.format.open_memmap(partial, mode="r+", dtype=np.float16)
            if cache.shape != shape or cache.dtype != np.float16:
                raise PolicyLearningError(f"head token partial has invalid shape/dtype: {cache.shape}/{cache.dtype}")
        else:
            cache = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=shape)
    else:
        if partial.exists():
            raise PolicyLearningError(f"head token partial exists without progress metadata: {partial}")
        next_frame = 0
        _write_json_atomic(progress, {**progress_base, "next_frame": 0})
        cache = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=shape)

    if not torch.cuda.is_available():
        raise PolicyLearningError("head_tokens requires CUDA for Theia-base inference")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    model = _load_base_model(device=device)
    for start in range(next_frame, frame_count, 256):
        end = min(frame_count, start + 256)
        view_batch = np.array(views[start:end], copy=True)
        view_tensor = torch.from_numpy(view_batch).to(device=device, dtype=torch.uint8)
        tokens = tokens_from_views(model, view_tensor, (0, 0, 256, 192), device=device)
        cache[start:end] = tokens.cpu().numpy().astype(np.float16)
        cache.flush()
        _write_json_atomic(progress, {**progress_base, "next_frame": end})
    check_rng = np.random.default_rng(0)
    verify_ids = check_rng.choice(frame_count, size=min(8, frame_count), replace=False).astype(np.int64)
    verify_tokens = np.empty((len(verify_ids), 196, 768), dtype=np.float32)
    for batch_start in np.unique((verify_ids // 256) * 256):
        batch_end = min(frame_count, int(batch_start) + 256)
        batch_tensor = torch.from_numpy(np.array(views[int(batch_start):batch_end], copy=True)).to(
            device=device, dtype=torch.uint8)
        batch_tokens = tokens_from_views(model, batch_tensor, (0, 0, 256, 192), device=device).cpu().numpy()
        selected = np.flatnonzero((verify_ids >= batch_start) & (verify_ids < batch_end))
        verify_tokens[selected] = batch_tokens[verify_ids[selected] - batch_start]
    cached_tokens = np.asarray(cache[verify_ids], dtype=np.float16)
    verify_tokens_fp16 = verify_tokens.astype(np.float16)
    max_abs = (float(np.max(np.abs(verify_tokens_fp16.astype(np.float32) - cached_tokens.astype(np.float32))))
               if len(verify_ids) else 0.0)
    raw_fp32_to_fp16_max_abs = (float(np.max(np.abs(verify_tokens - cached_tokens.astype(np.float32))))
                                if len(verify_ids) else 0.0)
    if max_abs > 1e-2:
        raise PolicyLearningError(f"head token cache verification failed: max abs {max_abs} > 1e-2")
    del cache
    os.replace(partial, cache_path)
    progress.unlink(missing_ok=True)
    summary = {
        "stage": "head_tokens", "cache_path": str(cache_path), "shape": list(shape),
        "dtype": "float16", "cache_bytes": expected_bytes,
        "internal_free_bytes_before": internal_free, "space_threshold_bytes": minimum_free,
        "used_ssd_fallback": cache_path == HEAD_TOKENS_FALLBACK,
        "verification": {"frame_ids": verify_ids.tolist(), "max_abs_diff": max_abs,
                         "raw_fp32_to_cached_fp16_max_abs_diff": raw_fp32_to_fp16_max_abs,
                         "batch_size": 256, "limit": 1e-2, "passed": True},
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "seconds": time.perf_counter() - started,
    }
    del model, views
    torch.cuda.empty_cache()
    json_once(summary_path, summary)
    return finish_stage("head_tokens", input_sha, config_sha, outputs, summary)


def _sample_token_crop_params(rng: np.random.Generator, count: int) -> np.ndarray:
    scale = rng.uniform(0.85, 1.0, size=count).astype(np.float32)
    span = 1.0 - scale
    cx = rng.uniform(-span, span).astype(np.float32)
    cy = rng.uniform(-span, span).astype(np.float32)
    return np.column_stack((scale, cx, cy)).astype(np.float32)


def _token_params_to_boxes(params: np.ndarray) -> np.ndarray:
    values = np.asarray(params, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"crop params must have shape (N,3), got {values.shape}")
    scale, cx, cy = values.T
    width = np.rint(256.0 * scale).astype(np.int32)
    height = np.rint(192.0 * scale).astype(np.int32)
    x0 = np.rint((cx + 1.0 - scale) * 0.5 * 256.0).astype(np.int32)
    y0 = np.rint((cy + 1.0 - scale) * 0.5 * 192.0).astype(np.int32)
    return np.column_stack((x0, y0, width, height)).astype(np.int32)


def _read_cached_tokens_sorted(cache: np.ndarray, frame_indices: np.ndarray) -> np.ndarray:
    indices = np.asarray(frame_indices, dtype=np.int64)
    order = np.argsort(indices, kind="stable")
    sorted_values = np.asarray(cache[indices[order]], dtype=np.float32)
    values = np.empty_like(sorted_values)
    values[order] = sorted_values
    return values


def _mem_available_bytes() -> int:
    with Path("/proc/meminfo").open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise PolicyLearningError("MemAvailable is missing from /proc/meminfo")


def _cgroup_memory_stats() -> tuple[int | None, int | None]:
    """Return the current cgroup-v2 memory limit and usage, when available."""
    try:
        relative = next(
            line.split(":", 2)[2].strip()
            for line in Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
            if line.startswith("0::")
        )
        cgroup = Path("/sys/fs/cgroup") / relative.lstrip("/")
        limit_text = (cgroup / "memory.max").read_text(encoding="ascii").strip()
        current_text = (cgroup / "memory.current").read_text(encoding="ascii").strip()
        limit = None if limit_text == "max" else int(limit_text)
        current = int(current_text)
        return limit, current
    except (OSError, StopIteration, ValueError):
        return None, None


def _preload_head_tokens(path: Path, device: torch.device) -> tuple[torch.Tensor | np.ndarray, str, dict]:
    cache = np.load(path, mmap_mode="r", allow_pickle=False)
    if cache.ndim != 3 or tuple(cache.shape[1:]) != (196, 768) or cache.dtype != np.float16:
        raise PolicyLearningError(f"head token cache has invalid shape/dtype: {cache.shape}/{cache.dtype}")
    token_bytes = int(cache.nbytes)
    cuda_free, cuda_total = torch.cuda.mem_get_info(device)
    host_available = _mem_available_bytes()
    cgroup_limit, cgroup_current = _cgroup_memory_stats()
    cgroup_headroom = (None if cgroup_limit is None else max(0, cgroup_limit - int(cgroup_current or 0)))
    gpu_threshold = token_bytes + 3 * 1024**3
    host_threshold = token_bytes + 2 * 1024**3
    pinned_peak_threshold = 2 * token_bytes + 2 * 1024**3
    load_started = time.perf_counter()
    mode = "memmap_fp16"
    reason = None
    storage: torch.Tensor | np.ndarray = cache
    if cuda_free >= gpu_threshold:
        mode = "gpu_fp16"
        storage = torch.empty(cache.shape, dtype=torch.float16, device=device)
        for start in range(0, len(cache), 64):
            end = min(len(cache), start + 64)
            chunk = torch.from_numpy(np.array(cache[start:end], copy=True))
            storage[start:end].copy_(chunk.to(device=device, dtype=torch.float16))
        del cache
    elif (host_available >= host_threshold
          and (cgroup_headroom is None or cgroup_headroom >= pinned_peak_threshold)):
        try:
            storage = torch.empty(cache.shape, dtype=torch.float16, device="cpu", pin_memory=True)
        except RuntimeError as exc:
            reason = f"pinned allocation failed: {type(exc).__name__}: {exc}"
            storage = cache
            mode = "memmap_fp16"
        else:
            mode = "pinned_cpu_fp16"
            for start in range(0, len(cache), 64):
                end = min(len(cache), start + 64)
                chunk = torch.from_numpy(np.array(cache[start:end], copy=True))
                storage[start:end].copy_(chunk)
            del cache
    else:
        if host_available < host_threshold:
            reason = "MemAvailable below token bytes + 2 GiB"
        else:
            reason = "cgroup headroom below 2 * token bytes + 2 GiB"
    info = {
        "mode": mode, "token_bytes": token_bytes,
        "cuda_free_bytes_before": int(cuda_free), "cuda_total_bytes": int(cuda_total),
        "cuda_threshold_bytes": int(gpu_threshold),
        "mem_available_bytes_before": int(host_available),
        "mem_available_threshold_bytes": int(host_threshold),
        "pinned_peak_threshold_bytes": int(pinned_peak_threshold),
        "cgroup_memory_max_bytes": cgroup_limit,
        "cgroup_memory_current_bytes": cgroup_current,
        "cgroup_memory_headroom_bytes": cgroup_headroom,
        "load_seconds": time.perf_counter() - load_started,
    }
    if reason:
        info["fallback_reason"] = reason
    return storage, mode, info


def _load_cmd_and_labels_inputs():
    rows = _load_npz(ROWS)
    cmd = _load_npz(CMD_FILE)
    norm = _load_npz(NORM)
    cmd_norm = _load_npz(CMD_MEAN_STD)
    return rows, cmd, norm, cmd_norm


def run_labels_cmd() -> dict:
    input_paths = [ROWS, NORM, CMD_FILE, CMD_MEAN_STD, V3_ROOT / "cmd_targets.done.json",
                   NODES, ALIGN_FEATURES, ALIGN_NODE_FEATURES, ALIGN_INFO, NODE_COST,
                   KAPPA_Z_PATH, V1_ROOT / "split.json"]
    started, input_sha, config_sha, done = stage_start(
        "labels_cmd", input_paths,
        {"candidate_source": "v2_labels_abs_fullE._fullE_targets", "candidate_rule": "fullE unchanged",
         "node_target": "normalized command FK chunk Y(row_j), 5x10",
         "map_goal": "MAP lambda weighted average of node command chunks", "max_candidates": 64},
        [LABEL_DIR / name for name in ("row_index.npy", "zhat.npy", "mprev.npy", "goals.npy",
                                       "weights.npy", "energy.npy", "candidate_ids.npy", "map_weights.npy", "map_slot.npy", "summary.json")],
    )
    if done is not None:
        return {"stage": "labels_cmd", "skipped": True, **done["result"]}
    rows, cmd, norm, cmd_norm = _load_cmd_and_labels_inputs()
    with np.load(NODES, allow_pickle=False) as saved:
        nodes = {k: saved[k].copy() for k in saved.files}
    a_nodes = np.asarray(np.load(ALIGN_NODE_FEATURES, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    a_rows = np.load(ALIGN_FEATURES, mmap_mode="r", allow_pickle=False)
    node_cost = np.asarray(np.load(NODE_COST, allow_pickle=False), dtype=np.float64)
    align_info = read_json(ALIGN_INFO)["tau_kappa"]
    tau = float(align_info["tau_cross_trial_16th_neighbor_p90"])
    kappa = float(align_info["kappa_median_5_over_f_delta_5"])
    kappa_z = float(read_json(KAPPA_Z_PATH)["kappa_z"])
    train_rows = np.flatnonzero(rows["train_mask"])
    trial_names = rows["trial_names"].astype(str)
    row_names = trial_names[rows["row_trial"].astype(np.int64)]
    node_names = nodes["trial_names"].astype(str)[nodes["trial"].astype(np.int64)]
    train_local = {str(name): i for i, name in enumerate(nodes["trial_names"].astype(str))}
    query_trial = np.asarray([train_local[str(row_names[i])] for i in train_rows], dtype=np.int32)
    node_trial_data = np.asarray([train_local[str(name)] for name in node_names], dtype=np.int32)
    node_row_idx = np.asarray(nodes["row"], dtype=np.int64)
    lookup = _row_lookup(rows)
    node_global_rows = np.asarray([lookup.get((int(tid), int(row)), -1)
                                   for tid, row in zip(rows["node_trial"], rows["node_row"], strict=True)], dtype=np.int64)
    # Graph nodes are in graph trial order, so map by the node artifact's trial name/row.
    data_trial_lookup = {name: i for i, name in enumerate(trial_names)}
    node_global_rows = np.asarray([lookup[(data_trial_lookup[str(name)], int(row))]
                                   for name, row in zip(node_names, node_row_idx, strict=True)], dtype=np.int64)
    row_by_trial = {int(tid): ids for tid in np.unique(rows["row_trial"])
                    for ids in [np.flatnonzero(rows["row_trial"] == tid)]}
    node_chunks = cmd["chunks"][node_global_rows]
    node_chunks_norm = ((node_chunks.astype(np.float64) - cmd_norm["cmd_mean"][None, None, :]) /
                        cmd_norm["cmd_std"][None, None, :]).astype(np.float32)
    node_z = rows["node_z_raw"][nodes["source_global_node_id"].astype(np.int64)].astype(np.float32)
    node_z_valid = rows["node_z_valid"][nodes["source_global_node_id"].astype(np.int64)].astype(bool)
    query_zhat = rows["zhat_raw"][train_rows].astype(np.float32)
    query_mprev = rows["mprev"][train_rows].astype(np.uint8)
    # Existing fullE candidate/MAP implementation is dimension-10; pass waypoint 1 solely to obtain its IDs and lambdas.
    targets = _fullE_targets(
        np.asarray(a_rows[train_rows], dtype=np.float32), query_trial, rows["row_ids"][train_rows].astype(np.int64),
        rows["state_raw"][train_rows, 145].astype(np.float64), query_zhat, query_mprev,
        a_nodes, nodes, node_cost, node_z, node_z_valid, node_chunks_norm[:, 0],
        norm["z_mean"].astype(np.float64), norm["z_std"].astype(np.float64), tau, kappa, kappa_z, DEVICE,
    )
    candidate_ids = targets["candidate_ids"]
    candidate_mask = targets["candidate_mask"]
    candidate_goals = node_chunks_norm[candidate_ids].astype(np.float32)
    map_goals = np.einsum("bi,bik->bk", targets["map_weights"].astype(np.float64),
                           candidate_goals[:, :, :].reshape(len(train_rows), 64, 50), optimize=True).astype(np.float32)
    goals = np.zeros((len(train_rows), 65, 50), dtype=np.float32)
    goals[:, :64] = candidate_goals.reshape(len(train_rows), 64, 50)
    goals[targets["map_slot"], 64] = map_goals[targets["map_slot"]]
    if not np.all(np.isfinite(goals)) or not np.all(np.abs(targets["weights"].sum(axis=1) - 1) <= 1e-6):
        raise PolicyLearningError("command chunk fullE labels are non-finite or weights do not sum to one")
    # The label advance summary uses weighted waypoint-1 pose against current measured hand pose.
    physical_first = goals[:, :, :10].astype(np.float64) * cmd_norm["cmd_std"][None, None, :] + cmd_norm["cmd_mean"][None, None, :]
    expected = np.einsum("bs,bsd->bd", targets["weights"].astype(np.float64), physical_first)
    pos_err, rot_err = absolute_pose_errors(expected, rows["hand_p"][train_rows], rows["hand_r6"][train_rows])
    phases = rows["phase"][train_rows]
    summary = {
        "stage": "labels_cmd", "row_count": len(train_rows),
        "candidate_count_p50_p90_max": [float(v) for v in (*np.percentile(targets["candidate_count"], [50, 90]), np.max(targets["candidate_count"]))],
        "primary_candidate_count_p50_p90_max": [float(v) for v in (*np.percentile(targets["candidate_count_primary"], [50, 90]), np.max(targets["candidate_count_primary"]))],
        "fallback_grip_count": int(targets["fallback_grip_count"]),
        "fallback_nearest_count": int(targets["fallback_nearest_count"]),
        "candidate_other_trial_fraction": float(targets["other_candidate_fraction"]),
        "other_weight_mass_mean": float(targets["other_weight_mass_mean"]),
        "map_slot_fraction": float(targets["map_slot_fraction"]),
        "solver_fallback_count": int(targets["solver_fallback_count"]),
        "solver_not_converged_count": int(targets["solver_not_converged_count"]),
        "weighted_waypoint1_vs_measured": {
            "position_mm": _phase_percentiles(pos_err, phases, unit="mm"),
            "rotation_deg": _phase_percentiles(rot_err, phases, unit="deg"),
        },
        "candidate_rule": "fullE unchanged; target is command-FK chunk Y(node row)",
        "seconds": time.perf_counter() - started,
    }
    LABEL_DIR.mkdir(parents=True, exist_ok=False)
    values = {
        "row_index.npy": train_rows.astype(np.int64),
        "zhat.npy": np.where(query_mprev[:, None] > 0,
                              (query_zhat - norm["z_mean"]) / norm["z_std"], 0.0).astype(np.float32),
        "mprev.npy": query_mprev.astype(np.uint8), "goals.npy": goals,
        "weights.npy": targets["weights"].astype(np.float32), "energy.npy": targets["energy"].astype(np.float32),
        "candidate_ids.npy": candidate_ids.astype(np.int64), "map_weights.npy": targets["map_weights"].astype(np.float32),
        "map_slot.npy": targets["map_slot"].astype(bool),
    }
    for name, value in values.items():
        _write_npy_once(LABEL_DIR / name, value)
    json_once(LABEL_DIR / "summary.json", summary)
    return finish_stage("labels_cmd", input_sha, config_sha, [LABEL_DIR / name for name in values] + [LABEL_DIR / "summary.json"], summary)


def _load_base_model(*, device: torch.device = DEVICE):
    os.environ["HF_HUB_CACHE"] = str(HF_HUB_CACHE)
    os.environ["HF_MODULES_CACHE"] = str(HF_MODULES_CACHE)
    from transformers import AutoModel
    try:
        import transformers.dynamic_module_utils as dynamic_module_utils
        dynamic_module_utils.HF_MODULES_CACHE = str(HF_MODULES_CACHE)
    except Exception:
        pass

    model = AutoModel.from_pretrained(
        MODEL_ROOT, local_files_only=True, trust_remote_code=True,
        feature_reduce_method=None, use_safetensors=True,
    ).eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _save_checkpoint_at_step(stage: str, output_dir: Path, step: int,
                             checkpoint_state: dict[str, dict[str, torch.Tensor]]) -> str | None:
    if step not in FLOW_CHECKPOINTS:
        return None
    path = output_dir / f"ema_{step}.pt"
    digest = _write_checkpoint_once(path, checkpoint_state)
    print(f"{stage} checkpoint step={step} path={path} bytes={path.stat().st_size} "
          f"sha256={digest} readback=pass", flush=True)
    return digest


def _flow_loss(prediction: torch.Tensor, target: torch.Tensor, noise: torch.Tensor,
               weights: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    row = torch.mean((prediction - (target - noise)) ** 2, dim=1)
    return torch.mean(row if weights is None else weights * row), torch.mean(row)


def _v3_training_stage_metadata(
        policy: str, *, label_dir: Path, output_dir: Path, stage_name: str | None,
        marker_root: Path | None, token_path: Path,
        custom_stage: bool, row_weights_dir: Path | None = None
        ) -> tuple[str, list[Path], dict, list[Path]]:
    if row_weights_dir is not None and policy != "bc":
        raise PolicyLearningError("row_weights_dir is supported only for BC v3 training")
    stage = stage_name or f"{policy}_v3"
    label_files = [label_dir / name for name in
                   ("row_index.npy", "zhat.npy", "mprev.npy", "goals.npy", "weights.npy", "summary.json")]
    inputs = [ROWS, V2_NORM, CMD_FILE, CMD_MEAN_STD, HEAD_ROW_FRAME, HEAD_SUMMARY,
              token_path, HEAD_TOKENS_SUMMARY, V3_ROOT / "head_tokens.done.json",
              V3_ROOT / "head_cache.done.json", V3_ROOT / "cmd_targets.done.json", *label_files]
    if policy == "gc":
        inputs.append(V3_ROOT / "labels_cmd.done.json")
    config = {
        "policy": policy, "head_pool": "v3_head.HeadTokenPool",
        "flow_condition": 220 if policy == "bc" else 228,
        "action_dim": 50, "batch": 256, "steps": 100000, "seed": 0,
        "checkpoints": list(FLOW_CHECKPOINTS),
        "head_input": "cached Theia-base tokens (full view)",
        "augmentation": "token-grid affine crop s~U(0.85,1), uniform offset, bilinear, border",
        "flow": "same as v2; EMA applies to pool and flow",
    }
    if custom_stage:
        config["output_dir"] = str(output_dir)
        config["marker_root"] = str(marker_root)
    if row_weights_dir is not None:
        inputs.extend([
            row_weights_dir / "row_index.npy", row_weights_dir / "row_weights.npy",
            row_weights_dir / "summary.json", V3_ROOT / "labels_gsr.done.json",
        ])
        config.update({
            "row_weights": "GSR Algorithm 1 (labels_gsr)",
            "row_weights_dir": str(row_weights_dir),
            "loss": "mean_b(w_b * mean_d(err^2))",
        })
    outputs = [output_dir / f"ema_{step}.pt" for step in FLOW_CHECKPOINTS] + [output_dir / "summary.json"]
    return stage, inputs, config, outputs


def _train_v3(policy: str, *, label_dir: Path | None = None,
              output_dir: Path | None = None, stage_name: str | None = None,
              label_done_marker: Path | None = None,
              marker_root: Path | None = None,
              row_weights_dir: Path | None = None) -> dict:
    if policy not in ("bc", "gc"):
        raise PolicyLearningError(f"unknown v3 policy {policy}")
    if row_weights_dir is not None and policy != "bc":
        raise PolicyLearningError("row_weights_dir is supported only for BC v3 training")
    custom_stage = stage_name is not None or output_dir is not None or marker_root is not None
    label_dir = LABEL_DIR if label_dir is None else Path(label_dir)
    output_dir = V3_ROOT / policy if output_dir is None else Path(output_dir)
    row_weights_dir = None if row_weights_dir is None else Path(row_weights_dir)
    token_path = _head_tokens_path()
    stage, inputs, config, outputs = _v3_training_stage_metadata(
        policy, label_dir=label_dir, output_dir=output_dir, stage_name=stage_name,
        marker_root=marker_root, token_path=token_path, custom_stage=custom_stage,
        row_weights_dir=row_weights_dir)
    if policy == "gc" and label_done_marker is not None:
        inputs[-1] = Path(label_done_marker)
    started, input_sha, config_sha, done = stage_start(stage, inputs, config, outputs,
                                                       marker_root=marker_root)
    if done is not None:
        return {"stage": stage, "skipped": True, **done["result"]}
    checkpoint_preflight = _checkpoint_write_preflight(output_dir)
    print(f"{stage} checkpoint_write_test=pass path={output_dir / '.write_test.pt'} "
          f"bytes={checkpoint_preflight['bytes']} sha256={checkpoint_preflight['sha256']}", flush=True)
    if not torch.cuda.is_available():
        raise PolicyLearningError("v3 flow training requires CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    pool = HeadTokenPool().to(device)
    flow = ConditionalFlowVectorField(220 if policy == "bc" else 228, 50).to(device)
    params = list(pool.parameters()) + list(flow.parameters())
    optimizer = torch.optim.Adam(params, lr=0.0, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    ema_pool = {n: p.detach().clone() for n, p in pool.state_dict().items()}
    ema_flow = {n: p.detach().clone() for n, p in flow.state_dict().items()}
    beta_dist = torch.distributions.Beta(torch.tensor(1.5, device=device), torch.tensor(1.0, device=device))
    sample_generator = torch.Generator(device=device)
    sample_generator.manual_seed(0)
    rows = _load_npz(ROWS, ("states", "train_mask", "row_trial", "row_ids", "trial_names", "zhat_raw", "mprev"))
    cmd = _load_npz(CMD_FILE, ("chunks", "future_indices"))
    cmd_norm = _load_npz(CMD_MEAN_STD)
    row_frame = np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False)
    token_store, token_storage_mode, token_storage_info = _preload_head_tokens(token_path, device)
    print(f"{stage} token_storage={token_storage_mode} token_bytes={token_storage_info['token_bytes']} "
          f"mem_available_bytes={token_storage_info['mem_available_bytes_before']} "
          f"fallback_reason={token_storage_info.get('fallback_reason', 'none')} "
          f"load_seconds={token_storage_info['load_seconds']:.2f}", flush=True)
    if len(row_frame) != len(rows["states"]) or np.max(row_frame, initial=-1) >= token_store.shape[0]:
        raise PolicyLearningError("row_frame contains an invalid head token frame index")
    row_frame_gpu = torch.as_tensor(np.array(row_frame, copy=True), dtype=torch.long, device=device)
    rest_gpu = torch.as_tensor(rows["states"][:, 64:156].copy(), dtype=torch.float32, device=device)
    if policy == "bc":
        valid_rows = np.flatnonzero(rows["train_mask"] & (cmd["future_indices"] >= 0))
        targets = ((cmd["chunks"][cmd["future_indices"][valid_rows]].reshape(len(valid_rows), 50) -
                    np.tile(cmd_norm["cmd_mean"], 5)) / np.tile(cmd_norm["cmd_std"], 5)).astype(np.float32)
        valid_rows_gpu = torch.as_tensor(valid_rows, dtype=torch.long, device=device)
        targets_gpu = torch.as_tensor(targets, dtype=torch.float32, device=device)
        label_row_gpu = None
        goals_gpu = zhat_gpu = mprev_gpu = None
        weights_gpu = None
        row_weights_gpu = None
        if row_weights_dir is not None:
            weight_index = np.asarray(np.load(row_weights_dir / "row_index.npy", mmap_mode="r",
                                              allow_pickle=False), dtype=np.int64)
            row_weights = np.asarray(np.load(row_weights_dir / "row_weights.npy", mmap_mode="r",
                                              allow_pickle=False), dtype=np.float32)
            if not np.array_equal(weight_index, valid_rows):
                raise PolicyLearningError("GSR row_index must exactly match BC valid_rows")
            if (row_weights.shape != (len(valid_rows),) or not np.isfinite(row_weights).all()
                    or np.any(row_weights < 0)):
                raise PolicyLearningError("GSR row_weights must be finite, nonnegative, and match BC valid_rows")
            row_weights_gpu = torch.as_tensor(row_weights.copy(), dtype=torch.float32, device=device)
    else:
        label_index = np.asarray(np.load(label_dir / "row_index.npy", mmap_mode="r", allow_pickle=False), dtype=np.int64)
        goals = np.load(label_dir / "goals.npy", mmap_mode="r", allow_pickle=False)
        weights = np.load(label_dir / "weights.npy", mmap_mode="r", allow_pickle=False)
        zhat = np.load(label_dir / "zhat.npy", mmap_mode="r", allow_pickle=False)
        mprev = np.load(label_dir / "mprev.npy", mmap_mode="r", allow_pickle=False)
        if len(label_index) == 0 or np.any(label_index < 0) or np.any(label_index >= len(rows["states"])):
            raise PolicyLearningError("GC label row_index contains an invalid global data row")
        valid_rows_gpu = torch.arange(len(label_index), dtype=torch.long, device=device)
        label_row_gpu = torch.as_tensor(label_index, dtype=torch.long, device=device)
        goals_gpu = torch.as_tensor(np.array(goals, copy=True), dtype=torch.float32, device=device)
        weights_gpu = torch.as_tensor(np.array(weights, copy=True), dtype=torch.float32, device=device)
        zhat_gpu = torch.as_tensor(np.array(zhat, copy=True), dtype=torch.float32, device=device)
        mprev_gpu = torch.as_tensor(np.array(mprev, copy=True), dtype=torch.float32, device=device)
        targets_gpu = None
        row_weights_gpu = None
        del label_index, goals, weights, zhat, mprev
    count = len(valid_rows_gpu)
    if count == 0:
        raise PolicyLearningError(f"{policy} v3 training has no valid rows")
    loss_curve = []
    checkpoint_hashes = {}
    sampled_map = torch.zeros((), dtype=torch.long, device=device)
    sampled_rows = 0
    training_started = time.perf_counter()
    interval_started = time.perf_counter()
    last_log_step = 0
    pinned_batch = (torch.empty((FLOW_BATCH, 196, 768), dtype=torch.float16, device="cpu", pin_memory=True)
                    if token_storage_mode == "pinned_cpu_fp16" else None)
    token_copy_event = None
    for step in range(FLOW_STEPS):
        if token_copy_event is not None:
            token_copy_event.synchronize()
        chosen_local = torch.randint(count, (FLOW_BATCH,), generator=sample_generator, device=device)
        chosen_rows = (valid_rows_gpu[chosen_local] if policy == "bc" else label_row_gpu[chosen_local])
        frame_indices = row_frame_gpu[chosen_rows]
        if token_storage_mode == "gpu_fp16":
            token_half = token_store.index_select(0, frame_indices)
        elif token_storage_mode == "pinned_cpu_fp16":
            frame_indices_cpu = frame_indices.cpu()
            torch.index_select(token_store, 0, frame_indices_cpu, out=pinned_batch)
            token_half = pinned_batch.to(device=device, dtype=torch.float16, non_blocking=True)
            token_copy_event = torch.cuda.Event()
            token_copy_event.record(torch.cuda.current_stream(device))
        else:
            frame_indices_cpu = frame_indices.cpu().numpy()
            order = np.argsort(frame_indices_cpu, kind="stable")
            sorted_tokens = np.array(token_store[frame_indices_cpu[order]], dtype=np.float16, copy=True)
            sorted_gpu = torch.from_numpy(sorted_tokens).to(device=device, dtype=torch.float16)
            token_half = torch.empty_like(sorted_gpu)
            token_half.index_copy_(0, torch.as_tensor(order, dtype=torch.long, device=device), sorted_gpu)
        token_batch = token_half.to(dtype=torch.float32)
        scale = 0.85 + 0.15 * torch.rand(FLOW_BATCH, device=device, generator=sample_generator)
        span = 1.0 - scale
        cx = (2.0 * torch.rand(FLOW_BATCH, device=device, generator=sample_generator) - 1.0) * span
        cy = (2.0 * torch.rand(FLOW_BATCH, device=device, generator=sample_generator) - 1.0) * span
        crop_params = torch.stack((scale, cx, cy), dim=1)
        augmented_tokens = token_grid_affine_crop(token_batch, crop_params)
        h = pool(augmented_tokens)
        rest = rest_gpu[chosen_rows]
        if policy == "bc":
            condition = torch.cat((h, rest), dim=1)
            target = targets_gpu[chosen_local]
        else:
            probabilities = weights_gpu[chosen_local]
            cumulative = torch.cumsum(probabilities, dim=1)
            uniforms = torch.rand((FLOW_BATCH, 1), device=device, generator=sample_generator) * cumulative[:, -1:]
            slots = torch.sum(cumulative <= uniforms, dim=1)
            sampled_map.add_((slots == 64).sum())
            sampled_rows += FLOW_BATCH
            goal_batch = goals_gpu[chosen_local, slots]
            z_batch = zhat_gpu[chosen_local]
            m_batch = mprev_gpu[chosen_local, None]
            condition = torch.cat((h, rest, z_batch * m_batch, m_batch), dim=1)
            target = goal_batch
        noise = torch.randn(target.shape, dtype=torch.float32, device=device)
        beta = beta_dist.sample((FLOW_BATCH, 1))
        times = 0.999 * (1.0 - beta)
        mixed = (1.0 - times) * noise + times * target
        prediction = flow(condition, mixed, times)
        sample_weights = None if row_weights_gpu is None else row_weights_gpu[chosen_local]
        loss, mse = _flow_loss(prediction, target, noise, sample_weights)
        if not torch.isfinite(loss):
            raise PolicyLearningError(f"{policy} v3 loss became non-finite at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step)
        optimizer.step()
        decay = _ema_decay(step)
        with torch.no_grad():
            for name, value in pool.state_dict().items():
                ema_pool[name].mul_(decay).add_(value, alpha=1.0 - decay)
            for name, value in flow.state_dict().items():
                ema_flow[name].mul_(decay).add_(value, alpha=1.0 - decay)
        completed = step + 1
        if completed == 1000 or completed % 5000 == 0:
            loss_value = float(loss.detach().cpu())
            mse_value = float(mse.detach().cpu())
            interval_seconds = time.perf_counter() - interval_started
            interval_steps = completed - last_log_step
            average_step_seconds = interval_seconds / interval_steps
            training_elapsed = time.perf_counter() - training_started
            eta_seconds = training_elapsed / completed * (FLOW_STEPS - completed)
            loss_curve.append({"step": completed, "loss": loss_value, "mse": mse_value,
                               "step_seconds": average_step_seconds,
                               "eta_seconds": eta_seconds})
            print(f"{stage} step={completed}/{FLOW_STEPS} loss={loss_value:.8g} mse={mse_value:.8g} "
                  f"step_seconds={average_step_seconds:.6f} eta_seconds={eta_seconds:.1f}", flush=True)
            interval_started = time.perf_counter()
            last_log_step = completed
        if completed in FLOW_CHECKPOINTS:
            checkpoint_state = {
                "pool": {name: value.detach().cpu().clone() for name, value in ema_pool.items()},
                "flow": {name: value.detach().cpu().clone() for name, value in ema_flow.items()},
            }
            checkpoint_hashes[str(completed)] = _save_checkpoint_at_step(
                stage, output_dir, completed, checkpoint_state)
            del checkpoint_state
    summary = {
        "stage": stage, "policy": policy, "training_rows": int(count), "condition_dim": 220 if policy == "bc" else 228,
        "action_dim": 50, "steps": FLOW_STEPS, "loss_and_timing": loss_curve,
        "sampled_map_slot_fraction": float(sampled_map.item()) / max(1, sampled_rows),
        "checkpoint_sha256": checkpoint_hashes, "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(device), "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)), "seconds": time.perf_counter() - started,
        "token_storage": token_storage_info,
        "config": config,
    }
    summary["checkpoint_write_preflight"] = checkpoint_preflight
    json_once(output_dir / "summary.json", summary)
    if token_copy_event is not None:
        token_copy_event.synchronize()
    del token_store, pool, flow, rest_gpu, row_frame_gpu
    torch.cuda.empty_cache()
    return finish_stage(stage, input_sha, config_sha, outputs, summary,
                        marker_root=marker_root)


def run_bc_v3() -> dict:
    return _train_v3("bc")


def run_gc_v3() -> dict:
    return _train_v3("gc")


def _heldout_decisions(rows: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from .build_gray_real_bundle import equispaced_rows

    split = read_json(SPLIT)
    names = rows["trial_names"].astype(str)
    row_names = names[rows["row_trial"].astype(np.int64)]
    held_mask = np.isin(row_names, np.asarray(split["held_out_trials"]).astype(str))
    lookup = _row_lookup(rows)
    future = np.asarray([lookup.get((int(tid), int(row) + 5), -1)
                         for tid, row in zip(rows["row_trial"], rows["row_ids"], strict=True)], dtype=np.int64)
    selected = np.flatnonzero(held_mask & (future >= 0) & (rows["row_ids"] % 5 == 0))
    if not len(selected):
        raise PolicyLearningError("check_v3 has no held-out five-row decisions")
    identities = equispaced_rows(held_mask)
    return selected, future[selected], identities


def _predict_training_rows(policy: str, rows: dict, indices: np.ndarray, *, step: int = 100_000,
                           checkpoint_path: Path | None = None):
    device = torch.device("cuda")
    checkpoint = (Path(checkpoint_path).expanduser().resolve() if checkpoint_path is not None
                  else V3_ROOT / policy / f"ema_{step}.pt")
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    pool = HeadTokenPool().to(device).eval()
    flow = ConditionalFlowVectorField(220 if policy == "bc" else 228, 50).to(device).eval()
    pool.load_state_dict(state["pool"], strict=True)
    flow.load_state_dict(state["flow"], strict=True)
    norm = _load_npz(NORM)
    cmd_norm = _load_npz(CMD_MEAN_STD)
    row_frame = np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False)
    cached_tokens = np.load(_head_tokens_path(), mmap_mode="r", allow_pickle=False)
    results = np.empty((len(indices), 5, 10), dtype=np.float32)
    for lo in range(0, len(indices), 64):
        hi = min(len(indices), lo + 64)
        selected = indices[lo:hi]
        frame_indices = np.asarray(row_frame[selected], dtype=np.int64)
        token_batch = torch.from_numpy(_read_cached_tokens_sorted(cached_tokens, frame_indices)).to(
            device=device, dtype=torch.float32)
        with torch.no_grad():
            h = pool(token_batch)
            rest = torch.as_tensor(rows["states"][selected, 64:156], dtype=torch.float32, device=device)
            condition = torch.cat((h, rest), dim=1)
            if policy == "gc":
                z = rows["zhat_raw"][selected]
                valid = rows["mprev"][selected].astype(np.float32)
                zbar = np.where(valid[:, None] > 0,
                                (z - norm["z_mean"]) / norm["z_std"], 0.0).astype(np.float32)
                ztensor = torch.as_tensor(zbar, dtype=torch.float32, device=device)
                m = torch.as_tensor(valid[:, None], dtype=torch.float32, device=device)
                condition = torch.cat((condition, ztensor * m, m), dim=1)
            normalized = flow_sample(flow, condition, steps=10).cpu().numpy()
        decoded = (normalized * np.tile(cmd_norm["cmd_std"], 5) +
                   np.tile(cmd_norm["cmd_mean"], 5)).reshape(-1, 5, 10)
        results[lo:hi] = decoded
    del cached_tokens, pool, flow
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def _decision_metrics(rows: dict, decision: np.ndarray, future: np.ndarray,
                      pred: np.ndarray, theta: float, kin: G1Dex1Model) -> dict:
    actual = np.load(CMD_FILE, allow_pickle=False)["y_cmd"][future]
    first = pred[:, 0]
    position, rotation = absolute_pose_errors(first, actual[:, :3], actual[:, 3:9])
    grip_error = first[:, 9] - actual[:, 9]
    target_transforms = transform_from_absolute(first)
    failed = np.zeros(len(decision), dtype=bool)
    for i, index in enumerate(decision):
        solution = kin.ik_right_arm(rows["q29"][index].astype(np.float64), target_transforms[i])
        failed[i] = bool(solution.failed)
    phases = rows["phase"][decision]
    result = {"count": int(len(decision)), "by_phase": {}}
    for phase in (0, 1, 2):
        keep = phases == phase
        result["by_phase"][str(phase)] = {
            "count": int(keep.sum()),
            "waypoint1_position_error_mm": percentile_summary(position[keep]),
            "waypoint1_rotation_error_deg": percentile_summary(rotation[keep]),
            "grip_rmse_rad": float(np.sqrt(np.mean(np.square(grip_error[keep])))) if np.any(keep) else None,
            "ik_failure_rate": float(np.mean(failed[keep])) if np.any(keep) else None,
            "grip_close_ratio": float(np.mean(first[keep, 9] < theta)) if np.any(keep) else None,
            "data_grip_close_ratio": float(np.mean(actual[keep, 9] < theta)) if np.any(keep) else None,
        }
    result["ik_failure_count"] = int(failed.sum())
    result["ik_failure_rate"] = float(np.mean(failed))
    return result


def _token_interpolation_approximation(rows: dict, row_frame: np.ndarray,
                                       cached_tokens: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    frame_count = int(cached_tokens.shape[0])
    frame_ids = rng.choice(frame_count, size=min(32, frame_count), replace=False).astype(np.int64)
    rows_by_frame = np.full(frame_count, -1, dtype=np.int64)
    for row, frame_id in enumerate(np.asarray(row_frame, dtype=np.int64)):
        if rows_by_frame[frame_id] < 0:
            rows_by_frame[frame_id] = row
    if np.any(rows_by_frame[frame_ids] < 0):
        raise PolicyLearningError("sampled head token frame has no linked data row")
    views = np.load(HEAD_VIEWS, mmap_mode="r", allow_pickle=False)
    device = torch.device("cuda")
    model = _load_base_model(device=device)
    models = {}
    norm = _load_npz(NORM)
    cmd_norm = _load_npz(CMD_MEAN_STD)
    for policy in ("bc", "gc"):
        state = torch.load(V3_ROOT / policy / "ema_100000.pt", map_location=device, weights_only=True)
        pool = HeadTokenPool().to(device).eval()
        flow = ConditionalFlowVectorField(220 if policy == "bc" else 228, 50).to(device).eval()
        pool.load_state_dict(state["pool"], strict=True)
        flow.load_state_dict(state["flow"], strict=True)
        models[policy] = (pool, flow)
        del state

    cosine_crop_grid = []
    cosine_full_crop = []
    position_crop_grid = {"bc_v3": [], "gc_v3": []}
    position_full_crop = {"bc_v3": [], "gc_v3": []}
    for frame_id in frame_ids:
        params = _sample_token_crop_params(rng, 4)
        boxes = _token_params_to_boxes(params)
        image_batch = np.repeat(np.asarray(views[int(frame_id)])[None, ...], 4, axis=0)
        image_tensor = torch.from_numpy(image_batch).to(device=device, dtype=torch.uint8)
        image_tokens = tokens_from_views(model, image_tensor, boxes, device=device)
        full_tokens = torch.from_numpy(np.asarray(cached_tokens[int(frame_id)], dtype=np.float32))
        full_tokens = full_tokens[None].expand(4, -1, -1).to(device=device)
        crop_params = torch.as_tensor(params, dtype=torch.float32, device=device)
        interpolated_tokens = token_grid_affine_crop(full_tokens, crop_params)
        cosine_crop_grid.extend(F.cosine_similarity(image_tokens, interpolated_tokens, dim=-1)
                                .mean(dim=-1).cpu().tolist())
        cosine_full_crop.extend(F.cosine_similarity(full_tokens, image_tokens, dim=-1)
                                .mean(dim=-1).cpu().tolist())

        row = int(rows_by_frame[int(frame_id)])
        rest = torch.as_tensor(rows["states"][row:row + 1, 64:156], dtype=torch.float32, device=device)
        row_previous = np.asarray(rows["zhat_raw"][row], dtype=np.float32)
        valid = float(rows["mprev"][row])
        for policy, (pool, flow) in models.items():
            token_variants = torch.cat((full_tokens, image_tokens, interpolated_tokens), dim=0)
            with torch.no_grad():
                head = pool(token_variants)
                condition = torch.cat((head, rest.expand(12, -1)), dim=1)
                if policy == "gc":
                    z = ((row_previous - norm["z_mean"]) / norm["z_std"] if valid else
                         np.zeros(7, dtype=np.float32)).astype(np.float32)
                    z_tensor = torch.as_tensor(z[None].repeat(12, axis=0), dtype=torch.float32, device=device)
                    m_tensor = torch.full((12, 1), valid, dtype=torch.float32, device=device)
                    condition = torch.cat((condition, z_tensor * m_tensor, m_tensor), dim=1)
                normalized = flow_sample(flow, condition, steps=10).cpu().numpy()
            decoded = (normalized * np.tile(cmd_norm["cmd_std"], 5) +
                       np.tile(cmd_norm["cmd_mean"], 5)).reshape(12, 5, 10)
            full_position = decoded[:4, 0, :3]
            image_position = decoded[4:8, 0, :3]
            interpolated_position = decoded[8:, 0, :3]
            key = f"{policy}_v3"
            position_crop_grid[key].extend(
                (np.linalg.norm(image_position - interpolated_position, axis=1) * 1000.0).tolist())
            position_full_crop[key].extend(
                (np.linalg.norm(full_position - image_position, axis=1) * 1000.0).tolist())

    def distribution(values: list[float]) -> dict:
        array = np.asarray(values, dtype=np.float64)
        return {"count": int(len(array)), "p50": float(np.percentile(array, 50)),
                "p90": float(np.percentile(array, 90)), "max": float(np.max(array))}

    result = {
        "seed": 0, "frame_count": int(len(frame_ids)), "crops_per_frame": 4,
        "sample_count": int(len(frame_ids) * 4),
        "token_mean_cosine": {
            "image_crop_vs_token_grid": {"mean": float(np.mean(cosine_crop_grid)),
                                         "p50": float(np.percentile(cosine_crop_grid, 50)),
                                         "p90": float(np.percentile(cosine_crop_grid, 90))},
            "full_view_vs_image_crop": {"mean": float(np.mean(cosine_full_crop)),
                                        "p50": float(np.percentile(cosine_full_crop, 50)),
                                        "p90": float(np.percentile(cosine_full_crop, 90))},
        },
        "waypoint1_position_diff_mm": {
            "image_crop_vs_token_grid": {key: distribution(value)
                                          for key, value in position_crop_grid.items()},
            "full_view_vs_image_crop": {key: distribution(value)
                                        for key, value in position_full_crop.items()},
        },
    }
    del models, model, views
    torch.cuda.empty_cache()
    return result


def _identity_row(index: int, rows: dict, row_frame: np.ndarray, frames: dict,
                  align: dict, baseline: dict[str, np.ndarray], *,
                  policies: tuple[str, ...] = ("bc_v3", "gc_v3")) -> dict:
    trial = str(rows["trial_names"][int(rows["row_trial"][index])])
    trial_dir = DATA_ROOT / trial
    image_entries = _read_image_index(trial_dir / "images_index.csv")
    head_frame_idx = int(row_frame[index])
    head_sequence = int(frames["sequence"][head_frame_idx])
    wrist_sequences = None
    with np.load(EMB_ROOT / f"{trial}.npz", allow_pickle=False) as saved:
        wrist_sequences = saved["right_wrist_frame_sequence"].astype(np.int64, copy=False)
        wrist_linked, valid = _link_rows(
            trial_dir, np.asarray([rows["row_times_ns"][index]], dtype=np.int64), "right_wrist",
            int(align[trial]["right_wrist"]["offset_ns"]),
            {"sequence": wrist_sequences, "features": saved["right_wrist_pooled"]},
        )
    if not bool(valid[0]):
        raise PolicyLearningError(f"identity wrist frame link missing at row {index}")
    wrist_sequence = int(wrist_linked[0])
    source_hashes = {}
    for camera, sequence in (("head", head_sequence), ("right_wrist", wrist_sequence)):
        entry = next(item for item in image_entries[camera] if int(item["frame_sequence"]) == sequence)
        source_hashes[camera] = sha256_file(_safe_image_path(trial_dir, entry["image_file"]))
    return {
        "trial": trial, "global_row": int(index), "source_row": int(rows["row_ids"][index]),
        "exact_training_sequences": {"head": head_sequence, "right_wrist": wrist_sequence},
        "training_image_sha256": source_hashes,
        "reference": {"proprio": rows["state_raw"][index, 128:].astype(float).tolist(),
                      "previous": rows["zhat_raw"][index].astype(float).tolist(),
                      "valid": bool(rows["mprev"][index])},
        "baseline_output": {name: baseline[name].tolist() for name in policies},
    }


def _runtime_equivalence(identity_rows: list[dict], rows: dict, *,
                         policies: tuple[str, ...] = ("bc_v3", "gc_v3"),
                         checkpoint_paths: dict[str, Path] | None = None) -> dict:
    from boost.perception.image_graph_theia_t.embedding import _prepare_image
    from .gc_v2_inference import PolicyInference

    results = {policy: [] for policy in policies}
    checkpoint_paths = {} if checkpoint_paths is None else checkpoint_paths
    for policy in policies:
        checkpoint = checkpoint_paths.get(policy, "100000")
        inference = PolicyInference(V3_ROOT, None, checkpoint, policy,
                                    device=DEVICE, head_encoder_dir=MODEL_ROOT)
        for item in identity_rows:
            trial_dir = DATA_ROOT / item["trial"]
            entries = _read_image_index(trial_dir / "images_index.csv")
            images = {}
            for camera in ("head", "right_wrist"):
                sequence = item["exact_training_sequences"][camera]
                entry = next(row for row in entries[camera] if int(row["frame_sequence"]) == sequence)
                payload = _safe_image_path(trial_dir, entry["image_file"]).read_bytes()
                decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                if decoded is None:
                    raise PolicyLearningError(f"cannot decode {item['trial']}/{camera}/{sequence}")
                images[camera] = head_view_bgr(decoded) if camera == "head" else _prepare_image(decoded, "right_wrist")
            if images["right_wrist"] is None:
                raise PolicyLearningError("real inference identity wrist dimensions differ")
            features = inference.encode_v3(images["head"], images["right_wrist"])
            global_row = item["global_row"]
            condition = inference.state(features, rows["state_raw"][global_row, 128:])
            predicted = inference.predict(condition, rows["zhat_raw"][global_row], rows["mprev"][global_row])
            reference = np.asarray(item["baseline_output"][policy], dtype=np.float32)
            position, rotation = absolute_pose_errors(predicted[0], reference[0, :3], reference[0, 3:9])
            result = {"trial": item["trial"], "global_row": global_row,
                      "waypoint1_position_mm": float(position), "waypoint1_rotation_deg": float(rotation),
                      "waypoint1_grip_abs_error_rad": float(abs(predicted[0, 9] - reference[0, 9]))}
            results[policy].append(result)
        del inference
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    passed = all(record["waypoint1_position_mm"] <= 1.0 and
                 record["waypoint1_rotation_deg"] <= 0.5 and
                 record["waypoint1_grip_abs_error_rad"] <= 0.01
                 for records in results.values() for record in records)
    return {"passed": bool(passed), "limits": {"position_mm": 1.0, "rotation_deg": 0.5, "grip_rad": 0.01},
            "by_policy": results}


def run_check_v3() -> dict:
    token_path = _head_tokens_path()
    inputs = [ROWS, NORM, CMD_FILE, CMD_MEAN_STD, HEAD_VIEWS, HEAD_FRAMES, HEAD_ROW_FRAME,
              token_path, HEAD_TOKENS_SUMMARY, V3_ROOT / "head_tokens.done.json",
              V3_ROOT / "bc/summary.json", V3_ROOT / "gc/summary.json",
              *(V3_ROOT / policy / f"ema_{step}.pt" for policy in ("bc", "gc") for step in FLOW_CHECKPOINTS),
              MODEL_ROOT / "config.json", MODEL_ROOT / "model.safetensors", SPLIT, TIME_ALIGN]
    outputs = [V3_ROOT / "check_v3" / name for name in ("bc.json", "gc.json", "summary.json", "identity.json")]
    started, input_sha, config_sha, done = stage_start(
        "check_v3", inputs,
        {"heldout": "10 held-out trials; decisions row_id%5==0 with exact +5 row",
         "checkpoint": 100_000, "flow_steps": 10, "box": [0, 0, 256, 192],
         "path_hard_rows": 4, "hard_limits": {"position_mm": 1, "rotation_deg": 0.5, "grip_rad": 0.01}}, outputs,
    )
    if done is not None:
        return {"stage": "check_v3", "skipped": True, **done["result"]}
    if not torch.cuda.is_available():
        raise PolicyLearningError("check_v3 requires CUDA for Theia-base inference")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = _load_npz(ROWS)
    selected, future, identity_indices = _heldout_decisions(rows)
    theta_summary = read_json(THETA_SUMMARY)
    thresholds = [float(item["arms"]["right"]["theta"]) for item in theta_summary["per_trial"].values()
                  if item["arms"]["right"]["theta"] is not None]
    theta = float(np.median(thresholds))
    kin = G1Dex1Model()
    detail = {}
    prediction_by_policy = {}
    all_eval_rows = np.unique(np.concatenate((selected, identity_indices))).astype(np.int64)
    eval_lookup = {int(row): i for i, row in enumerate(all_eval_rows)}
    decision_positions = np.asarray([eval_lookup[int(row)] for row in selected], dtype=np.int64)
    for policy in ("bc", "gc"):
        prediction = _predict_training_rows(policy, rows, all_eval_rows)
        prediction_by_policy[policy] = prediction
        detail[f"{policy}_v3"] = _decision_metrics(rows, selected, future,
                                                   prediction[decision_positions], theta, kin)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cached_tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
    approximation = _token_interpolation_approximation(
        rows, np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False), cached_tokens)
    del cached_tokens
    row_frame = np.load(HEAD_ROW_FRAME, mmap_mode="r", allow_pickle=False)
    with np.load(HEAD_FRAMES, allow_pickle=False) as saved:
        frames = {key: saved[key].copy() for key in saved.files}
    align = read_json(TIME_ALIGN)["per_trial"]
    identities = []
    for index in identity_indices:
        pred_local = eval_lookup[int(index)]
        identity = _identity_row(int(index), rows, row_frame, frames, align, {
            "bc_v3": prediction_by_policy["bc"][pred_local],
            "gc_v3": prediction_by_policy["gc"][pred_local],
        })
        identities.append(identity)
    equivalence = _runtime_equivalence(identities, rows)
    if not equivalence["passed"]:
        raise PolicyLearningError(f"real inference path hard check failed: {equivalence}")
    identity_path = V3_ROOT / "check_v3/identity.json"
    for policy in ("bc", "gc"):
        json_once(V3_ROOT / "check_v3" / f"{policy}.json", detail[f"{policy}_v3"])
    json_once(identity_path, {"rows": identities})
    result = {
        "stage": "check_v3", "checkpoint": 100_000, "theta_rad": theta,
        "heldout_decision_count": int(len(selected)), "identity_row_count": len(identities),
        "by_policy": detail, "token_interpolation_approximation": approximation,
        "real_path_equivalence": equivalence,
        "seconds": time.perf_counter() - started,
    }
    json_once(V3_ROOT / "check_v3/summary.json", result)
    if not equivalence["passed"]:
        raise PolicyLearningError("real path equivalence hard check failed")
    return finish_stage("check_v3", input_sha, config_sha, outputs, result)


def _all_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*") if path.is_file())


def _write_gray_v3_report(summaries: dict, bundle_hash: str) -> str:
    cmd = summaries["cmd_targets"]
    labels = summaries["labels_cmd"]
    check = summaries["check_v3"]
    token_cache = summaries["head_tokens"]
    approximation = check["token_interpolation_approximation"]
    lines = [
        "# BOOST gray v3 — 명령 기준 action chunk + Theia-base head patch token",
        "",
        "## 명령 vs 측정 pose 차이",
        "",
        "| Phase | 위치 p50 (mm) | p90 | max | 회전 p50 (°) | p90 | max |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pos = cmd["command_vs_measured"]["position_mm"]["by_phase"]
    rot = cmd["command_vs_measured"]["rotation_deg"]["by_phase"]
    for phase in ("0", "1", "2"):
        p, r = pos[phase], rot[phase]
        lines.append(f"| {phase} | {p['p50']:.4f} | {p['p90']:.4f} | {p['max']:.4f} | {r['p50']:.4f} | {r['p90']:.4f} | {r['max']:.4f} |")
    lines.extend(("", f"측정 FK hard max abs: 위치 {cmd['fk_measured_max_abs_position_m']:.9g} m, R6 {cmd['fk_measured_max_abs_rotation6']:.9g}; rows {cmd['rows']}.",
                  "", "## GC 라벨 요약", "",
                  "| Rows | 후보 수 p50/p90/max | fallback grip | fallback nearest | other trial 비율 | MAP 슬롯 비율 | solver fallback |",
                  "|---:|---:|---:|---:|---:|---:|---:|"))
    counts = labels["candidate_count_p50_p90_max"]
    lines.append(f"| {labels['row_count']} | {counts[0]:.1f}/{counts[1]:.1f}/{counts[2]:.0f} | {labels['fallback_grip_count']} | {labels['fallback_nearest_count']} | {labels['candidate_other_trial_fraction']:.6f} | {labels['map_slot_fraction']:.6f} | {labels['solver_fallback_count']} |")
    lines.extend(("", "가중 waypoint-1 목표와 측정 손 pose 차이 (mm/°):", "", "| Phase | 위치 p50/p90 | 회전 p50/p90 |", "|---:|---:|---:|"))
    adv = labels["weighted_waypoint1_vs_measured"]
    for phase in ("0", "1", "2"):
        p = adv["position_mm"]["by_phase"][phase]
        r = adv["rotation_deg"]["by_phase"][phase]
        lines.append(f"| {phase} | {p['p50']:.3f}/{p['p90']:.3f} | {r['p50']:.3f}/{r['p90']:.3f} |")
    lines.extend(("", "## 학습 loss 요약", "", "| Step | BC MSE | GC MSE |", "|---:|---:|---:|"))
    bc_loss = {item["step"]: item["mse"] for item in summaries["bc_v3"]["loss_and_timing"]}
    gc_loss = {item["step"]: item["mse"] for item in summaries["gc_v3"]["loss_and_timing"]}
    for step in sorted(bc_loss.keys() | gc_loss.keys()):
        lines.append(f"| {step} | {bc_loss.get(step, float('nan')):.8g} | {gc_loss.get(step, float('nan')):.8g} |")
    lines.extend(("", "## head token cache 및 학습 시간", "",
                  f"캐시: `{token_cache['cache_path']}`; shape {token_cache['shape']}; "
                  f"dtype {token_cache['dtype']}; 크기 {token_cache['cache_bytes']} bytes; "
                  f"SSD fallback 사용: {token_cache['used_ssd_fallback']}; "
                  f"8-frame 재계산 max abs {token_cache['verification']['max_abs_diff']:.8g} "
                  f"(한계 {token_cache['verification']['limit']}).",
                  "", "| Policy | Step | MSE | 평균 step 시간 (s) | 해당 시점 예상 잔여 (s) |",
                  "|---|---:|---:|---:|---:|"))
    for policy, key in (("BC", "bc_v3"), ("GC", "gc_v3")):
        for item in summaries[key]["loss_and_timing"]:
            lines.append(f"| {policy} | {item['step']} | {item['mse']:.8g} | "
                         f"{item['step_seconds']:.6f} | {item['eta_seconds']:.1f} |")
    lines.extend(("", "학습 토큰 데이터 경로:", "", "| Policy | 저장 방식 | 토큰 bytes | GPU free (시작) | MemAvailable (시작) | preload (s) |",
                  "|---|---|---:|---:|---:|---:|"))
    for policy, key in (("BC", "bc_v3"), ("GC", "gc_v3")):
        storage = summaries[key]["token_storage"]
        lines.append(f"| {policy} | {storage['mode']} | {storage['token_bytes']} | "
                     f"{storage['cuda_free_bytes_before']} | {storage['mem_available_bytes_before']} | "
                     f"{storage['load_seconds']:.2f} |")
    lines.extend(("", "## 토큰 보간 근사 확인", "",
                  f"seed {approximation['seed']}; frames {approximation['frame_count']}; "
                  f"crops/frame {approximation['crops_per_frame']}; samples {approximation['sample_count']}.",
                  "", "| 비교 | 토큰 평균 cosine mean/p50/p90 | BC 위치 차 p50/p90 (mm) | GC 위치 차 p50/p90 (mm) |",
                  "|---|---:|---:|---:|"))
    for comparison, token_key, diff_key in (
        ("image crop vs token grid (a·b)", "image_crop_vs_token_grid", "image_crop_vs_token_grid"),
        ("full view vs image crop (full·a)", "full_view_vs_image_crop", "full_view_vs_image_crop"),
    ):
        cosine = approximation["token_mean_cosine"][token_key]
        bc_pos = approximation["waypoint1_position_diff_mm"][diff_key]["bc_v3"]
        gc_pos = approximation["waypoint1_position_diff_mm"][diff_key]["gc_v3"]
        lines.append(f"| {comparison} | {cosine['mean']:.6f}/{cosine['p50']:.6f}/{cosine['p90']:.6f} | "
                     f"{bc_pos['p50']:.4f}/{bc_pos['p90']:.4f} | {gc_pos['p50']:.4f}/{gc_pos['p90']:.4f} |")
    lines.extend(("", "## check_v3 — held-out 결정 row", "", "| Policy | Phase | N | 위치 p50/p90 (mm) | 회전 p50/p90 (°) | Grip RMSE (rad) | IK 실패율 | 닫힘 예측 | 닫힘 데이터 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"))
    for policy in ("bc_v3", "gc_v3"):
        for phase in ("0", "1", "2"):
            item = check["by_policy"][policy]["by_phase"][phase]
            p, r = item["waypoint1_position_error_mm"], item["waypoint1_rotation_error_deg"]
            lines.append(f"| {policy} | {phase} | {item['count']} | {p['p50']:.3f}/{p['p90']:.3f} | {r['p50']:.3f}/{r['p90']:.3f} | {item['grip_rmse_rad']:.5f} | {item['ik_failure_rate']:.6f} | {item['grip_close_ratio']:.6f} | {item['data_grip_close_ratio']:.6f} |")
    lines.extend(("", "## 실기 경로 일치 hard check", "", f"통과: {check['real_path_equivalence']['passed']} (위치 ≤1 mm, 회전 ≤0.5°, grip ≤0.01 rad)",
                  "", "| Policy | Trial | Row | 위치 차 (mm) | 회전 차 (°) | Grip 차 (rad) |",
                  "|---|---|---:|---:|---:|---:|"))
    for policy, records in check["real_path_equivalence"]["by_policy"].items():
        for item in records:
            lines.append(f"| {policy} | {item['trial']} | {item['global_row']} | {item['waypoint1_position_mm']:.6f} | {item['waypoint1_rotation_deg']:.6f} | {item['waypoint1_grip_abs_error_rad']:.7f} |")
    lines.extend(("", "## 자원·번들", "", "| Stage | Wall time (s) | GPU peak allocated (bytes) | GPU peak reserved (bytes) |",
                  "|---|---:|---:|---:|"))
    for stage in ("cmd_targets", "head_cache", "theia_base", "labels_cmd", "head_tokens",
                  "bc_v3", "gc_v3", "check_v3", "bundle_v3"):
        summary = summaries.get(stage, {})
        lines.append(f"| {stage} | {summary.get('seconds', 0):.2f} | {summary.get('gpu_peak_allocated_bytes', 0)} | {summary.get('gpu_peak_reserved_bytes', 0)} |")
    lines.extend(("", "Bundle manifest verification: passed.", "", "## 부록 — 변경 및 고친 오류", "",
                  "- 개정 1: 학습 이미지 crop 대신 캐시된 Theia-base 토큰의 14×14 affine grid 보간을 적용.",
                  "- 개정 데이터 경로: 토큰을 시작 때 순차 preload; row/state/label 배열과 sampling·affine crop을 GPU에 배치; 변경 전 측정 0.185070 s/step.",
                  "- 기존 이미지 augmentation bc_v3 시도는 19분 10초 후 개정 지시에 따라 중지; checkpoint와 bc 산출물 없음; 최대 PSS 5,314,660,352 bytes.",
                  "- 토큰 memmap 학습 attempt2는 5,000 step, 0.185070 s/step 후 중지; checkpoint와 bc 산출물 없음; 최대 PSS 7,394,353,152 bytes."))
    lines.extend(f"- {error}." for error in IMPLEMENTATION_ERRORS)
    lines.append("")
    return "\n".join(lines)


def run_bundle_v3() -> dict:
    input_paths = [V3_ROOT / "cmd_targets.done.json", V3_ROOT / "head_cache.done.json",
                   V3_ROOT / "theia_base.done.json", V3_ROOT / "labels_cmd.done.json",
                   V3_ROOT / "head_tokens.done.json", HEAD_TOKENS_SUMMARY,
                   V3_ROOT / "bc_v3.done.json", V3_ROOT / "gc_v3.done.json", V3_ROOT / "check_v3.done.json",
                   CMD_MEAN_STD, V2_NORM, THETA_SUMMARY, V3_ROOT / "check_v3/identity.json",
                   IMAGE_ROOT / "graph/pca_right_wrist.npz"]
    input_paths.extend(V3_ROOT / policy / f"ema_{step}.pt" for policy in ("bc", "gc") for step in FLOW_CHECKPOINTS)
    input_paths.extend(path for path in _all_files(MODEL_ROOT))
    input_paths.extend(path for path in _all_files(HF_HUB_CACHE))
    input_paths.extend(path for path in _all_files(HF_MODULES_CACHE))
    config = {"bundle": str(BUNDLE_ROOT), "checkpoint_steps": list(FLOW_CHECKPOINTS),
              "include": ["policy_v3", "policy_v2 norm", "wrist PCA/center", "theta", "identity",
                          "theia-base", "dedicated HF caches"], "manifest": "sha256sum files"}
    started = time.perf_counter()
    inputs, input_sha = stage_hash(input_paths)
    config_sha = sha256_json(config)
    marker = V3_ROOT / "bundle_v3.done.json"
    summary_path = V3_ROOT / "bundle_v3_summary.json"
    if marker.is_file():
        outputs = _all_files(BUNDLE_ROOT) + [REPORT_PATH, summary_path]
        done = validate_stage("bundle_v3", input_sha, config_sha, outputs)
        if done is not None:
            return {"stage": "bundle_v3", "skipped": True, **done["result"]}
    elif BUNDLE_ROOT.exists() or REPORT_PATH.exists():
        raise PolicyLearningError("bundle_v3 or report exists without a matching done marker; refusing overwrite")
    BUNDLE_ROOT.mkdir(parents=True, exist_ok=False)
    for policy in ("bc", "gc"):
        src = V3_ROOT / policy
        dst = BUNDLE_ROOT / "policy_v3" / policy
        dst.mkdir(parents=True, exist_ok=False)
        for step in FLOW_CHECKPOINTS:
            shutil.copy2(src / f"ema_{step}.pt", dst / f"ema_{step}.pt")
    (BUNDLE_ROOT / "policy_v3").mkdir(exist_ok=True)
    shutil.copy2(CMD_MEAN_STD, BUNDLE_ROOT / "policy_v3/norm_cmd.npz")
    (BUNDLE_ROOT / "policy_v2").mkdir(exist_ok=False)
    shutil.copy2(V2_NORM, BUNDLE_ROOT / "policy_v2/norm.npz")
    pca_dir = BUNDLE_ROOT / "pca"
    pca_dir.mkdir()
    shutil.copy2(IMAGE_ROOT / "graph/pca_right_wrist.npz", pca_dir / "pca_right_wrist.npz")
    from . import v2_runtime
    blocks = np.zeros((5, 64), dtype=np.float32)
    blocks[4] = v2_runtime._projection_centers()["right_wrist"]
    _write_npz_once(pca_dir / "features_mu_sigma.npz", mu=blocks.reshape(-1), component_dims=np.full(5, 64, dtype=np.int32))
    theta_doc = read_json(THETA_SUMMARY)
    thresholds = [float(value["arms"]["right"]["theta"]) for value in theta_doc["per_trial"].values()
                  if value["arms"]["right"]["theta"] is not None]
    theta = float(np.median(thresholds))
    json_once(BUNDLE_ROOT / "real_config.json", {"dataset": "gray", "grip_close_threshold_rad": theta,
                                                  "theta_source": str(THETA_SUMMARY.resolve())})
    shutil.copy2(V3_ROOT / "check_v3/identity.json", BUNDLE_ROOT / "identity.json")
    shutil.copytree(MODEL_ROOT, BUNDLE_ROOT / "models/theia-base")
    shutil.copytree(HF_HUB_CACHE, BUNDLE_ROOT / "hf_cache_extra")
    shutil.copytree(HF_MODULES_CACHE, BUNDLE_ROOT / "hf_modules_extra")
    from .gray_real_bundle_v3 import write_manifest, verify_bundle
    write_manifest(BUNDLE_ROOT)
    threshold = verify_bundle(BUNDLE_ROOT)
    summaries = {
        "cmd_targets": read_json(V3_ROOT / "cmd_targets_summary.json"),
        "head_cache": read_json(HEAD_SUMMARY), "theia_base": read_json(V3_ROOT / "theia_base.done.json")["result"],
        "head_tokens": read_json(HEAD_TOKENS_SUMMARY),
        "labels_cmd": read_json(LABEL_DIR / "summary.json"),
        "bc_v3": read_json(V3_ROOT / "bc/summary.json"), "gc_v3": read_json(V3_ROOT / "gc/summary.json"),
        "check_v3": read_json(V3_ROOT / "check_v3/summary.json"),
    }
    result = {"stage": "bundle_v3", "bundle": str(BUNDLE_ROOT), "threshold_rad": threshold,
              "payload_file_count": len(_payload_file_hashes(BUNDLE_ROOT)),
              "bundle_manifest_sha256": sha256_file(BUNDLE_ROOT / "manifest.json"),
              "seconds": time.perf_counter() - started}
    summaries["bundle_v3"] = result
    report = _write_gray_v3_report(summaries, result["bundle_manifest_sha256"])
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    shutil.copy2(REPORT_PATH, BUNDLE_ROOT / "report.md")
    write_manifest(BUNDLE_ROOT)
    from .gray_real_bundle_v3 import verify_bundle
    verify_bundle(BUNDLE_ROOT)
    result["bundle_manifest_sha256"] = sha256_file(BUNDLE_ROOT / "manifest.json")
    result["seconds"] = time.perf_counter() - started
    json_once(summary_path, result)
    outputs = _all_files(BUNDLE_ROOT) + [REPORT_PATH, summary_path]
    return finish_stage("bundle_v3", input_sha, config_sha, outputs, result)


def _payload_file_hashes(root: Path) -> dict[str, str]:
    from .gray_real_bundle_v3 import _payload_hashes
    return _payload_hashes(root)

