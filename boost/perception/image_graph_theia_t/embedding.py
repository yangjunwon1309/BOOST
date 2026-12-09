from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModel

from .common import (
    CAMERAS,
    EXPECTED_FEATURE_DIM,
    GPU_BATCH_SIZE,
    MODEL_ID,
    OUTPUT_ROOT,
    TOKEN_COUNT,
    ImageGraphError,
    check_data_root,
    git_commit,
    load_inputs_manifest,
    sha256_json,
    stage_signature,
    trial_input_signature,
    trial_path,
    validate_done,
    write_json_once,
    write_npz_once,
)


def pool_spatial_tokens(tokens: np.ndarray, *, grid_size: int = 2) -> np.ndarray:
    tokens = np.asarray(tokens)
    if tokens.ndim != 3 or tokens.shape[1] != TOKEN_COUNT:
        raise ValueError(f"expected (B,196,D) spatial tokens, got {tokens.shape}")
    if grid_size != 2 or 14 % grid_size:
        raise ValueError(f"unsupported pooling grid: {grid_size}")
    batch, _, feature_dim = tokens.shape
    grid = tokens.reshape(batch, 14, 14, feature_dim)
    side = 14 // grid_size
    pooled = []
    for row in range(grid_size):
        for col in range(grid_size):
            pooled.append(grid[:, row * side:(row + 1) * side, col * side:(col + 1) * side].mean(axis=(1, 2)))
    return np.concatenate(pooled, axis=1)


def load_theia_model():
    torch.set_num_threads(1)
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True)
    if getattr(model, "feature_reduce_method", None) is not None:
        del model
        model = AutoModel.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            feature_reduce_method=None,
        )
    model.eval().to("cuda")
    if getattr(model, "feature_reduce_method", None) is not None:
        raise ImageGraphError(f"Theia feature reduction is not disabled: {model.feature_reduce_method}")
    return model


def resolved_model_revision(model) -> str | None:
    return getattr(model.config, "_commit_hash", None)


def _read_image_index(path: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            camera = row["camera"]
            if camera not in CAMERAS:
                raise ImageGraphError(f"unexpected camera in images_index.csv: {camera}")
            grouped[camera].append({
                "frame_sequence": int(row["sequence"]),
                "capture_monotonic_time_ns": int(row["capture_monotonic_time_ns"]),
                "receive_monotonic_time_ns": int(row["receive_monotonic_ns"]),
                "image_file": row["file"],
            })
    for camera in CAMERAS:
        grouped[camera].sort(key=lambda item: (item["capture_monotonic_time_ns"], item["frame_sequence"]))
    return grouped


def _safe_image_path(base: Path, relative: str) -> Path:
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ImageGraphError(f"image path escapes trial directory: {relative}")
    return path


def _prepare_image(image: np.ndarray, camera: str) -> np.ndarray | None:
    height, width = image.shape[:2]
    if camera == "head":
        if width != 1280 or height != 480:
            return None
        image = image[:, 640:1280]
    elif width != 640 or height != 480:
        return None
    resized = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def _forward_batch(model, images: list[np.ndarray]) -> np.ndarray:
    tensor = torch.from_numpy(np.stack(images)).to(device="cuda", dtype=torch.uint8)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        output = model.forward_feature(tensor)
    if output.ndim != 3 or output.shape[0] != len(images) or output.shape[1] != TOKEN_COUNT:
        raise ImageGraphError(f"Theia hard shape check failed: input={len(images)} output={tuple(output.shape)}")
    feature_dim = int(output.shape[2])
    if feature_dim <= 0:
        raise ImageGraphError(f"Theia output has empty feature dimension: {tuple(output.shape)}")
    if feature_dim != EXPECTED_FEATURE_DIM:
        # The token grid remains usable, but the actual dimension is recorded by I1.
        pass
    return pool_spatial_tokens(output.float().cpu().numpy()).astype(np.float16)


def _recover_saved_trial_output(output: Path, done_path: Path, signature: dict, rel: str,
                               source: Path, manifest: dict) -> dict:
    """Promote an atomic NPZ left by a process interrupted before its done marker."""
    p0_input = trial_input_signature(manifest, rel)
    frames = _read_image_index(source / "images_index.csv")
    camera_stats = {}
    arrays = np.load(output)
    try:
        for camera in CAMERAS:
            rows = frames[camera]
            seq = np.asarray([item["frame_sequence"] for item in rows], dtype=np.int64)
            times_ns = np.asarray([item["capture_monotonic_time_ns"] for item in rows], dtype=np.int64)
            pooled = arrays[f"{camera}_pooled"]
            if pooled.ndim != 2 or pooled.shape[0] != len(rows) or pooled.shape[1] == 0 or pooled.shape[1] % 4:
                raise ImageGraphError(f"partial I1 output shape cannot be recovered: {rel}/{camera}: {pooled.shape}")
            if not np.array_equal(arrays[f"{camera}_frame_sequence"], seq):
                raise ImageGraphError(f"partial I1 frame sequence mismatch: {rel}/{camera}")
            if not np.array_equal(arrays[f"{camera}_capture_monotonic_time_ns"], times_ns):
                raise ImageGraphError(f"partial I1 capture time mismatch: {rel}/{camera}")
            camera_stats[camera] = {
                "frame_count": len(rows),
                "decode_failed_count": int((~np.all(np.isfinite(pooled), axis=1)).sum()),
                "image_bytes": int(sum(_safe_image_path(source, item["image_file"]).stat().st_size for item in rows)),
                "feature_dim": int(pooled.shape[1] // 4),
                "wall_time_s": 0.0,
                "recovered_atomic_output": True,
            }
    except KeyError as exc:
        raise ImageGraphError(f"partial I1 output is missing an array: {output}: {exc}") from exc
    finally:
        arrays.close()
    frame_count = sum(value["frame_count"] for value in camera_stats.values())
    image_bytes = sum(value["image_bytes"] for value in camera_stats.values())
    if frame_count != int(p0_input["image_count"]) or image_bytes != int(p0_input["image_bytes"]):
        raise ImageGraphError(f"partial I1 output input count/bytes mismatch for {rel}")
    result = {
        "trial": rel, "camera": camera_stats,
        "decode_failed_count": sum(value["decode_failed_count"] for value in camera_stats.values()),
        "frame_count": frame_count, "image_bytes_read": image_bytes,
        "wall_time_s": 0.0, "img_per_s": None, "recovered_atomic_output": True,
        "output_shape_by_camera": {camera: [camera_stats[camera]["frame_count"], 4 * camera_stats[camera]["feature_dim"]] for camera in CAMERAS},
    }
    write_json_once(done_path, {"signature": signature, "code_commit": git_commit(), "result": result})
    return result


def _trial_embedding(model, rel: str, manifest: dict, manifest_sha256: str, config_hash: str, model_revision: str) -> dict:
    check_data_root()
    source = trial_path(rel)
    p0_input = trial_input_signature(manifest, rel)
    input_signature = {
        **p0_input,
        "images_index_sha256": p0_input["sha256"]["images_index.csv"],
    }
    params = {
        "model_id": MODEL_ID,
        "model_revision": model_revision,
        "batch_size": GPU_BATCH_SIZE,
        "head_crop_xyxy": [640, 0, 1280, 480],
        "resize": [224, 224],
        "resize_interpolation": "INTER_AREA",
        "color": "BGR_to_RGB",
        "pooling": "2x2_means_row_major",
        "output_dtype": "float16",
    }
    signature = stage_signature(manifest_sha256, config_hash, params, input_signature)
    stem = Path(rel)
    output = OUTPUT_ROOT / "emb" / stem.with_suffix(".npz")
    done_path = OUTPUT_ROOT / "emb" / stem.with_suffix(".done.json")
    if done_path.is_file() and validate_done(done_path, signature, [output]):
        with done_path.open(encoding="utf-8") as stream:
            saved = json.load(stream)["result"]
        return {**saved, "skipped": True}
    if output.exists() and not done_path.exists():
        return _recover_saved_trial_output(output, done_path, signature, rel, source, manifest)

    frames = _read_image_index(source / "images_index.csv")
    frame_count = sum(len(frames[camera]) for camera in CAMERAS)
    if frame_count != int(p0_input["image_count"]):
        raise ImageGraphError(f"images_index count differs from P0 for {rel}: {frame_count}")
    actual_size = sum(_safe_image_path(source, item["image_file"]).stat().st_size for camera in CAMERAS for item in frames[camera])
    if actual_size != int(p0_input["image_bytes"]):
        raise ImageGraphError(f"image bytes differ from P0 for {rel}: {actual_size} != {p0_input['image_bytes']}")

    started = time.monotonic()
    outputs: dict[str, np.ndarray] = {}
    camera_stats = {}
    decode_failed_total = 0
    total_image_bytes = 0
    for camera in CAMERAS:
        camera_started = time.monotonic()
        rows = frames[camera]
        pooled = np.full((len(rows), 4 * EXPECTED_FEATURE_DIM), np.nan, dtype=np.float16)
        # The model's actual feature width is checked below and recorded in the stage result.
        feature_dim_seen = None
        batch_images: list[np.ndarray] = []
        batch_indices: list[int] = []
        image_digest = hashlib.sha256()
        decode_failed = 0

        def infer_pending() -> None:
            nonlocal feature_dim_seen, pooled
            if not batch_images:
                return
            result = _forward_batch(model, batch_images)
            if feature_dim_seen is None:
                feature_dim_seen = int(result.shape[1] // 4)
                if result.shape[1] != 4 * feature_dim_seen:
                    raise ImageGraphError(f"invalid pooled feature shape: {result.shape}")
                if feature_dim_seen != EXPECTED_FEATURE_DIM:
                    pooled = np.full((len(rows), 4 * feature_dim_seen), np.nan, dtype=np.float16)
            elif result.shape[1] != pooled.shape[1]:
                raise ImageGraphError(f"Theia feature width changed in {rel}/{camera}")
            pooled[batch_indices] = result
            batch_images.clear()
            batch_indices.clear()

        for index, item in enumerate(rows):
            image_path = _safe_image_path(source, item["image_file"])
            try:
                payload = image_path.read_bytes()
            except OSError as exc:
                check_data_root()
                raise ImageGraphError(f"image read failed for {image_path}: {exc}") from exc
            image_digest.update(payload)
            total_image_bytes += len(payload)
            image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            rgb = None if image is None else _prepare_image(image, camera)
            if rgb is None:
                decode_failed += 1
                continue
            batch_images.append(rgb)
            batch_indices.append(index)
            if len(batch_images) == GPU_BATCH_SIZE:
                infer_pending()
        infer_pending()
        if feature_dim_seen is None:
            feature_dim_seen = EXPECTED_FEATURE_DIM
        outputs[f"{camera}_frame_sequence"] = np.asarray([item["frame_sequence"] for item in rows], dtype=np.int64)
        outputs[f"{camera}_capture_monotonic_time_ns"] = np.asarray(
            [item["capture_monotonic_time_ns"] for item in rows], dtype=np.int64
        )
        outputs[f"{camera}_pooled"] = pooled
        decode_failed_total += decode_failed
        camera_stats[camera] = {
            "frame_count": len(rows),
            "decode_failed_count": decode_failed,
            "image_bytes": int(sum(_safe_image_path(source, item["image_file"]).stat().st_size for item in rows)),
            "image_sha256": image_digest.hexdigest(),
            "feature_dim": feature_dim_seen,
            "wall_time_s": time.monotonic() - camera_started,
        }

    if total_image_bytes != int(p0_input["image_bytes"]):
        raise ImageGraphError(f"image bytes read differ from P0 for {rel}: {total_image_bytes}")
    wall_time = time.monotonic() - started
    write_npz_once(output, **outputs)
    result = {
        "trial": rel,
        "camera": camera_stats,
        "decode_failed_count": decode_failed_total,
        "frame_count": frame_count,
        "image_bytes_read": total_image_bytes,
        "wall_time_s": wall_time,
        "img_per_s": frame_count / max(wall_time, 1e-12),
        "output_shape_by_camera": {
            camera: list(outputs[f"{camera}_pooled"].shape) for camera in CAMERAS
        },
    }
    write_json_once(done_path, {"signature": signature, "code_commit": git_commit(), "result": result})
    return result


def run_i1() -> dict:
    check_data_root()
    manifest, manifest_sha = load_inputs_manifest()
    config_hash = sha256_json({
        "p0_configuration_sha256": manifest["configuration_sha256"],
        "stage": "I1",
        "model_id": MODEL_ID,
        "input": "uint8_rgb_224_square",
        "pooling": "2x2_mean",
    })
    stage_config = {
        "model_id": MODEL_ID,
        "batch_size": GPU_BATCH_SIZE,
        "head_crop_xyxy": [640, 0, 1280, 480],
        "resize": [224, 224],
        "interpolation": "INTER_AREA",
        "pooling": "2x2_mean_row_major",
    }
    model = load_theia_model()
    revision = resolved_model_revision(model) or "unresolved"
    params = {**stage_config, "model_revision": revision}
    signature = stage_signature(manifest_sha, config_hash, params)
    expected_outputs = []
    for rel in sorted(manifest["trials"]):
        stem = Path(rel).with_suffix(".npz")
        expected_outputs.extend([
            OUTPUT_ROOT / "emb" / stem,
            OUTPUT_ROOT / "emb" / stem.with_suffix(".done.json"),
        ])
    done_path = OUTPUT_ROOT / "I1.done.json"
    if done_path.is_file() and validate_done(done_path, signature, expected_outputs):
        return {"stage": "I1", "skipped": True}

    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    trial_results = []
    for rel in sorted(manifest["trials"]):
        result = _trial_embedding(model, rel, manifest, manifest_sha, config_hash, revision)
        trial_results.append(result)
    wall_time = time.monotonic() - started
    dimensions = sorted({int(item["camera"][camera]["feature_dim"])
                         for item in trial_results for camera in CAMERAS if item.get("camera", {}).get(camera)})
    by_camera = {
        camera: {
            "frame_count": sum(int(item.get("camera", {}).get(camera, {}).get("frame_count", 0)) for item in trial_results),
            "decode_failed_count": sum(int(item.get("camera", {}).get(camera, {}).get("decode_failed_count", 0)) for item in trial_results),
            "image_bytes": sum(int(item.get("camera", {}).get(camera, {}).get("image_bytes", 0)) for item in trial_results),
            "wall_time_s": sum(float(item.get("camera", {}).get(camera, {}).get("wall_time_s", 0.0)) for item in trial_results),
        }
        for camera in CAMERAS
    }
    result = {
        "stage": "I1",
        "trial_count": len(trial_results),
        "camera": by_camera,
        "frame_count": sum(value["frame_count"] for value in by_camera.values()),
        "decode_failed_count": sum(value["decode_failed_count"] for value in by_camera.values()),
        "output_shape": f"(B, {TOKEN_COUNT}, {dimensions[0] if len(dimensions) == 1 else dimensions})",
        "model_revision": revision,
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "package_versions": {name: importlib.metadata.version(package) for name, package in {
            "numpy": "numpy", "pandas": "pandas", "opencv": "opencv-python-headless",
            "scipy": "scipy", "scikit_learn": "scikit-learn", "transformers": "transformers",
            "accelerate": "accelerate", "safetensors": "safetensors", "einops": "einops", "omegaconf": "omegaconf",
        }.items()},
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_memory_max_bytes": int(torch.cuda.max_memory_allocated()),
        "wall_time_s": wall_time,
        "img_per_s": sum(value["frame_count"] for value in by_camera.values()) / max(wall_time, 1e-12),
        "inference_process_count": 1,
        "decode_process_count": 1,
        "trial_results": trial_results,
    }
    write_json_once(done_path, {"signature": signature, "code_commit": git_commit(), "result": result})
    return result

