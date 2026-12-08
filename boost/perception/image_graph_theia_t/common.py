from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
from pathlib import Path

import numpy as np

from boost.perception.object_pose_graph.common import (
    DATA_ROOT,
    OUTPUT_ROOT as PREP_ROOT,
    check_data_root,
)


ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = PREP_ROOT / "img_graph_theia_t"
MANIFEST_PATH = PREP_ROOT / "inputs_manifest.json"
CAMERAS = ("head", "left_wrist", "right_wrist")
MAX_WORKERS = 4
GPU_BATCH_SIZE = 64
MODEL_ID = "theaiinstitute/theia-tiny-patch16-224-cddsv"
TOKEN_COUNT = 196
EXPECTED_FEATURE_DIM = 192
POOL_GRID_SIZE = 2
FRAME_MAX_AGE_NS = 100_000_000


class ImageGraphError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def write_once(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            writer(stream)
        os.link(temporary, path)
    except FileExistsError as exc:
        raise ImageGraphError(f"refusing to overwrite output: {path}") from exc
    except OSError as exc:
        raise ImageGraphError(f"failed writing {path}: {exc}") from exc
    finally:
        temporary.unlink(missing_ok=True)


def write_json_once(path: Path, value: object) -> None:
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    write_once(path, lambda stream: stream.write(payload))


def write_npz_once(path: Path, **arrays: np.ndarray) -> None:
    def save(stream) -> None:
        np.savez_compressed(stream, **arrays)

    write_once(path, save)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_inputs_manifest() -> tuple[dict, str]:
    check_data_root()
    if not MANIFEST_PATH.is_file():
        raise ImageGraphError(f"P0 manifest is missing: {MANIFEST_PATH}")
    manifest = load_json(MANIFEST_PATH)
    if manifest.get("data_root") != str(DATA_ROOT):
        raise ImageGraphError(f"P0 data root mismatch: {manifest.get('data_root')}")
    if int(manifest.get("trial_count", -1)) != int(manifest.get("expected_trial_count", -2)):
        raise ImageGraphError("P0 manifest has incomplete trials")
    if manifest.get("incomplete_trials"):
        raise ImageGraphError(f"P0 manifest lists incomplete trials: {manifest['incomplete_trials']}")
    return manifest, sha256_file(MANIFEST_PATH)


def trial_path(rel: str) -> Path:
    path = (DATA_ROOT / rel).resolve()
    if not path.is_relative_to(DATA_ROOT.resolve()):
        raise ImageGraphError(f"trial escapes DATA_ROOT: {rel}")
    return path


def trial_input_signature(manifest: dict, rel: str) -> dict:
    try:
        entry = manifest["trials"][rel]
    except KeyError as exc:
        raise ImageGraphError(f"trial missing from P0 manifest: {rel}") from exc
    if entry.get("missing"):
        raise ImageGraphError(f"P0 manifest marks trial incomplete: {rel}: {entry['missing']}")
    return {
        "sha256": entry["sha256"],
        "image_count": int(entry["image_count"]),
        "image_bytes": int(entry["image_bytes"]),
    }


def current_relevant_config_hash(manifest: dict) -> str:
    expected = manifest.get("configuration_files_sha256", {})
    relevant = (
        ROOT / "assets/robot/g1_29dof_with_dex1.urdf",
        ROOT / "configs/sim/mujoco_dex1.yaml",
    )
    values = {}
    for path in relevant:
        key = str(path)
        if key not in expected:
            raise ImageGraphError(f"P0 configuration hash missing: {key}")
        actual = sha256_file(path)
        if actual != expected[key]:
            raise ImageGraphError(f"configuration changed since P0: {key}")
        values[key] = actual
    return sha256_json({
        "p0_configuration_sha256": manifest["configuration_sha256"],
        "relevant_files": values,
    })


def stage_signature(manifest_sha256: str, config_hash: str, params: dict, trial_input: dict | None = None) -> dict:
    value = {
        "inputs_manifest_sha256": manifest_sha256,
        "configuration_sha256": config_hash,
        "parameters_sha256": sha256_json(params),
    }
    if trial_input is not None:
        value["trial_input_sha256"] = sha256_json(trial_input)
    return value


def validate_done(done_path: Path, signature: dict, expected_outputs: list[Path]) -> bool:
    if done_path.is_file():
        done = load_json(done_path)
        if done.get("signature") != signature:
            raise ImageGraphError(f"completed stage signature differs; refusing overwrite: {done_path}")
        missing = [str(path) for path in expected_outputs if not path.is_file()]
        if missing:
            raise ImageGraphError(f"done marker has missing outputs: {missing}")
        return True
    existing = [str(path) for path in expected_outputs if path.exists()]
    if existing:
        raise ImageGraphError(f"outputs exist without a matching done marker; refusing overwrite: {existing}")
    return False


def git_commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def percentiles(values, q=(50, 90, 100)) -> list[float | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return [float(x) for x in np.percentile(array, q)] if len(array) else [None] * len(q)

