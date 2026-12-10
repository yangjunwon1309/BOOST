from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from boost.perception.dataset_config import (
    BOOST_DATASET, DATA_ROOT, DERIVED_ROOT, EXPECTED_TRIAL_COUNT,
    GRAY_EXCLUDED_TRIALS, HELD_OUT_RULE, PARCEL_NAME,
    TRIAL_GRADES_PATH,
)

ROOT = Path(__file__).resolve().parents[3]
GRAPH_ROOT = DERIVED_ROOT / "img_graph_theia_t"
OUTPUT_ROOT = DERIVED_ROOT / "policy_v1"
MANIFEST_PATH = DERIVED_ROOT / "inputs_manifest.json"
SPLIT_SEED = 0
HELD_OUT_COUNT = 10


class PolicyLearningError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> dict:
    try:
        with Path(path).open(encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyLearningError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PolicyLearningError(f"expected JSON object: {path}")
    return value


def write_json_once(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except FileExistsError as exc:
        raise PolicyLearningError(f"refusing to overwrite existing output: {path}") from exc


def check_data_root() -> None:
    if not DATA_ROOT.is_dir() or not os.access(DATA_ROOT, os.R_OK):
        raise PolicyLearningError(f"dataset is unavailable or unreadable: {DATA_ROOT}")


def load_manifest() -> tuple[dict, str]:
    check_data_root()
    manifest = read_json(MANIFEST_PATH)
    if Path(manifest.get("data_root", "")) != DATA_ROOT:
        raise PolicyLearningError("P0 inputs manifest data_root differs from DATA_ROOT")
    if int(manifest.get("trial_count", -1)) != EXPECTED_TRIAL_COUNT:
        raise PolicyLearningError(
            f"expected {EXPECTED_TRIAL_COUNT} manifest trials, got {manifest.get('trial_count')}"
        )
    if int(manifest.get("expected_trial_count", -1)) != EXPECTED_TRIAL_COUNT:
        raise PolicyLearningError(
            f"P0 manifest expected_trial_count is not {EXPECTED_TRIAL_COUNT}"
        )
    if manifest.get("incomplete_trials"):
        raise PolicyLearningError("P0 manifest contains incomplete trials")
    trials = manifest.get("trials")
    if not isinstance(trials, dict) or len(trials) != EXPECTED_TRIAL_COUNT:
        raise PolicyLearningError("P0 manifest trial mapping is incomplete")
    return manifest, sha256_file(MANIFEST_PATH)


def validate_done(stage: str, input_sha256: str, config_sha256: str,
                  outputs: list[Path]) -> bool:
    done_path = OUTPUT_ROOT / f"{stage}.done.json"
    if not done_path.is_file():
        if any(path.exists() for path in outputs):
            raise PolicyLearningError(f"stage outputs exist without {done_path}; refusing overwrite")
        return False
    done = read_json(done_path)
    if done.get("input_sha256") != input_sha256 or done.get("config_sha256") != config_sha256:
        raise PolicyLearningError(f"{stage} done marker hashes differ; refusing to overwrite stage outputs")
    recorded = done.get("outputs", {})
    for path in outputs:
        if not path.is_file():
            return False
        rel = str(path.relative_to(OUTPUT_ROOT))
        if recorded.get(rel) != sha256_file(path):
            raise PolicyLearningError(f"{stage} output hash differs from done marker: {rel}")
    return True


def finish_stage(stage: str, input_sha256: str, config_sha256: str,
                 outputs: list[Path], result: dict) -> dict:
    output_hashes = {str(path.relative_to(OUTPUT_ROOT)): sha256_file(path) for path in outputs}
    write_json_once(OUTPUT_ROOT / f"{stage}.done.json", {
        "stage": stage, "input_sha256": input_sha256, "config_sha256": config_sha256,
        "outputs": output_hashes, "result": result,
    })
    return result
