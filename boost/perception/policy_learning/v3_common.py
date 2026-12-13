from __future__ import annotations

import json
from pathlib import Path

from boost.perception.dataset_config import BOOST_DATASET, DERIVED_ROOT

from .common import PolicyLearningError, read_json, sha256_file, sha256_json, write_json_once


V1_ROOT = DERIVED_ROOT / "policy_v1"
V2_ROOT = DERIVED_ROOT / "policy_v2"
V3_ROOT = DERIVED_ROOT / "policy_v3"
MODEL_ROOT = Path("/home/yjw/data/boost/models/theia-base")
HF_HUB_CACHE = Path("/home/yjw/data/boost/models/theia-base_hf_cache")
HF_MODULES_CACHE = Path("/home/yjw/data/boost/models/theia-base_hf_modules")
BUNDLE_ROOT = Path("/media/yjw/Extreme SSD/boost_eval_in_gray_v3")
REPORT_PATH = Path(__file__).resolve().parents[3] / "docs/reports/boost_gray_v3.md"


def _require_gray() -> None:
    if BOOST_DATASET != "gray":
        raise PolicyLearningError(f"v3 stages require BOOST_DATASET=gray, got {BOOST_DATASET!r}")


def stage_hash(paths: list[Path]) -> tuple[dict[str, str], str]:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"policy_v3 inputs are missing: {missing[:16]}")
    hashes = {str(path): sha256_file(path) for path in paths}
    return hashes, sha256_json(hashes)


def validate_stage(stage: str, input_sha: str, config_sha: str,
                   outputs: list[Path], *, marker_root: Path | None = None) -> dict | None:
    marker_root = V3_ROOT if marker_root is None else Path(marker_root)
    marker = marker_root / f"{stage}.done.json"
    if not marker.is_file():
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise PolicyLearningError(f"{stage} outputs exist without {marker}; refusing overwrite")
        return None
    saved = read_json(marker)
    if saved.get("input_sha256") != input_sha or saved.get("config_sha256") != config_sha:
        raise PolicyLearningError(f"{stage} input/config hashes differ from its done marker")
    recorded = saved.get("outputs", {})
    for path in outputs:
        if not path.is_file():
            return None
        if recorded.get(str(path)) != sha256_file(path):
            raise PolicyLearningError(f"{stage} output hash mismatch: {path}")
    return saved


def finish_stage(stage: str, input_sha: str, config_sha: str,
                 outputs: list[Path], result: dict, *,
                 marker_root: Path | None = None) -> dict:
    marker_root = V3_ROOT if marker_root is None else Path(marker_root)
    marker_root.mkdir(parents=True, exist_ok=True)
    write_json_once(marker_root / f"{stage}.done.json", {
        "stage": stage, "input_sha256": input_sha, "config_sha256": config_sha,
        "outputs": {str(path): sha256_file(path) for path in outputs}, "result": result,
    })
    return result


def json_once(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def stage_start(stage: str, paths: list[Path], config: dict,
                outputs: list[Path], *,
                marker_root: Path | None = None) -> tuple[float, str, str, dict | None]:
    import time

    _require_gray()
    marker_root = V3_ROOT if marker_root is None else Path(marker_root)
    inputs, input_sha = stage_hash(paths)
    config_sha = sha256_json(config)
    done = validate_stage(stage, input_sha, config_sha, outputs, marker_root=marker_root)
    if done is not None:
        return time.perf_counter(), input_sha, config_sha, done
    marker_root.mkdir(parents=True, exist_ok=True)
    return time.perf_counter(), input_sha, config_sha, None
