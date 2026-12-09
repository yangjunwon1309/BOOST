from __future__ import annotations

from pathlib import Path

from .common import PolicyLearningError, read_json, sha256_file, sha256_json, write_json_once


V1_ROOT = Path("/home/yjw/data/boost/derived/prep_v1/policy_v1")
V2_ROOT = Path("/home/yjw/data/boost/derived/prep_v1/policy_v2")
SIM_ROOT = Path("/home/yjw/data/boost/sim_real_check/adaptation")


def stage_hash(paths: list[Path]) -> tuple[dict[str, str], str]:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"policy_v2 inputs are missing: {missing[:12]}")
    hashes = {str(path): sha256_file(path) for path in paths}
    return hashes, sha256_json(hashes)


def validate_stage(stage: str, input_sha: str, config_sha: str,
                   outputs: list[Path]) -> dict | None:
    marker = V2_ROOT / f"{stage}.done.json"
    if not marker.is_file():
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise PolicyLearningError(f"{stage} outputs exist without {marker}; refusing overwrite")
        return None
    saved = read_json(marker)
    if saved.get("input_sha256") != input_sha or saved.get("config_sha256") != config_sha:
        raise PolicyLearningError(f"{stage} input/config hashes differ from done marker")
    recorded = saved.get("outputs", {})
    for path in outputs:
        if not path.is_file():
            return None
        rel = str(path.relative_to(V2_ROOT))
        if recorded.get(rel) != sha256_file(path):
            raise PolicyLearningError(f"{stage} output hash mismatch: {rel}")
    return saved


def finish_stage(stage: str, input_sha: str, config_sha: str,
                 outputs: list[Path], result: dict) -> dict:
    V2_ROOT.mkdir(parents=True, exist_ok=True)
    write_json_once(V2_ROOT / f"{stage}.done.json", {
        "stage": stage, "input_sha256": input_sha, "config_sha256": config_sha,
        "outputs": {str(path.relative_to(V2_ROOT)): sha256_file(path) for path in outputs},
        "result": result,
    })
    return result
