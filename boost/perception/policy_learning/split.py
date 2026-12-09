from __future__ import annotations

import time

import numpy as np

from .common import (
    EXPECTED_TRIAL_COUNT, HELD_OUT_COUNT, OUTPUT_ROOT, SPLIT_SEED,
    PolicyLearningError, finish_stage, load_manifest, sha256_file, sha256_json, validate_done,
    write_json_once,
)


def make_split(trial_names: list[str], seed: int = SPLIT_SEED,
               held_out_count: int = HELD_OUT_COUNT) -> dict:
    if len(trial_names) != EXPECTED_TRIAL_COUNT or len(set(trial_names)) != len(trial_names):
        raise PolicyLearningError(f"expected 101 unique trials, got {len(trial_names)}")
    if trial_names != sorted(trial_names):
        raise PolicyLearningError("trial names must be sorted before applying the split seed")
    held_indices = np.random.default_rng(seed).choice(
        EXPECTED_TRIAL_COUNT, held_out_count, replace=False)
    held_set = set(map(int, held_indices))
    return {
        "seed": int(seed), "trial_count": EXPECTED_TRIAL_COUNT,
        "held_out_count": int(held_out_count),
        "trial_order": list(trial_names),
        "held_out_indices": [int(index) for index in held_indices],
        "held_out_trials": [trial_names[int(index)] for index in held_indices],
        "train_trials": [name for index, name in enumerate(trial_names) if index not in held_set],
    }


def run_split() -> dict:
    started = time.perf_counter()
    manifest, manifest_sha256 = load_manifest()
    trial_names = sorted(manifest["trials"])
    config = {"seed": SPLIT_SEED, "trial_count": EXPECTED_TRIAL_COUNT,
              "held_out_count": HELD_OUT_COUNT, "trial_order": trial_names}
    config_sha256 = sha256_json(config)
    output = OUTPUT_ROOT / "split.json"
    outputs = [output]
    if validate_done("split", manifest_sha256, config_sha256, outputs):
        return {"stage": "split", "skipped": True, "split_sha256": sha256_file(output)}
    value = make_split(trial_names)
    value.update({"inputs_manifest_sha256": manifest_sha256,
                  "configuration_sha256": config_sha256})
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json_once(output, value)
    result = {"stage": "split", "skipped": False, "trial_count": len(trial_names),
              "train_count": len(value["train_trials"]), "held_out_count": len(value["held_out_trials"]),
              "held_out_trials": value["held_out_trials"],
              "seconds": time.perf_counter() - started}
    return finish_stage("split", manifest_sha256, config_sha256, outputs, result)
