from __future__ import annotations

import time

import numpy as np

from .common import (
    BOOST_DATASET, EXPECTED_TRIAL_COUNT, GRAY_EXCLUDED_TRIALS, HELD_OUT_COUNT,
    HELD_OUT_RULE, OUTPUT_ROOT, SPLIT_SEED,
    TRIAL_GRADES_PATH, DATA_ROOT,
    PolicyLearningError, finish_stage, load_manifest, read_json, sha256_file, sha256_json, validate_done,
    write_json_once,
)


def make_split(trial_names: list[str], seed: int = SPLIT_SEED,
               held_out_count: int = HELD_OUT_COUNT, *,
               trial_grades: dict[str, str] | None = None,
               rule: str = HELD_OUT_RULE,
               expected_trial_count: int | None = None) -> dict:
    expected_count = EXPECTED_TRIAL_COUNT if expected_trial_count is None else int(expected_trial_count)
    if len(trial_names) != expected_count or len(set(trial_names)) != len(trial_names):
        raise PolicyLearningError(f"expected {expected_count} unique trials, got {len(trial_names)}")
    if trial_names != sorted(trial_names):
        raise PolicyLearningError("trial names must be sorted before applying the split seed")
    if held_out_count < 0 or held_out_count > expected_count:
        raise PolicyLearningError(f"invalid held-out count {held_out_count} for {expected_count} trials")
    if rule == "random10_seed0":
        held_indices = np.random.default_rng(seed).choice(
            expected_count, held_out_count, replace=False)
        held_set = set(map(int, held_indices))
        return {
            "seed": int(seed), "trial_count": expected_count,
            "held_out_count": int(held_out_count),
            "trial_order": list(trial_names),
            "held_out_indices": [int(index) for index in held_indices],
            "held_out_trials": [trial_names[int(index)] for index in held_indices],
            "train_trials": [name for index, name in enumerate(trial_names) if index not in held_set],
        }
    if rule != "stratified10_seed0":
        raise PolicyLearningError(f"unsupported held-out rule: {rule}")
    if trial_grades is None or set(trial_grades) != set(trial_names):
        raise PolicyLearningError("stratified split requires one grade for every trial")
    grade_order = ("Best", "Okay", "Worse")
    unknown = sorted(set(trial_grades.values()) - set(grade_order))
    if unknown:
        raise PolicyLearningError(f"unsupported trial grades: {unknown}")
    groups = {grade: [name for name in trial_names if trial_grades[name] == grade]
              for grade in grade_order}
    nonempty = [grade for grade in grade_order if groups[grade]]
    if held_out_count < len(nonempty):
        raise PolicyLearningError("held-out count cannot give every nonempty grade one trial")
    total = len(trial_names)
    quotas = {grade: held_out_count * len(groups[grade]) / total for grade in grade_order}
    allocations = {grade: int(np.floor(quotas[grade])) for grade in grade_order}
    for grade in nonempty:
        allocations[grade] = max(1, allocations[grade])
    while sum(allocations.values()) > held_out_count:
        candidates = [grade for grade in grade_order if allocations[grade] > (1 if groups[grade] else 0)]
        if not candidates:
            raise PolicyLearningError("cannot satisfy stratified minimum grade allocations")
        grade = max(candidates, key=lambda item: (allocations[item] - quotas[item], -grade_order.index(item)))
        allocations[grade] -= 1
    remainders = {grade: quotas[grade] - np.floor(quotas[grade]) for grade in grade_order}
    for grade in sorted(grade_order, key=lambda item: (-remainders[item], grade_order.index(item))):
        if sum(allocations.values()) >= held_out_count:
            break
        if allocations[grade] < len(groups[grade]):
            allocations[grade] += 1
    while sum(allocations.values()) < held_out_count:
        candidates = [grade for grade in grade_order if allocations[grade] < len(groups[grade])]
        if not candidates:
            raise PolicyLearningError("cannot allocate requested held-out trials")
        grade = max(candidates, key=lambda item: (quotas[item] - allocations[item], -grade_order.index(item)))
        allocations[grade] += 1

    rng = np.random.default_rng(seed)
    held_by_grade = {
        grade: [str(value) for value in rng.choice(groups[grade], allocations[grade], replace=False)]
        if allocations[grade] else []
        for grade in grade_order
    }
    held_out = [name for grade in grade_order for name in held_by_grade[grade]]
    held_set = set(held_out)
    indices = {name: index for index, name in enumerate(trial_names)}
    return {
        "seed": int(seed), "trial_count": expected_count,
        "held_out_count": int(held_out_count),
        "held_out_rule": rule,
        "trial_order": list(trial_names),
        "held_out_indices": [indices[name] for name in held_out],
        "held_out_trials": held_out,
        "train_trials": [name for name in trial_names if name not in held_set],
        "grade_counts": {
            grade: {
                "trial_count": len(groups[grade]),
                "train_count": len(groups[grade]) - allocations[grade],
                "held_out_count": allocations[grade],
                "train_trials": [name for name in groups[grade] if name not in held_set],
                "held_out_trials": held_by_grade[grade],
            }
            for grade in grade_order
        },
    }


def run_split() -> dict:
    started = time.perf_counter()
    manifest, manifest_sha256 = load_manifest()
    trial_names = sorted(manifest["trials"])
    config = {"seed": SPLIT_SEED, "trial_count": EXPECTED_TRIAL_COUNT,
              "held_out_count": HELD_OUT_COUNT, "trial_order": trial_names}
    grades_sha256 = None
    grades = None
    if HELD_OUT_RULE == "stratified10_seed0":
        if not TRIAL_GRADES_PATH.is_file():
            raise PolicyLearningError(f"trial grade manifest is missing: {TRIAL_GRADES_PATH}")
        grades_doc = read_json(TRIAL_GRADES_PATH)
        all_grades = grades_doc.get("grades")
        if not isinstance(all_grades, dict):
            raise PolicyLearningError("trial grade manifest has no grades mapping")
        missing_grades = sorted(set(trial_names) - set(all_grades))
        if missing_grades:
            raise PolicyLearningError(f"eligible trials are missing grades: {missing_grades}")
        grades = {trial: all_grades[trial] for trial in trial_names}
        excluded_grade_trials = []
        if BOOST_DATASET == "gray":
            expected_ignored = sorted(GRAY_EXCLUDED_TRIALS)
            if set(all_grades) != set(trial_names) or grades_doc.get("ignored_missing_trials") != expected_ignored:
                raise PolicyLearningError(
                    "gray grade manifest must contain eligible trials only and list missing folders separately"
                )
            excluded_grade_trials = expected_ignored
        if grades_doc.get("csv_sha256") != sha256_file(DATA_ROOT / "trial_quality_metadata.csv"):
            raise PolicyLearningError("trial grade CSV hash differs from trial_grades.json")
        grades_sha256 = sha256_file(TRIAL_GRADES_PATH)
        config.update({"held_out_rule": HELD_OUT_RULE, "trial_grades_sha256": grades_sha256})
        if BOOST_DATASET == "gray":
            config["excluded_gray_trials"] = excluded_grade_trials
    config_sha256 = sha256_json(config)
    output = OUTPUT_ROOT / "split.json"
    outputs = [output]
    if validate_done("split", manifest_sha256, config_sha256, outputs):
        return {"stage": "split", "skipped": True, "split_sha256": sha256_file(output)}
    value = make_split(trial_names, trial_grades=grades)
    if BOOST_DATASET == "gray":
        value["excluded_gray_trials"] = excluded_grade_trials
    value.update({"inputs_manifest_sha256": manifest_sha256,
                  "configuration_sha256": config_sha256})
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json_once(output, value)
    result = {"stage": "split", "skipped": False, "trial_count": len(trial_names),
              "train_count": len(value["train_trials"]), "held_out_count": len(value["held_out_trials"]),
              "held_out_trials": value["held_out_trials"],
              "seconds": time.perf_counter() - started}
    return finish_stage("split", manifest_sha256, config_sha256, outputs, result)
