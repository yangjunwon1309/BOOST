from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from boost.perception.dataset_config import ANALYSIS_ROOT
from boost.perception.image_graph_theia_t.common import DATA_ROOT as TRIAL_ROOT, OUTPUT_ROOT as IMAGE_ROOT

from .common import GRAPH_ROOT, OUTPUT_ROOT as V1_ROOT, PolicyLearningError, read_json, sha256_file, sha256_json, write_json_once
from .ik import G1Dex1Model
from .v2_absolute import absolute_pose_errors, percentile_summary, transform_from_absolute
from .v2_common import V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import NORM_PATH, ROWS_PATH
from .v2_evaluate_abs import _real_observation
from .v2_runtime import gc_abs_act


CHECK_DIR = ANALYSIS_ROOT / "gc_abs_fullE_check"
OLD_CHECKPOINT = V2_ROOT / "gc_abs/ema_100000.pt"
NEW_CHECKPOINT = V2_ROOT / "gc_abs_fullE/ema_100000.pt"
SUMMARY_PATH = CHECK_DIR / "summary.json"


def _phase_record(data: dict, decision: np.ndarray, goal: np.ndarray,
                  ik_failed: np.ndarray, close: np.ndarray) -> dict:
    position_mm, rotation_deg = absolute_pose_errors(
        goal, data["hand_p"][decision], data["hand_r6"][decision]
    )
    result = {
        "count": int(len(decision)),
        "position_advance_mm": percentile_summary(position_mm),
        "rotation_advance_deg": percentile_summary(rotation_deg),
        "ik_failure_rate": float(np.mean(ik_failed)),
        "grip_closed_ratio": float(np.mean(close)),
        "by_phase": {},
    }
    for phase in (0, 1, 2):
        keep = data["phase"][decision] == phase
        result["by_phase"][str(phase)] = {
            "count": int(keep.sum()),
            "position_advance_mm": percentile_summary(position_mm[keep]),
            "rotation_advance_deg": percentile_summary(rotation_deg[keep]),
            "ik_failure_rate": float(np.mean(ik_failed[keep])) if np.any(keep) else None,
            "grip_closed_ratio": float(np.mean(close[keep])) if np.any(keep) else None,
        }
    return result


def _trial_thresholds(trials: list[str]) -> dict[str, float]:
    summary = read_json(ANALYSIS_ROOT / "grasp_rule/summary.json")
    per_trial = summary.get("per_trial", {})
    thresholds = {}
    for trial in trials:
        value = per_trial.get(trial, {}).get("arms", {}).get("right", {}).get("theta")
        if value is None or not np.isfinite(float(value)):
            raise PolicyLearningError(f"fullE check has no finite right Dex1 threshold for {trial}")
        thresholds[trial] = float(value)
    return thresholds


def _input_paths() -> list[Path]:
    split = read_json(V1_ROOT / "split.json")
    held_trials = [str(value) for value in split["held_out_trials"]]
    paths = [
        ROWS_PATH, NORM_PATH, V1_ROOT / "split.json", GRAPH_ROOT / "graph/time_align.json",
        ANALYSIS_ROOT / "grasp_rule/summary.json",
        V2_ROOT / "state.done.json", V2_ROOT / "labels_abs_fullE.done.json",
        V2_ROOT / "gc_abs_fullE.done.json", V2_ROOT / "gc_abs_fullE/summary.json",
        V2_ROOT / "gc_abs/summary.json", V2_ROOT / "gc_abs.done.json",
        OLD_CHECKPOINT, NEW_CHECKPOINT,
        *(GRAPH_ROOT / "graph" / f"pca_{camera}.npz" for camera in ("head", "right_wrist")),
        *(GRAPH_ROOT / "emb" / f"{trial}.npz" for trial in held_trials),
        *(TRIAL_ROOT / trial / "images_index.csv" for trial in held_trials),
    ]
    return paths


def run_v2_fullE_check() -> dict:
    started = time.perf_counter()
    input_hashes, input_sha = stage_hash(_input_paths())
    split = read_json(V1_ROOT / "split.json")
    config = {
        "stage": "fullE_check", "held_out_trial_count": len(split["held_out_trials"]),
        "decision_rule": "same as eval_real: held-out exact same-trial row+5 transitions with row_id % 5 == 0",
        "observations": "eval_real _real_observation; recorded pooled Theia, raw calibration; stored zhat/mprev",
        "policies": {
            "gc_abs": str(OLD_CHECKPOINT), "gc_abs_fullE": str(NEW_CHECKPOINT),
        },
        "data_baseline": "row+5 hand_p, hand_r6, actions[:,7]",
        "metrics": ["target advance p50/p90", "ik_right_arm failure rate", "trial theta grip-closed ratio"],
        "phase": {"0": "pre-grasp", "1": "grasping", "2": "post-release"},
        "calibration": "raw", "flow_sampling": "gc_abs_act default epsilon=0, Euler 10",
    }
    config_sha = sha256_json(config)
    done = validate_stage("fullE_check", input_sha, config_sha, [SUMMARY_PATH])
    if done is not None:
        return {"stage": "fullE_check", "skipped": True, **done["result"]}

    if torch.cuda.is_available():
        torch.set_num_threads(1)
    else:
        torch.set_num_threads(1)
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        data = {name: saved[name].copy() for name in (
            "state_raw", "actions", "q29", "arm_command", "hand_p", "hand_r6",
            "row_trial", "row_ids", "row_times_ns", "phase", "trial_names", "zhat_raw", "mprev",
        )}
    time_align = read_json(GRAPH_ROOT / "graph/time_align.json")
    trial_names = data["trial_names"].astype(str)
    row_names = trial_names[data["row_trial"].astype(np.int64)]
    held_trials = np.asarray(split["held_out_trials"]).astype(str)
    held_rows = np.flatnonzero(np.isin(row_names, held_trials))
    held_set = set(map(int, held_rows))
    row_lookup = {(int(tid), int(row)): index for index, (tid, row) in
                  enumerate(zip(data["row_trial"], data["row_ids"]))}
    decisions, futures = [], []
    for current in held_rows:
        future = row_lookup.get((int(data["row_trial"][current]), int(data["row_ids"][current]) + 5))
        if future is not None and future in held_set and int(data["row_ids"][current]) % 5 == 0:
            decisions.append(int(current))
            futures.append(int(future))
    decision = np.asarray(decisions, dtype=np.int64)
    future = np.asarray(futures, dtype=np.int64)
    if not len(decision):
        raise PolicyLearningError("fullE check has no held-out row-mod-5 decision transitions")
    thresholds = _trial_thresholds(held_trials.tolist())
    theta = np.asarray([thresholds[row_names[index]] for index in decision], dtype=np.float64)

    data_goals = np.concatenate((data["hand_p"][future], data["hand_r6"][future],
                                 data["actions"][future, 7:8]), axis=1).astype(np.float32)
    data_kin = G1Dex1Model()
    data_ik = np.zeros(len(decision), dtype=bool)
    data_transforms = transform_from_absolute(data_goals)
    for index in range(len(decision)):
        solution = data_kin.ik_right_arm(data["q29"][decision[index]].astype(np.float64),
                                         data_transforms[index])
        data_ik[index] = bool(solution.failed)
    data_closed = data_goals[:, 9] < theta
    data_record = _phase_record(data, decision, data_goals, data_ik, data_closed)

    policy_records = {}
    for name, checkpoint in (("gc_abs", OLD_CHECKPOINT), ("gc_abs_fullE", NEW_CHECKPOINT)):
        goals = np.empty((len(decision), 10), dtype=np.float32)
        failures = np.empty(len(decision), dtype=bool)
        for position, row in enumerate(decision):
            observation = _real_observation(int(row), data, time_align)
            result = gc_abs_act(
                observation,
                {
                    "q_now29": data["q29"][row],
                    "zhat_raw": data["zhat_raw"][row],
                    "mprev": int(data["mprev"][row]),
                    "current_command_arm": data["arm_command"][row],
                },
                calibration="raw", checkpoint_path=checkpoint,
            )
            goals[position] = result["absolute_goal"]
            failures[position] = bool(result["ik_failed"])
        policy_records[name] = _phase_record(data, decision, goals, failures, goals[:, 9] < theta)

    summary = {
        "stage": "fullE_check", "held_out_trials": held_trials.tolist(),
        "decision_count": int(len(decision)), "phase_counts": {
            str(phase): int(np.count_nonzero(data["phase"][decision] == phase)) for phase in (0, 1, 2)
        },
        "grip_threshold_rad_by_trial": thresholds,
        "data_row_plus_5": data_record,
        "policies": policy_records,
        "checkpoint_sha256": {
            "gc_abs": sha256_file(OLD_CHECKPOINT),
            "gc_abs_fullE": sha256_file(NEW_CHECKPOINT),
        },
        "input_hashes": input_hashes,
        "seconds": time.perf_counter() - started,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "hard_checks": {
            "at_least_one_decision_each_phase": all(
                np.any(data["phase"][decision] == phase) for phase in (0, 1, 2)
            ),
            "finite_policy_goals": all(
                np.all(np.isfinite(record["position_advance_mm"][key]))
                for record in policy_records.values() for key in ("p50", "p90")
            ),
        },
    }
    if not all(summary["hard_checks"].values()):
        raise PolicyLearningError(f"fullE check hard checks failed: {summary['hard_checks']}")
    write_json_once(SUMMARY_PATH, summary)
    return finish_stage("fullE_check", input_sha, config_sha, [SUMMARY_PATH], summary)
