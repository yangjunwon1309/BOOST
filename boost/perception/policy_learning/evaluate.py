from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from boost.perception.object_pose_graph.common import configure_worker_threads
from boost.perception.image_graph_theia_t.graph import _r6_to_matrix

from .common import (
    OUTPUT_ROOT, PolicyLearningError, finish_stage, load_manifest, read_json,
    sha256_file, sha256_json, validate_done, write_json_once,
)
from .dataset import ROWS_PATH
from .flow_model import flow_sample
from .graph_train import GRAPH_TRAIN_DIR
from .ik import G1Dex1Model
from .labels import _query_targets
from .runtime import load_flow_checkpoint


EVAL_DIR = OUTPUT_ROOT / "eval"
CHECKPOINTS = (25_000, 50_000, 75_000, 100_000)
EVAL_BATCH = 512
IK_WORKERS = 4


def _input_sha(manifest_sha: str) -> str:
    paths = [
        OUTPUT_ROOT / "split.json", ROWS_PATH, OUTPUT_ROOT / "norm.npz",
        OUTPUT_ROOT / "labels" / "summary.json", GRAPH_TRAIN_DIR / "tau_kappa.json",
        GRAPH_TRAIN_DIR / "nodes.npz", GRAPH_TRAIN_DIR / "features.npy",
        GRAPH_TRAIN_DIR / "node_cost.npy",
    ]
    paths.extend(OUTPUT_ROOT / policy / f"ema_{step}.pt" for policy in ("bc", "gc") for step in CHECKPOINTS)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"evaluation inputs are missing: {missing}")
    return sha256_json({
        "inputs_manifest_sha256": manifest_sha,
        "artifacts": {str(path): sha256_file(path) for path in paths},
    })


def _ik_chunk(task: tuple[np.ndarray, np.ndarray]) -> dict:
    configure_worker_threads()
    q_values, transforms = task
    model = G1Dex1Model()
    results = np.empty((len(q_values), 7), dtype=np.float64)
    failed = np.zeros(len(q_values), dtype=bool)
    for index, (q_now, target) in enumerate(zip(q_values, transforms)):
        solution = model.ik_right_arm(q_now, target)
        results[index] = solution.q_arm7
        failed[index] = solution.failed
    return {"q_arm": results, "failed": failed}


def _solve_ik(q_values: np.ndarray, transforms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(q_values) != len(transforms):
        raise ValueError("IK q/target lengths differ")
    if not len(q_values):
        return np.empty((0, 7), dtype=np.float64), np.empty(0, dtype=bool)
    chunks = [ids for ids in np.array_split(np.arange(len(q_values)), min(IK_WORKERS, len(q_values))) if len(ids)]
    tasks = [(q_values[ids], transforms[ids]) for ids in chunks]
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=multiprocessing.get_context("fork")) as pool:
        parts = list(pool.map(_ik_chunk, tasks, chunksize=1))
    return (np.concatenate([part["q_arm"] for part in parts]),
            np.concatenate([part["failed"] for part in parts]))


def _matrix(p: np.ndarray, r6: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = _r6_to_matrix(r6)
    result[:3, 3] = p
    return result


def _transform_error(goal: np.ndarray, actual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    position = np.linalg.norm(goal[:, :3, 3] - actual[:, :3, 3], axis=1) * 1000.0
    rotation = np.asarray([
        np.degrees(Rotation.from_matrix(g[:3, :3].T @ a[:3, :3]).magnitude())
        for g, a in zip(goal, actual)
    ], dtype=np.float64)
    return position, rotation


def _error_metrics(action_errors: np.ndarray) -> dict:
    if not len(action_errors):
        return {"count": 0, "right_arm_joint_rmse_rad": [None] * 7,
                "right_arm_rmse_rad_mean": None, "dex1_gripper_rmse_rad": None}
    per_joint = np.sqrt(np.mean(np.square(action_errors[:, :7]), axis=0))
    return {
        "count": int(len(action_errors)),
        "right_arm_joint_rmse_rad": per_joint.astype(float).tolist(),
        "right_arm_rmse_rad_mean": float(np.mean(per_joint)),
        "dex1_gripper_rmse_rad": float(np.sqrt(np.mean(np.square(action_errors[:, 7])))),
    }


def _phase_action_metrics(errors: np.ndarray, phases: np.ndarray) -> dict:
    return {str(phase): _error_metrics(errors[phases == phase]) for phase in (0, 1, 2)}


def _array_summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"p50": None, "p90": None, "max": None}
    return {"p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)), "max": float(np.max(values))}


def _goal_metrics(data: dict, decision: np.ndarray, future: np.ndarray,
                  z_raw: np.ndarray) -> dict:
    if not len(decision):
        raise PolicyLearningError("no held-out GC decision transitions available")
    current_t = np.asarray([_matrix(data["hand_p"][row], data["hand_r6"][row]) for row in decision])
    future_t = np.asarray([_matrix(data["hand_p"][row], data["hand_r6"][row]) for row in future])
    delta = np.repeat(np.eye(4, dtype=np.float64)[None], len(decision), axis=0)
    delta[:, :3, :3] = Rotation.from_rotvec(z_raw[:, 3:6]).as_matrix()
    delta[:, :3, 3] = z_raw[:, :3]
    targets = current_t @ delta
    pos_error, rot_error = _transform_error(targets, future_t)
    q_goal, ik_failed = _solve_ik(data["q29"][decision].astype(np.float64), targets)
    arm_error = q_goal - data["arm_command"][future].astype(np.float64)
    arm_rmse = np.sqrt(np.mean(np.square(arm_error), axis=0))
    grip_error = z_raw[:, 6] - data["actions"][future, 7]
    return {
        "count": int(len(decision)),
        "ee_target_position_error_mm": _array_summary(pos_error),
        "ee_target_rotation_error_deg": _array_summary(rot_error),
        "ik_goal_right_arm_joint_rmse_rad": arm_rmse.astype(float).tolist(),
        "ik_goal_right_arm_rmse_rad_mean": float(np.mean(arm_rmse)),
        "gripper_goal_rmse_rad": float(np.sqrt(np.mean(np.square(grip_error)))),
        "ik_failure_rate": float(np.mean(ik_failed)),
        "by_phase": {
            str(phase): {
                "count": int(np.count_nonzero(data["phase"][decision] == phase)),
                "ee_target_position_error_mm": _array_summary(pos_error[data["phase"][decision] == phase]),
                "ee_target_rotation_error_deg": _array_summary(rot_error[data["phase"][decision] == phase]),
                "ik_goal_right_arm_joint_rmse_rad": (
                    np.sqrt(np.mean(np.square(arm_error[data["phase"][decision] == phase]), axis=0)).astype(float).tolist()
                    if np.any(data["phase"][decision] == phase) else [None] * 7
                ),
                "gripper_goal_rmse_rad": (
                    float(np.sqrt(np.mean(np.square(grip_error[data["phase"][decision] == phase]))))
                    if np.any(data["phase"][decision] == phase) else None
                ),
                "ik_failure_rate": (
                    float(np.mean(ik_failed[data["phase"][decision] == phase]))
                    if np.any(data["phase"][decision] == phase) else None
                ),
            } for phase in (0, 1, 2)
        },
    }


def _sample_model(model, condition: np.ndarray, device: torch.device) -> np.ndarray:
    outputs = []
    with torch.no_grad():
        for lo in range(0, len(condition), EVAL_BATCH):
            batch = torch.as_tensor(condition[lo:lo + EVAL_BATCH], dtype=torch.float32, device=device)
            outputs.append(flow_sample(model, batch, steps=10).cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0, model.action_dim), dtype=np.float32)


def run_evaluation() -> dict:
    started = time.perf_counter()
    _manifest, manifest_sha = load_manifest()
    input_sha = _input_sha(manifest_sha)
    config = {
        "held_out_trial_count": 10, "checkpoint_steps": list(CHECKPOINTS),
        "decision_rows": "raw_row_index mod 5 equals zero and exact same-trial row+5 exists",
        "flow_sampling": "epsilon=0, Euler 10 steps", "ik_workers_max": IK_WORKERS,
        "phase_ids": {"0": "pre-grasp", "1": "grasping", "2": "post-release"},
    }
    config_sha = sha256_json(config)
    output_names = ["ik_lower_bound.json", "teacher_map.json", "teacher_highest_weight_node.json"]
    output_names.extend(f"bc_ema_{step}.json" for step in CHECKPOINTS)
    output_names.extend(f"gc_ema_{step}.json" for step in CHECKPOINTS)
    output_names.append("summary.json")
    outputs = [EVAL_DIR / name for name in output_names]
    if validate_done("evaluation", input_sha, config_sha, outputs):
        done = read_json(OUTPUT_ROOT / "evaluation.done.json")
        return {"stage": "evaluation", "skipped": True, **done.get("result", {})}
    if not torch.cuda.is_available():
        raise PolicyLearningError("offline flow evaluation requires CUDA")
    torch.set_num_threads(1)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    with np.load(ROWS_PATH, allow_pickle=False) as source, np.load(OUTPUT_ROOT / "norm.npz", allow_pickle=False) as norm_file:
        data = {name: source[name].copy() for name in (
            "states", "actions", "q29", "arm_command", "hand_p", "hand_r6",
            "row_trial", "row_ids", "phase", "trial_names", "zhat_raw", "mprev",
            "image_features", "node_z_raw", "node_z_valid", "node_trial", "node_row",
        )}
        norm = {name: norm_file[name].copy() for name in (
            "state_mean", "state_std", "action_mean", "action_std", "z_mean", "z_std")}
        held_names = set(read_json(OUTPUT_ROOT / "split.json")["held_out_trials"])
        held_mask = np.asarray([str(data["trial_names"][int(tid)]) in held_names for tid in data["row_trial"]])
        held_global = np.flatnonzero(held_mask)
        held_set = set(map(int, held_global))
        row_lookup = {(int(tid), int(row)): idx for idx, (tid, row) in enumerate(zip(data["row_trial"], data["row_ids"]))}
        transitions = [(idx, row_lookup.get((int(data["row_trial"][idx]), int(data["row_ids"][idx]) + 5)))
                       for idx in held_global]
        transitions = [(idx, nxt) for idx, nxt in transitions if nxt is not None and int(nxt) in held_set]
        if not transitions:
            raise PolicyLearningError("held-out trials have no exact row+5 transitions")
        lower_current = np.asarray([item[0] for item in transitions], dtype=np.int64)
        lower_future = np.asarray([item[1] for item in transitions], dtype=np.int64)
        decisions = np.asarray([
            idx for idx, nxt in transitions if int(data["row_ids"][idx]) % 5 == 0
        ], dtype=np.int64)
        future_lookup = np.asarray([
            row_lookup[(int(data["row_trial"][idx]), int(data["row_ids"][idx]) + 5)]
            for idx in decisions
        ], dtype=np.int64)
        if not len(decisions):
            raise PolicyLearningError("held-out trials have no row-mod-5 GC transitions")
        held_local = {int(index): local for local, index in enumerate(held_global)}
        decision_held_local = np.asarray([held_local[int(index)] for index in decisions], dtype=np.int64)
        z_mean, z_std = norm["z_mean"], norm["z_std"]
        held_states = data["states"][held_global].astype(np.float32)
        actions_held = data["actions"][held_global].astype(np.float32)
        phases_held = data["phase"][held_global].astype(np.uint8)

        # P4 teacher targets query the train-only graph for every held-out linked row.
        graph_summary = read_json(GRAPH_TRAIN_DIR / "tau_kappa.json")
        tau = float(graph_summary["tau_kappa"]["tau_cross_trial_16th_neighbor_p90"])
        kappa = float(graph_summary["tau_kappa"]["kappa_median_5_over_f_delta_5"])
        kappa_z = float(read_json(OUTPUT_ROOT / "labels" / "summary.json")["kappa_z"])
        with np.load(GRAPH_TRAIN_DIR / "nodes.npz", allow_pickle=False) as node_file:
            graph_nodes = {name: node_file[name].copy() for name in node_file.files}
        graph_features = np.load(GRAPH_TRAIN_DIR / "features.npy", allow_pickle=False)
        node_cost = np.load(GRAPH_TRAIN_DIR / "node_cost.npy", allow_pickle=False).astype(np.float64)
        graph_node_trial = graph_nodes["trial"].astype(np.int32)
        graph_node_row = graph_nodes["row"].astype(np.int64)
        graph_global_ids = graph_nodes["source_global_node_id"].astype(np.int64)
        graph_node_z = data["node_z_raw"][graph_global_ids].astype(np.float32)
        graph_node_valid = data["node_z_valid"][graph_global_ids].astype(bool)
        held_query_trial = np.full(len(held_global), -1, dtype=np.int32)
        held_zhat = data["zhat_raw"][held_global].astype(np.float32)
        held_mprev = data["mprev"][held_global].astype(np.uint8)
        held_zhat_norm = np.where(held_mprev[:, None] > 0,
                                  (held_zhat - z_mean) / z_std, 0.0).astype(np.float32)
        teacher = _query_targets(
            data["image_features"][held_global].astype(np.float32), held_query_trial,
            held_zhat_norm, held_mprev, graph_features, graph_node_trial, graph_node_row,
            graph_node_z, graph_node_valid, node_cost, tau, kappa, kappa_z,
            z_mean, z_std, device,
        )
        coverage = teacher["coverage"]
        teacher_map = teacher["map_target"][decision_held_local] * z_std + z_mean
        node_slots = np.argmax(teacher["weights"][decision_held_local, :16], axis=1)
        teacher_node = teacher["goals"][decision_held_local, node_slots] * z_std + z_mean

    kinematics = G1Dex1Model()
    lower_targets = np.asarray([
        _matrix(data["hand_p"][idx], data["hand_r6"][idx]) for idx in lower_future
    ], dtype=np.float64)
    lower_q, lower_failed = _solve_ik(data["q29"][lower_current].astype(np.float64), lower_targets)
    lower_action_error = lower_q - data["arm_command"][lower_future].astype(np.float64)
    lower_rmse = np.sqrt(np.mean(np.square(lower_action_error), axis=0))
    lower_record = {
        "count": int(len(lower_current)),
        "right_arm_joint_rmse_rad": lower_rmse.astype(float).tolist(),
        "right_arm_rmse_rad_mean": float(np.mean(lower_rmse)),
        "ik_failure_rate": float(np.mean(lower_failed)),
        "by_phase": {},
    }
    for phase in (0, 1, 2):
        keep = data["phase"][lower_current] == phase
        values = lower_action_error[keep]
        rmse = np.sqrt(np.mean(np.square(values), axis=0)) if len(values) else None
        lower_record["by_phase"][str(phase)] = {
            "count": int(keep.sum()), "right_arm_joint_rmse_rad": rmse.astype(float).tolist() if rmse is not None else [None] * 7,
            "right_arm_rmse_rad_mean": float(np.mean(rmse)) if rmse is not None else None,
            "ik_failure_rate": float(np.mean(lower_failed[keep])) if len(values) else None,
        }

    teacher_map_record = _goal_metrics(data, decisions, future_lookup, teacher_map)
    teacher_node_record = _goal_metrics(data, decisions, future_lookup, teacher_node)
    teacher_record = {
        "stage": "teacher_reference", "held_out_row_count": int(len(held_global)),
        "candidate_coverage_fraction": float(np.mean(coverage)),
        "candidate_coverage_by_phase": {
            str(phase): (float(np.mean(coverage[phases_held == phase]))
                         if np.any(phases_held == phase) else None)
            for phase in (0, 1, 2)
        },
        "map_goal": teacher_map_record,
        "highest_weight_node_goal": teacher_node_record,
    }

    bc_records = {}
    gc_records = {}
    for step in CHECKPOINTS:
        bc_model = load_flow_checkpoint("bc", step, device)
        bc_normalized = _sample_model(bc_model, held_states, device)
        bc_actions = bc_normalized * norm["action_std"] + norm["action_mean"]
        bc_actions[:, :7] = np.clip(bc_actions[:, :7], kinematics.arm_lower, kinematics.arm_upper)
        per_row_errors = bc_actions - actions_held
        future_local = np.asarray([held_local[int(idx)] for idx in future_lookup], dtype=np.int64)
        future_action_errors = bc_actions[future_local] - data["actions"][future_lookup]
        bc_record = {
            "stage": "BC_eval", "checkpoint": step,
            "per_row": _error_metrics(per_row_errors),
            "per_row_by_phase": _phase_action_metrics(per_row_errors, phases_held),
            "five_row_future_action": _error_metrics(future_action_errors),
            "five_row_future_by_decision_phase": _phase_action_metrics(
                future_action_errors, data["phase"][decisions]),
        }
        bc_records[str(step)] = bc_record
        del bc_model

        gc_model = load_flow_checkpoint("gc", step, device)
        zhat_norm = held_zhat_norm[decision_held_local]
        mprev_decision = held_mprev[decision_held_local].astype(np.float32)
        gc_condition = np.concatenate((
            data["states"][decisions].astype(np.float32),
            zhat_norm * mprev_decision[:, None], mprev_decision[:, None],
        ), axis=1)
        predicted_z_norm = _sample_model(gc_model, gc_condition, device)
        predicted_z = predicted_z_norm * z_std + z_mean
        gc_records[str(step)] = {
            "stage": "GC_eval", "checkpoint": step,
            "policy_goal": _goal_metrics(data, decisions, future_lookup, predicted_z),
            "candidate_coverage_fraction_all_heldout_rows": float(np.mean(coverage)),
        }
        del gc_model

    summary = {
        "stage": "evaluation", "skipped": False,
        "held_out_trials": sorted(held_names), "held_out_row_count": int(len(held_global)),
        "held_out_transition_count": int(len(lower_current)),
        "held_out_gc_decision_count": int(len(decisions)),
        "phase_ids": config["phase_ids"],
        "teacher_candidate_coverage_fraction": float(np.mean(coverage)),
        "teacher_candidate_coverage_by_phase": teacher_record["candidate_coverage_by_phase"],
        "seconds": time.perf_counter() - started,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=False)
    write_json_once(EVAL_DIR / "ik_lower_bound.json", lower_record)
    write_json_once(EVAL_DIR / "teacher_map.json", teacher_map_record)
    write_json_once(EVAL_DIR / "teacher_highest_weight_node.json", teacher_node_record)
    for step in CHECKPOINTS:
        write_json_once(EVAL_DIR / f"bc_ema_{step}.json", bc_records[str(step)])
        write_json_once(EVAL_DIR / f"gc_ema_{step}.json", gc_records[str(step)])
    write_json_once(EVAL_DIR / "summary.json", summary)
    return finish_stage("evaluation", input_sha, config_sha, outputs, summary)

