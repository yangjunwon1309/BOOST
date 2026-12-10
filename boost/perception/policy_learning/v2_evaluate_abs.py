from __future__ import annotations

import time

import numpy as np
import torch

from boost.perception.image_graph_theia_t.common import DATA_ROOT as TRIAL_ROOT, OUTPUT_ROOT as IMAGE_ROOT
from boost.perception.image_graph_theia_t.graph_right import _link_rows

from .common import GRAPH_ROOT, OUTPUT_ROOT as V1_ROOT, PolicyLearningError, read_json, sha256_json, write_json_once
from .evaluate import (
    CHECKPOINTS, _error_metrics, _matrix, _phase_action_metrics,
    _sample_model, _solve_ik,
)
from .flow_model import ConditionalFlowVectorField
from .graph_train import GRAPH_TRAIN_DIR
from .v2_absolute import absolute_pose_errors, node_absolute_targets, percentile_summary, transform_from_absolute
from .v2_common import V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import NORM_PATH, ROWS_PATH
from .v2_labels import ALPHA, CANDIDATES, _v2_targets
from .v2_runtime import _raw_mode_equivalence_check, gc_abs_act


DUAL_ROOT = V1_ROOT / "dual_nolw"
EVAL_DIR = V2_ROOT / "eval"


def _input_paths() -> list:
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        trials = saved["trial_names"].astype(str).tolist()
    paths = [
        ROWS_PATH, NORM_PATH, V2_ROOT / "state.done.json",
        V2_ROOT / "bc/summary.json", V2_ROOT / "gc_abs/summary.json",
        V2_ROOT / "labels_abs/summary.json", V2_ROOT / "labels_abs.done.json",
        V1_ROOT / "split.json", V1_ROOT / "data/rows.npz", V1_ROOT / "labels/summary.json",
        GRAPH_TRAIN_DIR / "nodes.npz", GRAPH_TRAIN_DIR / "node_cost.npy",
        DUAL_ROOT / "align/features_rows.npy", DUAL_ROOT / "align/graph/features.npy",
        DUAL_ROOT / "align/graph/D_raw.npy", DUAL_ROOT / "align/graph/D.npy",
        DUAL_ROOT / "align/graph/tau_kappa.json", DUAL_ROOT / "pca/graph/features.npy",
        DUAL_ROOT / "pca/graph/D_raw.npy", DUAL_ROOT / "pca/graph/D.npy",
        DUAL_ROOT / "a1.5/graph/done.json", V2_ROOT / "bc_training.done.json",
        V2_ROOT / "gc_abs.done.json",
    ]
    paths.extend(V2_ROOT / "bc" / f"ema_{step}.pt" for step in CHECKPOINTS)
    paths.extend(V2_ROOT / "gc_abs" / f"ema_{step}.pt" for step in CHECKPOINTS)
    paths.extend((
        GRAPH_ROOT / "graph/nodes.npz", GRAPH_ROOT / "graph/time_align.json",
        *(GRAPH_ROOT / "graph" / f"pca_{camera}.npz" for camera in ("head", "right_wrist")),
        *(GRAPH_ROOT / "emb" / f"{trial}.npz" for trial in trials),
        *(TRIAL_ROOT / trial / "images_index.csv" for trial in trials),
    ))
    return paths


def _load_checkpoint(policy: str, step: int, device: torch.device) -> ConditionalFlowVectorField:
    action_dim = 8 if policy == "bc" else 10
    model = ConditionalFlowVectorField(156 if policy == "bc" else 164, action_dim).to(device)
    path = V2_ROOT / policy / f"ema_{step}.pt"
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
    model.eval()
    return model


def _goal_metrics_abs(data: dict, decision: np.ndarray, future: np.ndarray,
                      goal: np.ndarray) -> dict:
    target = np.asarray(goal, dtype=np.float64)
    transforms = transform_from_absolute(target)
    pos_error, rot_error = absolute_pose_errors(
        target, data["hand_p"][future], data["hand_r6"][future])
    q_goal, ik_failed = _solve_ik(data["q29"][decision].astype(np.float64), transforms)
    arm_error = q_goal - data["arm_command"][future].astype(np.float64)
    grip_error = target[:, 9] - data["actions"][future, 7]
    arm_joint = np.sqrt(np.mean(np.square(arm_error), axis=0))
    record = {
        "count": int(len(decision)),
        "ee_target_position_error_mm": percentile_summary(pos_error),
        "ee_target_rotation_error_deg": percentile_summary(rot_error),
        "gripper_goal_rmse_rad": float(np.sqrt(np.mean(np.square(grip_error)))),
        "ik_goal_right_arm_joint_rmse_rad": arm_joint.astype(float).tolist(),
        "ik_goal_right_arm_rmse_rad_mean": float(np.mean(arm_joint)),
        "ik_failure_rate": float(np.mean(ik_failed)), "by_phase": {},
    }
    for phase in (0, 1, 2):
        keep = data["phase"][decision] == phase
        arm = np.sqrt(np.mean(np.square(arm_error[keep]), axis=0)) if np.any(keep) else None
        record["by_phase"][str(phase)] = {
            "count": int(keep.sum()),
            "ee_target_position_error_mm": percentile_summary(pos_error[keep]),
            "ee_target_rotation_error_deg": percentile_summary(rot_error[keep]),
            "gripper_goal_rmse_rad": float(np.sqrt(np.mean(np.square(grip_error[keep])))) if np.any(keep) else None,
            "ik_goal_right_arm_joint_rmse_rad": arm.astype(float).tolist() if arm is not None else [None] * 7,
            "ik_goal_right_arm_rmse_rad_mean": float(np.mean(arm)) if arm is not None else None,
            "ik_failure_rate": float(np.mean(ik_failed[keep])) if np.any(keep) else None,
        }
    return record


def _real_observation(global_row: int, data: dict, time_align: dict) -> dict:
    trial_id = int(data["row_trial"][global_row])
    trial = str(data["trial_names"][trial_id])
    timestamp = int(data["row_times_ns"][global_row])
    source = TRIAL_ROOT / trial
    pooled_values = {}
    with np.load(IMAGE_ROOT / "emb" / f"{trial}.npz", allow_pickle=False) as saved:
        for camera, key in (("head", "head_pooled"), ("right_wrist", "right_wrist_pooled")):
            offset = int(time_align["per_trial"][trial][camera]["offset_ns"])
            sequence, valid = _link_rows(
                source, np.asarray([timestamp], dtype=np.int64), camera, offset,
                {"sequence": saved[f"{camera}_frame_sequence"], "features": saved[f"{camera}_pooled"]},
            )
            if not bool(valid[0]):
                raise PolicyLearningError(f"runtime check image link is invalid: {trial}/{camera}/{global_row}")
            seq = int(sequence[0])
            positions = np.flatnonzero(saved[f"{camera}_frame_sequence"].astype(np.int64, copy=False) == seq)
            if len(positions) != 1:
                raise PolicyLearningError(f"runtime check sequence is not unique: {trial}/{camera}/{seq}")
            pooled_values[key] = saved[f"{camera}_pooled"][int(positions[0])].astype(np.float32)
    pooled_values["proprio"] = data["state_raw"][global_row, 128:].astype(np.float32)
    return pooled_values


def run_v2_real_evaluation_abs() -> dict:
    started = time.perf_counter()
    input_hashes, input_sha = stage_hash(_input_paths())
    split = read_json(V1_ROOT / "split.json")
    config = {
        "held_out_trials": len(split["held_out_trials"]), "checkpoints": list(CHECKPOINTS),
        "state_dim": 156, "gc_condition_dim": 164, "gc_action_dim": 10,
        "decision_rule": "raw row index mod 5 == 0 and exact same-trial row+5 exists",
        "candidate_rule": "dual′ alpha=1.5 AND; 64 aligned neighbors; existing v2 fallback retained",
        "ik_workers": 4, "phase": {"0": "pre-grasp", "1": "grasping", "2": "post-release"},
        "flow_sampling": "epsilon=0, Euler 10 steps",
        "absolute_goal": "p, GS(R6), dex1 command from row+5",
    }
    config_sha = sha256_json(config)
    files = ["ik_lower_bound.json", "teacher_map_abs.json", "teacher_highest_weight_node_abs.json"]
    files += [f"bc_ema_{step}.json" for step in CHECKPOINTS]
    files += [f"gc_abs_ema_{step}.json" for step in CHECKPOINTS]
    files += ["summary.json"]
    outputs = [EVAL_DIR / name for name in files]
    done = validate_stage("eval_real", input_sha, config_sha, outputs)
    if done is not None:
        return {"stage": "eval_real", "skipped": True, **done["result"]}

    raw_mode_check = _raw_mode_equivalence_check()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with np.load(ROWS_PATH, allow_pickle=False) as source:
        data = {name: source[name].copy() for name in (
            "states", "state_raw", "actions", "q29", "arm_command", "hand_p", "hand_r6",
            "row_trial", "row_ids", "row_times_ns", "phase", "trial_names", "zhat_raw", "mprev",
            "image_features", "node_z_raw", "node_z_valid", "node_hand_p", "node_hand_r6",
            "node_trial", "node_row", "train_mask",
        )}
    with np.load(NORM_PATH, allow_pickle=False) as source:
        norm = {name: source[name].copy() for name in source.files}
    if norm.get("abs_mean", np.empty(0)).shape != (10,) or norm.get("abs_std", np.empty(0)).shape != (10,):
        raise PolicyLearningError("eval_real requires abs_mean/abs_std with ten values")
    trial_names = data["trial_names"].astype(str)
    row_names = trial_names[data["row_trial"].astype(np.int64)]
    held_rows = np.flatnonzero(np.isin(row_names, np.asarray(split["held_out_trials"]).astype(str)))
    held_set = set(map(int, held_rows))
    lookup = {(int(tid), int(row)): index for index, (tid, row) in
              enumerate(zip(data["row_trial"], data["row_ids"]))}
    transitions = [(index, lookup.get((int(data["row_trial"][index]), int(data["row_ids"][index]) + 5)))
                   for index in held_rows]
    transitions = [(current, future) for current, future in transitions
                   if future is not None and int(future) in held_set]
    if not transitions:
        raise PolicyLearningError("held-out eval has no exact row+5 transitions")
    lower_current = np.asarray([current for current, _ in transitions], dtype=np.int64)
    lower_future = np.asarray([future for _, future in transitions], dtype=np.int64)
    decision_pairs = [(current, future) for current, future in transitions
                      if int(data["row_ids"][current]) % 5 == 0]
    decisions = np.asarray([current for current, _ in decision_pairs], dtype=np.int64)
    future_rows = np.asarray([future for _, future in decision_pairs], dtype=np.int64)
    if not len(decisions):
        raise PolicyLearningError("held-out eval has no row-mod-5 GC decisions")
    held_local = {int(index): local for local, index in enumerate(held_rows)}
    decision_local = np.asarray([held_local[int(index)] for index in decisions], dtype=np.int64)

    with np.load(GRAPH_TRAIN_DIR / "nodes.npz", allow_pickle=False) as source:
        nodes = {name: source[name].copy() for name in source.files}
    a_nodes = np.load(DUAL_ROOT / "align/graph/features.npy", allow_pickle=False).astype(np.float32, copy=False)
    a_rows = np.load(DUAL_ROOT / "align/features_rows.npy", mmap_mode="r", allow_pickle=False)
    a_raw = np.load(DUAL_ROOT / "align/graph/D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
    a_tol = np.load(DUAL_ROOT / "align/graph/D.npy", allow_pickle=False).astype(np.float32, copy=False)
    p_nodes = np.load(DUAL_ROOT / "pca/graph/features.npy", allow_pickle=False).astype(np.float32, copy=False)
    p_raw = np.load(DUAL_ROOT / "pca/graph/D_raw.npy", allow_pickle=False).astype(np.float32, copy=False)
    p_tol = np.load(DUAL_ROOT / "pca/graph/D.npy", allow_pickle=False).astype(np.float32, copy=False)
    node_cost = np.load(DUAL_ROOT / "a1.5/graph/node_cost.npy", allow_pickle=False).astype(np.float64)
    align_info = read_json(DUAL_ROOT / "align/graph/tau_kappa.json")
    kappa_a = float(align_info["tau_kappa"]["kappa_median_5_over_f_delta_5"])
    kappa_z = float(read_json(V1_ROOT / "labels/summary.json")["kappa_z"])
    node_absolute, abs_node_check = node_absolute_targets(data, nodes)
    node_valid = data["node_z_valid"][nodes["source_global_node_id"].astype(np.int64)].astype(bool)
    node_z = data["node_z_raw"][nodes["source_global_node_id"].astype(np.int64)].astype(np.float32)
    targets = _v2_targets(
        a_rows[held_rows].astype(np.float32), data["image_features"][held_rows].astype(np.float32),
        np.full(len(held_rows), -1, dtype=np.int32), data["row_ids"][held_rows].astype(np.int64),
        data["state_raw"][held_rows, 145].astype(np.float64), data["zhat_raw"][held_rows].astype(np.float32),
        data["mprev"][held_rows].astype(np.uint8), a_nodes, p_nodes, nodes, a_raw, a_tol, p_raw, p_tol,
        node_cost, node_z, node_valid, norm["z_mean"].astype(np.float64), norm["z_std"].astype(np.float64),
        kappa_a, kappa_z, device,
    )
    node_abs_norm = ((node_absolute - norm["abs_mean"]) / norm["abs_std"]).astype(np.float32)
    absolute_candidates = node_abs_norm[targets["candidate_ids"]]
    absolute_map_norm = np.einsum("bi,bid->bd", targets["map_weights"], absolute_candidates).astype(np.float32)
    absolute_map = absolute_map_norm * norm["abs_std"] + norm["abs_mean"]
    best_slot = np.argmax(targets["weights"][:, :CANDIDATES], axis=1)
    absolute_node = absolute_candidates[np.arange(len(held_rows)), best_slot] * norm["abs_std"] + norm["abs_mean"]
    coverage = targets["candidate_count_before_fallback"] > 0
    coverage_by_phase = {
        str(phase): (float(np.mean(coverage[data["phase"][held_rows] == phase]))
                     if np.any(data["phase"][held_rows] == phase) else None)
        for phase in (0, 1, 2)
    }
    teacher_map_record = _goal_metrics_abs(data, decisions, future_rows, absolute_map[decision_local])
    teacher_node_record = _goal_metrics_abs(data, decisions, future_rows, absolute_node[decision_local])

    lower_targets = np.asarray([_matrix(data["hand_p"][idx], data["hand_r6"][idx]) for idx in lower_future])
    lower_q, lower_failed = _solve_ik(data["q29"][lower_current].astype(np.float64), lower_targets)
    lower_error = lower_q - data["arm_command"][lower_future].astype(np.float64)
    lower_joint = np.sqrt(np.mean(np.square(lower_error), axis=0))
    lower_record = {
        "count": int(len(lower_current)), "right_arm_joint_rmse_rad": lower_joint.astype(float).tolist(),
        "right_arm_rmse_rad_mean": float(np.mean(lower_joint)), "ik_failure_rate": float(np.mean(lower_failed)),
        "by_phase": {},
    }
    for phase in (0, 1, 2):
        keep = data["phase"][lower_current] == phase
        values = lower_error[keep]
        arm = np.sqrt(np.mean(np.square(values), axis=0)) if len(values) else None
        lower_record["by_phase"][str(phase)] = {
            "count": int(keep.sum()), "right_arm_joint_rmse_rad": arm.astype(float).tolist() if arm is not None else [None] * 7,
            "right_arm_rmse_rad_mean": float(np.mean(arm)) if arm is not None else None,
            "ik_failure_rate": float(np.mean(lower_failed[keep])) if len(values) else None,
        }

    from .ik import G1Dex1Model

    kin = G1Dex1Model()
    bc_records, gc_records = {}, {}
    held_states = data["states"][held_rows].astype(np.float32)
    held_actions = data["actions"][held_rows].astype(np.float32)
    phases = data["phase"][held_rows]
    mprev_decision = data["mprev"][decisions].astype(np.float32)
    zhat_norm = np.where(mprev_decision[:, None] > 0,
                         (data["zhat_raw"][decisions] - norm["z_mean"]) / norm["z_std"], 0.0).astype(np.float32)
    gc_condition = np.concatenate((data["states"][decisions].astype(np.float32),
                                   zhat_norm * mprev_decision[:, None], mprev_decision[:, None]), axis=1)
    gc_predictions = {}
    for step in CHECKPOINTS:
        bc_model = _load_checkpoint("bc", step, device)
        bc_outputs = _sample_model(bc_model, held_states, device)
        bc_actions = bc_outputs * norm["action_std"] + norm["action_mean"]
        bc_actions[:, :7] = np.clip(bc_actions[:, :7], kin.arm_lower, kin.arm_upper)
        all_errors = bc_actions - held_actions
        future_local = np.asarray([held_local[int(index)] for index in future_rows], dtype=np.int64)
        future_errors = bc_actions[future_local] - data["actions"][future_rows]
        bc_records[str(step)] = {
            "checkpoint": step, "per_row": _error_metrics(all_errors),
            "per_row_by_phase": _phase_action_metrics(all_errors, phases),
            "five_row_future_action": _error_metrics(future_errors),
            "five_row_future_by_decision_phase": _phase_action_metrics(future_errors, data["phase"][decisions]),
        }
        del bc_model

        gc_model = _load_checkpoint("gc_abs", step, device)
        gc_goal = _sample_model(gc_model, gc_condition, device) * norm["abs_std"] + norm["abs_mean"]
        gc_predictions[str(step)] = gc_goal
        gc_records[str(step)] = {
            "checkpoint": step,
            "policy_goal": _goal_metrics_abs(data, decisions, future_rows, gc_goal),
            "candidate_coverage_fraction_all_heldout_rows": float(np.mean(coverage)),
        }
        del gc_model

    runtime_rows = decisions[:4]
    if len(runtime_rows) != 4:
        raise PolicyLearningError(f"runtime goal equivalence requires four held-out rows, got {len(runtime_rows)}")
    time_align = read_json(GRAPH_ROOT / "graph/time_align.json")
    predicted_goal = gc_predictions[str(CHECKPOINTS[-1])][np.arange(4)]
    expected_transform = transform_from_absolute(predicted_goal)
    runtime_diffs = []
    for local, global_row in enumerate(runtime_rows):
        result = gc_abs_act(
            _real_observation(int(global_row), data, time_align),
            {
                "q_now29": data["q29"][global_row],
                "zhat_raw": data["zhat_raw"][global_row],
                "mprev": int(data["mprev"][global_row]),
                "current_command_arm": data["arm_command"][global_row],
            },
            calibration="raw",
        )
        runtime_diffs.append(float(np.max(np.abs(result["T_goal"] - expected_transform[local]))))
    runtime_max = max(runtime_diffs)
    if runtime_max > 1e-6:
        raise PolicyLearningError(f"gc_abs_act/eval T_goal max difference {runtime_max} exceeds 1e-6")

    summary = {
        "stage": "eval_real", "skipped": False,
        "held_out_trials": sorted(split["held_out_trials"]),
        "held_out_row_count": int(len(held_rows)), "held_out_transition_count": int(len(lower_current)),
        "held_out_gc_decision_count": int(len(decisions)), "phase_ids": config["phase"],
        "candidate_coverage_fraction": float(np.mean(coverage)),
        "candidate_coverage_by_phase": coverage_by_phase,
        "absolute_node_hard_check": abs_node_check,
        "runtime_t_goal_equivalence": {"rows": runtime_rows.astype(int).tolist(),
                                       "max_abs_difference": runtime_max, "tolerance": 1e-6},
        "raw_mode_equivalence": raw_mode_check, "dual_alpha": ALPHA,
        "candidate_count_p50_p90": np.percentile(targets["candidate_count_before_fallback"], [50, 90]).tolist(),
        "seconds": time.perf_counter() - started,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0,
        "input_hashes": input_hashes,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    write_json_once(EVAL_DIR / "ik_lower_bound.json", lower_record)
    write_json_once(EVAL_DIR / "teacher_map_abs.json", teacher_map_record)
    write_json_once(EVAL_DIR / "teacher_highest_weight_node_abs.json", teacher_node_record)
    for step in CHECKPOINTS:
        write_json_once(EVAL_DIR / f"bc_ema_{step}.json", bc_records[str(step)])
        write_json_once(EVAL_DIR / f"gc_abs_ema_{step}.json", gc_records[str(step)])
    write_json_once(EVAL_DIR / "summary.json", {**summary, "teacher_map_abs": teacher_map_record,
                                                 "teacher_highest_weight_node_abs": teacher_node_record,
                                                 "bc": bc_records, "gc_abs": gc_records})
    return finish_stage("eval_real", input_sha, config_sha, outputs, summary)
