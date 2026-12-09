from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from boost.perception.image_graph_theia_t.common import DATA_ROOT as TRIAL_ROOT

from .common import OUTPUT_ROOT as V1_ROOT, PolicyLearningError, read_json, sha256_file, sha256_json, write_json_once
from .dual import _physical_candidate_distances, _row_tolerances
from .evaluate import (
    CHECKPOINTS, EVAL_BATCH, _error_metrics, _goal_metrics, _matrix,
    _phase_action_metrics, _sample_model, _solve_ik,
)
from .flow_model import ConditionalFlowVectorField
from .graph_train import GRAPH_TRAIN_DIR
from .common import GRAPH_ROOT
from .v2_common import V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import NORM_PATH, ROWS_PATH
from .v2_runtime import _raw_mode_equivalence_check
from .v2_labels import ALPHA, CANDIDATES, GRIP_EPSILON, LABEL_SLOTS, _v2_targets


DUAL_ROOT = V1_ROOT / "dual_nolw"
EVAL_DIR = V2_ROOT / "eval"


def _load_checkpoint(policy: str, step: int, device: torch.device) -> ConditionalFlowVectorField:
    condition_dim, action_dim = ((156, 8) if policy == "bc" else (164, 7))
    model = ConditionalFlowVectorField(condition_dim, action_dim).to(device)
    path = V2_ROOT / policy / f"ema_{step}.pt"
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
    model.eval()
    return model


def _input_paths() -> list[Path]:
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        trials = saved["trial_names"].astype(str).tolist()
    raw_feature_inputs = [
        GRAPH_ROOT / "graph/nodes.npz", GRAPH_ROOT / "graph/time_align.json",
        *(GRAPH_ROOT / "graph" / f"pca_{camera}.npz" for camera in ("head", "right_wrist")),
        *(GRAPH_ROOT / "emb" / f"{trial}.npz" for trial in trials),
        *(TRIAL_ROOT / trial / "images_index.csv" for trial in trials),
    ]
    paths = [
        ROWS_PATH, NORM_PATH, V2_ROOT / "state.done.json",
        V2_ROOT / "bc/summary.json", V2_ROOT / "gc/summary.json",
        V2_ROOT / "labels/summary.json", V2_ROOT / "labels.done.json",
        V1_ROOT / "split.json", V1_ROOT / "data/rows.npz", V1_ROOT / "labels/summary.json",
        GRAPH_TRAIN_DIR / "nodes.npz", GRAPH_TRAIN_DIR / "node_cost.npy",
        DUAL_ROOT / "align/features_rows.npy", DUAL_ROOT / "align/graph/features.npy",
        DUAL_ROOT / "align/graph/D_raw.npy", DUAL_ROOT / "align/graph/D.npy",
        DUAL_ROOT / "align/graph/tau_kappa.json", DUAL_ROOT / "pca/graph/features.npy",
        DUAL_ROOT / "pca/graph/D_raw.npy", DUAL_ROOT / "pca/graph/D.npy",
        DUAL_ROOT / "a1.5/graph/done.json",
        *raw_feature_inputs,
    ]
    paths.extend(V2_ROOT / policy / f"ema_{step}.pt" for policy in ("bc", "gc") for step in CHECKPOINTS)
    return paths


def run_v2_real_evaluation() -> dict:
    started = time.perf_counter()
    input_hashes, input_sha = stage_hash(_input_paths())
    config = {
        "held_out_trials": 10, "checkpoints": list(CHECKPOINTS), "state_dim": 156,
        "gc_condition_dim": 164, "decision_rule": "raw row index mod 5 == 0 and exact same-trial row+5 exists",
        "candidate_rule": "dual′ alpha=1.5 AND; 64 aligned neighbors; v2 fallback retained",
        "ik_workers": 4, "phase": {"0": "pre-grasp", "1": "grasping", "2": "post-release"},
        "flow_sampling": "epsilon=0, Euler 10 steps",
    }
    config_sha = sha256_json(config)
    files = ["ik_lower_bound.json", "teacher_map.json", "teacher_highest_weight_node.json"]
    files += [f"bc_ema_{step}.json" for step in CHECKPOINTS]
    files += [f"gc_ema_{step}.json" for step in CHECKPOINTS]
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
            "row_trial", "row_ids", "phase", "trial_names", "zhat_raw", "mprev",
            "image_features", "node_z_raw", "node_z_valid",
        )}
    with np.load(NORM_PATH, allow_pickle=False) as source:
        norm = {name: source[name].copy() for name in (
            "state_mean", "state_std", "action_mean", "action_std", "z_mean", "z_std")}
    split = read_json(V1_ROOT / "split.json")
    trial_names = data["trial_names"].astype(str)
    row_names = trial_names[data["row_trial"].astype(np.int64)]
    held_mask = np.isin(row_names, np.asarray(split["held_out_trials"]).astype(str))
    held_rows = np.flatnonzero(held_mask)
    held_set = set(map(int, held_rows))
    lookup = {(int(tid), int(row)): index for index, (tid, row) in
              enumerate(zip(data["row_trial"], data["row_ids"]))}
    transitions = [(index, lookup.get((int(data["row_trial"][index]), int(data["row_ids"][index]) + 5)))
                   for index in held_rows]
    transitions = [(current, future) for current, future in transitions
                   if future is not None and int(future) in held_set]
    if not transitions:
        raise PolicyLearningError("v2 held-out evaluation has no row+5 transitions")
    lower_current = np.asarray([current for current, _ in transitions], dtype=np.int64)
    lower_future = np.asarray([future for _, future in transitions], dtype=np.int64)
    decisions = np.asarray([current for current, _ in transitions
                            if int(data["row_ids"][current]) % 5 == 0], dtype=np.int64)
    future_rows = np.asarray([lookup[(int(data["row_trial"][index]), int(data["row_ids"][index]) + 5)]
                              for index in decisions], dtype=np.int64)
    if not len(decisions):
        raise PolicyLearningError("v2 held-out evaluation has no row-mod-5 decisions")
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
    source_global = nodes["source_global_node_id"].astype(np.int64)
    node_z = data["node_z_raw"][source_global].astype(np.float32)
    node_z_valid = data["node_z_valid"][source_global].astype(bool)
    align_info = read_json(DUAL_ROOT / "align/graph/tau_kappa.json")
    kappa_a = float(align_info["tau_kappa"]["kappa_median_5_over_f_delta_5"])
    kappa_z = float(read_json(V1_ROOT / "labels/summary.json")["kappa_z"])
    targets = _v2_targets(
        a_rows[held_rows].astype(np.float32), data["image_features"][held_rows].astype(np.float32),
        np.full(len(held_rows), -1, dtype=np.int32), data["row_ids"][held_rows].astype(np.int64),
        data["state_raw"][held_rows, 145].astype(np.float64), data["zhat_raw"][held_rows].astype(np.float32),
        data["mprev"][held_rows].astype(np.uint8), a_nodes, p_nodes, nodes, a_raw, a_tol, p_raw, p_tol,
        node_cost, node_z, node_z_valid, norm["z_mean"].astype(np.float64), norm["z_std"].astype(np.float64),
        kappa_a, kappa_z, device,
    )
    coverage = targets["candidate_count_before_fallback"] > 0
    coverage_by_phase = {
        str(phase): (float(np.mean(coverage[data["phase"][held_rows] == phase]))
                     if np.any(data["phase"][held_rows] == phase) else None)
        for phase in (0, 1, 2)
    }
    z_mean, z_std = norm["z_mean"], norm["z_std"]
    teacher_map = targets["map_target"][decision_local] * z_std + z_mean
    best_slot = np.argmax(targets["weights"][decision_local, :CANDIDATES], axis=1)
    teacher_node = targets["goals"][decision_local, best_slot] * z_std + z_mean

    low_targets = np.asarray([_matrix(data["hand_p"][idx], data["hand_r6"][idx]) for idx in lower_future])
    low_q, low_failed = _solve_ik(data["q29"][lower_current].astype(np.float64), low_targets)
    low_error = low_q - data["arm_command"][lower_future].astype(np.float64)
    low_joint_rmse = np.sqrt(np.mean(np.square(low_error), axis=0))
    lower_record = {
        "count": int(len(lower_current)), "right_arm_joint_rmse_rad": low_joint_rmse.tolist(),
        "right_arm_rmse_rad_mean": float(np.mean(low_joint_rmse)),
        "ik_failure_rate": float(np.mean(low_failed)), "by_phase": {},
    }
    for phase in (0, 1, 2):
        keep = data["phase"][lower_current] == phase
        errors = low_error[keep]
        joint = np.sqrt(np.mean(np.square(errors), axis=0)) if len(errors) else None
        lower_record["by_phase"][str(phase)] = {
            "count": int(keep.sum()), "right_arm_joint_rmse_rad": joint.astype(float).tolist() if joint is not None else [None] * 7,
            "right_arm_rmse_rad_mean": float(np.mean(joint)) if joint is not None else None,
            "ik_failure_rate": float(np.mean(low_failed[keep])) if len(errors) else None,
        }

    teacher_map_record = _goal_metrics(data, decisions, future_rows, teacher_map)
    teacher_node_record = _goal_metrics(data, decisions, future_rows, teacher_node)
    teacher_record = {
        "held_out_row_count": int(len(held_rows)), "candidate_coverage_fraction": float(np.mean(coverage)),
        "candidate_coverage_by_phase": coverage_by_phase,
        "map_goal": teacher_map_record, "highest_weight_node_goal": teacher_node_record,
    }
    kin = _load_kinematics()
    bc_records, gc_records = {}, {}
    held_states = data["states"][held_rows].astype(np.float32)
    held_actions = data["actions"][held_rows].astype(np.float32)
    phases = data["phase"][held_rows]
    mprev_decision = data["mprev"][decisions].astype(np.float32)
    zhat_norm = np.where(mprev_decision[:, None] > 0,
                         (data["zhat_raw"][decisions] - z_mean) / z_std, 0.0).astype(np.float32)
    gc_condition = np.concatenate((
        data["states"][decisions].astype(np.float32), zhat_norm * mprev_decision[:, None],
        mprev_decision[:, None],
    ), axis=1).astype(np.float32)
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

        gc_model = _load_checkpoint("gc", step, device)
        gc_outputs = _sample_model(gc_model, gc_condition, device) * z_std + z_mean
        gc_records[str(step)] = {
            "checkpoint": step,
            "policy_goal": _goal_metrics(data, decisions, future_rows, gc_outputs),
            "candidate_coverage_fraction_all_heldout_rows": float(np.mean(coverage)),
        }
        del gc_model

    summary = {
        "stage": "eval_real", "skipped": False, "held_out_trials": sorted(split["held_out_trials"]),
        "held_out_row_count": int(len(held_rows)), "held_out_transition_count": int(len(lower_current)),
        "held_out_gc_decision_count": int(len(decisions)), "phase_ids": config["phase"],
        "candidate_coverage_fraction": float(np.mean(coverage)), "candidate_coverage_by_phase": coverage_by_phase,
        "raw_mode_equivalence": raw_mode_check,
        "dual_alpha": ALPHA, "candidate_count_p50_p90": np.percentile(targets["candidate_count_before_fallback"], [50, 90]).tolist(),
        "seconds": time.perf_counter() - started,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0,
        "input_hashes": input_hashes,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    write_json_once(EVAL_DIR / "ik_lower_bound.json", lower_record)
    write_json_once(EVAL_DIR / "teacher_map.json", teacher_map_record)
    write_json_once(EVAL_DIR / "teacher_highest_weight_node.json", teacher_node_record)
    for step in CHECKPOINTS:
        write_json_once(EVAL_DIR / f"bc_ema_{step}.json", bc_records[str(step)])
        write_json_once(EVAL_DIR / f"gc_ema_{step}.json", gc_records[str(step)])
    write_json_once(EVAL_DIR / "summary.json", {**summary, "teacher": teacher_record,
                                                  "bc": bc_records, "gc": gc_records})
    return finish_stage("eval_real", input_sha, config_sha, outputs, summary)


def _load_kinematics():
    from .ik import G1Dex1Model

    return G1Dex1Model()

