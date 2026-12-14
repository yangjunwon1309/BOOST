from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from boost.perception.dataset_config import report_path as campaign_report_path
from boost.perception.policy_learning.candidate_diag import _nearest_indices
from boost.perception.policy_learning.common import (
    GRAPH_ROOT, OUTPUT_ROOT, PolicyLearningError, sha256_file,
)
from boost.perception.policy_learning.dataset import ROWS_PATH


TCN_DIR = OUTPUT_ROOT / "tcn"
VARIANTS = ("Theia PCA", "TCN base", "tcn_same", "tcn_align")
PHASE_NAMES = ("pre-grasp", "grasping", "post-release")


def _f(value, digits: int = 5) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    number = float(value)
    if not np.isfinite(number):
        return "—"
    return f"{number:.{digits}g}"


def _pair(values, digits: int = 5) -> str:
    return " / ".join(_f(value, digits) for value in values)


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _read_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def _progress_rows(rows: dict) -> tuple[np.ndarray, dict, dict]:
    names = rows["trial_names"].astype(str).tolist()
    row_trial = rows["row_trial"].astype(np.int32, copy=False)
    row_ids = rows["row_ids"].astype(np.int64, copy=False)
    row_phase = rows["phase"].astype(np.uint8, copy=False)
    u = np.full(len(row_ids), np.nan, dtype=np.float64)
    starts, ends, full_phase_by_trial = {}, {}, {}
    for tid, name in enumerate(names):
        phase_path = GRAPH_ROOT / "hand_pose" / f"{name}.npz"
        with np.load(phase_path, allow_pickle=False) as saved:
            full_phase = saved["phase"][:, 1].astype(np.uint8, copy=True)
        selected = np.flatnonzero(row_trial == tid)
        if (len(selected) and (int(np.max(row_ids[selected])) >= len(full_phase)
                               or not np.array_equal(full_phase[row_ids[selected]], row_phase[selected]))):
            raise PolicyLearningError(f"P4 phase differs from cached policy rows: {name}")
        full_phase_by_trial[name] = full_phase
        for phase in range(3):
            full_rows = np.flatnonzero(full_phase == phase)
            if not len(full_rows):
                starts[(name, phase)] = None
                ends[(name, phase)] = None
                continue
            start, end = int(full_rows[0]), int(full_rows[-1])
            starts[(name, phase)], ends[(name, phase)] = start, end
            local = selected[row_phase[selected] == phase]
            u[local] = phase + (row_ids[local] - start) / max(1, end - start)
    if not np.all(np.isfinite(u)):
        raise PolicyLearningError("progress coordinate u is missing for one or more policy rows")
    return u, {name: index for index, name in enumerate(names)}, {
        "names": names, "full_phase_by_trial": full_phase_by_trial,
        "phase_start": starts, "phase_end": ends,
    }


def _node_u(nodes: dict, row_lookup: dict, name_lookup: dict,
            row_u: np.ndarray) -> np.ndarray:
    node_trial_names = nodes["trial_names"].astype(str)
    result = np.empty(len(nodes["row"]), dtype=np.float64)
    for index, (trial_id, row) in enumerate(zip(nodes["trial"], nodes["row"])):
        name = str(node_trial_names[int(trial_id)])
        key = (int(name_lookup[name]), int(row))
        if key not in row_lookup:
            raise PolicyLearningError(f"graph node has no linked policy row: {name}/{row}")
        result[index] = row_u[row_lookup[key]]
    return result


def _space_paths() -> dict:
    return {
        "Theia PCA": {
            "row_features": None,
            "graph_dir": OUTPUT_ROOT / "graph_train",
            "diag_summary": OUTPUT_ROOT / "diag_candidates" / "summary.json",
        },
        "TCN base": {
            "row_features": TCN_DIR / "features_rows.npy",
            "graph_dir": TCN_DIR / "graph_train_z",
            "diag_summary": TCN_DIR / "diag_candidates_z" / "summary.json",
        },
        "tcn_same": {
            "row_features": OUTPUT_ROOT / "tcn_same" / "features_rows.npy",
            "graph_dir": OUTPUT_ROOT / "tcn_same" / "graph_train_z",
            "diag_summary": OUTPUT_ROOT / "tcn_same" / "diag_candidates_z" / "summary.json",
        },
        "tcn_align": {
            "row_features": OUTPUT_ROOT / "tcn_align" / "features_rows.npy",
            "graph_dir": OUTPUT_ROOT / "tcn_align" / "graph_train_z",
            "diag_summary": OUTPUT_ROOT / "tcn_align" / "diag_candidates_z" / "summary.json",
        },
    }


def _nearest_u_by_space(rows: dict, row_u: np.ndarray, name_lookup: dict,
                        paths: dict) -> tuple[dict, dict]:
    train_mask = rows["train_mask"].astype(bool, copy=False)
    heldout = np.flatnonzero(~train_mask)
    if not len(heldout):
        raise PolicyLearningError("held-out rows are absent")
    row_lookup = {(int(tid), int(row)): index for index, (tid, row) in enumerate(
        zip(rows["row_trial"], rows["row_ids"]))}
    result, node_arrays = {}, {}
    query_features_by_space = {
        "Theia PCA": rows["image_features"].astype(np.float32, copy=False),
    }
    for label in VARIANTS[1:]:
        query_features_by_space[label] = np.load(paths[label]["row_features"], mmap_mode="r", allow_pickle=False)
    for label in VARIANTS:
        graph_dir = paths[label]["graph_dir"]
        nodes = _read_npz(graph_dir / "nodes.npz")
        graph_features = np.load(graph_dir / "features.npy", mmap_mode="r", allow_pickle=False)
        if graph_features.shape[0] != len(nodes["trial"]):
            raise PolicyLearningError(f"graph feature/node count mismatch: {label}")
        nodes["trial_names"] = nodes["trial_names"].astype(str)
        u_nodes = _node_u(nodes, row_lookup, name_lookup, row_u)
        query_features = query_features_by_space[label]
        if query_features.shape[0] != len(rows["row_ids"]):
            raise PolicyLearningError(f"row feature count mismatch: {label}")
        ids, distances, _, _, workers = _nearest_indices(
            np.asarray(query_features[heldout], dtype=np.float32),
            np.full(len(heldout), -1, dtype=np.int32),
            np.asarray(graph_features, dtype=np.float32), nodes["trial"].astype(np.int32),
        )
        nearest = ids[:, 0]
        delta_u = np.abs(row_u[heldout] - u_nodes[nearest])
        result[label] = {
            "heldout_abs_delta_u_p50_p90": [float(v) for v in np.percentile(delta_u, [50, 90])],
            "heldout_row_count": int(len(heldout)), "workers": int(workers),
        }
        node_arrays[label] = (nodes, graph_features, u_nodes)
    return result, node_arrays


def _bridge_pairs(graph_dir: Path, nodes: dict, expected_count: int) -> np.ndarray:
    matrix = load_npz(graph_dir / "edges_csr.npz").tocsr()
    coo = matrix.tocoo()
    keep = coo.row < coo.col
    pairs = np.column_stack((coo.row[keep], coo.col[keep])).astype(np.int64)
    if len(pairs) != int(expected_count):
        raise PolicyLearningError(f"bridge reconstruction mismatch in {graph_dir}: {len(pairs)} != {expected_count}")
    if len(pairs):
        same = nodes["trial"][pairs[:, 0]] == nodes["trial"][pairs[:, 1]]
        adjacent = same & (np.abs(nodes["node_order"][pairs[:, 0]] - nodes["node_order"][pairs[:, 1]]) == 1)
        if np.any(adjacent):
            raise PolicyLearningError(f"temporal edge found in bridge set: {graph_dir}")
    return pairs


def _graph_sources(paths: dict) -> dict:
    result = {}
    for label in VARIANTS:
        graph_dir = paths[label]["graph_dir"]
        if label == "Theia PCA":
            packed = json.loads((graph_dir / "tau_kappa.json").read_text(encoding="utf-8"))
            graph_result = packed["result"]
            independent = json.loads((TCN_DIR / "graph_train_z" / "done.json").read_text(encoding="utf-8"))[
                "comparison"]["existing_graph_train"]["independent_validation"]
            comparison_metrics = json.loads((TCN_DIR / "graph_train_z" / "done.json").read_text(encoding="utf-8"))[
                "comparison"]["existing_graph_train"]
            hard = packed.get("hard_checks", graph_result.get("hard_checks", {}))
        else:
            done = json.loads((graph_dir / "done.json").read_text(encoding="utf-8"))
            graph_result = done["result"]
            comparison_metrics = done["comparison"]["tcn_graph_train_z"]
            independent = comparison_metrics["independent_validation"]
            hard = graph_result["hard_checks"]
        result[label] = {
            "graph_dir": graph_dir,
            "graph_result": graph_result,
            "comparison": comparison_metrics,
            "independent": independent,
            "hard": hard,
        }
    return result


def _graph_rows(graph_sources: dict, node_arrays: dict, paths: dict) -> tuple[list[list[object]], list[list[object]]]:
    rows, hard_rows = [], []
    for label in VARIANTS:
        source = graph_sources[label]
        result = source["graph_result"]
        stats = source["comparison"]["bridge_stats"]
        cost = source["comparison"]["row_cost"]
        validation = source["independent"]["cross_trial_bridges"]
        nodes = node_arrays[label][0]
        u_nodes = node_arrays[label][2]
        pairs = _bridge_pairs(source["graph_dir"], nodes, stats["bridge_count"])
        cross = pairs[nodes["trial"][pairs[:, 0]] != nodes["trial"][pairs[:, 1]]] if len(pairs) else pairs
        delta_u = np.abs(u_nodes[cross[:, 0]] - u_nodes[cross[:, 1]]) if len(cross) else np.zeros(0)
        delta_summary = [float(v) for v in np.percentile(delta_u, [50, 90])] if len(delta_u) else [None, None]
        rows.append([
            label, stats["cross_trial_bridge_count"], stats["same_trial_bridge_count"],
            _f(stats["cross_trial_bridge_node_fraction"]), stats["trial_pair_count"],
            stats["phase_cross_trial_bridge_count"], stats["before_to_after_cross_trial_bridge_count"],
            _f(cost["C_lt_C_own_fraction"]), _pair(cost["shortening_p50_p90"]),
            _f(cost["C_start_over_trial_length_median"]),
            _f(validation["phase_match_fraction"]),
            _pair(validation["right_hand_position_difference_mm_p50_p90"]),
            _pair(validation["right_gripper_q_difference_rad_p50_p90"]),
            _pair(validation["progress_difference_p50_p90"]), _pair(delta_summary),
            _f(validation["error_fraction"]),
        ])
        hard_rows.append([
            label, _f(source["hard"].get("block_matches_double_loop_500")),
            _f(source["hard"].get("all_bridges_satisfy_rule")),
            _f(source["hard"].get("all_row_costs_finite")),
            _f(source["hard"].get("all_row_costs_le_own")),
        ])
    return rows, hard_rows


def _candidate_rows(paths: dict) -> list[list[object]]:
    rows = []
    for label in VARIANTS:
        summary = json.loads(paths[label]["diag_summary"].read_text(encoding="utf-8"))
        for rule in ("R1", "R2"):
            for phase in PHASE_NAMES:
                item = summary["rules"][rule]["held-out"][phase]
                hand = item["other_trial_node_right_hand_position_difference_mm_p50_p90"]
                grip = item["max_weight_gripper_abs_error_vs_actual_t_plus_5_rad_p50_p90"]
                pos = item["max_weight_goal_position_error_mm_p50_p90"]
                rot = item["max_weight_goal_rotation_error_deg_p50_p90"]
                rows.append([
                    label, rule, phase, _f(item["coverage_fraction"]),
                    _f(item["other_trial_node_phase_match_fraction"]),
                    f'{_f(hand["p50"])}/{_f(hand["p90"])}',
                    f'{_f(grip["p50"])}/{_f(grip["p90"])}',
                    f'{_f(pos["p50"])}/{_f(pos["p90"])}',
                    f'{_f(rot["p50"])}/{_f(rot["p90"])}',
                ])
    return rows


def _alignment_rows(paths: dict, nearest_u: dict) -> list[list[object]]:
    baseline_path = paths["TCN base"]["diag_summary"]
    base_diag = json.loads(baseline_path.read_text(encoding="utf-8"))
    rows = []
    for label in VARIANTS:
        diag = base_diag if label in ("Theia PCA", "TCN base") else json.loads(
            paths[label]["diag_summary"].read_text(encoding="utf-8")
        )
        if label == "Theia PCA":
            rho = base_diag["additional_metrics"]["rho"]["Theia PCA"]
            quality = base_diag["additional_metrics"]["held_out_nearest_other_trial_quality"]["Theia PCA"]
        elif label == "TCN base":
            rho = base_diag["additional_metrics"]["rho"]["TCN z"]
            quality = base_diag["additional_metrics"]["held_out_nearest_other_trial_quality"]["TCN z"]
        else:
            rho = diag["additional_metrics"]["rho"]["TCN z"]
            quality = diag["additional_metrics"]["held_out_nearest_other_trial_quality"]["TCN z"]
        rows.append([
            label,
            "/".join(_f(rho["train"][key]) for key in ("p10", "p50", "p90")),
            "/".join(_f(rho["held_out"][key]) for key in ("p10", "p50", "p90")),
            _f(quality["phase_match_fraction"]),
            _pair(quality["progress_difference_p50_p90"]),
            _pair(nearest_u[label]["heldout_abs_delta_u_p50_p90"]),
        ])
    return rows


def _head_rows(paths: dict) -> tuple[list[list[object]], list[list[object]], list[list[object]]]:
    curves, collapse_rows, phase_rows = [], [], []
    head_paths = {
        "TCN base": TCN_DIR / "head_summary.json",
        "tcn_same": OUTPUT_ROOT / "tcn_same" / "head_summary.json",
        "tcn_align": OUTPUT_ROOT / "tcn_align" / "head_summary.json",
    }
    for label in ("tcn_same", "tcn_align"):
        summary = json.loads(head_paths[label].read_text(encoding="utf-8"))
        align_key = ("positive_ij_beats_ik_fraction" if label == "tcn_same"
                     else "positive_beats_max_negative_fraction")
        for item in summary["loss_alignment_log"]:
            curves.append([label, item["step"], _f(item["loss"]), _f(item[align_key])])
    for label in ("TCN base", "tcn_same", "tcn_align"):
        summary = json.loads(head_paths[label].read_text(encoding="utf-8"))
        collapse = summary["collapse"]
        collapse_rows.append([
            label, summary["feature_shape"][0], summary["feature_shape"][1],
            collapse["low_std_dimension_count_below_1e-4"],
            _f(collapse["effective_rank_exp_entropy_normalized_singular_values"]),
            _pair(collapse["train_feature_std_p10_p50_p90"]), collapse["hard_check"],
        ])
    align = json.loads(head_paths["tcn_align"].read_text(encoding="utf-8"))["phase_coordinate"]
    for name, item in align["phase_rows_by_trial"].items():
        full_counts = item["full_phase_row_counts"]
        linked_counts = item["linked_policy_row_counts"]
        phase_stats = item["u_p10_p50_p90_by_phase"]
        phase_rows.append([
            name, *full_counts, *linked_counts,
            *["/".join(_f(v) for v in values) if values is not None else "—" for values in phase_stats],
        ])
    return curves, collapse_rows, phase_rows


def _resource_rows() -> list[list[object]]:
    logs = OUTPUT_ROOT / "logs"
    stages = [
        ("Theia PCA", "graph", logs / "graph_train.execution.json", None),
        ("Theia PCA", "diag", logs / "diag_candidates.execution.json", None),
        ("TCN base", "head", logs / "tcn_head.execution.json", TCN_DIR / "head_summary.json"),
        ("TCN base", "graph", logs / "tcn_graph-attempt2.execution.json", None),
        ("TCN base", "diag", logs / "tcn_diag_z.execution.json", None),
        ("tcn_same", "head", logs / "tcn_same_head.execution.json", OUTPUT_ROOT / "tcn_same" / "head_summary.json"),
        ("tcn_same", "graph", logs / "tcn_same_graph.execution.json", None),
        ("tcn_same", "diag", logs / "tcn_same_diag.execution.json", None),
        ("tcn_align", "head", logs / "tcn_align_head.execution.json", OUTPUT_ROOT / "tcn_align" / "head_summary.json"),
        ("tcn_align", "graph", logs / "tcn_align_graph.execution.json", None),
        ("tcn_align", "diag", logs / "tcn_align_diag.execution.json", None),
    ]
    result = []
    for label, stage, path, head_path in stages:
        if not path.is_file():
            continue
        item = json.loads(path.read_text(encoding="utf-8"))
        if item["exit_code"] != 0:
            continue
        if head_path is not None:
            head = json.loads(head_path.read_text(encoding="utf-8"))
            gpu = f'{_f(head["gpu_memory_peak_allocated_bytes"] / 1024**2)} / {_f(head["gpu_memory_peak_reserved_bytes"] / 1024**2)}'
        else:
            gpu = "—"
        result.append([
            label, stage, _f(item["wall_time_s"]), _f(item["max_pss_bytes"] / 1024**3),
            _f(item["memory_max_bytes"] / 1024**3), item["worker_count"], gpu,
        ])
    return result


def _build_section(rows: dict, summary_by_space: dict) -> str:
    paths = _space_paths()
    row_u, name_lookup, phase_info = _progress_rows(rows)
    nearest_u, node_arrays = _nearest_u_by_space(rows, row_u, name_lookup, paths)
    graph_sources = _graph_sources(paths)
    graph_rows, hard_rows = _graph_rows(graph_sources, node_arrays, paths)
    alignment_rows = _alignment_rows(paths, nearest_u)
    candidate_rows = _candidate_rows(paths)
    curves, collapse_rows, phase_rows = _head_rows(paths)
    resource_rows = _resource_rows()

    config_rows = [
        ["tcn_same", "i<j; same-trial (i,k) negative 1; S(i,j)>S(i,k)"],
        ["tcn_align", "u-matched other-trial positive; negatives 2 from A + 2 from B; |Δu|≥0.25"],
    ]
    with np.load(OUTPUT_ROOT / "graph_train/nodes.npz", allow_pickle=False) as saved:
        node_count = len(saved["row"])
    train_count = len(json.loads((OUTPUT_ROOT / "split.json").read_text(encoding="utf-8"))["train_trials"])
    graph_config = f"nodes={node_count}; train trials={train_count}; gsr α=1.0; M=16; bridge weight=5; τ/κ z-space"
    curve_table = _table(["variant", "step", "loss", "alignment fraction"], curves)
    phase_head = json.loads((OUTPUT_ROOT / "tcn_align" / "head_summary.json").read_text(encoding="utf-8"))["phase_coordinate"]
    missing_names = ", ".join(phase_head["excluded_train_trials"]) if phase_head["excluded_train_trials"] else "—"
    return "\n".join([
        "## 특징 head 비교",
        "",
        "### 변형 설정",
        "",
        _table(["variant", "표본 / 손실"], config_rows),
        "",
        "공통: 입력 2304; head 2304→512→256→128; ReLU; 출력 정규화 없음; S=−‖a−b‖²; τ_c=0.1; Adam β=(0.9,0.999); lr=0.0003; batch=128; steps=20000; seed=0; checkpoints=5000/10000/15000/20000.",
        "",
        "### 표 A — 특징 정렬",
        "",
        _table(["feature space", "train ρ p10/p50/p90", "held-out ρ p10/p50/p90", "held-out phase match", "progress abs diff p50/p90", "held-out |Δu| p50/p90"], alignment_rows),
        "",
        "u=p+(row−s_p)/max(1,e_p−s_p), p=0,1,2; |Δu|는 held-out 행과 최근접 다른 trial 노드 사이 값.",
        "",
        "### 표 B — 그래프",
        "",
        graph_config,
        "",
        _table(["feature space", "cross bridges", "same bridges", "cross-node fraction", "trial pairs", "phase-cross bridges", "pre↔post bridges", "C<C_own", "shortening p50/p90", "C_start/length", "cross phase match", "right pos p50/p90 mm", "gripper q p50/p90 rad", "progress p50/p90", "|Δu| p50/p90", "error fraction"], graph_rows),
        "",
        _table(["feature space", "500-node double loop", "bridge inequality", "finite C", "C≤C_own"], hard_rows),
        "",
        "### 표 C — held-out 후보 (R1, R2)",
        "",
        _table(["feature space", "rule", "phase", "coverage", "other-candidate phase match", "hand pos p50/p90 mm", "max-weight gripper error p50/p90 rad", "T_goal pos p50/p90 mm", "T_goal rot p50/p90 deg"], candidate_rows),
        "",
        "### 학습 곡선",
        "",
        curve_table,
        "",
        "### 붕괴 확인",
        "",
        _table(["feature space", "train rows", "z dim", "std<1e-4 dims", "effective rank", "std p10/p50/p90", "hard check"], collapse_rows),
        "",
        f"tcn_align: eligible train trials={phase_head['eligible_train_trial_count']}; excluded train trials={phase_head['excluded_train_trial_count']}; resampled samples={phase_head['resampled_sample_count']}; excluded names={missing_names}.",
        "",
        _table(["trial", "full n0", "full n1", "full n2", "linked n0", "linked n1", "linked n2", "u0 p10/p50/p90", "u1 p10/p50/p90", "u2 p10/p50/p90"], phase_rows),
        "",
        "### 단계 자원",
        "",
        _table(["feature space", "stage", "wall s", "max PSS GiB", "MemoryMax GiB", "workers", "GPU peak allocated/reserved MiB"], resource_rows),
        "",
    ])


def run_tcn_variant_report() -> dict:
    rows = _read_npz(ROWS_PATH)
    inputs = [
        ROWS_PATH, OUTPUT_ROOT / "split.json", OUTPUT_ROOT / "norm.npz",
        OUTPUT_ROOT / "graph_train" / "tau_kappa.json",
        OUTPUT_ROOT / "diag_candidates" / "summary.json",
        TCN_DIR / "head_summary.json", TCN_DIR / "diag_candidates_z" / "summary.json",
        TCN_DIR / "graph_train_z" / "done.json",
    ]
    for variant in ("tcn_same", "tcn_align"):
        base = OUTPUT_ROOT / variant
        inputs.extend([
            base / "head_summary.json", base / "diag_candidates_z" / "summary.json",
            base / "graph_train_z" / "done.json",
        ])
    for path in inputs:
        if not path.is_file():
            raise PolicyLearningError(f"comparison report input missing: {path}")
    summary_by_space = {}
    section = _build_section(rows, summary_by_space)
    report_path = campaign_report_path("boost_bc_gc_v1.md")
    report = report_path.read_text(encoding="utf-8")
    title, remainder = report.split("\n\n", 1)
    heading = "## 특징 head 비교"
    if heading in remainder:
        start = remainder.index(heading)
        end = remainder.find("\n## ", start + len(heading))
        remainder = remainder[:start] if end < 0 else remainder[:start] + remainder[end + 1:]
    new_report = title + "\n\n" + section.rstrip() + "\n\n" + remainder.lstrip()
    external_path = OUTPUT_ROOT / "report.md"
    marker_path = OUTPUT_ROOT / "report.done.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(new_report.encode("utf-8")).hexdigest()
    report_tmp = report_path.with_suffix(".md.tmp")
    external_tmp = external_path.with_suffix(".md.tmp")
    report_tmp.write_text(new_report, encoding="utf-8")
    external_tmp.write_text(new_report, encoding="utf-8")
    os.replace(report_tmp, report_path)
    os.replace(external_tmp, external_path)
    marker["outputs"]["report.md"] = digest
    marker["result"]["repo_report_sha256"] = digest
    marker_tmp = marker_path.with_suffix(".json.tmp")
    marker_tmp.write_text(json.dumps(marker, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(marker_tmp, marker_path)
    return {"stage": "tcn_compare_report", "worker_count": 4,
            "report_sha256": digest, "section_chars": len(section),
            "space_count": len(VARIANTS)}
