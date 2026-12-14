from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from boost.perception.dataset_config import report_path as campaign_report_path
from boost.perception.policy_learning.common import OUTPUT_ROOT, PolicyLearningError, read_json
from boost.perception.policy_learning.dual import ALPHAS, COMPONENTS, alpha_name, alpha_tag
from boost.perception.policy_learning.dual_nolw import ALIGN_ROOT, DUAL_NOLW_ROOT, PCA_ROOT
from boost.perception.policy_learning.dual_report import _existing_table_rows, _fmt, _pair, _table


def _summary_graph_row(label: str, summary: dict) -> list[str]:
    bridge = summary["bridge_stats"]
    cost = summary["row_cost"]
    quality = summary["independent_validation"]["cross_trial_bridges"]
    return [
        label, _fmt(bridge.get("cross_trial_bridge_count")),
        _fmt(bridge.get("same_trial_bridge_count")),
        _fmt(bridge.get("cross_trial_bridge_node_fraction")),
        _fmt(bridge.get("trial_pair_count")),
        _fmt(bridge.get("phase_cross_trial_bridge_count")),
        _fmt(bridge.get("before_to_after_cross_trial_bridge_count")),
        _fmt(cost.get("C_lt_C_own_fraction")), _pair(cost.get("shortening_p50_p90")),
        _fmt(cost.get("C_start_over_trial_length_median")),
        _fmt(quality.get("phase_match_fraction")),
        _pair(quality.get("right_hand_position_difference_mm_p50_p90")),
        _pair(quality.get("right_gripper_q_difference_rad_p50_p90")),
        _pair(quality.get("progress_difference_p50_p90")),
        _pair(summary.get("cross_trial_abs_delta_u_p50_p90")),
        _fmt(quality.get("error_fraction")),
    ]


def _stage_summary_paths() -> list[tuple[str, Path]]:
    values = [
        ("PCA′ α=1", PCA_ROOT / "diag/summary.json"),
        ("align′ α=1", ALIGN_ROOT / "diag/summary.json"),
    ]
    values.extend((f"dual′ α={alpha:g}", DUAL_NOLW_ROOT / alpha_name(alpha) / "diag/summary.json")
                  for alpha in ALPHAS)
    return values


def _candidate_rows() -> list[list[object]]:
    result = []
    for label, path in _stage_summary_paths():
        summary = read_json(path)
        if summary.get("status") != "pass":
            for split in ("train", "held-out"):
                for phase in ("pre-grasp", "grasping", "post-release"):
                    result.append([label, split, phase, *(["—"] * 12)])
            continue
        rule_name = "AND" if summary["feature_mode"] == "dual" else "GSR"
        metrics = summary["rules"][rule_name]
        full64 = summary["candidate_count_full64_by_split_phase"]
        for split in ("train", "held-out"):
            for phase in ("pre-grasp", "grasping", "post-release"):
                item = metrics[split][phase]
                count = item["candidate_count_p50_p90_all_rows"]
                mass = item["other_trial_weight_mass_p50_p90_mean"]
                gain = item["graph_gain_steps_p50_p90"]
                hand = item["other_trial_node_right_hand_position_difference_mm_p50_p90"]
                grip = item["max_weight_gripper_abs_error_vs_actual_t_plus_5_rad_p50_p90"]
                goal_position = item["max_weight_goal_position_error_mm_p50_p90"]
                goal_rotation = item["max_weight_goal_rotation_error_deg_p50_p90"]
                result.append([
                    label, split, phase, _fmt(item["coverage_fraction"]),
                    _pair([count["p50"], count["p90"]]),
                    _fmt(item["candidate_other_trial_node_fraction"]),
                    _fmt(mass["mean"]), _fmt(item["max_weight_candidate_other_trial_fraction"]),
                    _pair([gain["p50"], gain["p90"]] if gain else None),
                    _fmt(item["other_trial_node_phase_match_fraction"]),
                    _pair([hand["p50"], hand["p90"]]),
                    _pair([grip["p50"], grip["p90"]]),
                    _pair([goal_position["p50"], goal_position["p90"]]),
                    _pair([goal_rotation["p50"], goal_rotation["p90"]]),
                    _fmt(full64[split][phase]),
                ])
    return result


def _reference_line() -> str:
    candidates = []
    for alpha in ALPHAS:
        graph = read_json(DUAL_NOLW_ROOT / alpha_name(alpha) / "graph/summary.json")
        diag = read_json(DUAL_NOLW_ROOT / alpha_name(alpha) / "diag/summary.json")
        if graph.get("status") != "pass" or diag.get("status") != "pass":
            continue
        cross = graph["independent_validation"]["cross_trial_bridges"]
        hand = cross["right_hand_position_difference_mm_p50_p90"]
        error = cross["error_fraction"]
        if error is None or hand[1] is None or error > 0.05 or hand[1] > 100.0:
            continue
        phases = diag["rules"]["AND"]["held-out"]
        mean_coverage = sum(phases[name]["coverage_fraction"]
                            for name in ("pre-grasp", "grasping", "post-release")) / 3.0
        candidates.append((float(mean_coverage), alpha))
    if not candidates:
        return "참고 기준 (error≤0.05; hand position p90≤100 mm; held-out phase mean coverage 최대): α=—; coverage=—."
    best = max(value[0] for value in candidates)
    selected = [alpha for coverage, alpha in candidates if abs(coverage - best) <= 1e-12]
    names = ", ".join(_fmt(value) for value in selected)
    return f"참고 기준 (error≤0.05; hand position p90≤100 mm; held-out phase mean coverage 최대): α={names}; coverage={_fmt(best)}."


def _resource_rows() -> list[list[object]]:
    logs = OUTPUT_ROOT / "logs"
    stages = [
        ("align′", "head", "dual_nolw_head", ALIGN_ROOT / "head_summary.json"),
        ("PCA′", "graph", "dual_nolw_pca_graph", None),
        ("align′", "graph", "dual_nolw_align_graph", None),
        ("PCA′", "diag", "dual_nolw_pca_diag", None),
        ("align′", "diag", "dual_nolw_align_diag", None),
    ]
    for alpha in ALPHAS:
        tag = alpha_tag(alpha)
        stages.extend([
            (f"dual′ α={alpha:g}", "graph", f"dual_nolw_graph_{tag}", None),
            (f"dual′ α={alpha:g}", "diag", f"dual_nolw_diag_{tag}", None),
        ])
    result = []
    for label, kind, stem, head_path in stages:
        records = sorted(logs.glob(f"{stem}*.execution.json"), key=lambda path: path.stat().st_mtime)
        if not records:
            raise PolicyLearningError(f"resource monitor record missing for {stem}")
        record = read_json(records[-1])
        if head_path is not None:
            head = read_json(head_path)
            gpu = f"{_fmt(head['gpu_memory_peak_allocated_bytes'] / 1024**2)}/{_fmt(head['gpu_memory_peak_reserved_bytes'] / 1024**2)}"
        else:
            gpu = "—"
        result.append([
            label, kind, _fmt(record.get("wall_time_s")),
            _fmt(record.get("max_pss_bytes")), _fmt(record.get("worker_count")),
            _fmt(record.get("exit_code")), gpu,
        ])
    return result


def _build_section(existing_report: str) -> str:
    # The prior markdown header spells the absolute-delta column as `|Δu|`,
    # which the simple table reader otherwise treats as two extra columns.
    graph_headers, previous_rows = _existing_table_rows(existing_report.replace("|Δu|", "Δu"))
    graph_rows = [previous_rows["Theia PCA"], previous_rows["tcn_align"]]
    graph_rows[0][0] = "Theia PCA (기존, 왼손목 포함)"
    graph_rows[1][0] = "tcn_align (기존, 왼손목 포함)"
    hard_rows, rejection_rows = [], []
    references = [
        ("PCA′ (왼손목 제외)", PCA_ROOT / "graph/summary.json"),
        ("align′ (왼손목 제외)", ALIGN_ROOT / "graph/summary.json"),
    ]
    for label, path in references:
        summary = read_json(path)
        graph_rows.append(_summary_graph_row(label, summary))
        hard = summary["hard_checks"]
        hard_rows.append([
            label, summary["status"], _fmt(hard["block_matches_double_loop_500"]),
            _fmt(hard["all_bridges_satisfy_rule"]), _fmt(hard["all_row_costs_finite"]),
            _fmt(hard["all_row_costs_le_own"]),
        ])
    for alpha in ALPHAS:
        summary = read_json(DUAL_NOLW_ROOT / alpha_name(alpha) / "graph/summary.json")
        graph_rows.append(_summary_graph_row(f"dual′ α={alpha:g}", summary))
        hard = summary["hard_checks"]
        hard_rows.append([
            f"dual′ α={alpha:g}", summary["status"], _fmt(hard["block_matches_double_loop_500"]),
            _fmt(hard["all_bridges_satisfy_all_three_conditions"]),
            _fmt(hard["all_row_costs_finite"]), _fmt(hard["all_row_costs_le_own"]),
        ])
        first = summary["bridge_stats"]["first_rejection_component_counts"]
        limiting = summary["bridge_stats"]["rho_limiting_component_counts"]
        for index, component in enumerate(COMPONENTS):
            rejection_rows.append([f"{alpha:g}", component, first[index], limiting[index]])

    head = read_json(ALIGN_ROOT / "head_summary.json")
    curve_rows = []
    for row in head["loss_alignment_log"]:
        curve_rows.append([
            row["step"], _fmt(row["loss"]),
            _fmt(row["positive_beats_max_negative_fraction"]),
        ])
    collapse = head["collapse"]
    collapse_row = [[
        head["feature_shape"][0], head["feature_shape"][1],
        collapse["low_std_dimension_count_below_1e-4"],
        _fmt(collapse["effective_rank_exp_entropy_normalized_singular_values"]),
        _pair(collapse["train_feature_std_p10_p50_p90"]), collapse["hard_check"],
    ]]
    candidate_rows = _candidate_rows()
    resources = _resource_rows()
    return "\n".join([
        "## 정렬+물리 AND 규칙 (왼손목 제외)",
        "",
        "P′=head PCA64+right_wrist PCA64; a′=head pooled768+right_wrist pooled768 표준화 입력의 128차원 head.",
        "dual′ 조건: d_a′<min(D_a′); d_P′<α·min(D_P′); |Δdex1_right_q|<0.24 rad; 세 조건 모두 strict; 인접 same-trial 쌍 제외; 양방향; edge weight=5.",
        "standalone P′/a′ graph: gsr α=1. dual α={1.5,2,3}; query N64=a′ 공간; M=16; energy κ=κ_a′.",
        "",
        "### 표 B — 그래프",
        "",
        _table(graph_headers, graph_rows),
        "",
        _table(["graph", "status", "500-node double loop", "all bridge conditions", "finite C", "C≤C_own"], hard_rows),
        "",
        "### 성분별 첫 기각 수와 ρ 결정 수 (dual′)",
        "",
        _table(["α", "component", "first rejection count", "ρ limiting count"], rejection_rows),
        "",
        "### Table C — candidates (train/held-out, phase)",
        "",
        _table([
            "graph", "split", "phase", "coverage", "candidate n p50/p90",
            "other-trial candidates (train)", "other-trial weight mass mean",
            "max-weight other-trial fraction", "graph gain p50/p90 (train)",
            "other-trial phase match", "other-trial hand position p50/p90 mm",
            "max-weight grip error p50/p90 rad", "T_goal position p50/p90 mm",
            "T_goal rotation p50/p90 deg", "count with 64 candidates",
        ], candidate_rows),
        "",
        _reference_line(),
        "",
        "### align′ 학습 곡선",
        "",
        _table(["step", "loss", "positive > max negative"], curve_rows),
        "",
        "### align′ 붕괴 확인",
        "",
        _table(["train rows", "dimensions", "std<1e-4 dims", "effective rank", "std p10/p50/p90", "hard"], collapse_row),
        "",
        f"align′ eligible train trials={head['phase_coordinate']['eligible_train_trial_count']}; excluded={head['phase_coordinate']['excluded_train_trial_count']}; resampled samples={head['phase_coordinate']['resampled_sample_count']}.",
        "",
        "### 자원",
        "",
        _table(["stage", "kind", "wall s", "max PSS bytes", "workers", "exit", "GPU allocated/reserved MiB"], resources),
        "",
    ])


def run_dual_nolw_report() -> dict:
    report_path = campaign_report_path("boost_bc_gc_v1.md")
    external_path = OUTPUT_ROOT / "report.md"
    marker_path = OUTPUT_ROOT / "report.done.json"
    if not report_path.is_file() or not external_path.is_file() or not marker_path.is_file():
        raise PolicyLearningError("dual_nolw report source or report mirror marker is missing")
    report = report_path.read_text(encoding="utf-8")
    title, remainder = report.split("\n\n", 1)
    heading = "## 정렬+물리 AND 규칙 (왼손목 제외)"
    if heading in remainder:
        start = remainder.index(heading)
        end = remainder.find("\n## ", start + len(heading))
        remainder = remainder[:start] if end < 0 else remainder[:start] + remainder[end + 1:]
    clean_report = title + "\n\n" + remainder.lstrip()
    section = _build_section(clean_report)
    new_report = title + "\n\n" + section.rstrip() + "\n\n" + remainder.lstrip()
    digest = hashlib.sha256(new_report.encode("utf-8")).hexdigest()
    marker = read_json(marker_path)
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
    return {"stage": "dual_nolw_report", "graph_count": 5,
            "diagnostic_count": 5, "report_sha256": digest,
            "section_chars": len(section)}
