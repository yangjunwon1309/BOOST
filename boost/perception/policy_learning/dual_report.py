from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from boost.perception.dataset_config import report_path as campaign_report_path
from boost.perception.policy_learning.common import OUTPUT_ROOT, PolicyLearningError, read_json
from boost.perception.policy_learning.dual import ALPHAS, COMPONENTS, _diag_dir, _graph_dir, alpha_tag


def _fmt(value, digits: int = 5) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not __import__("math").isfinite(number):
        return "—"
    return f"{number:.{digits}g}"


def _pair(values, digits: int = 5) -> str:
    if values is None:
        return "—"
    return " / ".join(_fmt(value, digits) for value in values)


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _existing_table_rows(report: str) -> tuple[list[str], dict[str, list[str]]]:
    lines = report.splitlines()
    try:
        marker = lines.index("### 표 B — 그래프")
    except ValueError as exc:
        raise PolicyLearningError("existing feature-head report table B is missing") from exc
    table_start = next((i for i in range(marker + 1, len(lines))
                        if lines[i].startswith("| feature space |")), None)
    if table_start is None:
        raise PolicyLearningError("existing graph table header is missing")

    def cells(line: str) -> list[str]:
        return [part.strip() for part in line.strip().strip("|").split("|")]

    headers = cells(lines[table_start])
    result: dict[str, list[str]] = {}
    for line in lines[table_start + 2:]:
        if not line.startswith("|"):
            break
        value = cells(line)
        if value and value[0] in ("Theia PCA", "tcn_align"):
            result[value[0]] = value
    if set(result) != {"Theia PCA", "tcn_align"}:
        raise PolicyLearningError(f"existing graph rows are incomplete: {sorted(result)}")
    if len(headers) != len(result["Theia PCA"]):
        raise PolicyLearningError("existing graph table row width differs from header")
    return headers, result


def _graph_row(label: str, summary: dict) -> list[str]:
    bridge = summary["bridge_stats"]
    cost = summary["row_cost"]
    validation = summary["independent_validation"]["cross_trial_bridges"]
    return [
        label, _fmt(bridge.get("cross_trial_bridge_count")),
        _fmt(bridge.get("same_trial_bridge_count")),
        _fmt(bridge.get("cross_trial_bridge_node_fraction")),
        _fmt(bridge.get("trial_pair_count")),
        _fmt(bridge.get("phase_cross_trial_bridge_count")),
        _fmt(bridge.get("before_to_after_cross_trial_bridge_count")),
        _fmt(cost.get("C_lt_C_own_fraction")),
        _pair(cost.get("shortening_p50_p90")),
        _fmt(cost.get("C_start_over_trial_length_median")),
        _fmt(validation.get("phase_match_fraction")),
        _pair(validation.get("right_hand_position_difference_mm_p50_p90")),
        _pair(validation.get("right_gripper_q_difference_rad_p50_p90")),
        _pair(validation.get("progress_difference_p50_p90")),
        _pair(summary.get("cross_trial_abs_delta_u_p50_p90")),
        _fmt(validation.get("error_fraction")),
    ]


def _candidate_rows() -> list[list[object]]:
    result = []
    for alpha in ALPHAS:
        path = _diag_dir(alpha) / "summary.json"
        summary = read_json(path)
        if summary.get("status") != "pass":
            for split in ("train", "held-out"):
                for phase in ("pre-grasp", "grasping", "post-release"):
                    result.append([alpha, split, phase, *(["—"] * 12)])
            continue
        rule = summary["rules"]["AND"]
        full64 = summary["candidate_count_full64_by_split_phase"]
        for split in ("train", "held-out"):
            for phase in ("pre-grasp", "grasping", "post-release"):
                item = rule[split][phase]
                counts = item["candidate_count_p50_p90_all_rows"]
                mass = item["other_trial_weight_mass_p50_p90_mean"]
                gain = item["graph_gain_steps_p50_p90"]
                hand = item["other_trial_node_right_hand_position_difference_mm_p50_p90"]
                grip = item["max_weight_gripper_abs_error_vs_actual_t_plus_5_rad_p50_p90"]
                goal_pos = item["max_weight_goal_position_error_mm_p50_p90"]
                goal_rot = item["max_weight_goal_rotation_error_deg_p50_p90"]
                result.append([
                    _fmt(alpha), split, phase,
                    _fmt(item["coverage_fraction"]), _pair([counts["p50"], counts["p90"]]),
                    _fmt(item["candidate_other_trial_node_fraction"]),
                    _fmt(mass["mean"]), _fmt(item["max_weight_candidate_other_trial_fraction"]),
                    _pair([gain["p50"], gain["p90"]] if gain else None),
                    _fmt(item["other_trial_node_phase_match_fraction"]),
                    _pair([hand["p50"], hand["p90"]]),
                    _pair([grip["p50"], grip["p90"]]),
                    _pair([goal_pos["p50"], goal_pos["p90"]]),
                    _pair([goal_rot["p50"], goal_rot["p90"]]),
                    _fmt(full64[split][phase]),
                ])
    return result


def _qualifying_alpha() -> tuple[str, str]:
    eligible = []
    for alpha in ALPHAS:
        graph = read_json(_graph_dir(alpha) / "summary.json")
        diag = read_json(_diag_dir(alpha) / "summary.json")
        if graph.get("status") != "pass" or diag.get("status") != "pass":
            continue
        cross = graph["independent_validation"]["cross_trial_bridges"]
        hand = cross["right_hand_position_difference_mm_p50_p90"]
        error = cross["error_fraction"]
        if error is None or hand[1] is None or error > 0.05 or hand[1] > 100.0:
            continue
        phases = diag["rules"]["AND"]["held-out"]
        coverage = sum(phases[name]["coverage_fraction"] for name in ("pre-grasp", "grasping", "post-release")) / 3.0
        eligible.append((float(coverage), float(alpha)))
    if not eligible:
        return "—", "—"
    best = max(value[0] for value in eligible)
    tied = [alpha for coverage, alpha in eligible if abs(coverage - best) <= 1e-12]
    return ", ".join(_fmt(alpha) for alpha in tied), _fmt(best)


def _resource_rows() -> list[list[object]]:
    logs = OUTPUT_ROOT / "logs"
    result = []
    for alpha in ALPHAS:
        for kind in ("graph", "diag"):
            stem = f"dual_{kind}_{alpha_tag(alpha)}"
            records = sorted(logs.glob(f"{stem}*.execution.json"), key=lambda path: path.stat().st_mtime)
            if not records:
                raise PolicyLearningError(f"execution monitor record missing: {stem}")
            record = read_json(records[-1])
            result.append([
                _fmt(alpha), kind, _fmt(record.get("wall_time_s")),
                _fmt(record.get("max_pss_bytes")), _fmt(record.get("worker_count")),
                _fmt(record.get("exit_code")),
            ])
    return result


def _build_section(report: str) -> str:
    headers, existing = _existing_table_rows(report)
    graph_rows = [existing["Theia PCA"], existing["tcn_align"]]
    graph_rows[0][0] = "Theia PCA (기존)"
    graph_rows[1][0] = "tcn_align (기존)"
    hard_rows, rejection_rows = [], []
    for alpha in ALPHAS:
        summary = read_json(_graph_dir(alpha) / "summary.json")
        graph_rows.append(_graph_row(f"dual α={_fmt(alpha)}", summary))
        hard = summary.get("hard_checks", {})
        hard_rows.append([
            _fmt(alpha), summary.get("status", "failed"),
            _fmt(hard.get("block_matches_double_loop_500")),
            _fmt(hard.get("all_bridges_satisfy_all_three_conditions")),
            _fmt(hard.get("all_row_costs_finite")),
            _fmt(hard.get("all_row_costs_le_own")),
        ])
        counts_first = summary["bridge_stats"]["first_rejection_component_counts"]
        counts_rho = summary["bridge_stats"]["rho_limiting_component_counts"]
        for index, component in enumerate(COMPONENTS):
            rejection_rows.append([_fmt(alpha), component, counts_first[index], counts_rho[index]])

    candidate_rows = _candidate_rows()
    alpha_reference, coverage_reference = _qualifying_alpha()
    resources = _resource_rows()
    with np.load(OUTPUT_ROOT / "graph_train/nodes.npz", allow_pickle=False) as saved:
        node_count = len(saved["row"])
    train_count = len(read_json(OUTPUT_ROOT / "split.json")["train_trials"])
    return "\n".join([
        "## 정렬+물리 AND 규칙",
        "",
        f"정렬 입력=tcn_align; 물리 입력=Theia PCA 192; q=dex1_right_q 측정값; 노드={node_count}; train trial={train_count}.",
        "d_a<min(D_a,i,D_a,j); d_P<α·min(D_P,i,D_P,j); |Δq|<0.24 rad; 시간 인접 same-trial 쌍 제외; 양방향; edge weight=5.",
        "첫 기각 순서=gripper→aligned→physical; 후보 N64는 aligned 공간; κ=κ_align; M=16.",
        "",
        "### 표 B — 그래프",
        "",
        _table(headers, graph_rows),
        "",
        _table(["α", "status", "500-node double loop", "all three bridge conditions", "finite C", "C≤C_own"], hard_rows),
        "",
        "### 성분별 첫 기각 수와 ρ 결정 수",
        "",
        _table(["α", "component", "first rejection count", "ρ limiting count"], rejection_rows),
        "",
        "### 표 C — 후보 (train / held-out, phase별)",
        "",
        _table([
            "α", "split", "phase", "coverage", "candidate n p50/p90",
            "other-trial candidates (train)", "other-trial weight mass mean",
            "max-weight other-trial fraction", "graph gain p50/p90 (train)",
            "other-trial phase match", "other-trial hand position p50/p90 mm",
            "max-weight grip error p50/p90 rad", "T_goal position p50/p90 mm",
            "T_goal rotation p50/p90 deg", "count with 64 candidates",
        ], candidate_rows),
        "",
        f"참고 기준 (bridge error≤0.05; hand position p90≤100 mm; held-out coverage 세 phase 평균 최대): α={alpha_reference}; coverage={coverage_reference}.",
        "",
        "### 자원",
        "",
        _table(["α", "stage", "wall s", "max PSS bytes", "workers", "exit code"], resources),
        "",
    ])


def run_dual_report() -> dict:
    report_path = campaign_report_path("boost_bc_gc_v1.md")
    external_path = OUTPUT_ROOT / "report.md"
    marker_path = OUTPUT_ROOT / "report.done.json"
    if not report_path.is_file() or not external_path.is_file() or not marker_path.is_file():
        raise PolicyLearningError("dual report source or existing report mirror/marker is missing")
    report = report_path.read_text(encoding="utf-8")
    title, remainder = report.split("\n\n", 1)
    heading = "## 정렬+물리 AND 규칙"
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
    return {"stage": "dual_report", "alpha_count": len(ALPHAS),
            "report_sha256": digest, "section_chars": len(section)}
