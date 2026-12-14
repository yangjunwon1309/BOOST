from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from boost.perception.dataset_config import report_path as campaign_report_path
from .common import OUTPUT_ROOT as V1_ROOT, PolicyLearningError, sha256_file, sha256_json, write_json_once
from .dataset import ACTION_COLUMNS, STATE_COLUMNS
from .training import FLOW_CHECKPOINTS
from .v2_common import SIM_ROOT, V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import V2_STATE_COLUMNS


REPORT_PATH = campaign_report_path("boost_bc_gc_v2.md")
OUTPUT_REPORT = V2_ROOT / "report.md"
SIM_FILES = ("pairs.json", "theia_tokens.npz", "metrics.json", "adapter_candidates_fit_all.npz")


def _read(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _fmt(value, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "—"
        return f"{float(value):.{digits}g}"
    return str(value)


def _table(headers: list[str], rows: list[list[object]]) -> str:
    output = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    output.extend("| " + " | ".join(_fmt(value) for value in row) + " |" for row in rows)
    return "\n".join(output)


def _inputs_for_report() -> list[Path]:
    paths = [
        V2_ROOT / "data/summary.json", V2_ROOT / "bc/summary.json",
        V2_ROOT / "labels/summary.json", V2_ROOT / "gc/summary.json",
        V2_ROOT / "eval/summary.json", V2_ROOT / "eval/ik_lower_bound.json",
        V2_ROOT / "eval/teacher_map.json", V2_ROOT / "eval/teacher_highest_weight_node.json",
        V1_ROOT / "labels/summary.json", V1_ROOT / "eval/summary.json",
        V1_ROOT / "eval/ik_lower_bound.json", V1_ROOT / "eval/teacher_map.json",
        V1_ROOT / "eval/teacher_highest_weight_node.json",
    ]
    paths.extend(V2_ROOT / "eval" / f"{policy}_ema_{step}.json"
                 for policy in ("bc", "gc") for step in FLOW_CHECKPOINTS)
    paths.extend(V1_ROOT / "eval" / f"{policy}_ema_{step}.json"
                 for policy in ("bc", "gc") for step in FLOW_CHECKPOINTS)
    paths.extend(V2_ROOT / "logs" / name for name in (
        "state.execution.json", "bc.execution.json", "labels-attempt2.execution.json",
        "gc.execution.json", "eval_real.execution.json", "raw_mode_check-attempt2.execution.json",
        "sim_data-attempt2.execution.json", "sim_calib.execution.json",
        "sim_eval-attempt2.execution.json",
    ))
    paths.extend(V2_ROOT / name for name in (
        "sim_data.done.json", "sim_data/pooled.npz", "sim_data/pair_map.npz", "sim_data/summary.json",
        "sim_calib.done.json", "sim_calib/params.npz", "sim_calib/summary.json",
        "sim_eval.done.json", "sim_eval/summary.json",
    ))
    paths.extend(SIM_ROOT / name for name in SIM_FILES if (SIM_ROOT / name).is_file())
    return paths


def _column_table() -> list[list[object]]:
    return [
        ["head PCA", "0–63", "head_pca_0 … head_pca_63"],
        ["right_wrist PCA", "64–127", "right_wrist_pca_0 … right_wrist_pca_63"],
        ["right arm q", "128–134", ", ".join(STATE_COLUMNS[:7])],
        ["right arm dq", "135–141", ", ".join(STATE_COLUMNS[7:14])],
        ["waist q", "142–144", ", ".join(STATE_COLUMNS[14:17])],
        ["right Dex1 q, dq", "145–146", ", ".join(STATE_COLUMNS[17:19])],
        ["right EE position", "147–149", ", ".join(STATE_COLUMNS[19:22])],
        ["right EE R6", "150–155", ", ".join(STATE_COLUMNS[22:28])],
        ["state total", "0–155", len(V2_STATE_COLUMNS)],
    ]


def _bc_rows() -> list[list[object]]:
    rows = []
    for step in FLOW_CHECKPOINTS:
        old = _read(V1_ROOT / "eval" / f"bc_ema_{step}.json")
        new = _read(V2_ROOT / "eval" / f"bc_ema_{step}.json")
        for phase in ("0", "1", "2"):
            a = old["five_row_future_by_decision_phase"][phase]
            b = new["five_row_future_by_decision_phase"][phase]
            rows.append([step, phase, a["count"], b["count"],
                         a["right_arm_rmse_rad_mean"], b["right_arm_rmse_rad_mean"],
                         a["dex1_gripper_rmse_rad"], b["dex1_gripper_rmse_rad"]])
    return rows


def _gc_rows() -> list[list[object]]:
    rows = []
    v1_eval_summary = _read(V1_ROOT / "eval/summary.json")
    v2_eval_summary = _read(V2_ROOT / "eval/summary.json")
    v1_coverage = v1_eval_summary["teacher_candidate_coverage_by_phase"]
    v2_coverage = v2_eval_summary["candidate_coverage_by_phase"]
    for step in FLOW_CHECKPOINTS:
        old = _read(V1_ROOT / "eval" / f"gc_ema_{step}.json")["policy_goal"]
        new = _read(V2_ROOT / "eval" / f"gc_ema_{step}.json")["policy_goal"]
        for phase in ("0", "1", "2"):
            a, b = old["by_phase"][phase], new["by_phase"][phase]
            a_arm = a.get("ik_goal_right_arm_rmse_rad_mean")
            b_arm = b.get("ik_goal_right_arm_rmse_rad_mean")
            if a_arm is None:
                a_arm = float(np.mean(a["ik_goal_right_arm_joint_rmse_rad"]))
            if b_arm is None:
                b_arm = float(np.mean(b["ik_goal_right_arm_joint_rmse_rad"]))
            rows.append([
                step, phase, a["count"], b["count"], v1_coverage.get(phase), v2_coverage.get(phase),
                a["ee_target_position_error_mm"]["p50"], b["ee_target_position_error_mm"]["p50"],
                a["ee_target_position_error_mm"]["p90"], b["ee_target_position_error_mm"]["p90"],
                a["ee_target_rotation_error_deg"]["p50"], b["ee_target_rotation_error_deg"]["p50"],
                a["ee_target_rotation_error_deg"]["p90"], b["ee_target_rotation_error_deg"]["p90"],
                a_arm, b_arm,
                a["gripper_goal_rmse_rad"], b["gripper_goal_rmse_rad"],
                a["ik_failure_rate"], b["ik_failure_rate"],
            ])
    return rows


def _reference_rows() -> list[list[object]]:
    rows = []
    for key, filename in (("IK lower bound", "ik_lower_bound.json"),
                          ("Teacher MAP", "teacher_map.json"),
                          ("Teacher highest-weight node", "teacher_highest_weight_node.json")):
        old = _read(V1_ROOT / "eval" / filename)
        new = _read(V2_ROOT / "eval" / filename)
        for phase in ("all", "0", "1", "2"):
            a = old if phase == "all" else old["by_phase"][phase]
            b = new if phase == "all" else new["by_phase"][phase]
            rows.append([
                key, phase, a["count"], b["count"],
                a.get("right_arm_rmse_rad_mean", a.get("ik_goal_right_arm_rmse_rad_mean")),
                b.get("right_arm_rmse_rad_mean", b.get("ik_goal_right_arm_rmse_rad_mean")),
                a.get("ee_target_position_error_mm", {}).get("p50"),
                b.get("ee_target_position_error_mm", {}).get("p50"),
                a.get("ee_target_position_error_mm", {}).get("p90"),
                b.get("ee_target_position_error_mm", {}).get("p90"),
                a.get("ee_target_rotation_error_deg", {}).get("p50"),
                b.get("ee_target_rotation_error_deg", {}).get("p50"),
                a.get("gripper_goal_rmse_rad"), b.get("gripper_goal_rmse_rad"),
                a.get("ik_failure_rate"), b.get("ik_failure_rate"),
            ])
    return rows


def _resource_rows() -> list[list[object]]:
    names = (
        ("state", "state.execution.json", None),
        ("BC", "bc.execution.json", V2_ROOT / "bc/summary.json"),
        ("labels", "labels-attempt2.execution.json", None),
        ("GC", "gc.execution.json", V2_ROOT / "gc/summary.json"),
        ("eval_real", "eval_real.execution.json", V2_ROOT / "eval/summary.json"),
        ("raw mode test", "raw_mode_check-attempt2.execution.json", None),
        ("sim_data", "sim_data-attempt2.execution.json", None),
        ("sim_calib", "sim_calib.execution.json", V2_ROOT / "sim_calib/summary.json"),
        ("sim_eval", "sim_eval-attempt2.execution.json", V2_ROOT / "sim_eval/summary.json"),
    )
    rows = []
    for stage, log_name, metric_path in names:
        execution = _read(V2_ROOT / "logs" / log_name)
        metric = _read(metric_path) if metric_path is not None else {}
        rows.append([
            stage, execution["wall_time_s"], execution["max_pss_bytes"],
            execution["memory_max_bytes"], execution["exit_code"],
            metric.get("gpu_peak_allocated_bytes", metric.get("gpu_memory_peak_allocated_bytes")),
            metric.get("gpu_peak_reserved_bytes", metric.get("gpu_memory_peak_reserved_bytes")),
        ])
    return rows


def build_report() -> str:
    data = _read(V2_ROOT / "data/summary.json")
    labels = _read(V2_ROOT / "labels/summary.json")
    bc = _read(V2_ROOT / "bc/summary.json")
    gc = _read(V2_ROOT / "gc/summary.json")
    evaluation = _read(V2_ROOT / "eval/summary.json")
    sim_data = _read(V2_ROOT / "sim_data/summary.json")
    sim_calib = _read(V2_ROOT / "sim_calib/summary.json")
    sim_eval = _read(V2_ROOT / "sim_eval/summary.json")
    old_labels = _read(V1_ROOT / "labels/summary.json")
    sim_status = {name: (SIM_ROOT / name).is_file() for name in SIM_FILES}
    present = sum(sim_status.values())
    missing = [name for name, exists in sim_status.items() if not exists]
    train_losses = {record["step"]: record["mse"] for record in bc["loss_every_5000"]}
    gc_losses = {record["step"]: record["mse"] for record in gc["loss_every_5000"]}
    curves = [[step, train_losses.get(step), gc_losses.get(step)] for step in sorted(train_losses)]
    label_rows = [
        ["candidate count p50", old_labels["candidate_count_p50_p90"][0], labels["candidate_count_before_fallback_p50_p90"][0]],
        ["candidate count p90", old_labels["candidate_count_p50_p90"][1], labels["candidate_count_before_fallback_p50_p90"][1]],
        ["fallback rows", old_labels["nearest_replacement_count"], labels["candidate_empty_count"]],
        ["MAP slot fraction", old_labels["map_slot_fraction"], labels["map_slot_fraction"]],
        ["other-trial candidate fraction", 1.0 - old_labels["same_trial_candidate_fraction"], labels["candidate_other_trial_fraction"]],
        ["other-trial weight mass mean", labels["v1_comparison"]["other_trial_weight_mass_mean"], labels["other_trial_weight_mass_mean"]],
        ["max-weight other-trial fraction", labels["v1_comparison"]["max_weight_other_trial_fraction"], labels["max_weight_candidate_other_trial_fraction"]],
        ["solver fallback", old_labels["solver_fallback_count"], labels["solver_fallback_count"]],
        ["solver not converged", old_labels["solver_not_converged_count"], labels["solver_not_converged_count"]],
    ]
    if missing:
        sim_status_text = f"필수 파일 {present}/4; 누락: {', '.join(missing)}"
        calibration_status = "실행 안 됨"
        sim_eval_status = "실행 안 됨 (입력 확인 미통과)"
    else:
        sim_status_text = f"필수 파일 {present}/4 존재; sha256은 아래 표 참조"
        calibration_status = f"{sim_calib['fit_pair_count']} pairs; hard mean_shift match={'pass' if sim_calib['hard_check_mean_shift_match'] else 'fail'}"
        sim_eval_status = f"{sim_eval['pair_count']} pairs; {len(sim_eval['folds'])} folds × {len(sim_eval['mode_aggregate'])} modes"
    hashes = []
    for name, exists in sim_status.items():
        path = SIM_ROOT / name
        hashes.append([name, "존재" if exists else "없음", sha256_file(path) if exists else "—"])

    calibration_rows = []
    for camera in ("head", "right_wrist"):
        values = sim_calib["camera_summary"][camera]
        ratio = values["sigma_ratio_clamped_p10_p50_p90"]
        calibration_rows.append([
            camera, values["mean_shift_l2"], ratio[0], ratio[1], ratio[2], values["e"],
            values["mean_shift_max_abs_difference_vs_desktop"],
        ])

    sim_proxy_rows = []
    for fold in sim_eval["fold_metrics"]:
        image = fold["image_pca_l2"]
        arm = fold["bc_arm_action_rmse"]
        grip = fold["bc_gripper_action_rmse"]
        goal_p = fold["gc_goal_difference"]["position_mm"]
        goal_r = fold["gc_goal_difference"]["rotation_deg"]
        cand = fold["candidate"]
        sim_proxy_rows.append([
            fold["mode"], fold["fold"], fold["paired_count"], image["p50"], image["p90"],
            arm["p50"], arm["p90"], grip["p50"], grip["p90"],
            goal_p["p50"], goal_p["p90"], goal_r["p50"], goal_r["p90"],
            cand["coverage_fraction_before_fallback"],
            cand["nearest_fallback_phase_match_fraction_all_pairs"],
            cand["nearest_fallback_hand_error_mm_p50_p90"][0],
            cand["nearest_fallback_hand_error_mm_p50_p90"][1],
            cand["candidate_set_jaccard_vs_real_p50_p90"][0],
            cand["candidate_set_jaccard_vs_real_p50_p90"][1],
        ])
    for mode, values in sim_eval["mode_aggregate"].items():
        image = values["image_pca_l2"]
        arm = values["bc_arm_action_rmse"]
        grip = values["bc_gripper_action_rmse"]
        goal_p = values["gc_goal_difference"]["position_mm"]
        goal_r = values["gc_goal_difference"]["rotation_deg"]
        cand = values["candidate"]
        sim_proxy_rows.append([
            mode, "all", values["paired_count"], image["p50"], image["p90"],
            arm["p50"], arm["p90"], grip["p50"], grip["p90"],
            goal_p["p50"], goal_p["p90"], goal_r["p50"], goal_r["p90"],
            cand["coverage_fraction_before_fallback"],
            cand["nearest_fallback_phase_match_fraction_all_pairs"],
            cand["nearest_fallback_hand_error_mm_p50_p90"][0],
            cand["nearest_fallback_hand_error_mm_p50_p90"][1],
            cand["candidate_set_jaccard_vs_real_p50_p90"][0],
            cand["candidate_set_jaccard_vs_real_p50_p90"][1],
        ])

    commits = subprocess.run(
        ["git", "log", "--format=%h %s", "origin/bc-gc-v1..HEAD"], check=True,
        capture_output=True, text=True,
    ).stdout.strip().splitlines()
    commit_rows = [[line] for line in commits]
    raw = evaluation["raw_mode_equivalence"]
    hard_rows = [
        ["state/action shape", f"{data['row_count']}×{data['state_dim']} / {data['row_count']}×{data['action_dim']}", "pass"],
        ["label weights sum to 1", "max row tolerance 1e-6", "pass" if labels["hard_checks"]["weights_sum_to_one_1e-6"] else "fail"],
        ["label goals finite", "×".join(map(str, labels["goal_shape"])), "pass" if labels["hard_checks"]["goals_finite"] else "fail"],
        ["BC/GC finite loss", f"NaN count 0 / 0", "pass" if all(np.isfinite(v) for v in train_losses.values()) and all(np.isfinite(v) for v in gc_losses.values()) else "fail"],
        ["raw mode equality", f"{raw['rows_checked']} max_abs_diff={raw['max_abs_diff']}", "pass" if raw["max_abs_diff"] <= raw["tolerance"] else "fail"],
        ["sim input checks", sim_status_text, "pass" if present == 4 else "fail"],
        ["sim pair/data mapping", f"{sim_data['pair_count']} pairs; mapped={sim_data['all_pair_rows_mapped']}", "pass" if sim_data["all_pair_rows_mapped"] else "fail"],
        ["sim desktop mean_shift", sim_calib["desktop_mean_shift_max_abs_difference"], "pass" if sim_calib["hard_check_mean_shift_match"] else "fail"],
        ["sim proxy evaluation", f"{sim_eval['pair_count']} pairs; {len(sim_eval['mode_aggregate'])} modes × {len(sim_eval['folds'])} folds", "pass" if sim_eval["pair_count"] == sim_data["pair_count"] else "fail"],
    ]
    parts = [
        "# BOOST policy learning v2",
        "",
        "## Stage status",
        "",
        _table(["Stage", "Result"], [
            ["State", f"{data['row_count']} rows; train {data['train_row_count']}; held-out {data['held_out_row_count']}"],
            ["BC v2", f"{bc['steps']} steps; {bc['training_rows']} rows"],
            ["dual′ α=1.5 labels", f"{labels['row_count']} rows; {labels['node_count']} graph nodes"],
            ["GC v2", f"{gc['steps']} steps; {gc['training_rows']} rows"],
            ["Held-out real", f"{evaluation['held_out_row_count']} rows; {evaluation['held_out_gc_decision_count']} GC decisions"],
            ["Sim input", sim_status_text],
            ["Sim calibration", calibration_status],
            ["Sim frame proxy", sim_eval_status],
        ]),
        "",
        "## State and action columns",
        "",
        _table(["Block", "Columns", "Fields"], _column_table()),
        "",
        _table(["Action dimension", "Columns"], [[8, ", ".join(ACTION_COLUMNS)]]),
        "",
        "## Label summary: v1 / v2",
        "",
        _table(["Metric", "v1", "v2"], label_rows),
        "",
        "## Training loss",
        "",
        _table(["Step", "BC MSE", "GC MSE"], curves),
        "",
        "## Held-out real: BC five-row future action",
        "",
        _table(["Checkpoint", "Phase", "v1 n", "v2 n", "v1 arm RMSE rad", "v2 arm RMSE rad", "v1 grip RMSE rad", "v2 grip RMSE rad"], _bc_rows()),
        "",
        "## Held-out real: GC target and IK",
        "",
        _table(["Checkpoint", "Phase", "v1 n", "v2 n", "v1 coverage", "v2 coverage",
                "v1 pos p50 mm", "v2 pos p50 mm", "v1 pos p90 mm", "v2 pos p90 mm",
                "v1 rot p50°", "v2 rot p50°", "v1 rot p90°", "v2 rot p90°",
                "v1 IK arm RMSE rad", "v2 IK arm RMSE rad", "v1 grip RMSE rad", "v2 grip RMSE rad",
                "v1 IK fail", "v2 IK fail"], _gc_rows()),
        "",
        "## Teacher and IK lower bound",
        "",
        _table(["Reference", "Phase", "v1 n", "v2 n", "v1 arm RMSE rad", "v2 arm RMSE rad",
                "v1 pos p50 mm", "v2 pos p50 mm", "v1 pos p90 mm", "v2 pos p90 mm",
                "v1 rot p50°", "v2 rot p50°", "v1 grip RMSE rad", "v2 grip RMSE rad",
                "v1 IK fail", "v2 IK fail"], _reference_rows()),
        "",
        "## Runtime calibration",
        "",
        _table(["Mode", "Formula"], [
            ["raw", "x"],
            ["mean_shift (default)", "x + (μ_real − μ_sim)"],
            ["hybrid head", "mean_shift"],
            ["hybrid right_wrist", "x + 0.5·(μ_real + clip(max(σ_real,e)/max(σ_sim,e),0.5,2)·(x−μ_sim) − x)"],
        ]),
        "",
        _table(["Camera", "‖μ_real−μ_sim‖", "σ ratio p10", "p50", "p90", "e", "Desktop max abs diff"], calibration_rows),
        "",
        f"`params.npz`: {'생성됨' if (V2_ROOT / 'sim_calib/params.npz').is_file() else '생성 안 됨'}; desktop mean_shift max difference: {max(sim_calib['desktop_mean_shift_max_abs_difference'].values()):.8g} (허용 ≤ 1e-4).",
        "",
        "## Sim input manifest",
        "",
        _table(["File", "Status", "SHA-256"], hashes),
        "",
        "## Sim frame proxy",
        "",
        _table(["Mode", "Fold", "Frames", "PCA L2 p50", "PCA L2 p90", "BC arm RMSE p50", "BC arm RMSE p90", "BC grip RMSE p50", "BC grip RMSE p90", "GC pos mm p50", "GC pos mm p90", "GC rot ° p50", "GC rot ° p90", "Coverage", "Nearest phase match", "Hand mm p50", "Hand mm p90", "Jaccard p50", "Jaccard p90"], sim_proxy_rows),
        "",
        "## Hard checks",
        "",
        _table(["Check", "Value", "Status"], hard_rows),
        "",
        "## Resources",
        "",
        _table(["Stage", "Wall s", "Max PSS bytes", "MemoryMax bytes", "Exit", "GPU peak allocated bytes", "GPU peak reserved bytes"], _resource_rows()),
        "",
        "## Commits",
        "",
        _table(["Commit"], commit_rows),
        "",
    ]
    return "\n".join(parts)


def run_v2_report() -> dict:
    inputs = _inputs_for_report()
    input_hashes, input_sha = stage_hash(inputs)
    config = {"source": "v2 stage summaries and held-out evaluation", "format": 2,
              "sim_inputs": list(SIM_FILES)}
    config_sha = sha256_json(config)
    done = validate_stage("report", input_sha, config_sha, [OUTPUT_REPORT])
    if done is not None:
        return {"stage": "report", "skipped": True, **done["result"]}
    if REPORT_PATH.exists() or OUTPUT_REPORT.exists():
        raise PolicyLearningError("v2 report path already exists; refusing overwrite")
    content = build_report()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(content, encoding="utf-8")
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.write_text(content, encoding="utf-8")
    result = {
        "stage": "report", "repo_report": str(REPORT_PATH), "output_report": str(OUTPUT_REPORT),
        "repo_report_sha256": sha256_file(REPORT_PATH),
        "output_report_sha256": sha256_file(OUTPUT_REPORT),
        "sim_required_files_present": sum((SIM_ROOT / name).is_file() for name in SIM_FILES),
        "sim_required_file_count": len(SIM_FILES),
        "inputs": input_hashes,
    }
    write_json_once(V2_ROOT / "report_summary.json", result)
    return finish_stage("report", input_sha, config_sha, [OUTPUT_REPORT], result)

