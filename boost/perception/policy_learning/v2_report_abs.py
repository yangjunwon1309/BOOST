from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from boost.perception.dataset_config import (ANALYSIS_ROOT, DERIVED_ROOT, TRIAL_GRADES_PATH,
                                             report_path as campaign_report_path)

from .common import OUTPUT_ROOT as V1_ROOT, PolicyLearningError, read_json, sha256_json
from .training import FLOW_CHECKPOINTS
from .v2_common import V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import DATA_DIR, NORM_PATH


ROOT = Path(__file__).resolve().parents[3]
DOC_REPORT = campaign_report_path("boost_gray_abs_v1.md")
GATE_IMAGE = ANALYSIS_ROOT / "head_rot_check/gray_head_orientation_gate.png"
U0_ANALYSIS_COPY = ANALYSIS_ROOT / "U0_preflight.json"
U1_ANALYSIS_SUMMARY = ANALYSIS_ROOT / "head_rot_check/U1_rotation.json"
ANALYSIS_REPORT = ANALYSIS_ROOT / "report/boost_gray_abs_v1.md"


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(_fmt(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _fmt(value, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "—"
        return f"{float(value):.{digits}g}"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _inputs() -> list[Path]:
    paths = [
        TRIAL_GRADES_PATH, V1_ROOT / "split.json", DERIVED_ROOT / "inputs_manifest.json",
        U0_ANALYSIS_COPY, ANALYSIS_ROOT / "trial_eligibility.json",
        ANALYSIS_ROOT / "report/apriltag_failure_files.json",
        ANALYSIS_ROOT / "report/gray_manifest_summary.json",
        ANALYSIS_ROOT / "report/gray_grasp_segments_summary.json",
        ANALYSIS_ROOT / "grasp_rule/summary.json",
        ANALYSIS_ROOT / "report/orange_grasp_segments_validation.json",
        ANALYSIS_ROOT / "report/implementation_fix_notes.json",
        ANALYSIS_ROOT / "report/policy_v2/sim_data_real_input_diag.json",
        ANALYSIS_ROOT / "report/policy_v2/bc_reuse.json",
        ANALYSIS_ROOT / "report/policy_v2/sim_calib_comparison.json",
        ANALYSIS_ROOT / "superseded/phase_thr2p7/phase_thr2p7_baseline.json",
        U1_ANALYSIS_SUMMARY, GATE_IMAGE,
        DERIVED_ROOT / "img_graph_theia_t/I1.done.json",
        DERIVED_ROOT / "img_graph_theia_t/I2.done.json",
        DERIVED_ROOT / "img_graph_theia_t/I3.done.json",
        DERIVED_ROOT / "img_graph_theia_t/graph/nodes.npz",
        DERIVED_ROOT / "img_graph_theia_t/graph_gsr/features.npy",
        V1_ROOT / "graph_train/nodes.npz", V1_ROOT / "dual_nolw/align/head_summary.json",
        V1_ROOT / "dual_nolw/pca/graph/summary.json",
        V1_ROOT / "dual_nolw/align/graph/summary.json",
        V1_ROOT / "dual_nolw/a1.5/graph/summary.json",
        DATA_DIR / "summary.json", NORM_PATH, V2_ROOT / "state.done.json",
        V2_ROOT / "bc/summary.json", V2_ROOT / "gc_abs/summary.json",
        V2_ROOT / "bc_training.done.json", V2_ROOT / "gc_abs.done.json", V2_ROOT / "labels_abs.done.json",
        V2_ROOT / "labels_abs/summary.json", V2_ROOT / "eval/summary.json",
        V2_ROOT / "eval/teacher_map_abs.json", V2_ROOT / "eval/teacher_highest_weight_node_abs.json",
        V2_ROOT / "sim_data/summary.json", V2_ROOT / "sim_calib/summary.json",
        V2_ROOT / "sim_calib/params.npz",
    ]
    paths.extend(V2_ROOT / "eval" / f"bc_ema_{step}.json" for step in FLOW_CHECKPOINTS)
    paths.extend(V2_ROOT / "eval" / f"gc_abs_ema_{step}.json" for step in FLOW_CHECKPOINTS)
    return paths


def _loss_rows(bc: dict, gc: dict) -> list[list[object]]:
    bc_loss = {int(item["step"]): item["mse"] for item in bc["loss_every_5000"]}
    gc_loss = {int(item["step"]): item["mse"] for item in gc["loss_every_5000"]}
    return [[step, bc_loss.get(step), gc_loss.get(step)] for step in sorted(set(bc_loss) | set(gc_loss))]


def _eval_rows(evaluation: dict) -> list[list[object]]:
    rows = []
    for step in FLOW_CHECKPOINTS:
        policy = evaluation["gc_abs"][str(step)]["policy_goal"]
        for phase in ("0", "1", "2"):
            item = policy["by_phase"][phase]
            rows.append([
                step, phase, item["count"],
                item["ee_target_position_error_mm"]["p50"], item["ee_target_position_error_mm"]["p90"],
                item["ee_target_rotation_error_deg"]["p50"], item["ee_target_rotation_error_deg"]["p90"],
                item["gripper_goal_rmse_rad"], item["ik_goal_right_arm_rmse_rad_mean"],
                item["ik_failure_rate"],
            ])
    return rows


def _bc_rows(evaluation: dict) -> list[list[object]]:
    rows = []
    for step in FLOW_CHECKPOINTS:
        policy = evaluation["bc"][str(step)]
        for phase in ("0", "1", "2"):
            item = policy["five_row_future_by_decision_phase"][phase]
            rows.append([step, phase, item["count"], item["right_arm_rmse_rad_mean"],
                         item["dex1_gripper_rmse_rad"]])
    return rows


def _reference_rows(evaluation: dict) -> list[list[object]]:
    result = []
    for name, record in (("labels_abs MAP", evaluation["teacher_map_abs"]),
                         ("highest-weight candidate", evaluation["teacher_highest_weight_node_abs"])):
        for phase in ("0", "1", "2"):
            item = record["by_phase"][phase]
            result.append([
                name, phase, item["count"], item["ee_target_position_error_mm"]["p50"],
                item["ee_target_position_error_mm"]["p90"],
                item["ee_target_rotation_error_deg"]["p50"], item["ee_target_rotation_error_deg"]["p90"],
                item["gripper_goal_rmse_rad"], item["ik_goal_right_arm_rmse_rad_mean"],
                item["ik_failure_rate"],
            ])
    return result


def _graph_rows() -> tuple[list[list[object]], list[list[object]]]:
    graphs = [
        ("PCA′", V1_ROOT / "dual_nolw/pca/graph/summary.json"),
        ("align′", V1_ROOT / "dual_nolw/align/graph/summary.json"),
        ("dual′ α=1.5", V1_ROOT / "dual_nolw/a1.5/graph/summary.json"),
    ]
    rows, checks = [], []
    for label, path in graphs:
        summary = read_json(path)
        bridge = summary["bridge_stats"]
        cost = summary["row_cost"]
        quality = summary["independent_validation"]["cross_trial_bridges"]
        rows.append([
            label, summary.get("status"), bridge.get("cross_trial_bridge_count"),
            bridge.get("same_trial_bridge_count"), bridge.get("cross_trial_bridge_node_fraction"),
            bridge.get("trial_pair_count"), bridge.get("phase_cross_trial_bridge_count"),
            bridge.get("before_to_after_cross_trial_bridge_count"), cost.get("C_lt_C_own_fraction"),
            cost.get("shortening_p50_p90"), quality.get("phase_match_fraction"),
            quality.get("right_hand_position_difference_mm_p50_p90"),
            quality.get("right_gripper_q_difference_rad_p50_p90"), quality.get("error_fraction"),
        ])
        hard = summary.get("hard_checks", {})
        checks.append([
            label, summary.get("status"), hard.get("block_matches_double_loop_500"),
            hard.get("all_bridges_satisfy_rule", hard.get("all_bridges_satisfy_all_three_conditions")),
            hard.get("all_row_costs_finite"), hard.get("all_row_costs_le_own"),
        ])
    return rows, checks


def _resource_rows() -> list[list[object]]:
    paths = [
        *(("derived", path) for path in sorted(DERIVED_ROOT.rglob("*.execution.json"))),
        *(("analysis", path) for path in sorted(ANALYSIS_ROOT.rglob("*.execution.json"))),
    ]
    rows = []
    for location, path in paths:
        try:
            record = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("exit_code") is None:
            continue
        rows.append([
            f"{location}/{path.relative_to(DERIVED_ROOT if location == 'derived' else ANALYSIS_ROOT)}",
            record.get("wall_time_s"),
            record.get("max_pss_bytes"), record.get("max_individual_process_pss_bytes"),
            record.get("memory_max_bytes"), record.get("worker_count"), record.get("exit_code"),
        ])
    return rows


def _build_report() -> str:
    grades_doc = read_json(TRIAL_GRADES_PATH)
    grades = grades_doc["grades"]
    eligibility = read_json(ANALYSIS_ROOT / "trial_eligibility.json")
    manifest_summary = read_json(ANALYSIS_ROOT / "report/gray_manifest_summary.json")
    grasp_summary = read_json(ANALYSIS_ROOT / "report/gray_grasp_segments_summary.json")
    grasp_rule = read_json(ANALYSIS_ROOT / "grasp_rule/summary.json")
    prior_baseline = read_json(ANALYSIS_ROOT / "superseded/phase_thr2p7/phase_thr2p7_baseline.json")
    bc_reuse = read_json(ANALYSIS_ROOT / "report/policy_v2/bc_reuse.json")
    sim_calib_comparison = read_json(ANALYSIS_ROOT / "report/policy_v2/sim_calib_comparison.json")
    failed_apriltag = read_json(ANALYSIS_ROOT / "report/apriltag_failure_files.json")
    implementation_fix_notes_path = ANALYSIS_ROOT / "report/implementation_fix_notes.json"
    try:
        with implementation_fix_notes_path.open(encoding="utf-8") as stream:
            implementation_fix_notes = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyLearningError(
            f"cannot read implementation-fix appendix {implementation_fix_notes_path}: {exc}"
        ) from exc
    if not isinstance(implementation_fix_notes, list):
        raise PolicyLearningError("implementation_fix_notes.json must contain a JSON list")
    grade_order = ("Best", "Okay", "Worse")
    split = read_json(V1_ROOT / "split.json")
    eligible_trials = set(split["trial_order"])
    grade_counts = {
        grade: sum(grades[trial] == grade for trial in eligible_trials) for grade in grade_order
    }
    eligible_frame_counts = eligibility["eligible_trial_frame_counts"]
    excluded_details = [
        f"{item['trial']} ({', '.join(item['reasons'])}; "
        f"data.csv frames={item['data_frame_count']}; U0 head JPEGs={item['u0_head_jpeg_count']})"
        for item in eligibility["excluded_trials"]
    ]
    u0 = read_json(U0_ANALYSIS_COPY)
    u1 = read_json(U1_ANALYSIS_SUMMARY)
    i1 = read_json(DERIVED_ROOT / "img_graph_theia_t/I1.done.json")["result"]
    i2 = read_json(DERIVED_ROOT / "img_graph_theia_t/I2.done.json")["result"]
    i3 = read_json(DERIVED_ROOT / "img_graph_theia_t/I3.done.json")["result"]
    with np.load(DERIVED_ROOT / "img_graph_theia_t/graph/nodes.npz", allow_pickle=False) as saved:
        image_nodes = len(saved["row"])
    gsr_features = np.load(DERIVED_ROOT / "img_graph_theia_t/graph_gsr/features.npy", mmap_mode="r", allow_pickle=False)
    graph_nodes, graph_checks = _graph_rows()
    head = read_json(V1_ROOT / "dual_nolw/align/head_summary.json")
    state = read_json(DATA_DIR / "summary.json")
    bc = read_json(V2_ROOT / "bc/summary.json")
    labels = read_json(V2_ROOT / "labels_abs/summary.json")
    gc = read_json(V2_ROOT / "gc_abs/summary.json")
    evaluation = read_json(V2_ROOT / "eval/summary.json")
    sim_data = read_json(V2_ROOT / "sim_data/summary.json")
    sim_calib = read_json(V2_ROOT / "sim_calib/summary.json")
    loss_rows = _loss_rows(bc, gc)
    eval_rows = _eval_rows(evaluation)
    bc_rows = _bc_rows(evaluation)
    reference_rows = _reference_rows(evaluation)
    calibration_rows = []
    for camera in ("head", "right_wrist"):
        values = sim_calib["camera_summary"][camera]
        distances = values["sim_real_cosine_distance_median"]
        for group in ("train_pairs", "held_out_pairs", "static_pairs"):
            for mode in ("raw", "mean_shift", "hybrid"):
                calibration_rows.append([camera, group, mode, distances[group][mode]])
    candidate_error = labels["absolute_error_summary"]
    asset_link = f"<{GATE_IMAGE}>"
    resource_rows = _resource_rows()
    real_input_diag = sim_data["real_input_standardized_state_diagnostic"]
    head_pixel_mae = np.asarray(
        [item["head_crop_pixel_mean_abs_difference"] for item in real_input_diag["pairs"]],
        dtype=np.float64,
    )
    grasp_dist_rows = []
    for label, key in (("fixed 2.7 (previous)", "previous_fixed_2p7"),
                       ("trial relative midpoint", "trial_relative_mid")):
        item = grasp_rule[key]
        grasp_dist_rows.append([
            label, item["total_segment_count"],
            item["per_trial_segment_count_distribution"],
            item["right_hand_segment_count_distribution"],
        ])
    old_eval = prior_baseline["held_out_100k"]
    new_eval_100k = {
        "bc": evaluation["bc"]["100000"]["five_row_future_by_decision_phase"],
        "gc_abs": evaluation["gc_abs"]["100000"]["policy_goal"]["by_phase"],
    }
    threshold_eval_rows = []
    for phase in ("0", "1", "2"):
        old_bc, new_bc = old_eval["bc"][phase], new_eval_100k["bc"][phase]
        for label, old_key, new_key in (
            ("BC arm RMSE rad", "arm_rmse_rad", "right_arm_rmse_rad_mean"),
            ("BC grip RMSE rad", "grip_rmse_rad", "dex1_gripper_rmse_rad"),
        ):
            threshold_eval_rows.append([
                label, phase, old_bc["rows"], old_bc[old_key], new_bc["count"], new_bc[new_key],
            ])
        old_gc, new_gc = old_eval["gc_abs"][phase], new_eval_100k["gc_abs"][phase]
        for label, old_key, new_key, stat in (
            ("GC abs position p50 mm", "position_p50_mm", "ee_target_position_error_mm", "p50"),
            ("GC abs position p90 mm", "position_p90_mm", "ee_target_position_error_mm", "p90"),
            ("GC abs rotation p50 deg", "rotation_p50_deg", "ee_target_rotation_error_deg", "p50"),
            ("GC abs rotation p90 deg", "rotation_p90_deg", "ee_target_rotation_error_deg", "p90"),
            ("GC abs grip RMSE rad", "grip_rmse_rad", "gripper_goal_rmse_rad", None),
            ("GC abs IK arm RMSE rad", "ik_arm_rmse_rad", "ik_goal_right_arm_rmse_rad_mean", None),
            ("GC abs IK failure rate", "ik_failure_rate", "ik_failure_rate", None),
        ):
            value = new_gc[new_key][stat] if stat is not None else new_gc[new_key]
            threshold_eval_rows.append([
                label, phase, old_gc["rows"], old_gc[old_key], new_gc["count"], value,
            ])
    old_dual = prior_baseline["dual_nolw_a1_5_graph"]
    new_dual = next(row for row in graph_nodes if row[0] == "dual′ α=1.5")
    dual_threshold_rows = [
        ["fixed 2.7", old_dual["cross_trial_bridges"], old_dual["same_trial_bridges"],
         old_dual["phase_bridges"], old_dual["C_lt_C_own_fraction"], old_dual["phase_match_fraction"],
         old_dual["error_fraction"]],
        ["trial relative", new_dual[2], new_dual[3], new_dual[6], new_dual[8], new_dual[10], new_dual[13]],
    ]
    orange_rows = [
        ["101 trials", "EXPECTED_TRIAL_COUNT from dataset_config; orange remains 101; gray uses present trials with at least 120 data.csv frames"],
        ["91/10", "split.json train/held-out lengths; orange rule random10_seed0"],
        ["6402 nodes", "graph_train/nodes.npz length used in checks and reports"],
        ["90 pairs / 16 trajectories / phase counts", "orange keeps its configured baseline; gray reads pairs.json and sampling.json"],
        ["parcel_orange", "orange objects.yaml remains the default; gray uses it only as a config path and does not read parcel settings"],
    ]
    return "\n".join([
        "# BOOST gray absolute v1",
        "",
        "## 데이터와 분할",
        "",
        _table(["Grade", "Trials"], [[grade, grade_counts[grade]] for grade in grade_order]),
        "",
        f"U0 inventory {eligibility['base_trial_count']}개 중 현재 데이터 경로에 있는 {eligibility['eligible_trial_count']}개 trial을 사용했습니다. 현재 존재하는 trial의 data.csv frame 수는 최소 {min(eligible_frame_counts.values())}개이며, 기준 미달은 {len(eligibility['under_threshold_trials'])}개입니다. {eligibility['missing_trial_directories']}는 폴더가 없어 제외했습니다. 102는 {eligible_frame_counts['path_wrist_experiment_102']} frames라 포함했습니다. Held-out 규칙은 `{split.get('held_out_rule', 'stratified10_seed0')}`입니다.",
        "제외 상세: " + "; ".join(excluded_details) + ".",
        "",
        _table(["Grade", "All", "Train", "Held-out"], [
            [grade, values["trial_count"], values["train_count"], values["held_out_count"]]
            for grade, values in split["grade_counts"].items()
        ]),
        "",
        "## Head 전처리 게이트",
        "",
        f"U0 (previously passed; not rerun): {u0['trial_count']} inventory trials, {u0['total_head_jpegs']} head JPEG, dimensions={u0['dimension_counts']}, mismatches={u0['dimension_mismatch_count']}, read errors={u0['read_error_count']}.",
        f"Eligibility: include data.csv frame_count >= {eligibility['minimum_total_frame_count_inclusive']} ({eligibility['minimum_duration_seconds']} s at {eligibility['frame_rate_hz']} Hz); under threshold={len(eligibility['under_threshold_trials'])}, missing folders={len(eligibility['missing_trial_directories'])}.",
        f"U1: {u1['trial_count']} eligible trials; rotated={u1['rotated_count']}; already rotated before resume={u1['skipped_after_count']}; pixel-check max difference={u1['pixel_check_max_abs_difference']} (limit 2).",
        f"Tag-free inputs manifest: {manifest_summary['trial_count']} trials, required={manifest_summary['required_files']}; P0 tag processing and P1/P2/P4 object association were not run.",
        f"Grasp segments: {grasp_summary['trial_count']} trials and {grasp_summary['segment_count']} segments from gripper command only; orange comparison {grasp_summary['orange_validation_summary_sha256']}.",
        "",
        "## Previous 2.7 threshold comparison",
        "",
        "The segment distribution below compares the preserved fixed-2.7 run with the trial-relative midpoint rerun. The align′ head now reports the eligible train-trial count from its phase-coordinate selection. The graph table below includes the rebuilt dual′ α=1.5 result.",
        "",
        _table(["Grasp rule", "Total segments", "Segments per trial", "Right-hand segments per trial"], grasp_dist_rows),
        "",
        f"Align′ eligible training trials: previous fixed 2.7 = {prior_baseline['head_eligible_train_trial_count']}; rebuilt trial-relative = {head['phase_coordinate']['eligible_train_trial_count']} (train split only). BC reuse: {bc_reuse['decision']} ({bc_reuse.get('reason', 'array hash comparison')}).",
        "",
        _table(["Grasp rule", "Cross-trial bridges", "Same-trial bridges", "Phase bridges", "C<C_own", "Phase match", "Error fraction"], dual_threshold_rows),
        "",
        _table(["Held-out metric (100k)", "Phase", "Fixed 2.7 rows", "Fixed 2.7", "Trial relative rows", "Trial relative"], threshold_eval_rows),
        "",
        f"sim_calib fitted-parameter arrays equal the fixed-2.7 run: {sim_calib_comparison['fitted_parameter_arrays_equal']}; maximum absolute difference={sim_calib_comparison['max_abs_difference']:.8g}. Whole params.npz array equality={sim_calib_comparison['all_arrays_equal']}; changed keys={sim_calib_comparison['changed_keys']} (provenance only={sim_calib_comparison['changed_keys_are_provenance_only']}).",
        "",
        f"The failed AprilTag re-extraction created {failed_apriltag['trial_apriltag_head_offline_csv_count']} trial CSV files; none were deleted.",
        "",
        f"![Gray head orientation and left-eye crop gate]({asset_link})",
        "",
        "The full 1280×480 head stereo frame was rotated 180°; the left-eye image is the rear 640 px crop after rotation. Three eligible trial first-frame crops were checked against same-trial real-head references in matched_views.jpg.",
        "",
        "## Orange 상수 전환",
        "",
        _table(["Former orange constant", "Gray handling"], orange_rows),
        "",
        "Orange-only diagnostics and the historical MuJoCo closed-loop evaluation retain their orange object-specific fixtures; none were run in this campaign.",
        "",
        "## P/I 단계",
        "",
        _table(["Stage", "Result"], [
            ["Manifest", f"{manifest_summary['trial_count']} eligible trials; no P0.done markers or tag outputs"],
            ["Grasp segments", f"{grasp_summary['trial_count']} eligible trials; orange triplet check passed={read_json(ANALYSIS_ROOT / 'report/orange_grasp_segments_validation.json')['all_triplets_match']}"],
            ["P0/P1/P2/P4", "Not run by the tag-free spec; P2_summary.json intentionally absent"],
            ["I1", f"{i1['trial_count']} trials; {i1['frame_count']} frames; model revision {i1['model_revision']}"],
            ["I2", f"{i2['trial_count']} trials; {i2['all_camera_valid_count']} rows linked to all cameras; P2 first-row checks report expected missing P2_summary.json"],
            ["I3", f"{i3.get('node_count', image_nodes)} nodes; {i3.get('row_count', '—')} linked rows"],
            ["GSR-common", f"{len(gsr_features)} nodes; feature shape {list(gsr_features.shape)}"],
        ]),
        "",
        "## Graph 결과 — dual′ α=1.5",
        "",
        _table(["Graph", "Status", "Cross-trial bridges", "Same-trial bridges", "Cross-trial node fraction", "Trial pairs", "Phase bridges", "Before→after bridges", "C<C_own fraction", "Shortening p50/p90", "Phase match", "Hand position diff mm p50/p90", "Grip diff rad p50/p90", "Error fraction"], graph_nodes),
        "",
        _table(["Graph", "Status", "500-node loop", "Bridge rules", "Finite C", "C≤C_own"], graph_checks),
        "",
        "## Contrastive head 학습·붕괴 검사",
        "",
        _table(["Step", "Loss", "Positive beats max negative"], [
            [item["step"], item["loss"], item["positive_beats_max_negative_fraction"]]
            for item in head["loss_alignment_log"]
        ]),
        "",
        f"Collapse check: {head['collapse']['hard_check']}; low-std dimensions={head['collapse']['low_std_dimension_count_below_1e-4']}; effective rank={head['collapse']['effective_rank_exp_entropy_normalized_singular_values']}; feature shape={head['feature_shape']}.",
        "",
        "## labels_abs",
        "",
        f"Rows={labels['row_count']}; goals shape={labels['goal_shape']}; hard checks={labels['hard_checks']}; node r+5 verification={labels['absolute_node_hard_check']}.",
        "",
        _table(["Reference", "Count", "Position p50/p90 mm", "Rotation p50/p90°"], [
            [name, record["count"], record["position_error_mm"], record["rotation_error_deg"]]
            for name, record in candidate_error.items()
        ]),
        "",
        "## BC·GC absolute 학습 loss",
        "",
        _table(["Step", "BC MSE", "GC abs MSE"], loss_rows),
        "",
        "## Held-out 실측 — BC five-row future action",
        "",
        _table(["Checkpoint", "Phase", "Rows", "Arm RMSE rad", "Grip RMSE rad"], bc_rows),
        "",
        "## Held-out 실측 — GC absolute 목표와 IK",
        "",
        _table(["Checkpoint", "Phase", "Rows", "Position p50 mm", "Position p90 mm", "Rotation p50°", "Rotation p90°", "Grip RMSE rad", "IK arm RMSE rad", "IK failure rate"], eval_rows),
        "",
        _table(["Reference", "Phase", "Rows", "Position p50 mm", "Position p90 mm", "Rotation p50°", "Rotation p90°", "Grip RMSE rad", "IK arm RMSE rad", "IK failure rate"], reference_rows),
        "",
        f"Runtime target agreement: rows={evaluation['runtime_t_goal_equivalence']['rows']}; max |ΔT_goal|={evaluation['runtime_t_goal_equivalence']['max_abs_difference']:.8g} (limit 1e-6).",
        "",
        "## Sim paired-frame 보정",
        "",
        f"Input: {sim_data['pair_count']} paired frames across {sim_data['trajectory_count']} trajectories; {sim_data['static_pair_count']} independent static pairs. Standardized real-input differences (thresholds head p50 <= 0.01 and right-wrist max <= 0.01): head p50/p90/max={real_input_diag['camera_summary']['head']['p50']:.8g}/{real_input_diag['camera_summary']['head']['p90']:.8g}/{real_input_diag['camera_summary']['head']['max']:.8g}; right-wrist p50/p90/max={real_input_diag['camera_summary']['right_wrist']['p50']:.8g}/{real_input_diag['camera_summary']['right_wrist']['p90']:.8g}/{real_input_diag['camera_summary']['right_wrist']['max']:.8g}. Numeric thresholds={real_input_diag['gate_summary']['numerical_thresholds']}; alignment assessment={real_input_diag['alignment_assessment']}. Head crop pixel MAE p50/p90/max={np.percentile(head_pixel_mae, 50):.8g}/{np.percentile(head_pixel_mae, 90):.8g}/{head_pixel_mae.max():.8g}. Pair 26 neighbor check={real_input_diag['pair_26_head_sequence_neighborhood']['alternate_within_0_01']}; calibration-excluded={sim_data['pair_calibration_excluded']}. Pair/P4 phase comparison is diagnostic only: {sim_data['pair_policy_phase_diagnostic']['match_count']} matches, {sim_data['pair_policy_phase_diagnostic']['mismatch_count']} differences. Calibration uses {sim_calib['fit_pair_count']} train pairs and {sim_calib['held_out_pair_count']} held-out pairs; aligned-frame exclusions={sim_calib['excluded_alignment_pairs']}. Thor mean-shift comparison is diagnostic only: {sim_calib['desktop_mean_shift_reproduction_diagnostic']}.",
        "",
        _table(["Camera", "Set", "Mode", "Sim–real cosine distance median"], calibration_rows),
        "",
        "## 실행 자원",
        "",
        _table(["Stage record", "Wall s", "Max tree PSS bytes", "Max process PSS bytes", "MemoryMax bytes", "Workers", "Exit"], resource_rows),
        "",
        "## Orange grep 부록",
        "",
        "In-scope count/path checks are dataset-derived; the orange defaults are unchanged. Orange diagnostics and separate orange-only MuJoCo evaluation paths remain outside the gray stage sequence.",
        "",
        _table(["Search hit", "Disposition"], [
            ["dataset_config.py orange entries and configs/perception/objects.yaml", "Preserved as the required orange default; selected only when BOOST_DATASET is unset/orange."],
            ["diagnose_* parcel_orange / 101 references", "Historical orange-only diagnostics; not invoked by the gray launchers."],
            ["object_pose_graph/report.py orange CAD measurements", "Historical orange report generator; gray final report is generated here from gray stage summaries."],
            ["boost/sim/mujoco/closed_loop_eval and sim_eval_v2_common.py orange parcel names", "Orange simulation fixtures; sim closed-loop evaluation is excluded by §6."],
            ["dual_report.py, tcn_variant_report.py, v2_report.py fixed graph/split/eval counts", "Replaced with graph/split/data-derived counts; orange renders the same baseline numbers."],
        ]),
        "",
        "## 구현 오류 수정 부록",
        "",
        _table(["Stage / issue", "Correction and verification"], [
            [item["stage"] + " / " + item["issue"], item["correction"] + " Checks: " + "; ".join(item["verified_checks"])]
            for item in implementation_fix_notes
        ]),
        "",
    ])


def run_gray_report() -> dict:
    paths = _inputs()
    input_hashes, input_sha = stage_hash(paths)
    config = {"report": "BOOST gray absolute v1; spec sections 1–6", "schema_version": 1}
    config_sha = sha256_json(config)
    output = V2_ROOT / "gray_abs_report.md"
    outputs = [output]
    done = validate_stage("report", input_sha, config_sha, outputs)
    if done is not None:
        DOC_REPORT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output, DOC_REPORT)
        ANALYSIS_REPORT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output, ANALYSIS_REPORT)
        return {"stage": "report", "skipped": True, **done["result"]}
    report = _build_report()
    V2_ROOT.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".md.tmp")
    temporary.write_text(report, encoding="utf-8")
    os.replace(temporary, output)
    DOC_REPORT.parent.mkdir(parents=True, exist_ok=True)
    doc_tmp = DOC_REPORT.with_suffix(".md.tmp")
    doc_tmp.write_text(report, encoding="utf-8")
    os.replace(doc_tmp, DOC_REPORT)
    ANALYSIS_REPORT.parent.mkdir(parents=True, exist_ok=True)
    analysis_tmp = ANALYSIS_REPORT.with_suffix(".md.tmp")
    analysis_tmp.write_text(report, encoding="utf-8")
    os.replace(analysis_tmp, ANALYSIS_REPORT)
    result = {
        "stage": "report", "output": str(DOC_REPORT), "report_sha256": __import__("hashlib").sha256(report.encode("utf-8")).hexdigest(),
        "input_hashes": input_hashes,
    }
    return finish_stage("report", input_sha, config_sha, outputs, result)
