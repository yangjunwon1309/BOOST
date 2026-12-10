from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from boost.perception.dataset_config import DERIVED_ROOT, TRIAL_GRADES_PATH

from .common import OUTPUT_ROOT as V1_ROOT, PolicyLearningError, read_json, sha256_json
from .training import FLOW_CHECKPOINTS
from .v2_common import V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import DATA_DIR, NORM_PATH


ROOT = Path(__file__).resolve().parents[3]
DOC_REPORT = ROOT / "docs/reports/boost_gray_abs_v1.md"
DOC_ASSETS = ROOT / "docs/reports/boost_gray_abs_v1_assets"
GATE_IMAGE = DERIVED_ROOT / "report/head_rot_check/gray_head_orientation_gate.png"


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
        TRIAL_GRADES_PATH, V1_ROOT / "split.json", V1_ROOT / "inputs_manifest.json",
        DERIVED_ROOT / "report/U0_preflight.json", DERIVED_ROOT / "report/U1_rotation.json",
        DERIVED_ROOT / "report/U2_pose_transform.r1.json", GATE_IMAGE,
        DERIVED_ROOT / "P2_summary.json",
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
        V2_ROOT / "bc.done.json", V2_ROOT / "gc_abs.done.json", V2_ROOT / "labels_abs.done.json",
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
    paths = sorted(DERIVED_ROOT.rglob("*.execution.json"))
    rows = []
    for path in paths:
        try:
            record = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("exit_code") is None:
            continue
        rows.append([
            str(path.relative_to(DERIVED_ROOT)), record.get("wall_time_s"),
            record.get("max_pss_bytes"), record.get("max_individual_process_pss_bytes"),
            record.get("memory_max_bytes"), record.get("worker_count"), record.get("exit_code"),
        ])
    return rows


def _build_report() -> str:
    grades_doc = read_json(TRIAL_GRADES_PATH)
    grades = grades_doc["grades"]
    grade_order = ("Best", "Okay", "Worse")
    grade_counts = {grade: sum(value == grade for value in grades.values()) for grade in grade_order}
    split = read_json(V1_ROOT / "split.json")
    u0 = read_json(DERIVED_ROOT / "report/U0_preflight.json")
    u1 = read_json(DERIVED_ROOT / "report/U1_rotation.json")
    u2 = read_json(DERIVED_ROOT / "report/U2_pose_transform.r1.json")
    p2 = read_json(DERIVED_ROOT / "P2_summary.json").get("result", {})
    manifest = read_json(V1_ROOT / "inputs_manifest.json")
    p1_count = sum((DERIVED_ROOT / trial / "P1.done.json").is_file() for trial in manifest["trials"])
    p4_count = sum((DERIVED_ROOT / trial / "P4.done.json").is_file() for trial in manifest["trials"])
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
    crop_image = DOC_ASSETS / GATE_IMAGE.name
    DOC_ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(GATE_IMAGE, crop_image)
    asset_link = f"boost_gray_abs_v1_assets/{crop_image.name}"
    resource_rows = _resource_rows()
    orange_rows = [
        ["101 trials", "EXPECTED_TRIAL_COUNT from dataset_config; orange remains 101; gray 110"],
        ["91/10", "split.json train/held-out lengths; orange rule random10_seed0"],
        ["6402 nodes", "graph_train/nodes.npz length used in checks and reports"],
        ["90 pairs / 16 trajectories / phase counts", "orange keeps its configured baseline; gray reads pairs.json and sampling.json"],
        ["parcel_orange", "orange objects.yaml remains the default; object pose code selects parcel_name from dataset_config"],
    ]
    return "\n".join([
        "# BOOST gray absolute v1",
        "",
        "## 데이터와 분할",
        "",
        _table(["Grade", "Trials"], [[grade, grade_counts[grade]] for grade in grade_order]),
        "",
        f"전체 {len(grades)}개 trial을 학습 데이터에 사용했습니다. Held-out 규칙은 `{split.get('held_out_rule', 'stratified10_seed0')}`입니다.",
        "",
        _table(["Grade", "All", "Train", "Held-out"], [
            [grade, values["trial_count"], values["train_count"], values["held_out_count"]]
            for grade, values in split["grade_counts"].items()
        ]),
        "",
        "## Head 전처리 게이트",
        "",
        f"U0: {u0['trial_count']} trials, {u0['total_head_jpegs']} head JPEG, dimensions={u0['dimension_counts']}, mismatches={u0['dimension_mismatch_count']}, read errors={u0['read_error_count']}.",
        f"U1: rotated={u1['rotated_count']}, pixel-check max difference={u1['pixel_check_max_abs_difference']} (limit 2).",
        f"U2: pose equivalence passed={u2['pose_equivalence']['gate']['passed']}; image re-extract passed={u2['image_reextract']['gate']['passed']}; checked trials={u2['image_reextract']['trial_names']}.",
        "",
        f"![Gray head orientation and left-eye crop gate]({asset_link})",
        "",
        "The full 1280×480 head stereo frame was rotated 180°; the left-eye image is the rear 640 px crop after rotation. The three first head frames use the same trial order as the preflight gate.",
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
            ["P0", f"{len(manifest['trials'])} manifest trials; all {len(manifest['trials'])} P0 records are supplied to P1"],
            ["P1", f"{p1_count}/{len(manifest['trials'])} per-trial records"],
            ["P2", f"{p2.get('trial_count', len(manifest['trials']))} trials; stop_required={p2.get('stop_required', False)}"],
            ["P4", f"{p4_count}/{len(manifest['trials'])} per-trial records"],
            ["I1", f"{i1['trial_count']} trials; {i1['frame_count']} frames; model revision {i1['model_revision']}"],
            ["I2", f"{i2['trial_count']} trials; {i2['all_camera_valid_count']} rows linked to all cameras"],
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
        f"Input: {sim_data['pair_count']} paired frames across {sim_data['trajectory_count']} trajectories; {sim_data['static_pair_count']} independent static pairs. Full-set desktop mean-shift max abs differences={sim_data['desktop_mean_shift_max_abs_difference']} (limit 1e-4). Real input standardized state max difference={sim_data['real_input_standardized_state_match']['max_abs_difference']:.8g} (limit 0.01). Calibration fit pairs={sim_calib['fit_pair_count']} train-only; held-out pairs={sim_calib['held_out_pair_count']}.",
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
    result = {
        "stage": "report", "output": str(DOC_REPORT), "report_sha256": __import__("hashlib").sha256(report.encode("utf-8")).hexdigest(),
        "input_hashes": input_hashes,
    }
    return finish_stage("report", input_sha, config_sha, outputs, result)
