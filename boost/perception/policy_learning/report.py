from __future__ import annotations

import subprocess
import time
from pathlib import Path

from .common import (
    OUTPUT_ROOT, ROOT, PolicyLearningError, finish_stage, load_manifest, read_json,
    sha256_file, sha256_json, validate_done,
)


REPORT_PATH = ROOT / "docs" / "reports" / "boost_bc_gc_v1.md"
REPORT_OUTPUT = OUTPUT_ROOT / "report.md"
BASE_COMMIT = "dc63211"
CHECKPOINTS = (25_000, 50_000, 75_000, 100_000)
PHASE_NAMES = {"0": "pre-grasp", "1": "grasping", "2": "post-release"}


def _json(path: Path) -> dict:
    import json

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PolicyLearningError(f"cannot read report input {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PolicyLearningError(f"expected JSON object in report input: {path}")
    return value


def _number(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number or number in (float("inf"), float("-inf")):
        return "—"
    return f"{number:.{digits}g}"


def _vector(values) -> str:
    if values is None:
        return "—"
    return "[" + ", ".join(_number(value, 4) for value in values) + "]"


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def _execution_files() -> dict[str, Path]:
    logs = OUTPUT_ROOT / "logs"
    result = {}
    for stage in ("split", "tests", "ik", "data", "graph_train", "labels", "bc", "gc", "eval"):
        candidates = sorted(logs.glob(f"{stage}*.execution.json"), key=lambda path: path.stat().st_mtime_ns)
        successful = [path for path in candidates if _json(path).get("exit_code") == 0]
        if successful:
            result[stage] = successful[-1]
    required = ("split", "ik", "data", "graph_train", "labels", "bc", "gc", "eval")
    missing = [stage for stage in required if stage not in result]
    if missing:
        raise PolicyLearningError(f"successful stage execution records are missing: {missing}")
    return result


def _input_paths() -> list[Path]:
    paths = [
        OUTPUT_ROOT / "split.json", OUTPUT_ROOT / "data.done.json", OUTPUT_ROOT / "norm.npz",
        OUTPUT_ROOT / "eval" / "ik_hard_checks.json", OUTPUT_ROOT / "ik.done.json",
        OUTPUT_ROOT / "graph_train" / "tau_kappa.json", OUTPUT_ROOT / "graph_train.done.json",
        OUTPUT_ROOT / "labels" / "summary.json", OUTPUT_ROOT / "labels.done.json",
        OUTPUT_ROOT / "bc" / "summary.json", OUTPUT_ROOT / "bc_training.done.json",
        OUTPUT_ROOT / "gc" / "summary.json", OUTPUT_ROOT / "gc_training.done.json",
        OUTPUT_ROOT / "eval" / "summary.json", OUTPUT_ROOT / "evaluation.done.json",
    ]
    paths.extend(OUTPUT_ROOT / "eval" / name for name in (
        "ik_lower_bound.json", "teacher_map.json", "teacher_highest_weight_node.json",
        *(f"bc_ema_{step}.json" for step in CHECKPOINTS),
        *(f"gc_ema_{step}.json" for step in CHECKPOINTS),
    ))
    paths.extend(_execution_files().values())
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"report inputs are missing: {missing}")
    return paths


def _validate_hard_checks(ik: dict, graph: dict, labels: dict,
                          bc: dict, gc: dict) -> None:
    checks = graph["hard_checks"]
    if not all(checks.values()):
        raise PolicyLearningError(f"graph_train hard checks failed: {checks}")
    transition = ik["train_transition_check"]
    fk = ik["fk_consistency"]
    if not transition.get("passed") or not fk.get("passed"):
        raise PolicyLearningError("IK hard checks failed")
    if not all(labels["hard_checks"].values()):
        raise PolicyLearningError(f"label hard checks failed: {labels['hard_checks']}")
    for summary in (bc, gc):
        for point in summary["loss_every_5000"]:
            if not float(point["mse"]) == float(point["mse"]):
                raise PolicyLearningError(f"non-finite training loss in {summary['policy']}")


def _format_action_rows(bc_records: dict[int, dict], ik: dict) -> list[list[str]]:
    rows = []
    lower = ik["by_phase"] if "by_phase" in ik else {}
    for phase, name in PHASE_NAMES.items():
        lower_metrics = lower.get(phase, {})
        rows.append([
            "IK lower bound", "—", name, _number(lower_metrics.get("count"), 0),
            _vector(lower_metrics.get("right_arm_joint_rmse_rad")),
            _number(lower_metrics.get("right_arm_rmse_rad_mean")),
            _number(lower_metrics.get("dex1_gripper_rmse_rad")),
        ])
    for step in CHECKPOINTS:
        record = bc_records[step]
        for source_key, label in (("per_row_by_phase", "BC row"),
                                  ("five_row_future_by_decision_phase", "BC t+5")):
            for phase, name in PHASE_NAMES.items():
                metric = record[source_key][phase]
                rows.append([
                    label, str(step), name, _number(metric.get("count"), 0),
                    _vector(metric.get("right_arm_joint_rmse_rad")),
                    _number(metric.get("right_arm_rmse_rad_mean")),
                    _number(metric.get("dex1_gripper_rmse_rad")),
                ])
    return rows


def _format_goal_rows(source_records: dict[str, dict], source_name: str) -> list[list[str]]:
    rows = []
    for checkpoint, record in source_records.items():
        for phase, phase_name in PHASE_NAMES.items():
            metric = record.get("by_phase", {}).get(phase, {})
            pos = metric.get("ee_target_position_error_mm", {})
            rot = metric.get("ee_target_rotation_error_deg", {})
            per_joint = metric.get("ik_goal_right_arm_joint_rmse_rad")
            valid = [float(value) for value in (per_joint or []) if value is not None]
            arm = sum(valid) / len(valid) if valid else None
            rows.append([
                source_name, checkpoint, phase_name, _number(metric.get("count"), 0),
                _number(pos.get("p50")), _number(pos.get("p90")),
                _number(rot.get("p50")), _number(rot.get("p90")),
                _vector(per_joint), _number(arm), _number(metric.get("gripper_goal_rmse_rad")),
                _number(metric.get("ik_failure_rate")),
            ])
    return rows


def _commit_lines() -> list[str]:
    try:
        completed = subprocess.run(
            ["git", "log", "--oneline", f"{BASE_COMMIT}..HEAD"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PolicyLearningError(f"cannot read implementation commit list: {exc}") from exc
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def _build_report() -> str:
    split = _json(OUTPUT_ROOT / "split.json")
    data_done = _json(OUTPUT_ROOT / "data.done.json")["result"]
    ik = _json(OUTPUT_ROOT / "eval" / "ik_hard_checks.json")
    graph = _json(OUTPUT_ROOT / "graph_train" / "tau_kappa.json")
    graph_result = graph["result"]
    labels = _json(OUTPUT_ROOT / "labels" / "summary.json")
    bc = _json(OUTPUT_ROOT / "bc" / "summary.json")
    gc = _json(OUTPUT_ROOT / "gc" / "summary.json")
    eval_summary = _json(OUTPUT_ROOT / "eval" / "summary.json")
    _validate_hard_checks(ik, graph, labels, bc, gc)

    bc_records = {step: _json(OUTPUT_ROOT / "eval" / f"bc_ema_{step}.json") for step in CHECKPOINTS}
    gc_records = {str(step): _json(OUTPUT_ROOT / "eval" / f"gc_ema_{step}.json")["policy_goal"]
                  for step in CHECKPOINTS}
    teacher_map = _json(OUTPUT_ROOT / "eval" / "teacher_map.json")
    teacher_node = _json(OUTPUT_ROOT / "eval" / "teacher_highest_weight_node.json")
    lower = _json(OUTPUT_ROOT / "eval" / "ik_lower_bound.json")

    config = bc["config"]
    graph_stats = graph_result["bridge_stats"]
    row_cost = graph_result["row_cost"]
    split_rows = [
        ["trial_count", split["trial_count"]], ["train_trials", len(split["train_trials"])],
        ["held_out_trials", len(split["held_out_trials"])], ["seed", split["seed"]],
        ["held_out_trial_names", ", ".join(split["held_out_trials"])],
        ["train_rows", data_done["train_row_count"]], ["held_out_rows", data_done["held_out_row_count"]],
        ["all_rows", data_done["row_count"]], ["row_interval_p50_ms", _number(data_done["row_interval_ms_p50"])],
        ["node_target_count", data_done["train_node_target_count"]],
        ["node_feature_max_abs_diff", _number(data_done["node_image_feature_max_abs_diff"], 3)],
        ["state_dim", data_done["state_dim"]], ["action_dim", data_done["action_dim"]],
    ]
    state_column_rows = [
        ["0–63", "head PCA feature 0–63"],
        ["64–127", "left_wrist PCA feature 0–63"],
        ["128–191", "right_wrist PCA feature 0–63"],
    ]
    state_column_rows.extend([
        [index + 192, name] for index, name in enumerate(data_done["state_columns"])
    ])

    flow_rows = [
        ["BC / GC condition dimensions", f"{bc['condition_dim']} / {gc['condition_dim']}"],
        ["BC / GC target dimensions", f"{bc['action_dim']} / {gc['action_dim']}"],
        ["hidden / condition hidden", f"{config['hidden_dim']} / {config['condition_hidden_dim']}"],
        ["AdaLN-Zero residual blocks", config["residual_blocks"]],
        ["time Fourier features", f"sin/cos × {config['flow_time_frequencies']}; phase scale 1000"],
        ["activations / LayerNorm ε", "SiLU; GELU(tanh); 1e-6"],
        ["linear initialization", "LeCun normal; AdaLN-Zero scale/bias/gate = 0"],
        ["batch / steps / seed", f"{config['batch_size']} / {config['steps']} / {config['seed']}"],
        ["optimizer", config["optimizer"]],
        ["learning rate", f"peak {config['learning_rate']['peak']}; warmup {config['learning_rate']['warmup_steps']}; {config['learning_rate']['schedule']}"],
        ["EMA", f"power {config['ema']['power']}; max decay {config['ema']['max_decay']}"],
        ["time distribution", config["flow_time"]],
        ["sampling", config["sampling"]],
        ["loss", config["loss"]],
    ]

    graph_rows = [
        ["train trials", graph_result["train_trial_count"]],
        ["nodes / rows", f"{graph_result['node_count']} / {graph_result['row_count']}"],
        ["τ", _number(graph["tau_kappa"]["tau_cross_trial_16th_neighbor_p90"])],
        ["κ", _number(graph["tau_kappa"]["kappa_median_5_over_f_delta_5"])],
        ["bridges total / same-trial / cross-trial", f"{graph_stats['bridge_count']} / {graph_stats['same_trial_bridge_count']} / {graph_stats['cross_trial_bridge_count']}"],
        ["cross-trial phase crossings", graph_stats["phase_cross_trial_bridge_count"]],
        ["pre-grasp ↔ post-release bridges", graph_stats["before_to_after_cross_trial_bridge_count"]],
        ["C < C_own fraction", _number(row_cost["C_lt_C_own_fraction"])],
        ["shortening p50 / p90 (rows)", " / ".join(_number(v, 5) for v in row_cost["shortening_p50_p90"])],
        ["C_start / trial length median", _number(row_cost["C_start_over_trial_length_median"])],
        ["hard checks", "all pass" if all(graph["hard_checks"].values()) else "failed"],
    ]

    label_rows = [
        ["rows / state / zhat / goals / weights", f"{labels['row_count']} / {labels['state_shape']} / {labels['zhat_shape']} / {labels['goal_shape']} / {labels['weight_shape']}"],
        ["τ / κ / κ_z", " / ".join(_number(labels[key]) for key in ("tau", "kappa", "kappa_z"))],
        ["candidate count p50 / p90", " / ".join(_number(value) for value in labels["candidate_count_p50_p90"])],
        ["nearest replacement count", labels["nearest_replacement_count"]],
        ["MAP slot fraction", _number(labels["map_slot_fraction"])],
        ["exp weight entropy p50", _number(labels["exp_weight_entropy_p50"])],
        ["max-weight slot is MAP fraction", _number(labels["max_weight_slot_is_map_fraction"])],
        ["same-trial candidate fraction", _number(labels["same_trial_candidate_fraction"])],
        ["solver fallback / not converged", f"{labels['solver_fallback_count']} / {labels['solver_not_converged_count']}"],
        ["hard checks", "all pass" if all(labels["hard_checks"].values()) else "failed"],
    ]

    ik_rows = [
        ["FK consistency", ik["fk_consistency"]["valid_rows"],
         " / ".join(_number(v, 3) for v in ik["fk_consistency"]["position_error_mm_p50_p99_max"]),
         " / ".join(_number(v, 3) for v in ik["fk_consistency"]["rotation_error_deg_p50_p99_max"]), "pass" if ik["fk_consistency"]["passed"] else "fail"],
        ["train local round-trip", ik["train_transition_check"]["count"],
         " / ".join(_number(v, 4) for v in ik["train_transition_check"]["position_error_mm_p50_p99"]),
         " / ".join(_number(v, 4) for v in ik["train_transition_check"]["rotation_error_deg_p50_p99"]),
         "pass" if ik["train_transition_check"]["passed"] else "fail"],
        ["random local round-trip", ik["local_random_check"]["count"],
         " / ".join(_number(v, 4) for v in ik["local_random_check"]["position_error_mm_p50_p99"]),
         " / ".join(_number(v, 4) for v in ik["local_random_check"]["rotation_error_deg_p50_p99"]),
         f"success {_number(ik['local_random_check']['success_rate'])}; failed {ik['local_random_check']['failed_count']}"],
    ]

    loss_rows = []
    bc_losses = {item["step"]: item["mse"] for item in bc["loss_every_5000"]}
    gc_losses = {item["step"]: item["mse"] for item in gc["loss_every_5000"]}
    for step in sorted(set(bc_losses) | set(gc_losses)):
        loss_rows.append([step, _number(bc_losses.get(step), 6), _number(gc_losses.get(step), 6)])

    action_rows = _format_action_rows(bc_records, lower)
    goal_rows = _format_goal_rows({str(step): gc_records[str(step)] for step in CHECKPOINTS}, "GC")
    goal_rows.extend(_format_goal_rows({"—": teacher_map}, "teacher MAP"))
    goal_rows.extend(_format_goal_rows({"—": teacher_node}, "teacher highest-weight node"))

    stage_exec = _execution_files()
    training_gpu = {"bc": bc, "gc": gc}
    stage_rows = []
    for stage in ("split", "tests", "ik", "data", "graph_train", "labels", "bc", "gc", "eval"):
        path = stage_exec.get(stage)
        if path is None:
            continue
        execution = _json(path)
        summary = training_gpu.get(stage, {})
        gpu_alloc = summary.get("gpu_peak_allocated_bytes")
        gpu_reserved = summary.get("gpu_peak_reserved_bytes")
        if stage == "eval":
            eval_file = _json(OUTPUT_ROOT / "eval" / "summary.json")
            gpu_alloc = eval_file.get("gpu_peak_allocated_bytes")
            gpu_reserved = eval_file.get("gpu_peak_reserved_bytes")
        stage_rows.append([
            stage, _number(execution.get("wall_time_s"), 6),
            _number(execution.get("max_pss_bytes"), 8), _number(execution.get("memory_max_bytes"), 8),
            _number(gpu_alloc, 8), _number(gpu_reserved, 8),
        ])

    commit_lines = _commit_lines()
    body = [
        "# BOOST 정책 학습 v1 — BC(flow) 대 Graph Critic",
        "",
        "## 데이터·분할",
        "",
        _table(["항목", "값"], split_rows),
        "",
        "### 상태 열",
        "",
        _table(["state index", "state column"], state_column_rows),
        "",
        "### action 열",
        "",
        _table(["index", "action column"], [[index, name] for index, name in enumerate(data_done["action_columns"])]),
        "",
        "## Flow 설정",
        "",
        _table(["항목", "값"], flow_rows),
        "",
        "## Graph train",
        "",
        _table(["항목", "값"], graph_rows),
        "",
        "## 라벨",
        "",
        _table(["항목", "값"], label_rows),
        "",
        "## IK 검사",
        "",
        "LOCAL DLS, λ=1e-3, ‖dq‖≤0.2 rad, 최대 100회, 종료 1 mm·0.5°. 위치 오차 p50/p99/max (mm), 회전 오차 p50/p99/max (°). 임의 국소 검사는 p50/p99.",
        "",
        _table(["검사", "개수", "위치 오차", "회전 오차", "판정/기록"], ik_rows),
        "",
        "## 학습 손실",
        "",
        _table(["step", "BC MSE", "GC MSE"], loss_rows),
        "",
        "## Held-out action 평가",
        "",
        "팔 오차는 7관절 RMSE 평균(rad), 그리퍼 오차는 RMSE(rad). IK 하한은 실제 다음 EE pose를 IK로 풀어 기록 명령과 비교.",
        "",
        _table(["출처", "checkpoint", "phase", "count", "팔 관절 RMSE (7)", "팔 RMSE 평균", "그리퍼 RMSE"], action_rows),
        "",
        "## Held-out GC 목표 평가",
        "",
        "EE 위치 p50/p90 (mm), 회전 p50/p90 (°), IK 팔 목표 평균 RMSE(rad), 그리퍼 RMSE(rad), IK 실패율.",
        "",
        _table(["출처", "checkpoint", "phase", "count", "EE pos p50", "EE pos p90", "EE rot p50", "EE rot p90", "팔 관절 RMSE (7)", "팔 RMSE 평균", "그리퍼 RMSE", "IK 실패율"], goal_rows),
        "",
        "### GC graph coverage",
        "",
        _table(["phase", "후보 포함 비율"], [[PHASE_NAMES[phase], _number(eval_summary["teacher_candidate_coverage_by_phase"].get(phase))] for phase in PHASE_NAMES]),
        "",
        "## 자원·단계 시간",
        "",
        _table(["stage", "wall (s)", "최대 PSS (bytes)", "MemoryMax (bytes)", "GPU allocated (bytes)", "GPU reserved (bytes)"], stage_rows),
        "",
        "## commit",
        "",
        *(commit_lines or ["(none)"]),
        "",
        "오프라인 지표는 시연 재현도이며, GC는 그래프 최적 경로로 시연에서 의도적으로 벗어나므로 성공률을 대신하지 않는다.",
        "",
    ]
    return "\n".join(body)


def run_report() -> dict:
    started = time.perf_counter()
    _manifest, manifest_sha = load_manifest()
    input_paths = _input_paths()
    input_sha = sha256_json({
        "manifest_sha256": manifest_sha,
        "artifacts": {str(path): sha256_file(path) for path in input_paths},
    })
    config_sha = sha256_json({"report": "boost_bc_gc_v1", "phase_ids": PHASE_NAMES,
                              "base_commit": BASE_COMMIT, "checkpoints": CHECKPOINTS})
    outputs = [REPORT_OUTPUT]
    content = _build_report()
    done_path = OUTPUT_ROOT / "report.done.json"
    if done_path.is_file():
        if validate_done("report", input_sha, config_sha, outputs):
            done = read_json(done_path)
            expected_repo_sha = done.get("result", {}).get("repo_report_sha256")
            if not REPORT_PATH.is_file() or sha256_file(REPORT_PATH) != expected_repo_sha:
                raise PolicyLearningError(f"repository report differs from report completion record: {REPORT_PATH}")
            return {"stage": "report", "skipped": True, "report_path": str(REPORT_PATH)}
        raise PolicyLearningError(f"report completion marker exists but output is incomplete: {done_path}")
    elif REPORT_PATH.exists() or REPORT_OUTPUT.exists():
        # A prior attempt can create both report files before writing its done
        # marker. Reuse a complete identical pair; never overwrite either.
        if (not REPORT_PATH.is_file() or not REPORT_OUTPUT.is_file()
                or REPORT_PATH.read_bytes() != REPORT_OUTPUT.read_bytes()):
            raise PolicyLearningError("refusing to replace an incomplete or mismatched report pair")
        if not REPORT_PATH.read_bytes().startswith(b"# BOOST "):
            raise PolicyLearningError(f"existing report has an unexpected header: {REPORT_PATH}")
    else:
        for path in (REPORT_PATH, REPORT_OUTPUT):
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with path.open("x", encoding="utf-8") as stream:
                    stream.write(content)
            except FileExistsError as exc:
                raise PolicyLearningError(f"refusing to overwrite existing report: {path}") from exc
    result = {"stage": "report", "skipped": False, "report_path": str(REPORT_PATH),
              "seconds": time.perf_counter() - started, "input_count": len(input_paths),
              "repo_report_sha256": sha256_file(REPORT_PATH)}
    return finish_stage("report", input_sha, config_sha, outputs, result)
