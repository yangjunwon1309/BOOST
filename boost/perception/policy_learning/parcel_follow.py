from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from boost.perception.dataset_config import ANALYSIS_ROOT, report_path as campaign_report_path
from boost.perception.image_graph_theia_t.common import DATA_ROOT as TRIAL_DATA_ROOT
from .common import GRAPH_ROOT, PolicyLearningError, read_json
from .v3_common import V1_ROOT, V2_ROOT, V3_ROOT, finish_stage, json_once, stage_start
from .v2_absolute import absolute_pose_errors, transform_from_absolute


ROWS = V2_ROOT / "data/rows.npz"
CMD = V3_ROOT / "cmd_targets.npz"
CMD_NORM = V3_ROOT / "norm_cmd.npz"
NODES = V1_ROOT / "graph_train/nodes.npz"
SPLIT = V1_ROOT / "split.json"
ALIGN_REF = V3_ROOT / "align_ref_v2.json"
LABEL_DIR = V3_ROOT / "labels_cmd"
OUTPUT_DIR = V3_ROOT / "diag_parcel_follow"
FIGURE_DIR = ANALYSIS_ROOT / "parcel_follow"
REPORT_PATH = campaign_report_path("boost_gray_v3_parcel_follow.md")
FULL_E_CHECK = ANALYSIS_ROOT / "gc_abs_fullE_check/summary.json"


def _npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def _percentiles(values, quantiles=(50, 90)) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {f"p{q}": None for q in quantiles} | {"count": 0}
    result = {f"p{q}": float(np.percentile(values, q)) for q in quantiles}
    result["count"] = int(len(values))
    return result


def _pad_position(goals: np.ndarray, o_f_tip: np.ndarray) -> np.ndarray:
    transform = transform_from_absolute(goals)
    return transform[..., :3, 3] + np.einsum("...ij,j->...i", transform[..., :3, :3], o_f_tip)


def _axis_fit(x: np.ndarray, y: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return {"count": int(len(x)), "slope": None, "r2": None, "spread_ratio": None}
    variance = float(np.var(x, ddof=1))
    slope = float(np.cov(x, y, ddof=1)[0, 1] / variance) if variance > 0 else None
    intercept = float(np.mean(y) - slope * np.mean(x)) if slope is not None else None
    sst = float(np.sum(np.square(y - np.mean(y))))
    fitted = slope * x + intercept if slope is not None else np.full_like(y, np.mean(y))
    r2 = 1.0 - float(np.sum(np.square(y - fitted))) / sst if sst > 0 else None
    spread = float(np.std(y, ddof=1) / np.std(x, ddof=1)) if np.std(x, ddof=1) > 0 else None
    return {"count": int(len(x)), "slope": slope, "r2": r2, "spread_ratio": spread}


def _draw_scatter(path: Path, window_name: str, split_data: dict) -> None:
    width, height = 1320, 940
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    colors = {
        "demo": (70, 70, 70), "BC": (30, 70, 220), "GC": (30, 150, 30), "GC-align": (210, 80, 20),
        "gc_abs": (180, 40, 180), "gc_abs_fullE": (30, 170, 180),
        "label": (90, 120, 190), "label_shift": (60, 80, 40),
    }
    panels = [("train", 0, "x"), ("train", 1, "y"),
              ("held-out", 0, "x"), ("held-out", 1, "y")]
    panel_w, panel_h, top, left = 630, 445, 48, 30
    for split_name, axis, axis_name in panels:
        row = 0 if split_name == "train" else 1
        col = axis
        x0 = left + col * panel_w
        y0 = top + row * panel_h
        x1, y1 = x0 + panel_w - 70, y0 + panel_h - 72
        cv2.putText(canvas, f"{split_name}  {window_name}  {axis_name} (m)", (x0, y0 - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)
        group = split_data.get(split_name, {})
        means = group.get("plot", {}).get("trial_means", {})
        pairs = []
        for source, trials in means.items():
            for item in trials:
                pairs.append((source, float(item["parcel_tip"][axis]), float(item["source"][axis])))
        if not pairs:
            cv2.putText(canvas, "no valid trials", (x0 + 20, y0 + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 80, 80), 1, cv2.LINE_AA)
            continue
        values = [value for _, a, b in pairs for value in (a, b)]
        low, high = min(values), max(values)
        margin = max((high - low) * 0.08, 0.005)
        low -= margin
        high += margin
        def point(a, b):
            px = int(x0 + (a - low) / (high - low) * (x1 - x0))
            py = int(y1 - (b - low) / (high - low) * (y1 - y0))
            return px, py
        cv2.line(canvas, (x0, y1), (x1, y1), (0, 0, 0), 1)
        cv2.line(canvas, (x0, y0), (x0, y1), (0, 0, 0), 1)
        p0, p1 = point(low, low), point(high, high)
        cv2.line(canvas, p0, p1, (120, 120, 120), 1, cv2.LINE_AA)
        for source, a, b in pairs:
            cv2.circle(canvas, point(a, b), 4, colors[source], -1, cv2.LINE_AA)
        cv2.putText(canvas, f"{low:.3f}", (x0, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        cv2.putText(canvas, f"{high:.3f}", (x1 - 42, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        cv2.putText(canvas, f"{low:.3f}", (x0 - 3, y1 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        cv2.putText(canvas, f"{high:.3f}", (x0 - 3, y0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    legend_y = height - 25
    x = 30
    for name, color in colors.items():
        cv2.circle(canvas, (x + 5, legend_y - 5), 5, color, -1)
        cv2.putText(canvas, name, (x + 16, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1)
        x += 180
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise PolicyLearningError(f"could not write figure {path}")


def _trial_window_rows(rows: dict, trial_id: int, event_phase: int) -> tuple[int | None, np.ndarray]:
    tids = np.asarray(rows["row_trial"], dtype=np.int64)
    phases = np.asarray(rows["phase"], dtype=np.int64)
    times = np.asarray(rows["row_times_ns"], dtype=np.int64)
    row_ids = np.asarray(rows["row_ids"], dtype=np.int64)
    trial_rows = np.flatnonzero(tids == trial_id)
    event_rows = trial_rows[phases[trial_rows] == event_phase]
    if not len(event_rows):
        return None, np.empty(0, dtype=np.int64)
    event_row = int(event_rows[np.argmin(times[event_rows])])
    event_time = int(times[event_row])
    query_phase = 0 if event_phase == 1 else 1
    selected = trial_rows[(phases[trial_rows] == query_phase) &
                          (times[trial_rows] >= event_time - 1_000_000_000) &
                          (times[trial_rows] < event_time - 100_000_000) &
                          (row_ids[trial_rows] % 5 == 0)]
    selected = selected[np.argsort(times[selected], kind="stable")]
    return event_row, selected.astype(np.int64)


def _label_predictions(rows: dict, row_indices: np.ndarray, waypoint: np.ndarray,
                       label_local: dict[int, int], labels: dict[str, np.ndarray],
                       node_names: np.ndarray, align: dict, o_f_tip: np.ndarray,
                       window_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    norm = _npz(V3_ROOT / "norm_cmd.npz")
    norm_std = np.tile(norm["cmd_std"], 5)
    norm_mean = np.tile(norm["cmd_mean"], 5)
    weights = labels["weights"].astype(np.float64)
    candidate_ids = labels["candidate_ids"].astype(np.int64)
    map_weights = labels["map_weights"].astype(np.float64)
    map_slot = labels["map_slot"].astype(bool)
    trial_names = rows["trial_names"].astype(str)
    row_trials = rows["row_trial"].astype(np.int64)
    result = np.full((len(row_indices), 3), np.nan, dtype=np.float64)
    shifted = np.full((len(row_indices), 3), np.nan, dtype=np.float64)
    other_mass = np.full(len(row_indices), np.nan, dtype=np.float64)
    candidate_distance = np.full(len(row_indices), np.nan, dtype=np.float64)
    missing_candidate_ref = np.zeros(len(row_indices), dtype=bool)
    for out_i, (row, m) in enumerate(zip(row_indices, waypoint, strict=True)):
        local = label_local.get(int(row))
        if local is None:
            raise PolicyLearningError(f"train window row is missing from labels_cmd row_index: {row}")
        query_name = str(trial_names[row_trials[row]])
        if query_name not in align:
            continue
        query_tip = np.asarray(align[query_name]["g_tip" if window_key == "grasp" else "b_tip"], dtype=np.float64)
        physical_goals = labels["goals"][local].astype(np.float64) * norm_std + norm_mean
        slot_pose = physical_goals.reshape(65, 5, 10)[:, int(m)]
        slot_pad = _pad_position(slot_pose, o_f_tip)
        shifted_slot = slot_pad.copy()
        mass_other = 0.0
        weighted_dist = 0.0
        for slot in range(65):
            effective_candidates: list[tuple[int, float]] = []
            if slot < 64:
                node_id = int(candidate_ids[local, slot])
                slot_weight = float(weights[local, slot])
                if slot_weight > 0:
                    if node_id < 0 or node_id >= len(node_names):
                        raise PolicyLearningError(f"active candidate id out of range at row {row}, slot {slot}")
                    effective_candidates.append((node_id, slot_weight))
            elif map_slot[local] and weights[local, 64] > 0:
                for slot_id, raw_mass in enumerate(map_weights[local]):
                    effective = float(weights[local, 64] * raw_mass)
                    if effective > 0:
                        node_id = int(candidate_ids[local, slot_id])
                        if node_id < 0 or node_id >= len(node_names):
                            raise PolicyLearningError(f"active MAP candidate id out of range at row {row}, slot {slot_id}")
                        effective_candidates.append((node_id, effective))
            if not effective_candidates:
                continue
            delta = np.zeros(3, dtype=np.float64)
            for node_id, mass in effective_candidates:
                candidate_name = str(node_names[node_id])
                if candidate_name not in align:
                    missing_candidate_ref[out_i] = True
                    continue
                candidate_tip = np.asarray(align[candidate_name]["g_tip" if window_key == "grasp" else "b_tip"], dtype=np.float64)
                displacement = query_tip - candidate_tip
                delta += mass * displacement / (float(weights[local, slot]) if slot < 64 else float(weights[local, 64]))
                if candidate_name != query_name:
                    mass_other += mass
                weighted_dist += mass * float(np.linalg.norm(displacement))
            shifted_slot[slot] += delta
        result[out_i] = np.einsum("s,si->i", weights[local], slot_pad)
        shifted[out_i] = np.einsum("s,si->i", weights[local], shifted_slot)
        other_mass[out_i] = mass_other
        candidate_distance[out_i] = weighted_dist
        if missing_candidate_ref[out_i]:
            result[out_i] = np.nan
            shifted[out_i] = np.nan
            other_mass[out_i] = np.nan
            candidate_distance[out_i] = np.nan
    return result, shifted, other_mass, candidate_distance, missing_candidate_ref


def _summary_for_group(rows: dict, original_indices: np.ndarray, accepted_indices: np.ndarray,
                       predictions: dict[str, np.ndarray], trial_ids: np.ndarray,
                       row_trial_names: np.ndarray, parcel_tips: dict[str, np.ndarray],
                       row_parcel_tips: np.ndarray, labels_info: dict | None) -> tuple[dict, dict]:
    demo = predictions["demo"]
    sources = {}
    plot = {"trial_means": {}}
    compare_to_demo = {"demo", "BC", "GC", "GC-align", "label", "label_shift"}
    for name, values in predictions.items():
        if name in compare_to_demo and name != "demo":
            row_errors = np.linalg.norm(values - demo, axis=1) * 1000.0
            row_error_reference = "demo"
        elif name in ("gc_abs", "gc_abs_fullE"):
            row_errors = np.linalg.norm(values - row_parcel_tips, axis=1) * 1000.0
            row_error_reference = "event_parcel_tip"
        else:
            row_errors = np.empty(0)
            row_error_reference = None
        trial_mean: dict[str, dict] = {}
        for tid in np.unique(trial_ids):
            mask = trial_ids == tid
            if np.any(mask):
                trial_name = str(row_trial_names[np.flatnonzero(mask)[0]])
                if trial_name not in parcel_tips:
                    raise PolicyLearningError(f"event parcel tip is missing for included trial {trial_name}")
                trial_mean[trial_name] = {"source": np.mean(values[mask], axis=0).tolist(),
                                          "demo": np.mean(demo[mask], axis=0).tolist(),
                                          "parcel_tip": parcel_tips[trial_name].tolist()}
        axis_a, axis_b = {}, {}
        for dim, axis_name in enumerate(("x", "y")):
            x = np.asarray([entry["parcel_tip"][dim] for entry in trial_mean.values()], dtype=np.float64)
            y = np.asarray([entry["source"][dim] for entry in trial_mean.values()], dtype=np.float64)
            axis_a[axis_name] = _axis_fit(x, y)
            if name in compare_to_demo:
                demo_x = np.asarray([entry["demo"][dim] for entry in trial_mean.values()], dtype=np.float64)
                axis_b[axis_name] = _axis_fit(demo_x, y)
        sources[name] = {
            "row_count": int(len(values)), "trial_count": int(len(trial_mean)),
            "row_error_reference": row_error_reference,
            "row_error_mm_p50_p90": _percentiles(row_errors) if row_error_reference is not None else None,
            "trial_axis_A_event_parcel": axis_a,
            "trial_axis_B_demo": axis_b if name in compare_to_demo else None,
        }
        plot["trial_means"][name] = [
            {"trial": key, "demo": val["demo"], "source": val["source"],
             "parcel_tip": val["parcel_tip"]}
            for key, val in trial_mean.items()
        ]
    if labels_info is not None:
        sources["label_composition"] = labels_info
    result = {
        "row_count": int(len(original_indices)), "accepted_row_count": int(len(accepted_indices)),
        "dropped_row_count": int(len(original_indices) - len(accepted_indices)),
        "trial_count": int(len(np.unique(trial_ids))), "sources": sources,
    }
    return result, plot


def _render_report(summary: dict) -> str:
    lines = ["# BOOST gray v3 parcel-follow 진단", "", "## K1 — label chunk waypoint 0 검산", "",
             "| phase | n | 계산 위치 p50/p90 (mm) | 기존 위치 p50/p90 (mm) | 최대 차 p50/p90 | 계산 회전 p50/p90 (°) | 기존 회전 p50/p90 (°) |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    k1 = summary["K1"]
    for phase in ("0", "1", "2"):
        item = k1["by_phase"][phase]
        lines.append(f"| {phase} | {item['count']} | {item['computed_position_mm_p50_p90']} | {item['reference_position_mm_p50_p90']} | {item['absolute_difference_position_mm_p50_p90']} | {item['computed_rotation_deg_p50_p90']} | {item['reference_rotation_deg_p50_p90']} |")
    lines += ["", f"K1 일치: {k1['recomputed_same_as_labels_cmd']}; 최대 EE 위치·회전 오차: {k1['max_position_error_mm']:.9g} mm / {k1['max_rotation_error_deg']:.9g}°.",
              "", "## K2 — 이전 GC 목표 재검산", "",
              f"held-out 결정 행 {summary['K2']['row_count']}개; `gc_abs_act` raw 경로 재계산.", "",
              "| policy | phase | n | 계산 위치 p50/p90 (mm) | gc_abs_fullE_check p50/p90 (mm) | p50 차 (mm) |",
              "|---|---:|---:|---:|---:|---:|"]
    for policy in ("gc_abs", "gc_abs_fullE"):
        for phase in ("0", "1", "2"):
            item = summary["K2"]["policies"][policy]["by_phase"][phase]
            lines.append(f"| {policy} | {phase} | {item['count']} | {item['computed_p50_p90_mm']} | {item['check_p50_p90_mm']} | {item['p50_difference_mm']} |")
    lines += ["", f"BC v3 K2 대 `check_v3` p50 차 (phase 0/1/2, mm): {[summary['K2']['bc_v3_by_phase'][phase]['p50_difference_mm'] for phase in ('0','1','2')]}.",
              f"K2 `chunks[q,0]` 대 `y_cmd[q]` 최대 절대 차: {summary['K2']['demo_chunk_vs_y_cmd_max_abs']:.9g}.",
              "", "## Trial별 목표 추종", "",
              "β, R²(절편 포함 선형회귀), 퍼짐 비율은 pelvis x/y trial 평균 기준입니다. A의 기준은 사건 순간 측정 pad, B의 기준은 demo입니다. 행 오차 기준은 마지막 열에 적었습니다.", ""]
    for window in ("grasp", "release"):
        lines += [f"### {window}", "", "| split | source | 행 | trial | 제외 행 | A x β/R²/spread | A y β/R²/spread | B x β/R²/spread | B y β/R²/spread | 행 오차 기준; p50/p90 mm |",
                  "|---|---|---:|---:|---:|---|---|---|---|---|"]
        for split in ("train", "held-out"):
            group = summary["windows"][window][split]
            for source in ("demo", "BC", "GC", "GC-align", "gc_abs", "gc_abs_fullE", "label", "label_shift"):
                item = group["sources"].get(source)
                if item is None:
                    continue
                def fit(field, axis):
                    v = (item.get(field) or {}).get(axis)
                    if v is None:
                        return "—"
                    return " / ".join("—" if v[key] is None else f"{v[key]:.4g}"
                                      for key in ("slope", "r2", "spread_ratio"))
                err = item["row_error_mm_p50_p90"]
                err_text = "—" if err is None else f"{item['row_error_reference']}; {err['p50']:.4g}/{err['p90']:.4g}"
                lines.append(f"| {split} | {source} | {item['row_count']} | {item['trial_count']} | {group['dropped_row_count']} | {fit('trial_axis_A_event_parcel','x')} | {fit('trial_axis_A_event_parcel','y')} | {fit('trial_axis_B_demo','x')} | {fit('trial_axis_B_demo','y')} | {err_text} |")
        lines.append("")
        train_comp = summary["windows"][window]["train"]["sources"].get("label_composition")
        if train_comp:
            lines += ["라벨 구성 (train):", "",
                      f"- 다른 trial 후보 가중치 합 p50: {train_comp['other_trial_weight_mass_p50']}",
                      f"- 가중 후보 parcel-tip 거리 p50/p90 (mm): {train_comp['weighted_candidate_tip_distance_mm_p50_p90']}", ""]
    lines += ["## 판정", "", *[f"- {item}" for item in summary["verdict"]],
              "", "## 그림", "", f"- 잡기: `{summary['figures']['grasp']}`", f"- 놓기: `{summary['figures']['release']}`",
              "", "## 실행", "", f"- wall time: {summary['seconds']:.3f} s", f"- device: `{summary['device']}`",
              "", "## 부록: 수정 내역", "", "- 개정 명세 반영: chunk waypoint 인덱스는 k=0–4; 기준 A는 사건 순간 측정 pad; R²는 절편 포함 단순 선형회귀로 계산.",
              "- client run 번호는 실행별로 증가하고, 두 번째 이후 shadow 입력은 `shadow_inputs_rNN.npz`로 저장되도록 수정했습니다.", ""]
    return "\n".join(lines)


def run_parcel_follow() -> dict:
    from . import v3_stages as stages

    with np.load(ROWS, allow_pickle=False) as saved_rows:
        all_trial_names = saved_rows["trial_names"].astype(str).tolist()
    label_files = [LABEL_DIR / name for name in (
        "row_index.npy", "goals.npy", "weights.npy", "candidate_ids.npy", "map_weights.npy", "map_slot.npy", "summary.json")]
    token_path = stages._head_tokens_path()
    inputs = [ROWS, CMD, CMD_NORM, NODES, SPLIT, ALIGN_REF, V2_ROOT / "norm.npz",
              *label_files, V3_ROOT / "bc/ema_100000.pt", V3_ROOT / "gc/ema_100000.pt",
              V3_ROOT / "gc_align_v2/ema_10000.pt", V3_ROOT / "check_v3/summary.json",
              V2_ROOT / "gc_abs/ema_100000.pt", V2_ROOT / "gc_abs_fullE/ema_100000.pt",
              V2_ROOT / "fullE_check.done.json", FULL_E_CHECK,
              V3_ROOT / "labels_cmd.done.json", V3_ROOT / "cmd_targets.done.json",
              V3_ROOT / "check_v3.done.json",
              GRAPH_ROOT / "graph/time_align.json", stages.HEAD_ROW_FRAME,
              stages.HEAD_TOKENS_SUMMARY, token_path,
              *(GRAPH_ROOT / "emb" / f"{trial}.npz" for trial in all_trial_names),
              *(TRIAL_DATA_ROOT / trial / "images_index.csv" for trial in all_trial_names)]
    outputs = [OUTPUT_DIR / "summary.json", FIGURE_DIR / "scatter_grasp.png",
               FIGURE_DIR / "scatter_release.png", REPORT_PATH]
    config = {
        "stage": "parcel_follow", "event_phase": {"grasp": 1, "release": 2},
        "window_ns": [-1_000_000_000, -100_000_000], "row_stride": 5,
        "waypoint_period_ns": 200_000_000, "waypoint_clip": [0, 4],
        "policy_checkpoints": {"BC": "bc/ema_100000.pt", "GC": "gc/ema_100000.pt",
                               "GC-align": "gc_align_v2/ema_10000.pt"},
        "previous_gc_checkpoints": {"gc_abs": "policy_v2/gc_abs/ema_100000.pt",
                                     "gc_abs_fullE": "policy_v2/gc_abs_fullE/ema_100000.pt"},
        "trial_fit_r2": "OLS with intercept",
        "scatter_layout": "2 rows=train/held-out, 2 columns=x/y",
        "label_rule": "full weighted label pads; shift each candidate by event parcel tip displacement",
    }
    started, input_sha, config_sha, done = stage_start("parcel_follow", inputs, config, outputs)
    if done is not None:
        return {"stage": "parcel_follow", "skipped": True, **done["result"]}

    rows = stages._load_npz(ROWS)
    cmd = stages._load_npz(CMD)
    cmd_norm = stages._load_npz(CMD_NORM)
    labels = {name.removesuffix(".npy"): np.load(LABEL_DIR / name,
                                                    mmap_mode="r" if name == "goals.npy" else None,
                                                    allow_pickle=False)
              for name in ("row_index.npy", "goals.npy", "weights.npy", "candidate_ids.npy", "map_weights.npy", "map_slot.npy")}
    labels["summary"] = read_json(LABEL_DIR / "summary.json")
    nodes = stages._load_npz(NODES)
    align_doc = read_json(ALIGN_REF)
    align = {str(item["trial"]): item for item in align_doc["trials"]}
    split = read_json(SPLIT)
    train_names = set(map(str, split["train_trials"]))
    heldout_names = set(map(str, split["held_out_trials"]))
    if train_names & heldout_names:
        raise PolicyLearningError("split train/held-out trial sets overlap")
    trial_names = rows["trial_names"].astype(str)
    row_trial_names = trial_names[rows["row_trial"].astype(np.int64)]
    node_names = nodes["trial_names"].astype(str)[nodes["trial"].astype(np.int64)]
    labels_row_index = labels["row_index"].astype(np.int64)
    label_local = {int(row): index for index, row in enumerate(labels_row_index)}
    o_f_tip = np.asarray(align_doc["o_f_tip"], dtype=np.float64)

    windows: dict[str, dict[str, dict]] = {}
    row_windows: dict[str, dict[str, list[tuple[int, int, str]]]] = {"grasp": {"train": [], "held-out": []},
                                                                    "release": {"train": [], "held-out": []}}
    missing_event: dict[str, list[str]] = {"grasp": [], "release": []}
    for tid, trial in enumerate(trial_names):
        trial_name = str(trial)
        split_name = "train" if trial_name in train_names else ("held-out" if trial_name in heldout_names else None)
        if split_name is None:
            continue
        for window, phase in (("grasp", 1), ("release", 2)):
            event_row, selected = _trial_window_rows(rows, tid, phase)
            if len(selected) == 0:
                event_rows = np.flatnonzero((rows["row_trial"] == tid) & (rows["phase"] == phase))
                if len(event_rows) == 0:
                    missing_event[window].append(trial_name)
                continue
            event_time = int(rows["row_times_ns"][event_row])
            for row in selected:
                delta_ns = event_time - int(rows["row_times_ns"][row])
                waypoint = int(np.clip(np.rint(delta_ns / 200_000_000.0), 0, 4))
                row_windows[window][split_name].append((int(row), waypoint, trial_name))

    all_query = sorted({row for groups in row_windows.values() for entries in groups.values() for row, _, _ in entries})
    selected_k2, future_k2, _identity = stages._heldout_decisions(rows)
    all_predict_rows = np.asarray(sorted(set(all_query) | set(map(int, selected_k2))), dtype=np.int64)
    k1 = _compute_k1(rows, labels, cmd_norm)
    if not k1["recomputed_same_as_labels_cmd"]:
        raise PolicyLearningError("K1 weighted waypoint-1 errors differ from labels_cmd summary by more than 1e-6")
    print("parcel_follow K1 passed: weighted waypoint-0 label metrics match labels_cmd summary", flush=True)

    pred_row_local = {int(row): i for i, row in enumerate(all_predict_rows)}
    prediction_arrays: dict[str, np.ndarray] = {
        "BC": stages._predict_training_rows("bc", rows, all_predict_rows,
                                             checkpoint_path=V3_ROOT / "bc/ema_100000.pt")
    }
    from .v2_evaluate_abs import _real_observation
    from .v2_runtime import gc_abs_act
    time_align = read_json(GRAPH_ROOT / "graph/time_align.json")
    observations = {int(row): _real_observation(int(row), rows, time_align) for row in all_predict_rows}
    previous_predictions: dict[str, np.ndarray] = {}
    for source, checkpoint in (("gc_abs", V2_ROOT / "gc_abs/ema_100000.pt"),
                               ("gc_abs_fullE", V2_ROOT / "gc_abs_fullE/ema_100000.pt")):
        goals = np.empty((len(all_predict_rows), 10), dtype=np.float32)
        for local, row in enumerate(all_predict_rows):
            result = gc_abs_act(
                observations[int(row)],
                {"q_now29": rows["q29"][row], "zhat_raw": rows["zhat_raw"][row],
                 "mprev": int(rows["mprev"][row]), "current_command_arm": rows["arm_command"][row]},
                calibration="raw", checkpoint_path=checkpoint,
            )
            goals[local] = result["absolute_goal"]
        previous_predictions[source] = goals
    k2 = _compute_k2(rows, cmd, previous_predictions, pred_row_local, selected_k2, future_k2,
                      read_json(FULL_E_CHECK), prediction_arrays["BC"])
    if k2["demo_chunk_vs_y_cmd_max_abs"] > 1e-6:
        raise PolicyLearningError(f"K2 demo chunk is not y_cmd in the same coordinate frame: max diff={k2['demo_chunk_vs_y_cmd_max_abs']:.9g}")
    print(f"parcel_follow K2 recorded prior GC/check values for {len(selected_k2)} held-out rows", flush=True)
    prediction_arrays.update(previous_predictions)
    for source, checkpoint in (("GC", V3_ROOT / "gc/ema_100000.pt"),
                               ("GC-align", V3_ROOT / "gc_align_v2/ema_10000.pt")):
        prediction_arrays[source] = stages._predict_training_rows("gc", rows, all_predict_rows,
                                                                   checkpoint_path=checkpoint)

    for window in ("grasp", "release"):
        windows[window] = {}
        for split_name in ("train", "held-out"):
            entries = row_windows[window][split_name]
            original = np.asarray([entry[0] for entry in entries], dtype=np.int64)
            waypoints = np.asarray([entry[1] for entry in entries], dtype=np.int64)
            names = np.asarray([entry[2] for entry in entries], dtype=str)
            current_valid = np.asarray([str(row_trial_names[row]) in align for row in original], dtype=bool)
            keep = current_valid.copy()
            label_extra = None
            if split_name == "train" and len(original):
                label_pad, label_shift, other_mass, tip_distance, missing_candidate_ref = _label_predictions(
                    rows, original, waypoints, label_local, labels, node_names, align, o_f_tip, window)
                label_valid = np.all(np.isfinite(label_pad), axis=1) & np.all(np.isfinite(label_shift), axis=1)
                keep &= label_valid
                # Label candidates must have align references; the label helper validates active candidates.
                label_extra = (label_pad, label_shift, other_mass, tip_distance, missing_candidate_ref)
            accepted = original[keep]
            accepted_waypoint = waypoints[keep]
            accepted_names = names[keep]
            event_tips = {name: np.asarray(align[name]["g_tip" if window == "grasp" else "b_tip"], dtype=np.float64)
                          for name in set(accepted_names) if name in align}
            predictions = {"demo": np.asarray([_pad_position(cmd["chunks"][row, m], o_f_tip)
                                                 for row, m in zip(accepted, accepted_waypoint, strict=True)], dtype=np.float64)}
            for source in ("BC", "GC", "GC-align"):
                arr = prediction_arrays[source]
                predictions[source] = np.asarray([_pad_position(arr[pred_row_local[int(row)], m], o_f_tip)
                                                   for row, m in zip(accepted, accepted_waypoint, strict=True)], dtype=np.float64)
            for source in ("gc_abs", "gc_abs_fullE"):
                arr = prediction_arrays[source]
                predictions[source] = np.asarray([_pad_position(arr[pred_row_local[int(row)]], o_f_tip)
                                                   for row in accepted], dtype=np.float64)
            composition = None
            if split_name == "train" and label_extra is not None:
                label_pad, label_shift, other_mass, tip_distance, missing_candidate_ref = label_extra
                predictions["label"] = label_pad[keep]
                predictions["label_shift"] = label_shift[keep]
                composition = {
                    "other_trial_weight_mass_p50": float(np.nanpercentile(other_mass[keep], 50)) if np.any(keep) else None,
                    "weighted_candidate_tip_distance_mm_p50_p90": [float(v) for v in np.nanpercentile(tip_distance[keep] * 1000.0, [50, 90])] if np.any(keep) else [None, None],
                }
            trial_ids = np.asarray([int(rows["row_trial"][row]) for row in accepted], dtype=np.int64)
            accepted_names_for_rows = row_trial_names[accepted]
            row_parcel_tips = np.asarray([event_tips[str(name)] for name in accepted_names_for_rows], dtype=np.float64).reshape(-1, 3)
            group, plot_data = _summary_for_group(rows, original, accepted, predictions, trial_ids,
                                                  accepted_names_for_rows, event_tips, row_parcel_tips,
                                                  composition)
            group["missing_align_ref_current_trial_rows"] = int(np.count_nonzero(~current_valid))
            group["missing_align_ref_candidate_rows"] = int(np.count_nonzero(missing_candidate_ref)) if split_name == "train" and label_extra is not None else 0
            group["event_missing_trial_count"] = len(missing_event[window])
            group["sources"]["label_composition"] = composition if composition is not None else None
            group["plot"] = plot_data
            windows[window][split_name] = group

    # Keep the plots compact in JSON after rendering them.
    figures = {"grasp": FIGURE_DIR / "scatter_grasp.png", "release": FIGURE_DIR / "scatter_release.png"}
    for window, path in figures.items():
        _draw_scatter(path, window, {split: windows[window][split] for split in ("train", "held-out")})
    for window in windows.values():
        for group in window.values():
            group.pop("plot", None)

    verdict = _verdict(windows)
    result = {
        "stage": "parcel_follow", "inputs_sha256": input_sha, "config_sha256": config_sha,
        "row_count": int(len(rows["row_ids"])), "window_row_counts": {
            window: {split_name: len(row_windows[window][split_name]) for split_name in ("train", "held-out")}
            for window in ("grasp", "release")},
        "missing_event_trials": missing_event, "K1": k1, "K2": k2,
        "windows": windows, "verdict": verdict,
        "figures": {key: str(path) for key, path in figures.items()},
        "device": str(stages.DEVICE), "seconds": time.perf_counter() - started,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    json_once(OUTPUT_DIR / "summary.json", result)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(_render_report(result), encoding="utf-8")
    return finish_stage("parcel_follow", input_sha, config_sha, outputs, result)


def _compute_k1(rows: dict, labels: dict, cmd_norm: dict) -> dict:
    label_rows = labels["row_index"].astype(np.int64)
    physical_first = labels["goals"][:, :, :10].astype(np.float64) * cmd_norm["cmd_std"][None, None, :] + cmd_norm["cmd_mean"][None, None, :]
    expected = np.einsum("bs,bsd->bd", labels["weights"].astype(np.float64), physical_first)
    pos, rot = absolute_pose_errors(expected, rows["hand_p"][label_rows], rows["hand_r6"][label_rows])
    reference_path = LABEL_DIR / "summary.json"
    reference = read_json(reference_path)["weighted_waypoint1_vs_measured"]
    phase = rows["phase"][label_rows]
    result = {"by_phase": {}}
    for phase_id in (0, 1, 2):
        mask = phase == phase_id
        summary_pos = reference["position_mm"]["by_phase"][str(phase_id)]
        summary_rot = reference["rotation_deg"]["by_phase"][str(phase_id)]
        computed_pos = _percentiles(pos[mask])
        computed_rot = _percentiles(rot[mask])
        result["by_phase"][str(phase_id)] = {
            "count": int(mask.sum()),
            "computed_position_mm_p50_p90": [computed_pos["p50"], computed_pos["p90"]],
            "reference_position_mm_p50_p90": [summary_pos["p50"], summary_pos["p90"]],
            "absolute_difference_position_mm_p50_p90": [abs(computed_pos["p50"] - summary_pos["p50"]), abs(computed_pos["p90"] - summary_pos["p90"])],
            "computed_rotation_deg_p50_p90": [computed_rot["p50"], computed_rot["p90"]],
            "reference_rotation_deg_p50_p90": [summary_rot["p50"], summary_rot["p90"]],
            "absolute_difference_rotation_deg_p50_p90": [abs(computed_rot["p50"] - summary_rot["p50"]), abs(computed_rot["p90"] - summary_rot["p90"])],
        }
    result["max_position_error_mm"] = float(np.max(pos))
    result["max_rotation_error_deg"] = float(np.max(rot))
    result["recomputed_same_as_labels_cmd"] = bool(all(
        max(item["absolute_difference_position_mm_p50_p90"] + item["absolute_difference_rotation_deg_p50_p90"]) <= 1e-6
        for item in result["by_phase"].values()))
    return result


def _compute_k2(rows: dict, cmd: dict, old_predictions: dict[str, np.ndarray], pred_local: dict[int, int],
                selected: np.ndarray, future: np.ndarray, check_summary: dict,
                bc_prediction: np.ndarray) -> dict:
    chunk_diff = np.abs(cmd["chunks"][selected, 0].astype(np.float64) - cmd["y_cmd"][selected].astype(np.float64))
    if np.any(future < 0):
        raise PolicyLearningError("K2 held-out check contains a missing row+5 target")
    target = cmd["y_cmd"][future]
    phases = rows["phase"][selected]
    bc_pred = np.asarray([bc_prediction[pred_local[int(row)], 0] for row in selected], dtype=np.float64)
    bc_pos, _ = absolute_pose_errors(bc_pred, target[:, :3], target[:, 3:9])
    result = {
        "row_count": int(len(selected)),
        "demo_chunk_vs_y_cmd_max_abs": float(np.max(chunk_diff)),
        "bc_v3_by_phase": {}, "policies": {},
    }
    bc_ref = read_json(V3_ROOT / "check_v3/summary.json")["by_policy"]["bc_v3"]["by_phase"]
    for phase_id in (0, 1, 2):
        mask = phases == phase_id
        values = _percentiles(bc_pos[mask])
        check = bc_ref[str(phase_id)]["waypoint1_position_error_mm"]
        result["bc_v3_by_phase"][str(phase_id)] = {
            "count": int(mask.sum()), "computed_p50_p90_mm": [values["p50"], values["p90"]],
            "check_v3_p50_p90_mm": [check["p50"], check["p90"]],
            "p50_difference_mm": abs(values["p50"] - float(check["p50"])),
        }
    for policy in ("gc_abs", "gc_abs_fullE"):
        pred = old_predictions[policy][np.asarray([pred_local[int(row)] for row in selected], dtype=np.int64)]
        pos, _ = absolute_pose_errors(pred, rows["hand_p"][selected], rows["hand_r6"][selected])
        reference = check_summary["policies"][policy]["by_phase"]
        policy_result = {"by_phase": {}}
        for phase_id in (0, 1, 2):
            mask = phases == phase_id
            values = _percentiles(pos[mask])
            check = reference[str(phase_id)]["position_advance_mm"]
            policy_result["by_phase"][str(phase_id)] = {
                "count": int(mask.sum()), "computed_p50_p90_mm": [values["p50"], values["p90"]],
                "check_p50_p90_mm": [check["p50"], check["p90"]],
                "p50_difference_mm": abs(values["p50"] - float(check["p50"])),
            }
        result["policies"][policy] = policy_result
    return result


def _verdict(windows: dict) -> list[str]:
    result = []
    held = windows["grasp"]["held-out"]["sources"]
    gc = held.get("GC", {}).get("trial_axis_A_event_parcel", {})
    full_e = held.get("gc_abs_fullE", {}).get("trial_axis_A_event_parcel", {})
    gc_low = all(gc.get(axis, {}).get("slope") is not None and gc[axis]["slope"] < 0.5 for axis in ("x", "y"))
    full_e_high = all(full_e.get(axis, {}).get("slope") is not None and full_e[axis]["slope"] >= 0.8 for axis in ("x", "y"))
    full_e_low = all(full_e.get(axis, {}).get("slope") is not None and full_e[axis]["slope"] < 0.5 for axis in ("x", "y"))
    if gc_low and full_e_high:
        result.append("이전 GC는 parcel 위치를 따라갔고 GC v3는 평균 쪽으로 감 — 같은 후보 규칙이므로 목표 내용 또는 head 모듈 변경이 원인")
    if gc_low and full_e_low:
        result.append("두 GC 모두 평균 쪽 — 후보 규칙(다른 trial 절대 목표)이 공통 원인일 가능성")
    train = windows["grasp"]["train"]["sources"]
    label = train.get("label", {}).get("trial_axis_A_event_parcel", {})
    shifted = train.get("label_shift", {}).get("trial_axis_A_event_parcel", {})
    if all(label.get(axis, {}).get("slope") is not None and label[axis]["slope"] < 0.5 and
           shifted.get(axis, {}).get("slope") is not None and shifted[axis]["slope"] >= 0.8 for axis in ("x", "y")):
        result.append("라벨을 parcel 위치 차이만큼 옮기면 따라감")
    if not result:
        result.append("판정 보류")
    return result
