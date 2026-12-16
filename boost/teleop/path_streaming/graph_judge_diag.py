"""Offline comparison of a relaxed graph bridge and the live grasp band."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import resource
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist

from boost.perception.policy_learning.decision_readout import sha256_file
from boost.perception.policy_learning.v2_absolute import rotation6_to_matrix
from .graph_reentry import GRIP_EPS, NEIGHBORS, ReentryGraph, load_npz, rotation_distance_deg
from .graph_reentry_diag import completed_lines, measured_run_metrics, run_settings
from .graph_reentry_offline import matching_runs, write_csv
from .graph_state import PTransform
from .real_policy_metrics import is_plan, timestamp
from .support_reentry import default_support, load_support, node_tolerances, read_features


VARIANTS = {"aPq": ("a", "p"), "aPq+E": ("a", "p", "e"), "Pwq": ("pw",),
            "Pwq+E": ("pw", "e"), "aq": ("a",), "aq+E": ("a", "e")}
RANKS = (1, 2, 3, 5)
GRID = (1, 1.5, 2, 3, 4, 6)
LABELS = ("success", "drop", "held_other", "band_low", "band_high")
FRAME_VARIANTS = ("aq", "aq+E")
FK_FRAME = "right_dex1_base_link"


def ee_feature(pad, rotation, v_p, v_r):
    return np.concatenate((pad * (1000. / v_p),
                           rotation.reshape(*rotation.shape[:-2], 9) * (180. / np.pi / (np.sqrt(2) * v_r))), axis=-1)


def verify_tolerances(features, by_trial, raw, smooth):
    rebuilt_raw, rebuilt = node_tolerances(features, by_trial)
    errors = {}
    for name, saved, restored in (("raw", raw, rebuilt_raw), ("smooth", smooth, rebuilt)):
        errors[name] = float(np.max(np.abs(saved - restored)))
        if not np.allclose(saved, restored, rtol=1e-4, atol=1e-6):
            raise ValueError(f"Graph {name} tolerance does not match S0: max abs {errors[name]}")
    return errors


class BridgeJudge:
    def __init__(self, features, raw, smooth, trial, closed, grip, alpha):
        self.features = {name: np.asarray(value, dtype=float) for name, value in features.items()}
        self.raw, self.smooth, self.trial = raw, smooth, trial
        self.closed = closed[np.argsort(trial[closed], kind="stable")]
        self.grip = np.asarray(grip[self.closed], dtype=float)
        self.trials, self.starts = np.unique(trial[self.closed], return_index=True)
        self.multiplier = {"a": 1., "p": alpha, "pw": alpha, "e": 1.}
        if not np.isfinite(alpha) or alpha <= 0 or not len(closed):
            raise ValueError("Graph needs a positive alpha and closed nodes")

    def rank(self, features, q, exclude_trial=None, variants=tuple(VARIANTS)):
        """Reduce spatial bridge ratios to one minimum per eligible trial."""
        compatible = np.abs(np.asarray(q, dtype=float)[:, None] - self.grip) < GRIP_EPS
        excluded = None
        if exclude_trial is not None:
            excluded = np.asarray(exclude_trial)[:, None] == self.trial
            compatible &= ~excluded[:, self.closed]
        nq = np.minimum.reduceat(~compatible, self.starts, axis=1)
        nq = (~nq).sum(axis=1)
        ratios = {}
        for space in dict.fromkeys(space for variant in variants for space in VARIANTS[variant]):
            distance = cdist(features[space], self.features[space]).astype(np.float32)
            if excluded is not None:
                if np.any((~excluded).sum(axis=1) < NEIGHBORS):
                    raise ValueError("Not enough nodes outside a query's own trial")
                distance[excluded] = np.inf
            nearest = np.argpartition(distance, NEIGHBORS - 1, axis=1)[:, :NEIGHBORS]
            query_d = self.raw[space][nearest].mean(axis=1, dtype=np.float32)
            limit = self.multiplier[space] * np.minimum(query_d[:, None], self.smooth[space][self.closed])
            ratios[space] = np.divide(distance[:, self.closed], limit, out=np.full_like(limit, np.inf),
                                      where=(limit > 0) & compatible)

        ranked = {}
        for name in variants:
            node_ratios = np.maximum.reduce([ratios[space] for space in VARIANTS[name]])
            trial_ratios = np.minimum.reduceat(node_ratios, self.starts, axis=1)
            # Select the lowest trial ID on ties, then the first node within that trial.
            best_trial = trial_ratios.argmin(axis=1)
            best = np.full(len(nq), -1, dtype=int)
            for index, group in enumerate(best_trial):
                if np.isfinite(trial_ratios[index, group]):
                    begin = self.starts[group]
                    end = self.starts[group + 1] if group + 1 < len(self.starts) else len(self.closed)
                    best[index] = self.closed[begin + node_ratios[index, begin:end].argmin()]
            ordered = np.sort(trial_ratios, axis=1)
            ordered = np.pad(ordered, ((0, 0), (0, max(0, RANKS[-1] - ordered.shape[1]))),
                             constant_values=np.inf)
            ranked[name] = (ordered[:, np.asarray(RANKS) - 1], best)
        return nq, ranked


def row_indices(source, trial_key, row_key, graph):
    lookup = {(str(source["trial_names"][trial]), int(row)): index
              for index, (trial, row) in enumerate(zip(source[trial_key], source[row_key], strict=True))}
    if len(lookup) != len(source[row_key]):
        raise ValueError("Duplicate (trial, row) in EE alignment input")
    return np.asarray([lookup[(str(graph.names[t]), int(r))] for t, r in zip(graph.trial, graph.row, strict=True)])


def verify_ee(graph, common, rows_path, kin):
    """Verify row identity, independent FK implementations and the shared pad offset."""
    from boost.perception.object_pose_graph.kinematics import G1Dex1Kinematics
    from boost.perception.policy_learning.ik import ROOT
    from boost.perception.object_pose_graph.common import load_yaml

    pads = common["pad_meas"][row_indices(common, "trial", "row_id", graph)]
    pad_error = float(np.max(np.linalg.norm(pads - graph.pad, axis=1)) * 1000.)
    if not np.isfinite(pad_error) or pad_error > 1.:
        raise ValueError(f"Graph and readout pads differ: {pad_error:.6f} mm")
    if not np.allclose(common["o_f_tip"], graph.offset, atol=1e-8, rtol=0):
        raise ValueError("Graph and real readout pad offsets differ")
    rows_sha = sha256_file(rows_path)
    expected = {digest for name, digest in graph.config["input_sha256"].items()
                if name.endswith("/policy_v2/data/rows.npz")}
    if expected != {rows_sha}:
        raise ValueError("Dataset joint rows differ from the graph pack inputs")
    with np.load(rows_path, allow_pickle=False) as data:
        idx = row_indices(data, "row_trial", "row_ids", graph)
        joints = data["q29"][idx]
        recorded_pos = data["hand_p"][idx]
        recorded_rot = rotation6_to_matrix(data["hand_r6"][idx])
    dataset = G1Dex1Kinematics(ROOT, load_yaml(ROOT / "configs/sim/mujoco_dex1.yaml"))
    if kin.frame_id != dataset.frames[FK_FRAME] or tuple(kin.joint_ids) != dataset.joint_names:
        raise ValueError("Dataset and real FK frame or G1 joint order differ")
    live = np.stack([kin.forward(q) for q in joints])
    # The finger joints lie downstream of the compared base link.
    demo = np.stack([dataset.placements(q, {"left": 0., "right": 5.4})[FK_FRAME] for q in joints])
    model_error = float(np.max(np.abs(live - demo)))
    live_pos, live_rot = live[:, :3, 3], live[:, :3, :3]
    fk_pos_mm = float(np.max(np.linalg.norm(live_pos - recorded_pos, axis=1)) * 1000.)
    fk_rot_deg = float(np.max(rotation_distance_deg(live_rot, recorded_rot)))
    fk_pad_mm = float(np.max(np.linalg.norm(live_pos + live_rot @ graph.offset - graph.pad, axis=1)) * 1000.)
    fk_graph_deg = float(np.max(rotation_distance_deg(live_rot, graph.rotation)))
    if (not np.isfinite([model_error, fk_pos_mm, fk_rot_deg, fk_pad_mm, fk_graph_deg]).all()
            or model_error > 1e-8 or max(fk_pos_mm, fk_pad_mm) > 1. or max(fk_rot_deg, fk_graph_deg) > .1):
        raise ValueError(f"Dataset FK differs: model {model_error}, EE {fk_pos_mm} mm/{fk_rot_deg} deg, "
                         f"graph {fk_pad_mm} mm/{fk_graph_deg} deg")
    return {"rows": len(joints), "rows_sha256": rows_sha, "pack_common_pad_max_mm": pad_error,
            "dataset_live_fk_max_abs": model_error, "live_fk_to_dataset_mm_max": fk_pos_mm,
            "live_fk_to_dataset_deg_max": fk_rot_deg, "live_fk_to_pack_pad_max_mm": fk_pad_mm,
            "live_fk_to_pack_deg_max": fk_graph_deg, "offset_m": graph.offset.tolist()}


def rank_rows(graph, base, nq, ranked):
    rows = []
    for name, (ratios, best) in ranked.items():
        for record, q_count, values, node in zip(base, nq, ratios, best, strict=True):
            rows.append({**record, "variant": name, "n_q": int(q_count),
                         **{f"r{k}": float(v) for k, v in zip(RANKS, values, strict=True)},
                         "best_trial": str(graph.names[graph.trial[node]]) if node >= 0 else None,
                         "best_node": int(node) if node >= 0 else None,
                         "best_row": int(graph.row[node]) if node >= 0 else None})
    return rows


def demos(graph, judge):
    closed = np.flatnonzero(graph.closed[:, 0])
    first = dict(zip(judge.trials, np.minimum.reduceat(graph.row[judge.closed], judge.starts), strict=True))
    rows = []
    for start in range(0, len(closed), 256):
        nodes = closed[start:start + 256]
        trials = graph.trial[nodes]
        nq, ranked = judge.rank({space: value[nodes] for space, value in judge.features.items()},
                                graph.q[nodes], exclude_trial=trials)
        base = [{"node": int(i), "trial": str(graph.names[t]), "row": int(graph.row[i]), "q": float(graph.q[i]),
                 "positive": (int(graph.row[i]) - int(first[t])) * graph.row_dt_s <= 1.}
                for i, t in zip(nodes, trials, strict=True)]
        rows.extend(rank_rows(graph, base, nq, ranked))
    by_q = [{"q": float(q), "n_q": int(len(np.unique(graph.trial[closed[np.abs(graph.q[closed] - q) < GRIP_EPS]])))}
            for q in np.arange(13) * .25]
    counts = Counter(graph.trial[closed[graph.q[closed] < GRIP_EPS]])
    low_q = [{"trial": str(name), "closed_q_below_0_24": counts[i]} for i, name in enumerate(graph.names)]
    return rows, by_q, low_q


def labels_and_frames(rows, attempts, path):
    """Join delayed classification records to attempts using session and close time."""
    by_attempt = {(item["session"], item["close_proposal_ns"], item["classified_ns"]): item for item in attempts}
    sessions = defaultdict(list)
    for row in rows:
        sessions[row.get("session")].append(row)
    events = []
    for session, trace in sessions.items():
        outcomes = sorted((r for r in trace if r["type"] == "grasp_guard_classify"), key=lambda r: r["t_close"])
        if not outcomes:
            continue
        closes = sorted({r["t_close"] for r in outcomes} |
                        {timestamp(r) for r in trace if r["type"] == "grasp_guard_transition" and r["state"] == "CLOSE"})
        drops = sorted(timestamp(r) for r in trace if r["type"] == "grasp_guard_transition"
                       and r["state"] == "OPEN" and r.get("reason") == "drop")
        opens = sorted(timestamp(r) for r in trace if is_plan(r) and r.get("right_grip") is False)
        drags = {r["t_close"] for r in trace if r["type"] == "grasp_guard_drag" and r.get("accepted") is True}
        guards = sorted((r for r in trace if r["type"] == "grasp_guard" and r.get("g1_q") is not None), key=timestamp)
        guard_times = [timestamp(r) for r in guards]
        decisions = sorted((r for r in trace if r["type"] == "decision" and r.get("published") is False
                            and r.get("guard_state", "CLOSE") == "CLOSE" and r.get("a") is not None
                            and r.get("g1_q") is not None and r.get("grip_q_dq") is not None), key=timestamp)
        decision_times = [timestamp(r) for r in decisions]
        for outcome in outcomes:
            t_close, stamp = outcome["t_close"], timestamp(outcome)
            attempt = by_attempt.get((session, t_close, stamp), {})
            close_index = bisect_right(closes, t_close)
            next_close = closes[close_index] if close_index < len(closes) else np.inf
            open_index = bisect_right(opens, stamp)
            next_open = opens[open_index] if open_index < len(opens) else np.inf
            drop_index = bisect_left(drops, stamp)
            dropped = drop_index < len(drops) and drops[drop_index] < min(next_close, next_open)
            if outcome["held"]:
                label = "success" if attempt.get("held_lift_policy_open_proxy") else "drop" if dropped else "held_other"
            else:
                label = {"below_hold_band": "band_low", "above_hold_band": "band_high"}[outcome["classification"]]
            files = (outcome.get("guard_frames") or {}).get("classify") or {}
            paths = tuple(path / "guard_frames" / Path(files[key]).name for key in ("head", "wrist") if key in files)
            frame_ns = (outcome.get("guard_frame_ns") or {}).get("classify")
            guard_index = bisect_left(guard_times, frame_ns) - 1 if frame_ns is not None else -1
            lo = bisect_left(decision_times, max(t_close, outcome["settle_ns"] - 200_000_000))
            hi = bisect_right(decision_times, outcome["settle_ns"])
            events.append({"session": session, "outcome": outcome, "label": label, "metrics_match": bool(attempt),
                           "drag_confirmed": label == "band_low" and t_close in drags,
                           "paths": paths, "frame_ns": frame_ns, "decisions": decisions[lo:hi],
                           "guard": guards[guard_index] if guard_index >= 0 else None})
    return events


def runtime_events(graph, transform, selected, kin, readout_dir, checkpoint, encoder_dir):
    import cv2
    import torch
    from transformers import AutoModel

    from boost.perception.policy_learning.decision_readout import DecisionReadout
    from .gc_v2_policy_source import readout_pooled_pair

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    readout = DecisionReadout(readout_dir, checkpoint, "gc_v3", "cpu")
    encoder = AutoModel.from_pretrained(
        encoder_dir, local_files_only=True, trust_remote_code=True, use_safetensors=True,
    ).eval().to("cuda")
    real, runs = [], []

    def hand_pose(q):
        pose = kin.forward(q)
        return pose[:3, 3] + pose[:3, :3] @ graph.offset, pose[:3, :3]

    def feature_e(q):
        return ee_feature(*hand_pose(q), graph.v_p, graph.v_r)

    for path, _ in selected:
        cfg = json.loads((path / "run.json").read_text())
        rotation = cfg["head_rotation"]
        if rotation not in (0, 180):
            raise ValueError(f"Invalid head rotation for {path.name}: {rotation}")
        _, attempts = measured_run_metrics(path, lambda row: float(hand_pose(row["g1_q"])[0][2]))
        events = labels_and_frames((json.loads(line) for line in completed_lines(path / "decisions.jsonl")),
                                   attempts, path)
        run_counts = Counter()
        for event in events:
            outcome = event["outcome"]
            if len(event["paths"]) != 2 or not all(p.is_file() for p in event["paths"]):
                run_counts["without_pair"] += 1
                continue
            if event["guard"] is None:
                raise ValueError(f"No earlier grasp_guard joint sample: {path.name}/{outcome['t_close']}")
            frames = [SimpleNamespace(bgr=cv2.imread(str(p))) for p in event["paths"]]
            if any(frame.bgr is None for frame in frames):
                raise ValueError(f"Cannot decode guard JPEG in {path.name}/{outcome['t_close']}")
            pooled = readout_pooled_pair(frames, rotation, encoder)
            a, p = readout._align_feature(pooled), transform.project(pooled)
            old_a = np.asarray((outcome.get("view") or {}).get("a"), dtype=float)
            if old_a.shape != a.shape or not np.isfinite(old_a).all():
                raise ValueError(f"Missing logged view.a in {path.name}/{outcome['t_close']}")
            error = float(np.max(np.abs(a - old_a)))
            q_s = float(outcome["q_s"])
            if not np.isfinite(q_s):
                raise ValueError(f"Nonfinite settled grip measurement in {path.name}/{outcome['t_close']}")
            e = feature_e(event["guard"]["g1_q"])
            label = event["label"]
            frames = event["decisions"]
            row = {"run": path.name, "session": event["session"], "t_close": outcome["t_close"],
                   "classify_ns": timestamp(outcome), "frame_ns": event["frame_ns"], "q_s": q_s,
                   "q_band_held": outcome["held"], "label": label, "matched_metrics": event["metrics_match"],
                   "drag_confirmed": event["drag_confirmed"], "a_max_abs": error,
                   "fk_age_ms": (event["frame_ns"] - timestamp(event["guard"])) / 1e6,
                   "head_jpeg": event["paths"][0].name, "wrist_jpeg": event["paths"][1].name}
            real.append((row, a, p, e, frames))
            run_counts[label] += 1
            run_counts["metrics_unmatched"] += not event["metrics_match"]
            run_counts["without_decision_frames"] += not frames
        runs.append({"run": path.name, "head_rotation": rotation, "classifications": len(events),
                     **run_settings(cfg), **{key: run_counts[key] for key in
                                             (*LABELS, "without_pair", "without_decision_frames", "metrics_unmatched")}})
        print(f"G1 {path.name}: {len(events) - run_counts['without_pair']}/{len(events)} JPEG pairs", flush=True)
    return real, runs


def score_runtime_events(graph, judge, events, kin):
    real, multi = [], []
    for row, a, p, e, frames in events:
        nq, ranked = judge.rank({"a": a[None], "p": p[None], "pw": p[None, 64:], "e": e[None]}, [row["q_s"]])
        real.extend(rank_rows(graph, [row], nq, ranked))
        if not frames:
            continue
        poses = np.stack([kin.forward(r["g1_q"]) for r in frames])
        rotation = poses[:, :3, :3]
        pad = poses[:, :3, 3] + rotation @ graph.offset
        frame_features = {"a": np.asarray([r["a"] for r in frames]),
                          "e": ee_feature(pad, rotation, graph.v_p, graph.v_r)}
        frame_q = [r["grip_q_dq"][0] for r in frames]
        _, frame_ranks = judge.rank(frame_features, frame_q, variants=FRAME_VARIANTS)
        for variant, (ratios, _) in frame_ranks.items():
            p10, p50, p90 = quantiles(ratios[:, 1])
            spread = p90 - p10 if np.isfinite(p10) else None
            multi.append({**{key: row[key] for key in ("run", "session", "t_close", "label")},
                          "variant": variant, "frames": len(frames),
                          "r2_p10": p10, "r2_p50": p50, "r2_p90": p90, "r2_p90_p10": spread})
    return real, multi


def quantiles(values, levels=(.1, .5, .9)):
    """Linear percentiles with +inf ranks kept as missing bridge trials."""
    ordered = np.sort(values)
    if not len(ordered):
        return [None] * len(levels)
    result = []
    for level in levels:
        rank = (len(ordered) - 1) * level
        lo, hi = int(np.floor(rank)), int(np.ceil(rank))
        first, last = float(ordered[lo]), float(ordered[hi])
        result.append(last if lo == hi or not np.isfinite(last) else first + (rank - lo) * (last - first))
    return result


def distribution(rows):
    return {f"r{k}": quantiles([r[f"r{k}"] for r in rows]) for k in RANKS}


def pass_counts(rows, key, limit):
    return {"passed": sum(np.isfinite(r[key]) and r[key] <= limit for r in rows) if limit is not None else None,
            "n": len(rows)}


def summarize(g0, g1, frames):
    summary, grid, calibrated, comparison, secondary, frame_results = {}, [], [], [], [], []
    for variant in VARIANTS:
        demo = [r for r in g0 if r["variant"] == variant]
        positive = [r for r in demo if r["positive"]]
        by_label = {label: [r for r in g1 if r["variant"] == variant and r["label"] == label] for label in LABELS}
        details = {}
        for name, rows in (("positive", positive), ("all_closed", demo)):
            details[name] = {"n": len(rows), "ratios": distribution(rows), "strict": pass_counts(rows, "r1", 1.)}
        lambdas = {k: details["positive"]["ratios"][f"r{k}"][-1] for k in RANKS}
        summary[variant] = {**details, "lambda90": lambdas,
                            "real": {label: {"n": len(rows), "ratios": distribution(rows)}
                                     for label, rows in by_label.items()}}
        for k in RANKS:
            key = f"r{k}"
            live_threshold = quantiles([r[key] for r in by_label["success"]], (.9,))[0]
            for label in ("success", "drop", "band_low"):
                secondary.append({"variant": variant, "k": k, "lambda": live_threshold, "label": label,
                                  **pass_counts(by_label[label], key, live_threshold)})
            if k == 5:
                continue
            for label, rows in by_label.items():
                calibrated.append({"variant": variant, "k": k, "lambda": lambdas[k], "label": label,
                                   **pass_counts(rows, key, lambdas[k])})
                for limit in GRID:
                    grid.append({"variant": variant, "k": k, "lambda": limit, "label": label,
                                 **pass_counts(rows, key, limit)})
        for label, rows in by_label.items():
            counts = Counter((r["q_band_held"], np.isfinite(r["r2"]) and r["r2"] <= lambdas[2]) for r in rows)
            comparison.append({"variant": variant, "label": label, "both_pass": counts[True, True],
                               "band_only": counts[True, False], "bridge_only": counts[False, True],
                               "both_reject": counts[False, False]})
            if variant in FRAME_VARIANTS:
                subset = [r for r in frames if r["label"] == label and r["variant"] == variant]
                frame_results.append({"variant": variant, "label": label, "without_frames": len(rows) - len(subset),
                                      **pass_counts(subset, "r2_p50", lambdas[2])})
    return summary, grid, calibrated, comparison, secondary, frame_results


def plots(output, demo, q_curve, *, real=None, summary=None, grid=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def axes(width=13.):
        return plt.subplots(2, 3, figsize=(width, 7), layout="constrained")

    def boxes(ax, groups, labels):
        # Box plots show finite ratios; annotations supply the missing-trial counts.
        finite = [[v for v in group if np.isfinite(v)] for group in groups]
        ax.boxplot(finite, tick_labels=labels, showfliers=False)
        for i, (group, values) in enumerate(zip(groups, finite, strict=True), 1):
            if group:
                ax.text(i, .98, f"∞ {len(group) - len(values)}/{len(group)}", ha="center", va="top",
                        transform=ax.get_xaxis_transform(), fontsize=8)
        ax.set_ylabel("Bridge ratio")
        ax.grid(alpha=.25, axis="y")

    fig, panels = axes()
    for ax, variant in zip(panels.flat, VARIANTS, strict=True):
        rows = [r for r in demo if r["positive"] and r["variant"] == variant]
        boxes(ax, [[r[f"r{k}"] for r in rows] for k in (1, 2, 3)], ("k=1", "k=2", "k=3"))
        ax.set_title(variant)
    fig.savefig(output / "g0_ratio.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot([r["q"] for r in q_curve], [r["n_q"] for r in q_curve], marker="o")
    ax.set(xlabel="Settled grip q (rad)", ylabel="Compatible closed trials")
    ax.grid(alpha=.25)
    fig.savefig(output / "g0_nq.png", dpi=150)
    plt.close(fig)
    if real is None:
        return

    fig, panels = axes(15.)
    for ax, variant in zip(panels.flat, VARIANTS, strict=True):
        rows = [r for r in real if r["variant"] == variant]
        boxes(ax, [[r["r2"] for r in rows if r["label"] == label] for label in LABELS], LABELS)
        cutoff = summary[variant]["lambda90"][2]
        if np.isfinite(cutoff):
            ax.axhline(cutoff, color="tab:red", linestyle="--", label="Demo λ90(2)")
            ax.legend(loc="upper right", fontsize=8, bbox_to_anchor=(1., .9))
        ax.tick_params(axis="x", labelrotation=15)
        ax.set_title(variant)
    fig.savefig(output / "g1_ratio_by_label.png", dpi=150)
    plt.close(fig)

    fig, panels = axes()
    for ax, variant in zip(panels.flat, VARIANTS, strict=True):
        for label in ("success", "drop", "band_low"):
            cells = [r for r in grid if r["variant"] == variant and r["label"] == label and r["k"] == 2]
            ax.plot(GRID, [100 * r["passed"] / r["n"] if r["n"] else np.nan for r in cells], marker="o", label=label)
        ax.set(title=variant, xlabel="λ (k=2)", ylabel="Pass (%)", ylim=(-4, 104))
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(output / "g1_pass_grid.png", dpi=150)
    plt.close(fig)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return "inf" if np.isposinf(value) else None
    return value


def judge_diag(pack_dir):
    from boost.perception.policy_learning.ik import G1Dex1Model

    started = time.perf_counter()
    data = Path(os.environ.get("BOOST_EVAL_DATA", "/home/url/data/boost"))
    bundle = Path(os.environ.get("BOOST_EVAL_INPUT", data / "boost_eval_in_gray_combined_v3"))
    graph = ReentryGraph(pack_dir)
    readout_dir = graph.root.parent / "readout"
    support_path = default_support(graph.root)
    support = load_support(graph, support_path)
    graph.verify_readout(readout_dir)
    transform = PTransform(graph.root)
    common = load_npz(readout_dir / "common.npz")
    kin = G1Dex1Model()
    ee_gate = verify_ee(graph, common, data / "derived/prep_gray_combined_v1/policy_v2/data/rows.npz", kin)
    checkpoint = bundle / "policy_v3/gc/ema_100000.pt"
    checkpoint_sha, readout_sha = sha256_file(checkpoint), sha256_file(readout_dir / "common.npz")
    selected = list(matching_runs(data / "gc_v2_real", checkpoint_sha, readout_sha))
    if not selected:
        raise ValueError("No run matches the GC-v3 checkpoint and readout hashes")
    print(f"Verified EE for {ee_gate['rows']} nodes; {len(selected)} runs match hashes", flush=True)

    p, da, dp = read_features(graph)
    features = {"a": graph.a, "p": p, "pw": p[:, 64:], "e": ee_feature(graph.pad, graph.rotation, graph.v_p, graph.v_r)}
    raw = {"a": support["D_raw_a"], "p": support["D_raw_p"]}
    smooth = {"a": da, "p": dp}
    tolerance_gate = {key: verify_tolerances(features[key], graph.by_trial, raw[key], smooth[key]) for key in raw}
    for key in ("pw", "e"):
        raw[key], smooth[key] = node_tolerances(features[key], graph.by_trial)
    judge = BridgeJudge(features, raw, smooth, graph.trial, np.flatnonzero(graph.closed[:, 0]), graph.q,
                        graph.config["alpha"])
    g0, q_curve, low_q = demos(graph, judge)
    print(f"G0 {len(judge.closed)} closed demonstration nodes", flush=True)
    output = data / "boost_gray_analysis/prep_gray_combined_v1/graph_judge"
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("g0_nodes", g0), ("g0_nq", q_curve), ("g0_low_q_by_trial", low_q)):
        write_csv(output / f"{name}.csv", rows)
    events, runs = runtime_events(graph, transform, selected, kin, readout_dir, checkpoint,
                                  data / "theia_sim_real_check/model")
    sample = [row for row, *_ in events]
    if not sample:
        raise ValueError("No matched classification with a saved head/wrist pair")
    a_error = quantiles([r["a_max_abs"] for r in sample], (.5, .9, .95, 1.))
    accepted = a_error[2] <= .02
    print(f"G1 {len(sample)} events, a′ max-component error p50/p90/p95/max = {a_error}", flush=True)
    alignment = [{key: row[key] for key in ("run", "session", "t_close", "classify_ns", "frame_ns",
                                           "head_jpeg", "wrist_jpeg", "a_max_abs")} for row in sample]
    write_csv(output / "g1_alignment.csv", alignment)
    write_csv(output / "runs.csv", runs)

    g1, frame_rows = score_runtime_events(graph, judge, events, kin) if accepted else ([], [])
    summary, grid, calibrated, comparison, secondary, frame_results = summarize(g0, g1, frame_rows)
    result = {"gates": {"ee": ee_gate, "tolerances": tolerance_gate, "a_error_p50_p90_p95_max": a_error,
                        "a_error_gate_passed": accepted, "jpeg_pairs": len(sample),
                        "graph_manifest_sha256": graph.manifest_sha256, "support_sha256": sha256_file(support_path),
                        "p_transform_sha256": transform.sha256, "checkpoint_sha256": checkpoint_sha,
                        "readout_sha256": readout_sha},
              "runs": runs, "variants": summary, "g0_nq": q_curve}
    if accepted:
        band_low = [r for r in g1 if r["variant"] == "aPq" and r["label"] == "band_low"]
        result.update(
            g1_counts=dict(Counter(r["label"] for r in sample)),
            g1_band_low={"q_s": quantiles([r["q_s"] for r in band_low]),
                         "n_q": quantiles([r["n_q"] for r in band_low]),
                         "n_q_counts": dict(Counter(r["n_q"] for r in band_low)),
                         "drag_confirmed": sum(r["drag_confirmed"] for r in band_low)},
        )
        for name, rows in (("g1_events", g1), ("g1_grid", grid), ("g1_demo_calibrated", calibrated),
                           ("g1_band_agreement", comparison), ("g1_success90_reference", secondary),
                           ("g1_frames", frame_rows), ("g1_frame_pass", frame_results)):
            write_csv(output / f"{name}.csv", rows)
        plots(output, g0, q_curve, real=g1, summary=summary, grid=grid)
    else:
        for variant in summary.values():
            del variant["real"]
        plots(output, g0, q_curve)
    result.update(elapsed_s=time.perf_counter() - started,
                  max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.)
    (output / "summary.json").write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n")
    print(f"Saved {output} in {result['elapsed_s']:.1f} s; max RSS {result['max_rss_mib']:.0f} MiB", flush=True)
    if not accepted:
        raise ValueError(f"Guard JPEG re-encode alignment gate failed: a′ error p95={a_error[2]:.6f} > .02")
