"""Verify the graph against Thor identity frames and replay recorded grasp failures."""

from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import resource
import shutil
import time
from types import SimpleNamespace

import numpy as np

from boost.perception.policy_learning.decision_readout import DecisionReadout, sha256_file
from boost.perception.policy_learning.ik import G1Dex1Model
from .gc_v2_control import CONFIG, RIGHT, load_config, right_limits
from .graph_reentry import GraphReentry, default_stability, load_npz, rotation_distance_deg


# The existing readout selftest checks images and execution but has no numeric a′ tolerance.
ALIGN_ABS_LIMIT = 1e-3


def percentiles(values, quantiles=(25, 50, 75)):
    finite = [item for item in values if item is not None and np.isfinite(item)]
    result = np.percentile(finite, quantiles).tolist() if finite else [None] * len(quantiles)
    return {"n": len(finite), **dict(zip((f"p{q}" for q in quantiles), result, strict=True))}


def stability_by_close(planner):
    graph = planner.graph
    offsets = np.full(len(graph.row), np.nan)
    for nodes in graph.by_trial.values():
        closed = nodes[graph.closed[nodes, 0]]
        if len(closed):
            offsets[nodes] = graph.row[nodes] - graph.row[closed[0]]
    edges = np.rint(np.arange(-3., 1.01, .2) / graph.row_dt_s).astype(int)
    result = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        above = offsets >= lo
        inside = above & ((offsets <= hi) if i == len(edges) - 2 else (offsets < hi))
        result.append({"start_s": lo * graph.row_dt_s, "end_s": hi * graph.row_dt_s, "nodes": int(inside.sum()),
                       **percentiles(planner.U[inside])})
    return result


def verify_identity(graph, readout_path, bundle, checkpoint, data_root, output, *, ptransform=None, p_limit=None):
    import cv2
    import torch
    from transformers import AutoModel
    from .gc_v2_policy_source import readout_identity_frames, reentry_feature

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    device = torch.device("cuda")
    encoder_path = bundle / "models/theia-tiny"
    if not encoder_path.is_dir():
        encoder_path = data_root.parent / "theia_sim_real_check/model"
    encoder = AutoModel.from_pretrained(encoder_path, local_files_only=True, trust_remote_code=True,
                                        feature_reduce_method=None, use_safetensors=True).eval().to(device)
    readout = DecisionReadout(readout_path, checkpoint, "gc_v3", device)
    reference = load_npz(graph.root / "identity_ref.npz")
    identity_path = bundle / "identity.json"
    expected = {digest for name, digest in graph.config["input_sha256"].items() if name.endswith("/identity.json")}
    if expected and expected != {sha256_file(identity_path)}:
        raise ValueError("Graph pack and bundle identity.json hashes differ")
    rows = {(str(r["trial"]), int(r["source_row"])): r
            for r in json.loads(identity_path.read_text(encoding="utf-8"))["rows"]}
    if reference["a"].shape != (4, 128) or len(rows) != 4:
        raise ValueError("Graph reentry requires four identity rows")
    jpegtran = shutil.which("jpegtran") or str(data_root.parent / "boost_eval_in/preflight_tools/local/usr/bin/jpegtran")
    results = []
    for index, (trial, row, a_ref) in enumerate(zip(reference["trial"], reference["source_row"], reference["a"], strict=True)):
        images = readout_identity_frames(rows[(str(trial), int(row))], data_root, jpegtran)
        frames = [SimpleNamespace(bgr=images[camera]) for camera in ("head", "right_wrist")]
        pooled, a = reentry_feature(frames, 0, encoder, readout)
        delta = np.asarray(a, dtype=np.float64) - a_ref
        record = {"trial": str(trial), "source_row": int(row), "max_abs": float(np.max(np.abs(delta))),
                  "l2": float(np.linalg.norm(delta))}
        if ptransform is not None:
            p_delta = ptransform.project(pooled).astype(np.float64) - reference["p"][index]
            record["p_l2"] = float(np.linalg.norm(p_delta))
        results.append(record)
    result = {"max_abs_limit": ALIGN_ABS_LIMIT, "rows": results,
              "passed": all(r["max_abs"] <= ALIGN_ABS_LIMIT for r in results)}
    if ptransform is not None:
        result["p_l2_limit"] = p_limit
        result["passed"] = result["passed"] and all(r["p_l2"] <= p_limit for r in results)
    (output / "identity_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"V1 identity: {json.dumps(result)}", flush=True)
    if not result["passed"]:
        raise ValueError("Graph reentry identity feature check failed")
    return result


def matching_runs(runs, checkpoint_sha, readout_sha):
    for candidate in sorted(Path(runs).glob("*/run.json")):
        run = json.loads(candidate.read_text(encoding="utf-8"))
        support = run.get("grasp_support") or {}
        config = support.get("config", {})
        if (run.get("policy") == "gc_v3" and run.get("empty_grasp_recovery")
                and run.get("hashes", {}).get(run.get("checkpoint")) == checkpoint_sha
                and config.get("input_sha256", {}).get("common.npz") == readout_sha
                and (candidate.parent / "decisions.jsonl").is_file()):
            yield candidate.parent, config["q_open_ok"]


def trace_sessions(path, q_open_ok):
    sessions = defaultdict(lambda: defaultdict(list))
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                # An inference log may still be appended while replay reads it.
                break
            row = json.loads(line)
            kind, session = row["type"], row.get("session")
            if not session:
                continue
            trace = sessions[session]
            if kind == "decision" and row.get("a") is not None and row.get("grip_q_dq") and row.get("g1_q"):
                item = {key: row[key] for key in ("obs_ns", "decision_index", "a", "grip_q_dq", "g1_q")}
                trace["decisions"].append(item)
                if row.get("right_grip") is False and row["grip_q_dq"][0] >= q_open_ok:
                    trace["open_decisions"].append(item)
            elif kind == "grasp_guard_transition" and row["state"] in ("CLOSE", "OPEN"):
                trace[row["state"]].append(row)
            elif kind == "grasp_guard_classify":
                trace["classify"].append(row)
            elif kind == "grasp_guard_back" and row.get("q_back") is not None:
                trace["back"].append(row)
            elif kind == "grasp_guard" and row.get("q") is not None:
                trace["measured"].append({"obs_ns": row["obs_ns"], "q": row["q"]})
    for trace in sessions.values():
        for rows in trace.values():
            rows.sort(key=lambda row: row["obs_ns"])
    return sessions


def replay_failure(planner, run_name, session, trace, back, times, decisions_by_index, classified):
    def latest(key, ns):
        index = bisect_right(times[key], ns)
        return trace[key][index - 1] if index else None

    result = {"run": run_name, "session": session, "back_ns": back["obs_ns"], "outcome": "skipped"}
    opening = latest("OPEN", back["obs_ns"])
    close = latest("CLOSE", opening["obs_ns"]) if opening else None
    pre = latest("open_decisions", close["obs_ns"] - 1) if close else None
    if pre is None:
        return result | {"reason": "no_open_decision_before_close"}
    history = decisions_by_index.get(back.get("decision_index"))
    status = classified.get(close["obs_ns"])
    failure_decision = latest("decisions", opening["obs_ns"])
    grip = latest("measured", opening["obs_ns"])
    view = (status.get("view") or {}) if status and opening["reason"] != "drop" else {}
    graph = planner.graph
    if view.get("a") is not None:
        result["failure_U"] = graph.instability_at(view["a"], status["q_s"])
        result["failure_a_source"] = "settled_guard_view"
    elif failure_decision is not None:
        q_failed = grip["q"] if grip is not None else failure_decision["grip_q_dq"][0]
        result["failure_U"] = graph.instability_at(failure_decision["a"], q_failed)
        result["failure_a_source"] = "last_logged_decision"

    q_pre = np.asarray(pre["g1_q"], dtype=float)
    pose = planner.kin.forward(q_pre)
    q_history = q_pre.copy()
    q_history[RIGHT] = back["q_back"]
    old = planner.kin.forward(q_history)
    tip = graph.offset
    old_distance = float(np.linalg.norm(old[:3, 3] + old[:3, :3] @ tip - pose[:3, 3] - pose[:3, :3] @ tip) * 1000.)
    old_angle = float(rotation_distance_deg(pose[:3, :3], old[:3, :3]))
    result.update({"failure_reason": opening["reason"], "proxy_decision_index": pre["decision_index"],
                   "history_decision_index": back.get("decision_index"), "history_move_mm": old_distance,
                   "history_move_deg": old_angle, "history_move_rows": old_distance / graph.v_p + old_angle / graph.v_r,
                   "history_U": graph.instability_at(history["a"], history["grip_q_dq"][0]) if history else None})
    plan, info = planner.plan(pre["a"], pre["grip_q_dq"][0], q_pre, pose)
    if plan is None:
        return result | {"outcome": "fallback", "reason": info["reason"], "elapsed_ms": info["elapsed_ms"]}
    detail = plan.summary()
    detail.pop("top5")
    detail.pop("target_q7")
    detail.pop("T_target")
    return result | {"outcome": "ik_ok"} | detail


def replay_runs(planner, runs, checkpoint_sha, readout_sha):
    events, run_summary = [], []
    for path, open_q in matching_runs(runs, checkpoint_sha, readout_sha):
        sessions = trace_sessions(path / "decisions.jsonl", open_q)
        close_count = back_count = 0
        for session, trace in sessions.items():
            times = {k: [r["obs_ns"] for r in trace[k]] for k in ("CLOSE", "OPEN", "decisions", "open_decisions", "measured")}
            decisions = {r["decision_index"]: r for r in trace["decisions"]}
            classified = {r["t_close"]: r for r in trace["classify"]}
            close_count += len(trace["CLOSE"])
            back_count += len(trace["back"])
            for back in trace["back"]:
                events.append(replay_failure(planner, path.name, session, trace, back, times, decisions, classified))
        run_summary.append({"run": path.name, "close_events": close_count, "back_events": back_count})
    return events, run_summary


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def draw_plots(output, stability, events):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    midpoint = [(r["start_s"] + r["end_s"]) / 2. for r in stability]
    curves = [np.asarray([r[q] for r in stability], dtype=float) for q in ("p25", "p50", "p75")]
    ax.plot(midpoint, curves[1], color="#165e76", label="Median")
    ax.fill_between(midpoint, curves[0], curves[2], color="#c5e1e8", label="25th–75th percentile")
    ax.axvline(0., color="#777", linestyle="--", linewidth=1)
    ax.set(xlabel="Time from first close (s)", ylabel="Instability (rows)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "stability_vs_close.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, old_key, new_key, label in zip(axes, ("history_U", "history_move_rows"),
                                            ("instability_rows", "move_rows"), ("Instability (rows)", "Motion (rows)"),
                                            strict=True):
        # Compare both methods over the same events with a finite value for both.
        paired = [(r[old_key], r[new_key]) for r in events if r.get(old_key) is not None
                  and r.get(new_key) is not None and np.isfinite([r[old_key], r[new_key]]).all()]
        if paired:
            ax.boxplot(np.asarray(paired), tick_labels=["History", "Graph"])
        else:
            ax.text(.5, .5, "No paired samples", ha="center", transform=ax.transAxes)
        ax.set(ylabel=label, title=f"{len(paired)} paired failures")
    fig.tight_layout()
    fig.savefig(output / "reentry_compare.png", dpi=160)
    plt.close(fig)


def offline_check(pack_dir):
    started = time.perf_counter()
    base = Path(os.environ.get("BOOST_EVAL_DATA", "/home/url/data/boost"))
    bundle = Path(os.environ.get("BOOST_EVAL_INPUT", base / "boost_eval_in_gray_combined_v3"))
    trials = Path(os.environ.get("BOOST_GRAY_DATA_ROOT", base / "box_parcel_gray_combined"))
    output = base / "boost_gray_analysis/prep_gray_combined_v1/graph_reentry"
    readout = Path(pack_dir).resolve().parent / "readout"
    ckpt = bundle / "policy_v3/gc/ema_100000.pt"
    output.mkdir(parents=True, exist_ok=True)

    kin = G1Dex1Model()
    lo, hi = right_limits()
    margin = load_config(CONFIG, "raw")["joint_margin_rad"]
    with np.load(readout / "common.npz", allow_pickle=False) as saved:
        offset = saved["o_f_tip"]
    planner = GraphReentry(pack_dir, default_stability(pack_dir), kin, offset, lo + margin, hi - margin)
    planner.graph.verify_readout(readout)
    stability = stability_by_close(planner)
    write_csv(output / "stability_vs_close.csv", stability)
    identity = verify_identity(planner.graph, readout, bundle, ckpt, trials, output)
    events, run_summary = replay_runs(planner, base / "gc_v2_real", sha256_file(ckpt), sha256_file(readout / "common.npz"))
    write_csv(output / "reentry_events.csv", events)
    draw_plots(output, stability, events)

    paired = {}
    for key, history_key, graph_key in (("instability_rows", "history_U", "instability_rows"),
                                       ("move_rows", "history_move_rows", "move_rows"),
                                       ("move_mm", "history_move_mm", "move_mm"), ("move_deg", "history_move_deg", "move_deg")):
        both = [(r[history_key], r[graph_key]) for r in events if r.get(history_key) is not None
                and r.get(graph_key) is not None and np.isfinite([r[history_key], r[graph_key]]).all()]
        paired[key] = {"history": percentiles([r[0] for r in both]), "graph": percentiles([r[1] for r in both])}
    summary = {
        "nodes": len(planner.U), "finite_stability_nodes": int(np.isfinite(planner.U).sum()),
        "pack_manifest_sha256": planner.graph.manifest_sha256, "stability_sha256": planner.stability_sha256,
        "V0": stability, "V1": identity, "V2": {
            "runs": run_summary, "outcomes": dict(Counter(r["outcome"] for r in events)),
            "reasons": dict(Counter(r["reason"] for r in events if r["outcome"] != "ik_ok")),
            "same_node": sum(r["row_j"] == r["row_target"] for r in events if r["outcome"] == "ik_ok"),
            "failure_instability": percentiles([r.get("failure_U") for r in events]),
            "rewind_s": percentiles([r.get("rewind_s") for r in events]),
            "match_rows": percentiles([r.get("match_rows") for r in events]),
            "planning_ms": percentiles([r.get("elapsed_ms") for r in events], (50, 95)),
            "paired": paired,
        }, "elapsed_s": time.perf_counter() - started, "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"V2 {summary['V2']['outcomes']}; saved {output}")
