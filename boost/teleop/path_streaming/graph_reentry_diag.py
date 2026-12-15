"""Offline comparison of measured retries and graph reentry selection rules."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import resource

import numpy as np

from boost.perception.policy_learning.decision_readout import sha256_file
from boost.perception.policy_learning.ik import G1Dex1Model
from . import real_policy_metrics
from .gc_v2_control import CONFIG, load_config, right_limits
from .graph_reentry import GraphReentry, default_stability, rotation_distance_deg
from .graph_reentry_offline import matching_runs, percentiles, write_csv


OUTCOMES = ("success", "held_other", "not_held", "none")
METHODS = ("history_back", "history_none", "graph_inplace", "graph_moved", "graph_fallback")
RULES = ("current", "no_inplace", "consensus")
R1_METRICS = ("U_pre", "U_res", "delta_U", "d_mm", "dz_mm", "rot_deg", "close_to_resume_s",
              "rewind_s", "planned_move_mm", "planned_U")
R2_METRICS = ("U_res", "delta_U", "d_mm", "dz_mm")
R3_METRICS = ("rewind_s", "move_mm", "move_deg", "dz_mm", "target_U", "Ubar_at_choice")
NS = 1_000_000_000


def run_settings(config):
    chunk = config.get("chunk_select") or {}
    drag = (config.get("grasp_support") or {}).get("runtime_config", {}).get("parcel_drag", False)
    settings = {
        "mode": (config.get("recovery_reentry") or {}).get("mode", "history"),
        "executor": config.get("executor"), "flow_hz": config.get("flow_hz"), "reach_mm": config.get("reach_mm"),
        "chunk_select": chunk.get("mode"), "chunk_n": chunk.get("n"), "chunk_noise": chunk.get("noise"),
        "parcel_drag": drag,
    }
    settings["standard"] = (settings["executor"], settings["flow_hz"], settings["reach_mm"],
                            settings["chunk_select"], settings["chunk_n"], settings["chunk_noise"],
                            drag) == ("track", 5., 17., "continuity", 16, 1., True)
    return settings


def completed_lines(path):
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            yield line


def measured_run_metrics(path, pad_z):
    trace = path / "decisions.jsonl"
    with trace.open("rb") as f:
        complete = not f.seek(0, os.SEEK_END)
        if not complete:
            f.seek(-1, os.SEEK_END)
            complete = f.read(1) == b"\n"
    if complete:
        return real_policy_metrics.run_metrics(path, pad_z, 50., None)
    # The existing metrics reader expects complete JSON. Preserve the run name and input files.
    with tempfile.TemporaryDirectory(prefix="reentry-diag-") as temp:
        snapshot = Path(temp) / path.name
        snapshot.mkdir()
        shutil.copyfile(path / "run.json", snapshot / "run.json")
        with (snapshot / "decisions.jsonl").open("wb") as f:
            f.writelines(completed_lines(trace))
        return real_policy_metrics.run_metrics(snapshot, pad_z, 50., None)


def read_retry_traces(path, q_open_ok):
    sessions = defaultdict(lambda: defaultdict(list))
    for line in completed_lines(path):
        row = json.loads(line)
        session, kind = row.get("session"), row["type"]
        if not session:
            continue
        rows = sessions[session]
        if kind == "grasp_guard_transition":
            rows["transition"].append(row)
        elif kind == "decision":
            item = {key: row.get(key) for key in ("obs_ns", "a", "grip_q_dq", "g1_q", "decision_index")}
            item["vision_ns"] = row.get("vision_obs_ns", row["obs_ns"])
            rows["decision"].append(item)
            if row.get("right_grip") is False and item["grip_q_dq"] and item["grip_q_dq"][0] >= q_open_ok:
                rows["open_decision"].append(item)
        elif kind == "grasp_guard" and row.get("g1_q") is not None:
            rows["guard"].append({key: row.get(key) for key in ("obs_ns", "q", "g1_q")})
        elif kind in ("grasp_guard_back", "grasp_guard_reentry"):
            rows[kind].append(row)
    for session in sessions.values():
        for rows in session.values():
            rows.sort(key=lambda row: row["obs_ns"])
    return sessions


def extract_retries(path, mode, q_open_ok, attempts):
    sessions = read_retry_traces(path, q_open_ok)
    by_session, events, counts = defaultdict(list), [], Counter()
    for attempt in attempts:
        by_session[attempt["session"]].append(attempt)
    for session, rows in sessions.items():
        times = {key: [r["obs_ns"] for r in rows[key]] for key in
                 ("transition", "decision", "open_decision", "guard", "grasp_guard_back", "grasp_guard_reentry")}
        followups = sorted(by_session[session], key=lambda r: r["close_proposal_ns"])
        followup_times = [r["close_proposal_ns"] for r in followups]
        close = failure = None
        for transition in rows["transition"]:
            state, origin, stamp = transition["state"], transition["from"], transition["obs_ns"]
            if state == "CLOSE":
                counts["close"] += 1
                close, failure = stamp, None
            elif state == "OPEN" and close is not None and failure is None:
                failure = transition
            elif state == "STOP":
                counts["stop"] += 1
                counts["stop_after_open"] += failure is not None
                close = failure = None
            elif state == "RUN" and origin == "REGRASP_OPEN":
                counts["drag_regrasp_excluded"] += 1
                close = failure = None
            elif state == "RUN" and origin in ("BACK", "OPEN", "PLAN") and failure is not None:
                start = failure["obs_ns"]
                key = "grasp_guard_reentry" if mode == "graph" else "grasp_guard_back"
                option = bisect_right(times[key], stamp) - 1
                target = rows[key][option] if option >= 0 and times[key][option] >= start else None
                if mode == "history" and target is not None:
                    method = "history_none" if target.get("back") == "none" else "history_back"
                elif mode == "graph" and target is not None:
                    method = ("graph_fallback" if target["reason"] != "graph_target" else
                              "graph_inplace" if target["row_j"] == target["row_target"] else "graph_moved")
                else:
                    method = "unlogged"
                    counts["missing_reentry_event"] += 1

                pre_index = bisect_left(times["open_decision"], close) - 1
                pre = rows["open_decision"][pre_index] if pre_index >= 0 else None
                guard_index = bisect_left(times["guard"], close)
                close_guard = rows["guard"][guard_index] if guard_index < len(rows["guard"]) else None
                resume_index = bisect_left(times["decision"], stamp)
                resume = next((r for r in rows["decision"][resume_index:] if r["vision_ns"] > stamp), None)
                plan_stamp = target["obs_ns"] if target is not None else stamp
                guard_index = bisect_left(times["guard"], plan_stamp)
                guard_before = rows["guard"][guard_index - 1] if guard_index else None
                guard_at = (rows["guard"][guard_index] if guard_index < len(rows["guard"])
                            and times["guard"][guard_index] == plan_stamp else None)
                next_index = bisect_right(followup_times, stamp)
                after = followups[next_index:]
                first = after[0] if after else None
                if first is None:
                    outcome = "none"
                elif first["held_lift_policy_open_proxy"]:
                    outcome = "success"
                else:
                    outcome = "held_other" if first["guard_held"] else "not_held"
                until_success = next((i for i, r in enumerate(after, 1) if r["held_lift_policy_open_proxy"]), None)
                events.append({
                    "session": session, "mode": mode, "method": method, "close_ns": close,
                    "open_ns": start, "resume_ns": stamp, "failure": failure["reason"], "outcome": outcome,
                    "later_success": until_success is not None, "closes_to_success": until_success,
                    "next_close_ns": first["close_proposal_ns"] if first else None, "pre": pre, "resume": resume,
                    "close_guard": close_guard, "target": target, "guard_before": guard_before, "guard_at": guard_at,
                })
                close = failure = None
        counts["open_without_resume"] += failure is not None
    return events, dict(counts)


def finite_or_none(value):
    return float(value) if value is not None and np.isfinite(value) else None


def event_metrics(event, planner):
    graph = planner.graph
    pre, resume, target, close_guard = (event[k] for k in ("pre", "resume", "target", "close_guard"))

    def instability(row):
        if row is None or row["a"] is None or not row["grip_q_dq"]:
            return None
        return finite_or_none(graph.instability_at(row["a"], row["grip_q_dq"][0]))

    u_pre, u_res = instability(pre), instability(resume)
    q_close = close_guard["g1_q"] if close_guard is not None else pre["g1_q"] if pre else None
    mm = dz = deg = None
    if q_close is not None and resume is not None and resume["g1_q"] is not None:
        start, end = planner.kin.forward(q_close), planner.kin.forward(resume["g1_q"])
        displacement = ((end[:3, :3] - start[:3, :3]) @ graph.offset + end[:3, 3] - start[:3, 3]) * 1000.
        mm, dz = float(np.linalg.norm(displacement)), float(displacement[2])
        deg = float(rotation_distance_deg(start[:3, :3], end[:3, :3]))
    rewind = target.get("rewind_s") if target else None
    if event["method"] == "history_back" and target.get("source_ns") is not None:
        rewind = (event["close_ns"] - target["source_ns"]) / NS
    return {
        "U_pre": u_pre, "U_res": u_res, "delta_U": u_res - u_pre if u_pre is not None and u_res is not None else None,
        "d_mm": mm, "dz_mm": dz, "rot_deg": deg, "close_q29_source": "guard" if close_guard else "pre" if pre else None,
        "pre_decision_ns": pre["obs_ns"] if pre else None, "resume_vision_ns": resume["vision_ns"] if resume else None,
        "close_to_resume_s": (event["resume_ns"] - event["close_ns"]) / NS, "rewind_s": rewind,
        "planned_move_mm": target.get("move_mm") if target else None,
        "planned_U": target.get("instability_rows") if target else None,
        "reentry_reason": target.get("reason") if target else None,
    }


def outcome_counts(rows):
    n = len(rows)
    counts = Counter(row["outcome"] for row in rows)
    later = sum(row["later_success"] for row in rows)
    return {"n": n, "counts": {name: counts[name] for name in OUTCOMES},
            "fractions": {name: counts[name] / n if n else None for name in OUTCOMES},
            "later_success": later, "later_success_fraction": later / n if n else None}


def tertile_outcomes(rows, key, cuts):
    available = [row for row in rows if finite_or_none(row.get(key)) is not None]
    bins = [[] for _ in range(3)]
    if cuts is not None:
        for row in available:
            bins[np.searchsorted(cuts, row[key], side="left")].append(row)
    return {"bins": [outcome_counts(bucket) for bucket in bins], "missing": len(rows) - len(available)}


def summarize_retries(rows):
    standard = [row for row in rows if row["standard"]]
    r1 = {}
    for label, sample in (("standard", standard), ("all", rows)):
        r1[label] = {}
        for method in METHODS:
            selected = [row for row in sample if row["method"] == method]
            r1[label][method] = {"n": len(selected), **{
                metric: percentiles([row.get(metric) for row in selected]) for metric in R1_METRICS}}
    r2 = {"by_method": {method: outcome_counts([row for row in standard if row["method"] == method])
                        for method in METHODS}, "tertiles": {}}
    for metric in R2_METRICS:
        values = [row[metric] for row in standard if finite_or_none(row.get(metric)) is not None]
        cuts = np.quantile(values, [1 / 3, 2 / 3]).tolist() if values else None
        r2["tertiles"][metric] = {"edges": cuts, **{
            mode: tertile_outcomes([r for r in standard if mode == "all" or r["mode"] == mode], metric, cuts)
            for mode in ("all", "history", "graph")}}
    return r1, r2


def consensus_curve(graph, unstable, neighbors, node_by_row):
    """Return per-rewind support and aggregate U for the same matched trials."""
    candidates, ubar, counts = [], [], []
    for steps in range(11):
        pairs = {}
        for node in neighbors:
            target = node_by_row.get((graph.trial[node], graph.row[node] - 5 * steps))
            if target is not None and not graph.closed[target, 0] and np.isfinite(unstable[target]):
                pairs[int(node)] = target
        counts.append(len(pairs))
        ubar.append(float(np.median(unstable[list(pairs.values())]))
                    if pairs and len(pairs) >= (len(neighbors) + 1) // 2 else None)
        candidates.append(pairs)
    return ubar, counts, candidates


def rank_rule(rule, planner, a, neighbors, curve=None):
    if rule == "consensus":
        ubar, _, pairs = curve
        defined = [step for step, value in enumerate(ubar) if value is not None]
        if not defined:
            return [], "no_consensus"
        best = min(defined, key=lambda step: (ubar[step], step))
        targets = pairs[best]
        ranked = [replace(c, score_rows=c.match_rows + c.move_rows)
                  for c in planner.candidates(a, neighbors) if targets.get(c.node) == c.target_node]
        return sorted(ranked, key=lambda c: (c.score_rows, c.node, c.target_node)), None
    ranked = planner.candidates(a, neighbors)
    if rule == "no_inplace":
        ranked = [c for c in ranked if c.row_target != c.row_j]
    return ranked, None


def valid_neighbors(planner, a, q):
    nearest = planner.graph.nearest(np.asarray(a)[None], [q])[0]
    return nearest[nearest >= 0]


def replay_input(event):
    target, pre, observed = (event[k] for k in ("target", "pre", "guard_before"))
    if target is None:
        return None, "no_reentry_event"
    if event["mode"] == "graph" and target.get("a") is None:
        return None, "no_post_open_feature"
    if event["mode"] == "history" and (pre is None or pre["a"] is None or not pre["grip_q_dq"]):
        return None, "no_preclose_feature"
    if observed is None or observed["q"] is None:
        return None, "no_prior_guard_pose"
    if event["mode"] == "graph":
        return (np.asarray(target["a"]), observed["q"], observed["g1_q"]), "post_open_feature_previous_guard"
    return (np.asarray(pre["a"]), pre["grip_q_dq"][0], observed["g1_q"]), "preclose_feature_previous_guard"


def reentry_key(plan):
    if plan is None:
        return None
    candidate = plan.candidate
    return candidate.trial, candidate.row_j, candidate.row_target


def audit_mismatch(event, planner, a, q, q29, neighbors, recorded):
    """Audit the nominal replay against a measured guard sample at the exact event time."""
    guard_at = event["guard_at"]
    if guard_at is None or guard_at["q"] is None:
        return {"same_timestamp_available": False}
    audit_q, audit_q29 = guard_at["q"], guard_at["g1_q"]
    exact_neighbors = valid_neighbors(planner, a, audit_q)
    plan, info = planner.solve_ranked(planner.candidates(a, exact_neighbors), audit_q29,
                                     planner.kin.forward(audit_q29), time.perf_counter(), timeout_s=None)
    at_event = reentry_key(plan)
    reproduced = at_event == recorded
    return {
        "same_timestamp_available": True, "same_timestamp_q": audit_q, "nominal_q": q,
        "q29_max_abs_delta": float(np.max(np.abs(np.asarray(audit_q29) - q29))),
        "neighbor_set_changed": set(neighbors.tolist()) != set(exact_neighbors.tolist()),
        "same_timestamp_selection": at_event, "same_timestamp_reason": info["reason"],
        "same_timestamp_explains_mismatch": reproduced,
    }


def replay_rules(events, planner):
    graph = planner.graph
    node_by_row = {(trial, row): i for i, (trial, row) in enumerate(zip(graph.trial, graph.row, strict=True))}
    outputs, curves, mismatches, excluded = [], [], [], []
    matched_count = reproduced_count = 0
    for event in events:
        if not event["standard"]:
            continue
        identifiers = {key: event[key] for key in ("run", "session", "mode", "method", "close_ns", "resume_ns")}
        data, input_source = replay_input(event)
        if data is None:
            excluded.append(identifiers | {"reason": input_source})
            continue
        a, q, q29 = data
        pose = planner.kin.forward(q29)
        started = time.perf_counter()
        neighbors = valid_neighbors(planner, a, q)
        matching_seconds = time.perf_counter() - started
        started = time.perf_counter()
        curve = consensus_curve(graph, planner.U, neighbors, node_by_row)
        consensus_seconds = time.perf_counter() - started
        ubar, counts, _ = curve
        curves.append({"mode": event["mode"], "values": ubar})
        target = event["target"]
        planned_ns = target["obs_ns"]
        inputs = {"input_source": input_source, "q_now": float(q), "pose_obs_ns": event["guard_before"]["obs_ns"],
                  "plan_event_ns": planned_ns, "guard_lag_ms": (planned_ns - event["guard_before"]["obs_ns"]) / 1e6,
                  "neighbor_count": len(neighbors)}
        for rule in RULES:
            started = time.perf_counter() - matching_seconds - (consensus_seconds if rule == "consensus" else 0.)
            ranked, reason = rank_rule(rule, planner, a, neighbors, curve)
            reason = "no_q_nodes" if not len(neighbors) else reason
            if reason is None:
                plan, info = planner.solve_ranked(ranked, q29, pose, started, timeout_s=None)
                elapsed = plan.elapsed_ms if plan else info["elapsed_ms"]
                reason = info["reason"]
            else:
                plan, elapsed = None, (time.perf_counter() - started) * 1000.
            row = identifiers | inputs | {"rule": rule, "reason": reason, "ik_success": plan is not None,
                                          "elapsed_ms": elapsed}
            if plan is not None:
                c = plan.candidate
                steps, remainder = divmod(c.row_j - c.row_target, 5)
                displacement_z = ((plan.T_target[2, :3] - pose[2, :3]) @ graph.offset
                                  + plan.T_target[2, 3] - pose[2, 3]) * 1000.
                row.update(in_place=c.row_j == c.row_target, rewind_s=c.rewind_s,
                           move_mm=c.move_mm, move_deg=c.move_deg, dz_mm=float(displacement_z),
                           target_U=c.instability_rows, Ubar_at_choice=ubar[steps] if not remainder and steps <= 10 else None,
                           trial=c.trial, row_j=c.row_j, row_target=c.row_target)
            if rule == "consensus":
                row.update(Ubar_curve=json.dumps(ubar), consensus_counts=json.dumps(counts))
            if rule == "current" and event["mode"] == "graph" and target.get("reason") == "graph_target":
                matched_count += 1
                recorded = target["trial"], target["row_j"], target["row_target"]
                replayed = reentry_key(plan)
                row["recorded_selection_matches"] = recorded == replayed
                reproduced_count += recorded == replayed
                if recorded != replayed:
                    audit = audit_mismatch(event, planner, a, q, q29, neighbors, recorded)
                    mismatches.append(identifiers | inputs | {
                        "recorded": recorded, "replayed": replayed, "replay_reason": reason, **audit,
                    })
            outputs.append(row)
    reproduction = {"matched": reproduced_count, "n": matched_count, "mismatches": mismatches}
    return outputs, curves, excluded, reproduction


def summarize_rules(rows):
    summary = {}
    for mode in ("all", "history", "graph"):
        summary[mode] = {}
        for rule in RULES:
            sample = [r for r in rows if r["rule"] == rule and (mode == "all" or r["mode"] == mode)]
            planned = [r for r in sample if r["ik_success"]]
            in_place = sum(row["in_place"] for row in planned)
            failures = len(sample) - len(planned)
            summary[mode][rule] = {
                "n": len(sample), "ik_success": len(planned), "in_place": in_place,
                "in_place_fraction": in_place / len(planned) if planned else None,
                "fallback": failures, "fallback_fraction": failures / len(sample) if sample else None,
                "fallback_reasons": dict(Counter(r["reason"] for r in sample if not r["ik_success"])),
                "planning_ms": percentiles([r["elapsed_ms"] for r in sample], (50, 95)),
                **{k: percentiles([r.get(k) for r in planned]) for k in R3_METRICS},
            }
    return summary


def draw_plots(output, r2, curves, replay):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    methods = [name for name in METHODS if r2["by_method"][name]["n"]]
    colors = ["#247a6b", "#92b9a9", "#c35d54", "#b6b9c4"]
    labels = ["Success proxy", "Held only", "Not held", "No later close"]
    fig, ax = plt.subplots(figsize=(8, 4))
    base = np.zeros(len(methods))
    for outcome, color, label in zip(OUTCOMES, colors, labels, strict=True):
        heights = np.array([r2["by_method"][m]["fractions"][outcome] for m in methods])
        ax.bar(methods, heights, bottom=base, color=color, label=label)
        base += heights
    ax.set_xticks(range(len(methods)), [f"{m.replace('_', ' ')}\nn={r2['by_method'][m]['n']}" for m in methods])
    ax.yaxis.set_major_formatter(PercentFormatter(1.))
    ax.set(ylim=(0, 1.04), ylabel="Share of retries")
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.22))
    fig.tight_layout()
    fig.savefig(output / "retry_outcome_by_mode.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    titles = ("Resume instability U", "Change in instability ΔU", "Pad distance", "Vertical pad displacement")
    for ax, metric, title in zip(axes.flat, R2_METRICS, titles, strict=True):
        bins = r2["tertiles"][metric]["all"]["bins"]
        values = [b["fractions"]["success"] or 0 for b in bins]
        ax.bar(range(3), values, color="#247a6b", width=.55)
        for i, (val, bucket) in enumerate(zip(values, bins, strict=True)):
            ax.text(i, val + .025, f"n={bucket['n']}", ha="center")
        ax.set_xticks(range(3), ["Low", "Middle", "High"])
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.set(title=title, ylim=(0, 1.13), ylabel="Success proxy")
    fig.tight_layout()
    fig.savefig(output / "retry_outcome_vs_state.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    times = .2 * np.arange(11)
    values = np.array([r["values"] for r in curves], dtype=float).reshape(-1, 11)
    for curve in values:
        ax.plot(times, curve, color="#8abac3", alpha=.28, linewidth=.8)
    median = [percentiles(col, (50,))["p50"] for col in values.T]
    ax.plot(times, np.asarray(median, dtype=float), color="#17566d", linewidth=2.2, label="Median")
    ax.set(xlabel="Rewind (s)", ylabel="Neighborhood median instability (rows)", xticks=times[::2])
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "ubar_curves.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    for ax, key, label in zip(axes, ("move_mm", "dz_mm", "Ubar_at_choice"),
                             ("Pad distance (mm)", "Vertical displacement (mm)", "Neighborhood median U (rows)"),
                             strict=True):
        groups = [[r[key] for r in replay if r["rule"] == rule and finite_or_none(r.get(key)) is not None]
                  for rule in RULES]
        labels = [f"{name}\nn={len(group)}" for name, group in zip(("Current", "No in-place", "Consensus"),
                                                                   groups, strict=True)]
        ax.boxplot(groups, tick_labels=labels)
        ax.set_ylabel(label)
    fig.tight_layout()
    fig.savefig(output / "rule_compare.png", dpi=160)
    plt.close(fig)


def totals_by_mode(run_rows):
    totals = {}
    for kind in ("standard", "all"):
        totals[kind] = {}
        for mode in ("history", "graph"):
            selected = [row for row in run_rows if row["mode"] == mode and (kind == "all" or row["standard"])]
            totals[kind][mode] = {key: sum(r[key] for r in selected)
                                  for key in ("metrics_close", "success", "retries", "metrics_stop")}
            group = totals[kind][mode]
            group["runs"] = len(selected)
            group["closes_per_success"] = group["metrics_close"] / group["success"] if group["success"] else None
    return totals


def retry_csv_row(event):
    return {k: v for k, v in event.items() if k not in {"pre", "resume", "target", "guard_before", "guard_at", "close_guard"}}


def run_diagnostics(pack_dir):
    started = time.perf_counter()
    data = Path(os.environ.get("BOOST_EVAL_DATA", "/home/url/data/boost"))
    bundle = Path(os.environ.get("BOOST_EVAL_INPUT", data / "boost_eval_in_gray_combined_v3"))
    runs = data / "gc_v2_real"
    graph_dir = Path(pack_dir).resolve()
    readout_dir = graph_dir.parent / "readout"
    output = data / "boost_gray_analysis/prep_gray_combined_v1/graph_reentry_diag"

    kin = G1Dex1Model()
    lo, hi = right_limits()
    margin = load_config(CONFIG, "raw")["joint_margin_rad"]
    with np.load(readout_dir / "common.npz", allow_pickle=False) as saved:
        offset = saved["o_f_tip"]
    planner = GraphReentry(graph_dir, default_stability(graph_dir), kin, offset, lo + margin, hi - margin)
    planner.graph.verify_readout(readout_dir)
    checkpoint_sha = sha256_file(bundle / "policy_v3/gc/ema_100000.pt")
    readout_sha = sha256_file(readout_dir / "common.npz")
    selected = [(path, q, run_settings(json.loads((path / "run.json").read_text(encoding="utf-8"))))
                for path, q in matching_runs(runs, checkpoint_sha, readout_sha)]
    if not any(settings["mode"] == "graph" for _, _, settings in selected):
        raise ValueError("No matching run with recovery_reentry.mode == 'graph'")

    def pad_z(row):
        pose = kin.forward(row["g1_q"])
        return float(pose[2, 3] + pose[2, :3] @ offset)

    output.mkdir(parents=True, exist_ok=True)
    events, run_rows = [], []
    for path, q_open_ok, settings in selected:
        metrics, attempts = measured_run_metrics(path, pad_z)
        retries, excluded = extract_retries(path / "decisions.jsonl", settings["mode"], q_open_ok, attempts)
        total = metrics["total"]
        summary = settings | excluded | {
            "run": path.name, "retries": len(retries), "metrics_close": total["close_proposals"],
            "metrics_stop": total["guard_stop_events"], "success": sum(a["held_lift_policy_open_proxy"] for a in attempts),
            "sessions_not_in_metrics": metrics["excluded_no_healthy_path_status"],
        }
        run_rows.append(summary)
        for event in retries:
            events.append(event | event_metrics(event, planner) | {"run": path.name, "standard": settings["standard"]})
        print(f"{path.name}: {settings['mode']}, standard={settings['standard']}, retries={len(retries)}", flush=True)

    r1, r2 = summarize_retries(events)
    replay, curves, excluded_replay, reproduction = replay_rules(events, planner)
    write_csv(output / "retry_events.csv", [retry_csv_row(event) for event in events])
    write_csv(output / "rule_replay.csv", replay)
    write_csv(output / "replay_excluded.csv", excluded_replay)
    write_csv(output / "reproduction_mismatches.csv", reproduction["mismatches"])
    draw_plots(output, r2, curves, replay)
    summary = {
        "pack_manifest_sha256": planner.graph.manifest_sha256, "stability_sha256": planner.stability_sha256,
        "runs": run_rows, "run_totals": totals_by_mode(run_rows), "R1": r1, "R2": r2, "R3": summarize_rules(replay),
        "R3_reproduction": reproduction,
        "R3_excluded": dict(Counter(item["reason"] for item in excluded_replay)),
        "elapsed_s": time.perf_counter() - started, "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"R3 current reproduction: {reproduction['matched']}/{reproduction['n']}")
    print(f"Wrote diagnostic artifacts to {output}")
