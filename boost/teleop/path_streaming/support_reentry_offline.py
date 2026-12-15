"""Replay the previous 78 standard retries using graph support."""

from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from boost.perception.policy_learning.decision_readout import sha256_file
from boost.perception.policy_learning.ik import G1Dex1Model
from .gc_v2_control import CONFIG, load_config, right_limits
from .graph_reentry_diag import extract_retries, measured_run_metrics, replay_input, tertile_outcomes
from .graph_reentry_offline import matching_runs, percentiles, write_csv
from .support_reentry import SupportReentry, default_support


def support_by_close(planner):
    graph, support = planner.graph, planner.support
    offsets = np.full(len(graph.row), np.nan)
    for nodes in graph.by_trial.values():
        closed = nodes[graph.closed[nodes, 0]]
        if len(closed):
            offsets[nodes] = graph.row[nodes] - graph.row[closed[0]]
    edges = np.rint(np.arange(-3., 1.01, .2) / graph.row_dt_s).astype(int)
    result = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        inside = (offsets >= lo) & ((offsets <= hi) if i == len(edges) - 2 else (offsets < hi))
        values = support[inside]
        result.append({"start_s": lo * graph.row_dt_s, "end_s": hi * graph.row_dt_s,
                       "zero_fraction": float(np.mean(values == 0)) if len(values) else None,
                       **percentiles(values)})
    return result


def event_key(row):
    return row["run"], row["session"], int(row["close_ns"]), int(row["resume_ns"])


def previous_events(folder):
    with (folder / "retry_events.csv").open(encoding="utf-8") as f:
        ids = {event_key(row) for row in csv.DictReader(f) if row["standard"] == "True"}
    with (folder / "rule_replay.csv").open(encoding="utf-8") as f:
        baseline = {event_key(row): row for row in csv.DictReader(f) if row["rule"] == "current"}
    if not ids or set(baseline) != ids:
        raise ValueError("Previous standard events and current-rule replay do not match")
    return ids, baseline


def replay_support_event(planner, event, baseline):
    data, source = replay_input(event)
    row = {key: event[key] for key in ("run", "session", "mode", "method", "close_ns", "resume_ns", "outcome", "later_success")}
    row["input_source"] = source
    resume = event["resume"]
    if resume and resume["a"] is not None and resume["grip_q_dq"]:
        nearest = planner.graph.nearest(np.asarray(resume["a"])[None], [resume["grip_q_dq"][0]])[0, 0]
        row["resume_support"] = int(planner.support[nearest]) if nearest >= 0 else None
    else:
        row["resume_support"] = None
    for key in ("rewind_s", "move_mm", "move_deg", "dz_mm", "elapsed_ms"):
        row[f"baseline_{key}"] = float(baseline[key]) if baseline.get(key) else None
    row["baseline_in_place"] = baseline["in_place"] == "True"
    row["baseline_ik"] = baseline["ik_success"] == "True"
    row["live"] = None
    if data is None:
        return row | {"reason": source, "ik_success": None, "in_place": None}
    a, q, joints = data
    plan, info = planner.plan({"a": a, "q": q, "p": None}, joints, planner.kin.forward(joints), timeout_s=None)
    row["reason"] = info["reason"]
    row["ik_success"] = plan is not None
    row["in_place"] = plan is None
    if plan is None:
        return row | {"rewind_s": 0., "move_mm": 0., "move_deg": 0., "dz_mm": 0.,
                      "elapsed_ms": info["elapsed_ms"], "matches": json.dumps(info.get("matches", []))}
    choice = plan.candidate
    return row | {"trial": choice.trial, "row_j": choice.row_j, "row_target": choice.row_target,
                  "rewind_s": choice.rewind_s, "move_mm": choice.move_mm, "move_deg": choice.move_deg, "dz_mm": plan.dz_mm,
                  "support_j": choice.support_j, "support_target": choice.support_target,
                  "support_gain": choice.support_target - choice.support_j, "elapsed_ms": plan.elapsed_ms}


def draw(output, by_close, events):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    time_axis = [(r["start_s"] + r["end_s"]) / 2 for r in by_close]
    lower, center, upper = [np.asarray([r[k] for r in by_close], dtype=float) for k in ("p25", "p50", "p75")]
    fig, (ax, zero) = plt.subplots(2, 1, figsize=(7.8, 5.8), sharex=True)
    ax.fill_between(time_axis, lower, upper, color="#cadee9", label="25th–75th percentile")
    ax.plot(time_axis, center, color="#115876", label="Median")
    ax.set(ylabel="Support (other trials)")
    ax.legend(frameon=False)
    zero.plot(time_axis, [r["zero_fraction"] for r in by_close], color="#954e3b")
    zero.yaxis.set_major_formatter(PercentFormatter(1))
    zero.set(xlabel="Time from first close (s)", ylabel="Zero support")
    for panel in (ax, zero):
        panel.axvline(0, linestyle="--", linewidth=1, color="#757575")
    fig.tight_layout()
    fig.savefig(output / "support_vs_close.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, key, label in zip(axes[:2], ("move_mm", "dz_mm"),
                              ("Pad displacement (mm)", "Vertical displacement (mm)"), strict=True):
        pairs = [(r[f"baseline_{key}"], r[key]) for r in events
                 if r.get(key) is not None and r.get(f"baseline_{key}") is not None]
        ax.boxplot(np.asarray(pairs).reshape(-1, 2), tick_labels=["Prior rule", "Support"])
        ax.set(ylabel=label, title=f"{len(pairs)} paired retries")
    gains = [r["support_gain"] for r in events if "support_gain" in r]
    axes[2].boxplot(gains, tick_labels=["Support"])
    axes[2].set(ylabel="Support gain (other trials)", title=f"{len(gains)} planned moves")
    fig.tight_layout()
    fig.savefig(output / "support_replay.png", dpi=160)
    plt.close(fig)


def support_check(pack_dir):
    started = time.perf_counter()
    root = Path(os.environ.get("BOOST_EVAL_DATA", "/home/url/data/boost"))
    bundle = Path(os.environ.get("BOOST_EVAL_INPUT", root / "boost_eval_in_gray_combined_v3"))
    analysis = root / "boost_gray_analysis/prep_gray_combined_v1"
    output = analysis / "support_reentry"
    output.mkdir(parents=True, exist_ok=True)
    ids, baseline = previous_events(analysis / "graph_reentry_diag")
    by_run = defaultdict(set)
    for key in ids:
        by_run[key[0]].add(key)
    readout = Path(pack_dir).resolve().parent / "readout"
    kin = G1Dex1Model()
    low, high = right_limits()
    margin = load_config(CONFIG, "raw")["joint_margin_rad"]
    with np.load(readout / "common.npz", allow_pickle=False) as saved:
        offset = saved["o_f_tip"]
    planner = SupportReentry(pack_dir, default_support(pack_dir), kin, offset, low + margin, high - margin)
    planner.graph.verify_readout(readout)

    def pad_z(row):
        pose = kin.forward(row["g1_q"])
        return float(pose[2, 3] + pose[2, :3] @ offset)

    runs = matching_runs(root / "gc_v2_real", sha256_file(bundle / "policy_v3/gc/ema_100000.pt"),
                         sha256_file(readout / "common.npz"))
    rows = []
    wanted = ids.copy()
    for path, q_open_ok in runs:
        if path.name not in by_run:
            continue
        cfg = json.loads((path / "run.json").read_text(encoding="utf-8"))
        mode = (cfg.get("recovery_reentry") or {}).get("mode", "history")
        _, attempts = measured_run_metrics(path, pad_z)
        events, _ = extract_retries(path / "decisions.jsonl", mode, q_open_ok, attempts)
        for event in events:
            event["run"] = path.name
            key = event_key(event)
            if key in wanted:
                rows.append(replay_support_event(planner, event, baseline[key]))
                wanted.remove(key)
    if wanted:
        raise ValueError(f"Could not reproduce {len(wanted)} prior standard retry events")

    by_close = support_by_close(planner)
    write_csv(output / "support_vs_close.csv", by_close)
    write_csv(output / "support_replay.csv", rows)
    draw(output, by_close, rows)
    resumed = [r["resume_support"] for r in rows if r["resume_support"] is not None]
    cuts = np.quantile(resumed, [1 / 3, 2 / 3]).tolist() if resumed else None
    fields = ("rewind_s", "move_mm", "move_deg", "dz_mm")
    summary = {
        "S0": {"max_abs_tolerances": planner.saved["s0_max_abs"].tolist(),
               "max_bridge_ratios": planner.saved["s0_max_ratio"].tolist(),
               "bridge_count": int(planner.saved["bridge_count"]), "build_s": float(planner.saved["elapsed_s"]),
               "manifest_sha256": planner.graph.manifest_sha256, "support_sha256": planner.support_sha256},
        "S1": {"bins": by_close, "distribution": {int(v): n for v, n in sorted(Counter(planner.support).items())},
               **percentiles(planner.support), "zero_fraction": float(np.mean(planner.support == 0))},
        "S2": {"events": len(rows), "in_place": sum(r["in_place"] is True for r in rows),
               "reason": dict(Counter(r["reason"] for r in rows)), "ik_ok": sum(r["ik_success"] is True for r in rows),
               "baseline_ik_ok": sum(r["baseline_ik"] for r in rows),
               "baseline_in_place": sum(r["baseline_in_place"] for r in rows),
               "support_gain": percentiles([r.get("support_gain") for r in rows]),
               "support_j": percentiles([r.get("support_j") for r in rows]),
               "support_target": percentiles([r.get("support_target") for r in rows]),
               "support": {k: percentiles([r.get(k) for r in rows]) for k in fields},
               "baseline": {k: percentiles([r.get(f"baseline_{k}") for r in rows]) for k in fields},
               "runtime_ms": {mode: percentiles([r.get(key) for r in rows], (50, 95))
                              for mode, key in (("baseline", "baseline_elapsed_ms"), ("support", "elapsed_ms"))},
               "resume_support_cuts": cuts, "outcomes_by_resume_support": tertile_outcomes(rows, "resume_support", cuts)},
        "elapsed_s": time.perf_counter() - started, "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"S2 {summary['S2']['reason']}; saved {output}", flush=True)
