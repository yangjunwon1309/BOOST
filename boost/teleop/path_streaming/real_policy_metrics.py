"""Summarize gray real-policy telemetry and externally verified task trials."""

import argparse
from bisect import bisect_left
from collections import Counter
import csv
from itertools import groupby
import json
from math import isfinite, sqrt
from pathlib import Path

import numpy as np


NS = 1_000_000_000
MAX_SAMPLE_GAP_NS = 300_000_000
PLAN_TYPES = ("decision", "executor_tick")
RECORDED_TYPES = (*PLAN_TYPES, "executor_hold", "grasp_guard", "grasp_guard_classify",
                  "grasp_guard_drag", "grasp_guard_transition", "path_status", "reject", "track_rate")
ATTEMPT_FIELDS = (
    "run", "session", "close_proposal_ns", "classified_ns", "classification", "guard_held",
    "settle_timeout", "retries_used", "q_settled_rad", "close_to_classify_s", "dds_close_ns",
    "dds_open_ns", "pad_lift_mm", "policy_open", "held_lift_policy_open_proxy", "close_to_open_s",
)
REVIEW_FIELDS = (
    "run", "session", "episode_id", "start_ns", "end_ns", "outcome", "end_key", "end_reason",
    "elapsed_s", "start_head", "start_wrist", "end_head", "end_wrist",
)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc


def timestamp(row):
    return row.get("obs_ns", row.get("time_ns", 0))


def distribution(values):
    values = [x for x in values if isinstance(x, (int, float)) and isfinite(x)]
    if not values:
        return {"n": 0, "p50": None, "p95": None}
    p50, p95 = np.percentile(values, [50, 95])
    return {"n": len(values), "p50": float(p50), "p95": float(p95)}


def policy_windows(rows):
    """Use only sessions with a healthy PATH status in this log."""
    statuses = [r for r in rows if r["type"] == "path_status"]
    for session, sequence in groupby(
        statuses, key=lambda r: r.get("session") if r["mode"] == "policy" else None
    ):
        block = list(sequence)
        if not session:
            continue
        start = next((timestamp(r) for r in block if not r.get("fault")), None)
        if start is None:
            continue
        next_status = next((r for r in statuses if timestamp(r) > timestamp(block[-1])), None)
        end = timestamp(next_status) if next_status else timestamp(rows[-1]) + 1
        yield session, start, end, next_status is None


def closed_intervals(samples):
    """Yield complete open-to-close-to-open command intervals.

    Samples are ordered pairs (monotonic ns, commanded closed). Missing samples
    break the interval so an unobserved transition cannot complete a cycle.
    """
    previous = started = None
    for ns, closed in samples:
        if previous is None or ns - previous[0] > MAX_SAMPLE_GAP_NS:
            started = None
        elif closed and not previous[1]:
            started = ns
        elif not closed and previous[1] and started is not None:
            yield started, ns
            started = None
        previous = ns, closed


def demo_reference(root, threshold):
    durations = []
    for path in sorted(root.glob("path_wrist_experiment_*/data.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            samples = [(int(r["recorded_monotonic_ns"]), float(r["dex1_right_cmd_q"]) < threshold)
                       for r in csv.DictReader(stream)
                       if r["dex1_right_cmd_valid"] == "1" and isfinite(float(r["dex1_right_cmd_q"]))]
        if not samples or samples[0][1] or samples[-1][1]:
            continue
        rises = sum(not a[1] and b[1] for a, b in zip(samples, samples[1:]))
        cycles = list(closed_intervals(samples))
        if rises == len(cycles) == 1:
            durations.append((cycles[0][1] - cycles[0][0]) / NS)
    if not durations:
        raise ValueError(f"No complete single-grasp command traces under {root}")
    return {"root": str(root), "close_threshold_rad": threshold,
            "single_close_command_to_open_s": distribution(durations)}


def lift_mm(samples, times, cycle, settle_ns, pad_z):
    if not cycle or pad_z is None:
        return None
    start, end = (bisect_left(times, t) for t in cycle)
    segment = samples[start:end + 1]
    if not segment or any(b[0] - a[0] > MAX_SAMPLE_GAP_NS for a, b in zip(segment, segment[1:])):
        return None
    baseline = pad_z(segment[0][2])
    heights = [pad_z(row) for t, _, row in segment if settle_ns <= t < cycle[1]]
    return 1000 * (max(heights) - baseline) if heights else None


def is_plan(row):
    if row.get("type") not in PLAN_TYPES:
        return False
    # Older BC logs omit the publisher bit on successful plan records.
    return row.get("published", row.get("eligible") is True)


def session_metrics(rows, threshold, lift_threshold, pad_z, recovery_enabled):
    plans = [r for r in rows if is_plan(r)]
    decisions = [r for r in plans if r["type"] == "decision"]
    outcomes = [r for r in rows if r["type"] == "grasp_guard_classify"]
    transitions = [r for r in rows if r["type"] == "grasp_guard_transition"]
    drag_results = [r for r in rows if r["type"] == "grasp_guard_drag"]
    commands = {}
    for row in rows:
        q = row.get("applied_grip_rad")
        if row["type"] in (*PLAN_TYPES, "grasp_guard") and isinstance(q, (float, int)) and isfinite(q):
            commands[timestamp(row)] = (q < threshold, row)
    samples = [(ns, closed, row) for ns, (closed, row) in sorted(commands.items())]
    times = [t for t, _, _ in samples]
    cycles = list(closed_intervals((t, closed) for t, closed, _ in samples))
    cycle_starts = [cycle[0] for cycle in cycles]
    open_plans = [timestamp(r) for r in plans if r.get("right_grip") is False]
    failed_after_hold = sorted(timestamp(r) for r in transitions if r.get("state") in ("OPEN", "STOP"))

    attempts = []
    for outcome in outcomes:
        closed_at, settled_at = outcome["t_close"], timestamp(outcome)
        index = bisect_left(cycle_starts, closed_at - 40_000_000)
        cycle = cycles[index] if index < len(cycles) else None
        if cycle and not (cycle[0] <= closed_at + MAX_SAMPLE_GAP_NS and settled_at < cycle[1]):
            cycle = None
        held = outcome.get("held") is True
        lifted = lift_mm(samples, times, cycle, settled_at, pad_z) if held else None
        release = cycle[1] if cycle else None
        policy_open = False
        if cycle:
            open_index = bisect_left(open_plans, max(settled_at + 1, release - MAX_SAMPLE_GAP_NS))
            policy_open = open_index < len(open_plans) and open_plans[open_index] <= release
        failure_index = bisect_left(failed_after_hold, settled_at)
        interrupted = (cycle is not None and failure_index < len(failed_after_hold)
                       and failed_after_hold[failure_index] <= release)
        proxy = (held and cycle is not None and policy_open and not interrupted
                 and lifted is not None and lifted >= lift_threshold)
        attempts.append({
            "close_proposal_ns": closed_at, "classified_ns": settled_at,
            "classification": outcome.get("classification"), "guard_held": held,
            "settle_timeout": outcome.get("settle_timeout"),
            "retries_used": outcome.get("retries_used"), "q_settled_rad": outcome.get("q_s"),
            "close_to_classify_s": (settled_at - closed_at) / NS,
            "dds_close_ns": cycle[0] if cycle else None, "dds_open_ns": release,
            "pad_lift_mm": lifted, "policy_open": policy_open,
            "held_lift_policy_open_proxy": bool(proxy),
            "close_to_open_s": (release - cycle[0]) / NS if proxy else None,
        })

    sources = [r.get("vision_obs_ns", timestamp(r)) for r in decisions]
    metrics = {
        "guard_enabled": recovery_enabled, "classifications": len(outcomes),
        "classification_counts": dict(Counter(r["classification"] for r in attempts)),
        "close_proposals": sum(r.get("state") == "CLOSE" for r in transitions),
        "retry_back_starts": sum(r.get("state") == "BACK" for r in transitions),
        "guard_stop_events": sum(r.get("state") == "STOP" for r in transitions),
        "guard_drop_flags": sum(r.get("reason") == "drop" for r in transitions),
        "drag_checks": len(drag_results),
        "drag_motion_confirmed": sum(r.get("accepted") is True for r in drag_results),
        "drag_regrasp_resumed": sum(r.get("from") == "REGRASP_OPEN" and r.get("state") == "RUN" for r in transitions),
        "drag_check_reasons": dict(Counter(r["reason"] for r in drag_results)),
        "dds_closed_cycles": len(cycles), "policy_decisions": len(decisions),
        "waypoint_plan_updates": len(plans) - len(decisions),
        "plan_count_inferred": sum("published" not in r for r in plans),
        "executor_holds": dict(Counter(r["reason"] for r in rows if r["type"] == "executor_hold")),
        "reject_rows": dict(Counter(r["reason"] for r in rows if r["type"] == "reject")),
    }
    series = {
        "classified_held_close_to_classify_s": [r["close_to_classify_s"] for r in attempts if r["guard_held"]],
        "held_lift_policy_open_close_to_open_s": [r["close_to_open_s"] for r in attempts],
        "dds_close_to_open_all_cycles_s": [(end - start) / NS for start, end in cycles],
        "obs_to_prepublication_ms": [r.get("elapsed_ms") for r in decisions],
        "decision_source_interval_ms": [(b - a) / 1e6 for a, b in zip(sources, sources[1:])],
        "waypoint_checks_hz": [r.get("checks_hz") for r in rows if r["type"] == "track_rate"],
    }
    return metrics, series, attempts


def summarize(sessions, attempts, reference_s, fk_enabled):
    count_keys = ("classifications", "close_proposals", "retry_back_starts", "guard_stop_events",
                  "guard_drop_flags", "dds_closed_cycles", "policy_decisions", "waypoint_plan_updates",
                  "plan_count_inferred", "drag_checks", "drag_motion_confirmed", "drag_regrasp_resumed")
    result = {key: sum(m[key] for m, _ in sessions) for key in count_keys}
    for key in ("classification_counts", "executor_holds", "reject_rows", "drag_check_reasons"):
        totals = Counter()
        for metrics, _ in sessions:
            totals.update(metrics[key])
        result[key] = dict(totals)
    held = sum(r["guard_held"] for r in attempts)
    result.update({
        "guard_held": held if any(m["guard_enabled"] for m, _ in sessions) else None,
        "guard_held_fraction": held / len(attempts) if attempts else None,
        "settle_timeouts": sum(r["settle_timeout"] is True for r in attempts),
        "held_lift_policy_open_proxy": sum(r["held_lift_policy_open_proxy"] for r in attempts)
        if result["classifications"] and fk_enabled else None,
    })
    series_by_key = {}
    for _, series in sessions:
        for key, values in series.items():
            series_by_key.setdefault(key, []).extend(values)
    result.update({key: distribution(values) for key, values in series_by_key.items()})
    time = result.get("held_lift_policy_open_close_to_open_s", {}).get("p50")
    result["normalized_phase_speed_proxy"] = reference_s / time if reference_s and time else None
    return result


def run_metrics(path, pad_z, lift_threshold, reference_s):
    config = json.loads((path / "run.json").read_text())
    rows = sorted((r for r in read_rows(path / "decisions.jsonl") if r["type"] in RECORDED_TYPES),
                  key=timestamp)
    threshold = float(config["grip_close_threshold_rad"])
    sessions, all_attempts, session_summaries = [], [], []
    recorded_sessions = {r.get("session") for r in rows} - {None}
    for session, start, end, censored in policy_windows(rows):
        active = [r for r in rows if start <= timestamp(r) < end and r.get("session") == session]
        metrics, series, attempts = session_metrics(
            active, threshold, lift_threshold, pad_z, bool(config.get("empty_grasp_recovery"))
        )
        all_attempts.extend({"run": path.name, "session": session, **r} for r in attempts)
        session_summaries.append({
            "session": session, "start_ns": start, "end_ns": end, "end_censored": censored,
            "policy_window_s": (end - start) / NS,
            **summarize([(metrics, series)], attempts, reference_s, pad_z is not None),
        })
        recorded_sessions.discard(session)
        sessions.append((metrics, series))
    return {
        "run": path.name, "policy": config.get("policy"), "checkpoint": config.get("checkpoint"),
        "flow_hz": config.get("flow_hz"), "waypoint_poll_hz": config.get("waypoint_poll_hz"),
        "grip_close_threshold_rad": threshold,
        "excluded_no_healthy_path_status": sorted(recorded_sessions), "sessions": session_summaries,
        "total": summarize(sessions, all_attempts, reference_s, pad_z is not None),
    }, all_attempts


def evaluate_trials(trials, reference):
    successes = [(int(r["end_ns"]) - int(r["start_ns"])) / NS for r in trials if r["outcome"] == "success"]
    failures = sum(r["outcome"] == "failure" for r in trials)
    known = len(successes) + failures
    mean_tts = sum(successes) / len(successes) if successes else None
    interval = None
    if known:
        rate = len(successes) / known
        z2 = 1.95996398454 ** 2
        center = (rate + z2 / (2 * known)) / (1 + z2 / known)
        radius = sqrt(rate * (1 - rate) / known + z2 / (4 * known * known)) * sqrt(z2) / (1 + z2 / known)
        interval = [max(0., center - radius), min(1., center + radius)]
    return {
        "trials": len(trials), "labeled": len(trials), "adjudicated": known,
        "success": len(successes), "failure": failures,
        "unknown": len(trials) - known,
        "success_rate": len(successes) / known if known == len(trials) and known else None,
        "success_rate_wilson95": interval if known == len(trials) else None,
        "success_rate_bounds": [len(successes) / len(trials), (len(trials) - failures) / len(trials)]
        if trials else None,
        "success_time_s": distribution(successes), "success_time_mean_s": mean_tts,
        "normalized_efficiency_gsr": (reference[1] - mean_tts) / (reference[1] - reference[0])
        if mean_tts is not None and reference is not None and known == len(trials) else None,
    }


def recorded_trials(path):
    events = path / "episodes.jsonl"
    if not events.is_file():
        return []
    starts, ends = {}, {}
    for row in read_rows(events):
        if row["type"] == "episode_start":
            starts[row["session"]] = row
        elif row["type"] == "episode_end":
            ends[row["session"]] = row

    def images(event, phase):
        values = {}
        for camera, suffix in (("head_camera", "head"), ("right_wrist_camera", "wrist")):
            image = event.get("images", {}).get(camera, {}).get("path")
            values[f"{phase}_{suffix}"] = str((path / image).resolve()) if image else ""
        return values

    trials = []
    for session, start in sorted(starts.items(), key=lambda pair: pair[1]["start_ns"]):
        end = ends.get(session, {})
        end_ns = end.get("end_ns")
        trials.append({
            "run": path.name, "session": session, "episode_id": session,
            "start_ns": start["start_ns"], "end_ns": end_ns, "outcome": "unknown",
            "end_key": end.get("end_key"), "end_reason": end.get("end_reason"),
            "elapsed_s": (end_ns - start["start_ns"]) / NS if end_ns is not None else None,
            **images(start, "start"), **images(end, "end"),
        })
    return trials


def read_trials(path, runs, recorded=()):
    windows = {}
    for run in runs:
        for row in run["sessions"]:
            windows.setdefault((run["run"], row["session"]), []).append((row["start_ns"], row["end_ns"]))
    by_run, seen, last_end = {}, set(), {}
    logged = {(r["run"], r["episode_id"]): r for r in recorded}
    modern_runs = {r["run"] for r in recorded}
    with path.open(newline="", encoding="utf-8") as stream:
        trials = sorted(csv.DictReader(stream), key=lambda r: int(r["start_ns"]))
    for row in trials:
        run, session, episode, outcome = (row[k] for k in ("run", "session", "episode_id", "outcome"))
        start = int(row["start_ns"])
        end = int(row["end_ns"]) if row["end_ns"] else None
        episode_key = run, episode
        if not episode or episode_key in seen or outcome not in ("success", "failure", "unknown"):
            raise ValueError(f"Invalid or duplicate trial annotation: {row}")
        seen.add(episode_key)
        if run in modern_runs:
            original = logged.get(episode_key)
            if (not original or (session, start) != (original["session"], original["start_ns"])
                    or (end != original["end_ns"] and (outcome != "unknown" or end is not None))
                    or (outcome != "unknown" and (end is None or start >= end))
                    or (outcome == "success" and original["end_key"] not in ("z", "x"))):
                raise ValueError(f"Annotation does not match the recorded trial boundary: {row}")
            original["outcome"] = outcome
            continue
        key = run, session
        if (end is None or not any(a <= start < end <= b for a, b in windows.get(key, ()))
                or last_end.get(key, 0) > start):
            raise ValueError(f"Invalid or overlapping trial annotation: {row}")
        last_end[key] = end
        by_run.setdefault(run, []).append(row)
    for row in recorded:
        by_run.setdefault(row["run"], []).append(row)
    return by_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--readout-dir", type=Path, help="Use common.npz pad offset and Pinocchio for lift")
    parser.add_argument("--lift-mm", type=float, default=50.)
    parser.add_argument("--demo-root", type=Path, help="Human teleop logs for the DDS command-phase proxy")
    parser.add_argument("--episodes", type=Path,
                        help="Adjudicated CSV columns: run,session,episode_id,start_ns,end_ns,outcome")
    parser.add_argument("--human-tts-sec", nargs=2, type=float, metavar=("BEST_MEAN", "WORST_MEAN"),
                        help="Matched full-task reference for GSR normalization")
    args = parser.parse_args()
    if not isfinite(args.lift_mm) or args.lift_mm <= 0:
        parser.error("--lift-mm must be positive and finite")
    if args.human_tts_sec and not (0 < args.human_tts_sec[0] < args.human_tts_sec[1]
                                  and isfinite(args.human_tts_sec[1])):
        parser.error("--human-tts-sec requires finite, ascending positive means")

    pad_z = None
    if args.readout_dir:
        from boost.perception.policy_learning.ik import G1Dex1Model

        kin = G1Dex1Model()
        with np.load(args.readout_dir / "common.npz", allow_pickle=False) as source:
            offset = np.asarray(source["o_f_tip"], dtype=float).reshape(3)

        def pad_z(row):
            pose = kin.forward(row["g1_q"])
            return float(pose[2, 3] + pose[2, :3] @ offset)

    reference = None
    if args.demo_root:
        thresholds = [json.loads((p / "run.json").read_text())["grip_close_threshold_rad"] for p in args.runs]
        if max(thresholds) - min(thresholds) > 1e-5:
            parser.error("Run close thresholds differ, so they need separate phase reference calculations")
        reference = demo_reference(args.demo_root, thresholds[0])
    ref_s = reference["single_close_command_to_open_s"]["p50"] if reference else None
    runs, attempts, recorded = [], [], []
    for path in args.runs:
        summary, events = run_metrics(path, pad_z, args.lift_mm, ref_s)
        runs.append(summary)
        attempts.extend(events)
        recorded.extend(recorded_trials(path))
    review = args.out / "episode_review.csv"
    labels_path = args.episodes or (review if recorded and review.is_file() else None)
    if labels_path:
        labeled = read_trials(labels_path, runs, recorded)
    else:
        labeled = {}
        for row in recorded:
            labeled.setdefault(row["run"], []).append(row)
    for run in runs:
        run["task_metrics"] = evaluate_trials(labeled.get(run["run"], []), args.human_tts_sec)
    output = {"pad_lift_threshold_mm": args.lift_mm if pad_z else None, "demo_phase_reference": reference,
              "human_task_tts_sec": args.human_tts_sec, "runs": runs}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.out / "grasp_attempts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=ATTEMPT_FIELDS)
        writer.writeheader()
        writer.writerows(attempts)
    if recorded:
        with review.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            writer.writerows(recorded)
    print(f"{len(runs)} runs, {len(attempts)} guard classifications. {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
