"""Replay recorded grasp decisions using v2 without fabricating robot motion."""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from boost.perception.policy_learning.grasp_support_pack import ANALYSIS, DATA, EXTRA, write_json
from boost.perception.policy_learning.ik import G1Dex1Model
from .empty_grasp_recovery import EmptyGraspRecovery, GraspSupport, RecoveryConfig, Sample

RUNS = ("20261214_155658_824993", "20261214_160146_489549",
        "20261214_161245_118256", "20261214_162206_409934")


def _read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                continue
            yield json.loads(line)


def _pad(kin, q, offset):
    pose = kin.forward(q)
    return pose[:3, 3] + pose[:3, :3] @ offset


def _sample(record, kin, offset):
    t = record["obs_ns"]
    q = np.asarray(record["g1_q"])
    hand = record["grip_q_dq"]
    ages = record.get("input_age_ms", {})
    camera_ages = record.get("camera_age_ms")
    camera_ns = t - int(max(camera_ages) * 1e6) if camera_ages else None
    return Sample(t, hand[0], hand[1], ages.get("right Dex1", 0.) + ages.get("collector", 0.),
                  record["applied_grip_rad"], bool(record["path_grip"][1]),
                  q[22:29].copy(), _pad(kin, q, offset), camera_ns)


def _seconds(event_t, t0):
    return (event_t - t0) / 1e9 if event_t is not None else None


class ReplayV2Recovery(EmptyGraspRecovery):
    """Retain the archived v2 classification rules for the v2 replay tool."""

    def _classify_settled(self, sample):
        pass

    def classify_ready(self, sample, neighbors):
        has_view = neighbors is not None
        if has_view and sample.camera_ns < self.view_floor_ns:
            return None
        if not has_view and sample.t - self.settle_ns < 400_000_000:
            return None
        hold = self.support.evaluate(None, self.q_s, "hold", neighbors=neighbors)
        held = hold["rows"] >= 1 if has_view else hold["q_rows"] >= 1
        if not has_view:
            reason = "view_unavailable"
        elif held:
            reason = "held"
        else:
            reason = "no_grip_support" if hold["q_rows"] == 0 else "no_view_support"
        if held:
            self.holding = True
            self._transition("RUN", sample.t, reason)
        else:
            self._failure(sample.t, reason, stop_reason="grasp not supported")
        return {"obs_ns": sample.t, "classification": reason, "held": held, "hold": hold,
                "view_source": "neighbors" if has_view else None}


def replay_run(directory, support, offset, kin, output):
    rows = list(_read_jsonl(directory / "decisions.jsonl"))
    rows.sort(key=lambda r: r.get("obs_ns", r.get("time_ns", 0)))
    readouts_by_id = {r["decision_index"]: r for r in rows if r["type"] == "decision_readout"}
    all_results = []
    sessions = dict.fromkeys(r["session"] for r in rows if r.get("session"))
    for session in sessions:
        records = [r for r in rows if r.get("session") == session
                   and all(k in r for k in ("obs_ns", "grip_q_dq", "g1_q", "path_grip", "applied_grip_rad"))
                   and r["path_grip"] is not None]
        policy = [r for r in records if r["type"] in ("decision", "executor_tick") and r.get("eligible", True)
                  and r.get("published", True)]
        samples = {r["obs_ns"]: _sample(r, kin, offset) for r in records}
        sample_times = sorted(samples)
        stops = [r for r in rows if r.get("session") == session and r["type"] == "grasp_recovery_state"
                 and r["phase"] == "blocked"]
        for i, start in enumerate(policy):
            if not start["right_grip"] or (i > 0 and policy[i - 1]["right_grip"]):
                continue
            close_sample = samples[start["obs_ns"]]
            if i == 0 and close_sample.q < support.config["q_open_ok"]:
                continue
            t0 = close_sample.t
            guard = ReplayV2Recovery(RecoveryConfig(), support, hold_band=None)
            for old in policy[:i]:
                if old["type"] != "decision" or old["obs_ns"] < t0 - 4e9 or old["right_grip"]:
                    continue
                readout = readouts_by_id.get(old["decision_index"])
                old_sample = samples[old["obs_ns"]]
                neighbors = readout["readout"]["now_graph"]["neighbors"] if readout else None
                status = support.evaluate(None, old_sample.q, "approach", neighbors=neighbors)
                guard.record_decision({"t": old_sample.t, "arm_q7": old_sample.arm_q7, "q": old_sample.q,
                                       "pad": old_sample.pad, "right_grip": old["right_grip"],
                                       "decision_index": old["decision_index"],
                                       "approach_support": status["rows"] >= 1 if neighbors is not None else None})
            target = np.asarray(start["limited_q"])
            q = np.asarray(start["g1_q"]).copy()
            q[22:29] = target
            target_pad = _pad(kin, q, offset)
            close_error = float(np.linalg.norm(target_pad - close_sample.pad) * 1000)
            if i > 0:
                guard.last_grip = policy[i - 1]["right_grip"]
            guard.on_published(t0, True, target, {"q": close_sample.q, "pad_error_mm": close_error})
            end_open = next((r for r in policy[i + 1:] if not r["right_grip"]), None)
            end_ns = end_open["obs_ns"] if end_open else sample_times[-1] + 1
            diag = [readouts_by_id[r["decision_index"]] for r in policy[i:] if r["type"] == "decision"
                    and r["decision_index"] in readouts_by_id and r["obs_ns"] < end_ns]
            classified = None
            traces = [samples[t] for t in sample_times if t0 <= t < min(end_ns, t0 + 3e9)]
            for sample in traces[1:]:
                guard.step(sample, pad_error_mm=float(np.linalg.norm(target_pad - sample.pad) * 1000))
                if guard.state == "STOP":
                    break
                if guard.settle_ns is None:
                    continue
                candidates = [r for r in diag if guard.settle_ns <= r["obs_ns"] <= guard.settle_ns + 400_000_000
                              and r["obs_ns"] <= sample.t]
                view = min(candidates, key=lambda row: row["obs_ns"]) if candidates else None
                neighbors = view["readout"]["now_graph"]["neighbors"] if view else None
                # Old logs don't retain per-camera frame timestamps in the readout record.
                observed = replace(sample, camera_ns=view["obs_ns"]) if view is not None else sample
                classified = guard.classify_ready(observed, neighbors=neighbors)
                if classified is not None:
                    break
            # A v1 blocked event can be logged at the first tick with no
            # measurement-bearing plan, just beyond the final valid sample.
            block_limit = end_open["obs_ns"] if end_open else t0 + 3_000_000_000
            old_block = next((r for r in stops if t0 <= r["obs_ns"] < block_limit), None)
            chunk = next((r["chunk"] for r in reversed(policy[:i + 1])
                          if r["decision_index"] == start["decision_index"] and "chunk" in r), None)
            status = classified["hold"] if classified else (support.evaluate(None, guard.q_s, "hold")
                                                              if guard.settle_ns is not None else None)
            result = {
                "run": directory.name, "session": session, "decision": start["decision_index"],
                "executor_k": start.get("executor_k"), "chunk_grip": [r[9] for r in chunk] if chunk else None,
                "q_close": close_sample.q, "response_s": _seconds(guard.response_ns, t0),
                "settle_s": _seconds(guard.settle_ns, t0),
                "q_s": guard.q_s if guard.settle_ns is not None else None,
                "q_support_rows": status["q_rows"] if status else None,
                "q_support_trials": status["q_trials"] if status else None,
                "view": ("top20_match" if status["rows"] else "top20_no_match") if classified and
                classified["view_source"] == "neighbors" else "unavailable",
                "classification": classified["classification"] if classified else
                f"STOP: {guard.fault}" if guard.fault else f"censored:{guard.state}",
                "v2_state": guard.state, "v2_held": classified["held"] if classified else None,
                "classify_s": _seconds(classified["obs_ns"], t0) if classified else None,
                "v1_block_s": _seconds(old_block["obs_ns"], t0) if old_block else None,
                "close_pad_error_mm": close_error,
                "settle_pad_error_mm": guard.settle_pad_error_mm if guard.settle_ns is not None else None,
                "lift_gt_50mm_observed": any(s.path_close and (s.pad[2] - close_sample.pad[2]) > .05 for s in traces),
                "trace_s": _seconds(traces[-1].t, t0),
                "first_open_s": _seconds(end_open["obs_ns"], t0) if end_open else None,
                "first_open_pad": samples[end_open["obs_ns"]].pad.tolist() if end_open else None,
            }
            figure = output / f"{directory.name}_{session[:7]}_{result['decision']}.png"
            plot(traces, result, figure, support)
            result["figure"] = str(figure)
            all_results.append(result)
    return all_results


def plot(trace, result, filename, support):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = trace[0].t
    x = [(r.t - t0) / 1e9 for r in trace]
    lower, upper = np.percentile(support.q[support.masks["hold"]], [1, 99])
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 4.7), layout="constrained")
    axes[0].axhspan(lower, upper, alpha=.15, color="tab:green", label="Demo hold q p1–p99")
    axes[0].plot(x, [r.q for r in trace], marker=".", label="Measured q")
    axes[0].plot(x, [r.applied for r in trace], label="DDS command")
    axes[0].set_ylabel("Dex1 (rad)")
    axes[1].plot(x, [abs(r.dq) for r in trace], color="tab:blue")
    axes[1].axhline(.12, linestyle=":", color="gray")
    axes[1].set(xlabel="Time since close publication (s)", ylabel="|dq| (rad/s)")
    for name, color, label in (("v1_block_s", "tab:red", "v1 blocked"), ("classify_s", "tab:green", "v2 classified")):
        if result[name] is not None:
            for i, axis in enumerate(axes):
                axis.axvline(result[name], color=color, linestyle="--", label=label if i == 0 else None)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{result['run']} · decision {result['decision']} · {result['classification']}", fontsize=10)
    fig.savefig(filename, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", default=[DATA / "gc_v2_real" / run for run in RUNS])
    parser.add_argument("--readout-dir", type=Path, default=EXTRA / "readout")
    parser.add_argument("--grasp-support-dir", type=Path, default=EXTRA / "grasp_support")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "replay")
    args = parser.parse_args()
    common_path = args.readout_dir / "common.npz"
    with np.load(common_path, allow_pickle=False) as source:
        common = {name: source[name] for name in ("trial", "row_id", "trial_names", "align", "theta", "o_f_tip")}
    support = GraspSupport(args.grasp_support_dir, common, common_path=common_path)
    kin = G1Dex1Model()
    args.out.mkdir(parents=True, exist_ok=True)
    data = [event for run in args.runs for event in replay_run(run, support, common["o_f_tip"], kin, args.out)]
    write_json(args.out / "events.json", data)
    if data:
        with (args.out / "events.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    print(f"{len(data)} close events → {args.out / 'events.csv'}")


if __name__ == "__main__":
    main()
