"""Build the gray grasp-support index without changing the training artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

GRIP_EPS = .24
DATA = Path("/home/url/data/boost")
DERIVED = DATA / "derived/prep_gray_v1"
EXTRA = DATA / "boost_gray_v3_extra"
ANALYSIS = DATA / "boost_gray_analysis/prep_gray_v1/grasp_support"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def nearest_other(align, q, names, query, reference):
    ref = align[reference].astype(np.float64)
    squared = (ref * ref).sum(axis=1)
    near = []
    for start in range(0, len(query), 256):
        index = query[start:start + 256]
        a = align[index].astype(np.float64)
        distance = (a * a).sum(axis=1)[:, None] + squared[None, :] - 2. * (a @ ref.T)
        eligible = (np.abs(q[index, None] - q[reference]) < GRIP_EPS)
        # Use integer trial IDs at the caller. Unicode broadcasts can dominate memory.
        eligible &= names[index, None] != names[reference]
        distance[~eligible] = np.inf
        near.append(np.sqrt(np.maximum(np.min(distance, axis=1), 0.)))
    return np.concatenate(near) if near else np.empty(0)


def build(common_path, rows_path, summary_path, tau_path, output, analysis):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite the existing pack: {output}")
    with np.load(common_path, allow_pickle=False) as source:
        common = {name: source[name] for name in source.files}
    with np.load(rows_path, allow_pickle=False) as source:
        train = {name: source[name] for name in
                 ("trial_names", "row_trial", "row_ids", "phase", "state_raw", "train_mask", "row_times_ns")}
    trial = common["trial"]
    row_id = common["row_id"]
    phase = common["phase"]
    names = common["trial_names"]
    if not (np.array_equal(names[trial], train["trial_names"][train["row_trial"]])
            and np.array_equal(row_id, train["row_ids"]) and np.array_equal(phase, train["phase"])):
        raise ValueError("Trial names, row IDs or phases differ in the policy and readout inputs")
    columns = json.loads(summary_path.read_text())["state_columns"]
    if columns[145:147] != ["dex1_right_q", "dex1_right_dq"]:
        raise ValueError("Unexpected Dex1 q/dq columns")
    q, dq = train["state_raw"][:, 145:147].T
    if not np.isfinite(q).all() or np.any((q < -.1) | (q > 5.6)) or not np.isfinite(dq).all():
        raise ValueError("Invalid measured right Dex1 q or dq")
    align = common["align"]
    theta = float(common["theta"])
    tau = float(json.loads(tau_path.read_text())["tau_kappa"]["tau_cross_trial_16th_neighbor_p90"])
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("Invalid fullE alignment radius")
    finite = np.isfinite(align).all(axis=1)
    hold = (phase == 1) & (np.abs(dq) <= .12) & (common["grip_cmd"][:, 0] < theta) & finite
    approach = (phase == 0) & (common["grip_cmd"][:, 0] >= theta) & finite
    h = np.flatnonzero(hold)
    a = np.flatnonzero(approach)
    if not len(h) or not len(a):
        raise ValueError("Support pack requires both hold and approach rows")
    rng = np.random.default_rng(0)

    def subsample(indices, maximum):
        return rng.choice(indices, size=min(len(indices), maximum), replace=False)

    sample = subsample(h, 20_000)
    near = nearest_other(align, q, trial, sample, h)
    valid = near[np.isfinite(near)]
    if not len(valid):
        raise ValueError("Hold radius has no finite cross-trial reference")
    tau_hold = max(tau, float(np.percentile(valid, 99)))
    trial_q = []
    approach_before = []
    first_close_error = []
    q_arrival_delay = []
    times = train["row_times_ns"]
    hold_median = float(np.median(q[h]))
    for tid in np.unique(trial):
        rows = np.flatnonzero(trial == tid)
        holding = q[rows[hold[rows]]]
        if len(holding):
            trial_q.append(float(np.median(holding)))
        close = rows[phase[rows] == 1]
        if not len(close):
            continue
        index = close[0]
        t_close = times[index]
        approach_before.extend(rows[approach[rows] & (times[rows] >= t_close - 1e9) & (times[rows] <= t_close)])
        first_close_error.append(float(np.linalg.norm(common["pad_cmd"][index, 0] - common["pad_meas"][index]) * 1000))
        threshold_crossing = rows[q[rows] < hold_median + GRIP_EPS]
        if len(threshold_crossing):
            q_arrival_delay.append(float((times[threshold_crossing[0]] - t_close) / 1e9))
    approach_sample = subsample(np.asarray(approach_before, dtype=int), 5_000)
    approach_distance = nearest_other(align, q, trial, approach_sample, a)
    hold_q_percentiles = (0, .5, 1, 5, 50, 95, 99, 100)

    def percentile(values, levels):
        return {str(level): float(value) for level, value in zip(levels, np.percentile(values, levels), strict=True)}

    config = {
        "theta": theta, "tau": tau, "tau_hold": tau_hold,
        "q_open_ok": (theta + float(np.median(q[a]))) / 2., "grip_eps": GRIP_EPS,
        "input_sha256": {path.name: sha256(path) for path in (common_path, rows_path, summary_path, tau_path)},
    }
    summary = {
        **config, "rows": len(q), "hold_count": len(h), "approach_count": len(a),
        "hold_q_percentiles": percentile(q[h], hold_q_percentiles),
        "hold_trial_median_percentiles": percentile(trial_q, hold_q_percentiles),
        "hold_trial_medians_q": {str(names[tid]): float(np.median(q[hold & (trial == tid)]))
                                 for tid in np.unique(trial[hold])},
        "hold_q_lt_grip_eps_fraction": float(np.mean(q[h] < GRIP_EPS)),
        "hold_calibration_queries": len(near), "hold_calibration_finite": len(valid),
        "hold_d_min_percentiles": percentile(valid, (50, 90, 99)),
        "hold_pass_tau": float(np.mean(near <= tau)),
        "hold_pass_tau_hold": float(np.mean(near <= tau_hold)),
        "synthetic_empty_q_matches_other_trial_fraction": float(np.mean([
            np.any(trial[h[np.abs(q[h]) < GRIP_EPS]] != tid) for tid in trial[sample]])),
        "approach_calibration_queries": len(approach_distance),
        "approach_pass_tau": float(np.mean(approach_distance <= tau)) if len(approach_distance) else None,
        "open_q_p50": float(np.median(q[a])),
        "demo_first_close_pad_error_median_mm": float(np.median(first_close_error)),
        "demo_first_q_below_hold_median_plus_eps_delay_s": float(np.median(q_arrival_delay)),
        "demo_close_trials": len(first_close_error), "demo_threshold_trials": len(q_arrival_delay),
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "rows_grip.npz", trial_names=names, trial=trial, row_id=row_id,
                        q=q, dq=dq, hold_mask=hold, approach_mask=approach)
    write_json(output / "config.json", config)
    write_json(output / "manifest.json", {name: sha256(output / name)
                                         for name in ("rows_grip.npz", "config.json")})
    write_json(output / "summary.json", summary)
    analysis.mkdir(parents=True, exist_ok=True)
    write_json(analysis / "summary.json", summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, values, xlabel, markers in (
        ("hold_q", q[h], "Measured right Dex1 q (rad)", [(GRIP_EPS, "q = 0.24")]),
        ("hold_d_min", valid, "Nearest other trial align distance", [(tau, "tau"), (tau_hold, "tau_hold")]),
    ):
        fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
        axis.hist(values, bins=65, color="#407da4")
        for index, (value, label) in enumerate(markers):
            axis.axvline(value, color=("#bc4935", "#8354a3")[index], linestyle="--", label=label)
        axis.set(xlabel=xlabel, ylabel="Rows")
        axis.legend()
        fig.savefig(analysis / f"{name}.png", dpi=150)
        plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readout-dir", type=Path, default=EXTRA / "readout")
    parser.add_argument("--rows", type=Path, default=DERIVED / "policy_v2/data/rows.npz")
    parser.add_argument("--rows-summary", type=Path, default=DERIVED / "policy_v2/data/summary.json")
    parser.add_argument("--tau-kappa", type=Path, default=DERIVED / "policy_v1/dual_nolw/align/graph/tau_kappa.json")
    parser.add_argument("--out", type=Path, default=EXTRA / "grasp_support")
    parser.add_argument("--analysis-dir", type=Path, default=ANALYSIS)
    args = parser.parse_args()
    build(args.readout_dir / "common.npz", args.rows, args.rows_summary, args.tau_kappa, args.out, args.analysis_dir)


if __name__ == "__main__":
    main()
