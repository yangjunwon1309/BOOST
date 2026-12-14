"""Run and summarize isolated headless gray episodes in config order."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import zmq

from boost.perception.dataset_config import ANALYSIS_ROOT
from boost.sim.mujoco.gc_walk_protocol import decode_message, encode_message
from boost.sim.mujoco.sim_eval_v3_runtime import write_json_atomic


def _wait_for_server(endpoint, process):
    deadline = time.monotonic() + 45.
    with zmq.Context() as context, context.socket(zmq.REQ) as socket:
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(endpoint)
        socket.send_multipart(encode_message({"command": "hello"}))
        while time.monotonic() < deadline and process.poll() is None:
            if socket.poll(200):
                hello, _ = decode_message(socket.recv_multipart())
                if hello.get("scene") != "gray":
                    raise RuntimeError(f"Unexpected batch simulator response: {hello}")
                return
    raise RuntimeError(f"Headless sim did not respond (exit={process.poll()})")


def _run(config, output):
    checkpoint = Path(config["checkpoint"]).expanduser().resolve(strict=True)
    root = ",".join(str(value) for value in config["start_root_qpos7"])
    base_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                **{key: "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    sim_env = base_env.copy()
    sim_env.pop("MUJOCO_GL", None)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="boost-chunk-") as socket_dir, (
        output / "sim.log"
    ).open("a") as server_log, (output / "client.log").open("a") as client_log:
        endpoint = f"ipc://{socket_dir}/gray.sock"
        sim = subprocess.Popen([
            sys.executable, "-m", "boost.sim.mujoco.run_dds_sim",
            "--controller", "dreamwaq", "--dreamwaq-device", "cpu",
            "--gc-eval-scene", "gray", "--gc-eval-seed", str(config.get("seed", 0)),
            "--headless", "--gc-endpoint", endpoint, "--interface", "lo", "--domain-id", "73",
            f"--start-root-qpos7={root}", "--auto-place-after", str(config.get("auto_place_after", 2.)),
            "--table-dz", str(config.get("table_dz", .00997)), "--grasp-assist", "on",
        ], stdin=subprocess.DEVNULL, stdout=server_log, stderr=subprocess.STDOUT, env=sim_env)
        try:
            _wait_for_server(endpoint, sim)
            cmd = [
                sys.executable, "-m", "boost.sim.mujoco.gc_walk_client", "--scene", "gray",
                "--endpoint", endpoint, "--auto-run", "--max-cycles", str(config["max_cycles"]),
                "--executor", config.get("executor", "wp0"), "--reach-mm", str(config.get("reach_mm", 15)),
                "--policy", config["policy"], "--checkpoint", str(checkpoint),
                "--head-cam-calib", "auto", "--flow-noise", "zero", "--readout-every", "1",
                "--output-root", str(output),
            ]
            if "v3_bundle" in config:
                cmd.extend(("--v3-bundle", config["v3_bundle"]))
            subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, stdout=client_log,
                           stderr=subprocess.STDOUT, env={**base_env, "MUJOCO_GL": "egl"})
        finally:
            if sim.poll() is None:
                sim.terminate()
                try:
                    sim.wait(timeout=8.)
                except subprocess.TimeoutExpired:
                    sim.kill()
                    sim.wait()
    run = max(output.glob("*/run.json"), key=lambda p: p.stat().st_mtime_ns).parent
    return run


def _first_time(t, condition):
    found = np.flatnonzero(condition)
    return float(t[found[0]]) if len(found) else None


def _stall_time(t, pad):
    dt = np.diff(t)
    distance = np.linalg.norm(np.diff(pad, axis=0), axis=1)
    stalled = distance < .010 * dt
    boundaries = np.flatnonzero(np.diff(np.r_[False, stalled, False]))
    spans = [float(t[end] - t[start]) for start, end in zip(boundaries[::2], boundaries[1::2], strict=True)]
    return sum(value for value in spans if value > 1.)


def _verify_wp0(records, cycles):
    from boost.perception.policy_learning.ik import G1Dex1Model
    from boost.perception.policy_learning.v2_absolute import transform_from_absolute

    kin = G1Dex1Model()
    for record in records:
        wp0 = np.asarray(record["chunk_50"], dtype=np.float32)[0]
        solution = kin.ik_right_arm(np.asarray(record["q29_before"]), transform_from_absolute(wp0))
        arm = np.clip(solution.q_arm7, kin.arm_lower, kin.arm_upper)
        grip = float(np.clip(wp0[9], cycles["grip_min"], cycles["grip_max"]))
        i = record["cycle"]
        if not np.array_equal(cycles["right_arm_command7"][i], arm) or cycles["grip_command"][i] != grip:
            raise ValueError(f"wp0 differs from legacy commands at cycle {i}")
    return {"passed": True, "decisions_checked": len(records)}


def _summarize(config, run, figure):
    result_path = next(run.glob("episode_*_r01.json"))
    result = json.loads(result_path.read_text())
    if result["status"] != "cycle_limit" or result["cycles"] != config["max_cycles"]:
        raise RuntimeError(f"Incomplete batch episode: {result_path}: {result['status']}")
    stem = result_path.stem
    doc = json.loads((run / f"{stem}_decisions.json").read_text())
    decisions = doc["decisions"]
    events = decisions + doc["executor_ticks"]
    with np.load(run / f"{stem}_cycles.npz", allow_pickle=False) as saved:
        cycles = dict(saved)
    pad = cycles["pad_xyz"]
    t = cycles["sim_time"] - cycles["sim_time"][0] + .04
    distance = 1000. * np.linalg.norm(pad - cycles["gray_center_xyz"], axis=1)
    grip = cycles["grip_command"]
    theta = result["closed_threshold_rad"]
    readouts = [record["readout"] for record in decisions if "readout" in record]
    progress = {}
    for key in ("now_graph", "target_graph"):
        series = [{"time_s": r["t_s"], "u": r[key]["u_p50"]} for r in readouts if r[key]["u_p50"] is not None]
        progress[key] = {"series": series, "median_u": float(np.median([r["u"] for r in series])) if series else None}
    summary = {
        "config": config, "run": str(run), "cycles": len(t), "figure": figure.name,
        "grasp": result["grasp_reached"], "transport": result["transport_reached"], "success": result["success"],
        "first_close_s": _first_time(t - .04, grip < theta),
        "theta_rad": theta, "first_assist_s": result["grasp_assist_first_attach_time_s"],
        "first_box_xy_s": _first_time(t, cycles["box_xy_inside"]),
        "stalled_s": _stall_time(t, pad),
        "ik_failure_rate": sum(bool(e.get("ik_failed")) for e in events) / max(1, len(events)),
        "skipped_waypoints": sum(len(e.get("skipped_ks", ())) for e in events),
        "executor_k_counts_by_cycle": dict(Counter(map(int, cycles["executor_k"]))),
        "pad_path_mm": float(np.linalg.norm(np.diff(pad, axis=0), axis=1).sum() * 1000.),
        "pad_net_mm": float(np.linalg.norm(pad[-1] - pad[0]) * 1000.),
        "progress": progress,
    }
    if config.get("verify_wp0"):
        summary["legacy_wp0"] = _verify_wp0(decisions, cycles)
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        _plot_cv2(figure, config["name"], t, pad, distance, grip, theta, cycles["executor_k"])
        return summary
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(9, 8), layout="constrained")
    axes[0].plot(t, pad * 1000.)
    axes[0].legend(("x", "y", "z"), loc="best")
    axes[0].set_ylabel("Pad (mm)")
    axes[1].plot(t, distance)
    axes[1].set_ylabel("Pad to parcel (mm)")
    axes[2].plot(t, grip)
    axes[2].axhline(theta, color="tab:red", linestyle=":")
    axes[2].set_ylabel("Sent grip (rad)")
    axes[3].step(t, cycles["executor_k"], where="post")
    axes[3].set_ylabel("Waypoint index")
    axes[3].set_xlabel("Simulated time (s)")
    for axis in axes:
        axis.grid(alpha=.2)
    fig.suptitle(config["name"])
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    return summary


def _plot_cv2(path, name, t, pad, distance, grip, theta, executor_k):
    import cv2

    canvas = np.full((845, 1000, 3), 255, dtype=np.uint8)
    colors = [(181, 108, 0), (84, 128, 0), (74, 72, 191)]
    series = [("Pad x / y / z (mm)", pad * 1000.),
              ("Pad to parcel (mm)", distance[:, None]),
              ("Sent grip / threshold (rad)", np.column_stack((grip, np.full_like(t, theta)))),
              ("Waypoint index", executor_k[:, None])]
    cv2.putText(canvas, name, (78, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (20, 20, 20), 2, cv2.LINE_AA)
    x = np.round(78 + 890 * t / max(float(t[-1]), .04)).astype(np.int32)
    for i, (label, data) in enumerate(series):
        top = 55 + i * 189
        bottom = top + 153
        ylo, yhi = float(data.min()), float(data.max())
        span = max(yhi - ylo, 1.e-6)
        cv2.rectangle(canvas, (78, top), (968, bottom), (185, 185, 185), 1)
        cv2.putText(canvas, label, (81, top - 6), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1, cv2.LINE_AA)
        for y, value in ((top + 12, yhi), (bottom, ylo)):
            cv2.putText(canvas, f"{value:.2f}", (8, y), cv2.FONT_HERSHEY_SIMPLEX, .4, (20, 20, 20), 1, cv2.LINE_AA)
        for j, values in enumerate(data.T):
            y = np.round(bottom - (bottom - top) * (values - ylo) / span).astype(np.int32)
            pts = np.column_stack((x, y)).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], False, colors[j], 1, cv2.LINE_AA)
    cv2.putText(canvas, f"0                                                       simulated time (s)                                                       {t[-1]:.1f}",
                (78, 815), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError(f"Could not write batch figure: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    configs = json.loads(args.config.read_text())
    if not isinstance(configs, list) or not configs:
        parser.error("Batch config must be a non-empty JSON list")
    stamp = datetime.fromtimestamp(args.config.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
    output = (args.out or ANALYSIS_ROOT / "chunk_exec" / stamp).resolve()
    output.mkdir(parents=True, exist_ok=True)
    all_results = []
    names = set()
    for config in configs:
        name = config["name"]
        if not isinstance(name, str) or not name.replace("-", "").replace("_", "").isalnum():
            parser.error(f"Invalid run name: {name!r}")
        if name in names:
            parser.error(f"Duplicate batch run name: {name}")
        names.add(name)
        if config["policy"] not in ("bc_v3", "gc_v3") or config["max_cycles"] <= 0:
            parser.error(f"Invalid batch policy or duration: {name}")
        key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        folder = output / f"{name}_{key[:12]}"
        marker = folder / "result.json"
        figure = output / f"run_{name}.png"
        if marker.is_file() and figure.is_file():
            summary = json.loads(marker.read_text())
            if summary["config"] != config:
                raise RuntimeError(f"Batch marker does not match the configuration: {marker}")
            print(f"resume {name}: {summary['run']}", flush=True)
        else:
            run = _run(config, folder)
            summary = _summarize(config, run, figure)
            write_json_atomic(marker, summary)
            print(f"complete {name}: {run}", flush=True)
        all_results.append(summary)
        write_json_atomic(output / "summary.json", {"runs": all_results})


if __name__ == "__main__":
    main()
