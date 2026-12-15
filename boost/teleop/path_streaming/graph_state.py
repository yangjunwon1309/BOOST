"""Serialize the image and robot state used by the demonstration graph."""

import json
import os
from pathlib import Path
import tempfile
import threading
import time

import numpy as np

from boost.perception.policy_learning.decision_readout import sha256_file
from boost.perception.policy_learning.v2_absolute import matrix_to_rotation6


POOLED_FILE = "pooled_f16.bin"
POOLED_HEADER = "pooled_f16.json"
POOLED_SHAPE = (2, 768)
POOLED_DTYPE = np.dtype("<f2")
RECORD_BYTES = int(np.prod(POOLED_SHAPE) * POOLED_DTYPE.itemsize)


class PTransform:
    def __init__(self, pack_dir):
        root = Path(pack_dir).resolve()
        manifest = root / "manifest.json"
        data_path = root / "p_transform.npz"
        self.manifest_sha256 = sha256_file(manifest)
        self.sha256 = sha256_file(data_path)
        if self.sha256 != json.loads(manifest.read_text(encoding="utf-8")).get(data_path.name):
            raise ValueError("Graph P′ transform hash mismatch")
        with np.load(data_path, allow_pickle=False) as saved:
            self.cameras = []
            for camera in ("head", "right_wrist"):
                arrays = []
                for name, shape in (("mean", (768,)), ("std", (768,)), ("components", (64, 768)), ("center", (64,))):
                    values = np.asarray(saved[f"{camera}_{name}"], dtype=np.float32)
                    if values.shape != shape or not np.isfinite(values).all():
                        raise ValueError(f"Invalid graph P′ transform: {camera}_{name}")
                    arrays.append(values)
                if np.any(arrays[1] <= 0):
                    raise ValueError(f"Graph P′ transform has nonpositive std: {camera}")
                self.cameras.append(tuple(arrays))

    def project(self, pooled):
        pooled = np.asarray(pooled, dtype=np.float32)
        if pooled.shape != POOLED_SHAPE or not np.isfinite(pooled).all():
            raise ValueError("P′ projection needs a finite (2, 768) pooled pair")
        return np.concatenate([(pixels - mean) / std @ components.T - center
                               for pixels, (mean, std, components, center)
                               in zip(pooled, self.cameras, strict=True)])


class PooledLog:
    def __init__(self, log_dir):
        root = Path(log_dir)
        root.mkdir(parents=True, exist_ok=True)
        header = {"dtype": POOLED_DTYPE.str, "shape": list(POOLED_SHAPE), "record_bytes": RECORD_BYTES}
        header_path = root / POOLED_HEADER
        if header_path.is_file():
            if json.loads(header_path.read_text(encoding="utf-8")) != header:
                raise ValueError("Pooled log headers differ")
        else:
            header_path.write_text(json.dumps(header) + "\n", encoding="utf-8")
        self.lock = threading.Lock()
        self.stream = (root / POOLED_FILE).open("ab")
        if self.stream.tell() % RECORD_BYTES:
            self.stream.close()
            raise ValueError("Pooled log ends with a partial record")
        self.next_record = self.stream.tell() // RECORD_BYTES

    def append(self, pooled):
        with self.lock:
            values = np.asarray(pooled)
            if values.shape != POOLED_SHAPE:
                raise ValueError("Pooled log records must have shape (2, 768)")
            self.stream.write(values.astype(POOLED_DTYPE, copy=False).tobytes())
            self.stream.flush()
            record = self.next_record
            self.next_record += 1
            return record

    def close(self):
        with self.lock:
            self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def read_pooled(log_dir, rec):
    if not isinstance(rec, (int, np.integer)) or rec < 0:
        raise IndexError("Pooled record index must be nonnegative")
    with (Path(log_dir) / POOLED_FILE).open("rb") as stream:
        stream.seek(int(rec) * RECORD_BYTES)
        data = stream.read(RECORD_BYTES)
    if len(data) != RECORD_BYTES:
        raise IndexError(f"Pooled record {rec} is unavailable")
    return np.frombuffer(data, dtype=POOLED_DTYPE).reshape(POOLED_SHAPE).astype(np.float32)


def state_record(pooled, a, ptransform, pooled_log, q, dq, g1_q, ee, o_f_tip, capture_ns):
    def round5(values):
        return np.round(np.asarray(values, dtype=np.float64), 5).tolist() if values is not None else None

    pad = hand_r6 = None
    if ee is not None:
        rotation = ee[:3, :3]
        pad = ee[:3, 3] + rotation @ o_f_tip
        hand_r6 = matrix_to_rotation6(rotation)
    return {
        "a": round5(a), "p": round5(ptransform.project(pooled)) if ptransform is not None else None,
        "q": float(q), "dq": float(dq) if dq is not None else None,
        "g1_q": np.asarray(g1_q).tolist() if g1_q is not None else None,
        "pad": round5(pad), "hand_r6": round5(hand_r6), "capture_ns": int(capture_ns),
        "pooled_rec": pooled_log.append(pooled),
    }


def state_selftest(pack_dir):
    from .graph_reentry import ReentryGraph, load_npz
    from .graph_reentry_offline import verify_identity

    root = Path(os.environ.get("BOOST_EVAL_DATA", "/home/url/data/boost"))
    bundle = Path(os.environ.get("BOOST_EVAL_INPUT", root / "boost_eval_in_gray_combined_v3"))
    trials = Path(os.environ.get("BOOST_GRAY_DATA_ROOT", root / "box_parcel_gray_combined"))
    output = root / "boost_gray_analysis/prep_gray_combined_v1/state_log"
    output.mkdir(parents=True, exist_ok=True)
    graph, transform = ReentryGraph(pack_dir), PTransform(pack_dir)
    readout = graph.root.parent / "readout"
    graph.verify_readout(readout)
    dp = load_npz(graph.root / "graph.npz")["Dp"]
    p_limit = .01 * float(np.median(dp))
    report = verify_identity(graph, readout, bundle, bundle / "policy_v3/gc/ema_100000.pt", trials, output,
                             ptransform=transform, p_limit=p_limit)

    rng = np.random.default_rng(0)
    pooled = rng.normal(0., .05, POOLED_SHAPE).astype(np.float16)
    a, q = rng.normal(size=128), np.zeros(29)
    baseline = {"type": "decision", "a": np.round(a, 4).tolist()}
    elapsed, sizes = [], []
    with tempfile.TemporaryDirectory(dir=output) as directory, PooledLog(directory) as binary:
        for i in range(220):
            start = time.perf_counter_ns()
            bare = json.dumps(baseline, allow_nan=False)
            middle = time.perf_counter_ns()
            record = state_record(pooled, a, transform, binary, 5.4, 0., q, np.eye(4), graph.offset, i)
            enhanced = json.dumps(baseline | {"graph_state": record}, allow_nan=False)
            end = time.perf_counter_ns()
            if i >= 20:
                elapsed.append((end - middle - (middle - start)) / 1e6)
                sizes.append(len(enhanced) - len(bare) + RECORD_BYTES)
    report["benchmark"] = dict(zip(("p50_ms", "p95_ms"), np.percentile(elapsed, [50, 95]).tolist(), strict=True))
    report["benchmark"].update(records=len(elapsed), extra_bytes_median=int(np.median(sizes)), pooled_bytes=RECORD_BYTES)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"State log overhead: {report['benchmark']}", flush=True)
