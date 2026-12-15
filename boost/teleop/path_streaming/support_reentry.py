"""Recover toward nearby demonstration states supported by more trials."""

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.sparse import load_npz as load_sparse
from scipy.spatial.distance import cdist

from boost.perception.policy_learning.decision_readout import sha256_file
from .graph_reentry import (
    BLOCK, GRIP_EPS, NEIGHBORS, PLAN_TIMEOUT_S, Plan, ReentryCandidate, ReentryGraph, load_npz, relative_motion,
    solve_ranked,
)


def default_support(pack_dir):
    return Path(pack_dir).resolve().parent / "graph_pack_derived/support.npz"


def node_tolerances(features, by_trial):
    """Reconstruct raw adjacent-node and 16-nearest-neighbor tolerances."""
    features = np.asarray(features, dtype=np.float32)
    n = len(features)
    if n <= NEIGHBORS:
        raise ValueError("Graph tolerance reconstruction needs at least 17 nodes")
    raw = np.zeros(n, dtype=np.float32)
    for nodes in by_trial.values():
        distances = np.linalg.norm(features[nodes[1:]] - features[nodes[:-1]], axis=1)
        raw[nodes[:-1]] = distances
        raw[nodes[1:]] = np.maximum(raw[nodes[1:]], distances)
    smooth = np.empty(n, dtype=np.float32)
    features64 = features.astype(np.float64)
    for start in range(0, n, BLOCK):
        stop = min(start + BLOCK, n)
        distances = cdist(features64[start:stop], features64).astype(np.float32)
        distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
        picked = np.argpartition(distances, NEIGHBORS - 1, axis=1)[:, :NEIGHBORS]
        # Match graph_train._knn ordering before the float32 mean.
        picked_distance = np.take_along_axis(distances, picked, axis=1)
        ordered = np.take_along_axis(picked, picked_distance.argsort(axis=1, kind="stable"), axis=1)
        smooth[start:stop] = np.mean(raw[ordered], axis=1, dtype=np.float32)
    return raw, smooth


def bridge_pairs(edges, graph):
    coo = edges.tocoo()
    upper = coo.row < coo.col
    left, right = coo.row[upper], coo.col[upper]
    order = np.empty(len(graph.trial), dtype=int)
    for nodes in graph.by_trial.values():
        order[nodes] = np.arange(len(nodes))
    if np.any((graph.trial[left] == graph.trial[right]) & (np.abs(order[left] - order[right]) == 1)):
        raise ValueError("Graph bridge reconstruction contains a temporal neighbor")
    return left, right


def cross_trial_support(trial, left, right):
    cross = trial[left] != trial[right]
    a, b = left[cross], right[cross]
    links = np.concatenate((np.column_stack((a, trial[b])), np.column_stack((b, trial[a]))))
    counts = np.bincount(np.unique(links, axis=0)[:, 0], minlength=len(trial))
    return counts.astype(np.int32)


def read_features(graph):
    with np.load(graph.root / "graph.npz", allow_pickle=False) as saved:
        p, da, dp = (saved[name] for name in ("p", "Da", "Dp"))
    if p.shape != graph.a.shape or da.shape != graph.q.shape or dp.shape != graph.q.shape or any(
        not np.isfinite(values).all() for values in (p, da, dp)
    ) or np.any(da < 0) or np.any(dp < 0):
        raise ValueError("Graph support inputs contain invalid PCA features or tolerances")
    return p, da, dp


def build_support(pack_dir, path):
    started = time.perf_counter()
    graph, path = ReentryGraph(pack_dir), Path(path)
    if path.is_file():
        saved = load_npz(path)
        if str(saved["pack_manifest_sha256"].item()) == graph.manifest_sha256:
            load_support(graph, path)
            print(f"Reused {path}", flush=True)
            return
    p, da, dp = read_features(graph)
    raw_a, rebuilt_a = node_tolerances(graph.a, graph.by_trial)
    raw_p, rebuilt_p = node_tolerances(p, graph.by_trial)
    errors = [float(np.max(np.abs(actual - rebuilt))) for actual, rebuilt in ((da, rebuilt_a), (dp, rebuilt_p))]
    if not np.allclose(da, rebuilt_a, rtol=1e-4, atol=1e-6) or not np.allclose(dp, rebuilt_p, rtol=1e-4, atol=1e-6):
        raise ValueError(f"S0 node tolerances do not match the graph pack: max abs {errors}")
    edges = load_sparse(graph.root / "edges_csr.npz")
    if edges.shape != (len(graph.q), len(graph.q)):
        raise ValueError("Graph edges and nodes have different sizes")
    left, right = bridge_pairs(edges, graph)
    d_a = np.linalg.norm(graph.a[left] - graph.a[right], axis=1)
    d_p = np.linalg.norm(p[left] - p[right], axis=1)
    d_q = np.abs(graph.q[left] - graph.q[right])
    limit_a = np.minimum(da[left], da[right])
    limit_p = float(graph.config["alpha"]) * np.minimum(dp[left], dp[right])
    if not np.all((d_a < limit_a) & (d_p < limit_p) & (d_q < GRIP_EPS)):
        raise ValueError("S0 graph bridge violates feature or grip thresholds")
    ratios = [float(np.max(values, initial=0.)) for values in (d_a / limit_a, d_p / limit_p, d_q / GRIP_EPS)]
    support = cross_trial_support(graph.trial, left, right)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        temporary = Path(f.name)
        try:
            np.savez_compressed(f, D_raw_a=raw_a, D_raw_p=raw_p, support=support, bridge_count=len(left),
                                pack_manifest_sha256=graph.manifest_sha256, s0_max_abs=errors, s0_max_ratio=ratios,
                                elapsed_s=time.perf_counter() - started)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"S0 tolerances max abs {errors}; {len(left)} bridges, max ratios {ratios}", flush=True)
    print(f"Saved {path} in {time.perf_counter() - started:.2f} s", flush=True)


def load_support(graph, path):
    saved = load_npz(path)
    if str(saved["pack_manifest_sha256"].item()) != graph.manifest_sha256:
        raise ValueError("Support graph pack manifest SHA256 mismatch")
    for key in ("D_raw_a", "D_raw_p", "support"):
        values = saved[key]
        if values.shape != graph.q.shape or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"Invalid graph support array: {key}")
    if saved["support"].dtype != np.int32 or int(saved["bridge_count"]) < 0:
        raise ValueError("Invalid graph support counts")
    return saved


@dataclass(frozen=True)
class SupportCandidate(ReentryCandidate):
    support_j: int
    support_target: int

    def summary(self):
        result = super().summary()
        result.pop("instability_rows")
        return result


@dataclass(frozen=True)
class SupportPlan(Plan):
    dz_mm: float
    live: dict | None

    def summary(self):
        return super().summary() | {"dz_mm": self.dz_mm, "live": self.live}


class SupportReentry:
    def __init__(self, pack_dir, support_path, kin, o_f_tip, joint_lo, joint_hi):
        self.graph = ReentryGraph(pack_dir)
        self.saved = load_support(self.graph, support_path)
        self.support_sha256 = sha256_file(Path(support_path))
        self.support = self.saved["support"]
        self.p, self.da, self.dp = read_features(self.graph)
        self.alpha = float(self.graph.config["alpha"])
        self.kin, self.offset = kin, np.asarray(o_f_tip, dtype=float)
        self.lo, self.hi = np.asarray(joint_lo), np.asarray(joint_hi)
        if not np.array_equal(self.offset, self.graph.offset):
            raise ValueError("Graph and runtime pad offsets differ")
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("Graph PCA bridge multiplier must be positive")

    def live_support(self, state):
        a, p = np.asarray(state["a"], dtype=float), np.asarray(state["p"], dtype=float)
        if a.shape != (128,) or p.shape != (128,) or not np.isfinite(a).all() or not np.isfinite(p).all():
            raise ValueError("Live graph support needs finite a′ and P′")
        d_a, d_p = np.linalg.norm(self.graph.a - a, axis=1), np.linalg.norm(self.p - p, axis=1)

        def query_tolerance(distances, raw):
            nearest = np.argpartition(distances, NEIGHBORS - 1)[:NEIGHBORS]
            return float(np.mean(raw[nearest], dtype=np.float32))

        da = query_tolerance(d_a, self.saved["D_raw_a"])
        dp = query_tolerance(d_p, self.saved["D_raw_p"])
        limit_a, limit_p = np.minimum(da, self.da), np.minimum(dp, self.dp)
        bridge = (d_a < limit_a) & (d_p < self.alpha * limit_p) & (np.abs(self.graph.q - state["q"]) < GRIP_EPS)
        trials = self.graph.names[np.unique(self.graph.trial[bridge])].tolist()

        def min_ratio(distances, limits):
            valid = limits > 0
            return float(np.min(distances[valid] / limits[valid])) if valid.any() else None

        return {"Da": da, "Dp": dp, "bridge_count": int(bridge.sum()), "support_live": len(trials),
                "rho_a": min_ratio(d_a, limit_a), "rho_p": min_ratio(d_p, limit_p), "bridge_trials": trials}

    def candidates(self, a, neighbors):
        graph, support = self.graph, self.support
        ranked, matched = [], []
        for node in neighbors:
            match = graph.kappa * float(np.linalg.norm(a - graph.a[node]))
            window = graph.preceding_open(node)
            matched.append({"trial": str(graph.names[graph.trial[node]]), "row_j": int(graph.row[node]),
                            "support_j": int(support[node]), "max_open_support": int(support[window].max()) if len(window) else None})
            targets = window[support[window] > support[node]]
            moves, angles, costs = relative_motion(graph, node, targets)
            for target, mm, deg, cost in zip(targets, moves, angles, costs, strict=True):
                ranked.append(SupportCandidate(
                    int(node), int(target), str(graph.names[graph.trial[node]]), int(graph.row[node]), int(graph.row[target]),
                    float((graph.row[node] - graph.row[target]) * graph.row_dt_s), match, float(cost), float(mm), float(deg),
                    None, match + float(cost), int(support[node]), int(support[target]),
                ))
        ranked.sort(key=lambda c: (c.score_rows, -c.support_target, c.row_j - c.row_target, c.node, c.target_node))
        return ranked, matched

    def plan(self, state, q29_now, T_hand_now, *, timeout_s=PLAN_TIMEOUT_S):
        started = time.perf_counter()
        live = self.live_support(state) if state.get("p") is not None else None
        a = np.asarray(state["a"], dtype=float)
        neighbors = self.graph.nearest(a[None], [state["q"]])[0]
        neighbors = neighbors[neighbors >= 0]
        if not len(neighbors):
            return None, {"reason": "no_q_nodes", "live": live, "elapsed_ms": (time.perf_counter() - started) * 1000.}
        ranked, matched = self.candidates(a, neighbors)
        if not ranked:
            return None, {"reason": "no_better_support", "live": live, "matches": matched,
                          "elapsed_ms": (time.perf_counter() - started) * 1000.}
        plan, info = solve_ranked(self.kin, self.lo, self.hi, self.graph, self.offset, ranked, q29_now,
                                  T_hand_now, started, timeout_s)
        if plan is None:
            return None, info | {"live": live, "matches": matched, "top5": [c.summary() for c in ranked[:5]]}
        target = plan.T_target
        dz = (target[2, 3] - T_hand_now[2, 3] + (target[2, :3] - T_hand_now[2, :3]) @ self.offset) * 1000.
        return SupportPlan(plan.target_q7, target, plan.candidate, plan.top5, plan.elapsed_ms, float(dz), live), {
            "reason": "support_target",
        }
