"""Plan a grasp recovery from verified demonstration graph states."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.spatial.distance import cdist

from boost.perception.policy_learning.decision_readout import sha256_file
from boost.perception.policy_learning.v2_absolute import rotation6_to_matrix, transform_from_absolute


NEIGHBORS = 16
BLOCK = 512
GRIP_EPS = .24
BACK_ROWS = 50
IK_LIMIT = 20
PLAN_TIMEOUT_S = .5


def rotation_distance_deg(first, second):
    cosine = np.clip((np.sum(first * second, axis=(-2, -1)) - 1.) / 2., -1., 1.)
    return np.degrees(np.arccos(np.where(cosine >= 1. - 1e-14, 1., cosine)))


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


class ReentryGraph:
    def __init__(self, pack_dir):
        self.root = Path(pack_dir).resolve()
        manifest_file = self.root / "manifest.json"
        self.manifest_sha256 = sha256_file(manifest_file)
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        required = {"config.json", "graph.npz", "identity_ref.npz", "edges_csr.npz", "p_transform.npz"}
        if not required <= manifest.keys():
            raise ValueError("Graph pack manifest is incomplete")
        for name, expected in manifest.items():
            path = (self.root / name).resolve()
            if not path.is_relative_to(self.root) or sha256_file(path) != expected:
                raise ValueError(f"Graph pack hash mismatch: {name}")
        self.config = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        arrays = load_npz(self.root / "graph.npz")
        self.a, self.q = arrays["a"], arrays["q"]
        self.trial, self.row, self.names = arrays["trial"], arrays["row"], arrays["trial_names"]
        self.pad, self.chunk = arrays["pad"], arrays["chunk"]
        self.offset = np.asarray(self.config["o_f_tip"], dtype=float)
        self.theta = float(self.config["theta"])
        self.kappa = float(self.config["kappa"])
        self.v_p = float(self.config["v_p_mm_per_row"])
        self.v_r = float(self.config["v_r_deg_per_row"])
        self.row_dt_s = float(self.config["row_dt_s"])
        count = len(self.q)
        expected = {"a": (count, 128), "q": (count,), "trial": (count,), "row": (count,), "pad": (count, 3),
                    "chunk": (count, 5, 10), "hand_p": (count, 3), "hand_r6": (count, 6)}
        if (not count or count != self.config["node_count"]
                or any(arrays[k].shape != shape or not np.isfinite(arrays[k]).all() for k, shape in expected.items())
                or not np.issubdtype(self.trial.dtype, np.integer) or np.any(self.trial < 0)
                or np.any(self.trial >= len(self.names)) or not np.issubdtype(self.row.dtype, np.integer)
                or self.offset.shape != (3,) or not np.isfinite(self.offset).all()
                or not np.isfinite([self.theta, self.kappa, self.v_p, self.v_r, self.row_dt_s]).all()
                or min(self.kappa, self.v_p, self.v_r, self.row_dt_s) <= 0
                or float(self.config["grip_eps"]) != GRIP_EPS):
            raise ValueError("Invalid graph arrays or configuration")

        self.rotation = rotation6_to_matrix(arrays["hand_r6"])
        poses = transform_from_absolute(self.chunk)
        chunk_rotation = poses[..., :3, :3]
        self.delta_pad_mm = (poses[..., :3, 3] + chunk_rotation @ self.offset - self.pad[:, None]) * 1000.
        self.rel_rotation = self.rotation.transpose(0, 2, 1)[:, None] @ chunk_rotation
        self.closed = self.chunk[..., 9] < self.theta
        self.order = np.lexsort((self.row, self.trial))
        self.a_sorted = np.ascontiguousarray(self.a[self.order], dtype=np.float64)
        self.q_sorted, self.trial_sorted = self.q[self.order], self.trial[self.order]
        self.groups, self.starts = np.unique(self.trial_sorted, return_index=True)
        self.ends = np.r_[self.starts[1:], count]
        self.by_trial = dict(zip(self.groups, np.split(self.order, self.starts[1:]), strict=True))

    def verify_readout(self, readout_dir):
        for name in ("common.npz", "align_head.pt"):
            relative = f"readout/{name}"
            expected = {digest for key, digest in self.config["input_sha256"].items()
                        if key == relative or key.endswith(f"/{relative}")}
            if expected != {sha256_file(Path(readout_dir) / name)}:
                raise ValueError(f"Graph pack readout hash mismatch: {relative}")

    def nearest(self, features, q, exclude_trial=None):
        """Find up to one node per trial, padding the result with -1."""
        features, q = np.asarray(features, dtype=float), np.asarray(q, dtype=float)
        if features.shape != (len(q), 128) or not np.isfinite(features).all() or not np.isfinite(q).all():
            raise ValueError("Reentry matching needs finite aligned features and grip measurements")
        distance = cdist(features, self.a_sorted)
        distance[np.abs(q[:, None] - self.q_sorted) >= GRIP_EPS] = np.inf
        if exclude_trial is not None:
            distance[np.asarray(exclude_trial)[:, None] == self.trial_sorted] = np.inf
        group_min = np.minimum.reduceat(distance, self.starts, axis=1)
        best = np.argsort(group_min, axis=1, kind="stable")[:, :NEIGHBORS]
        minima = np.column_stack([lo + distance[:, lo:hi].argmin(axis=1)
                                  for lo, hi in zip(self.starts, self.ends, strict=True)])
        best_distance = np.take_along_axis(group_min, best, axis=1)
        chosen = np.where(np.isfinite(best_distance), self.order[np.take_along_axis(minima, best, axis=1)], -1)
        return np.pad(chosen, ((0, 0), (0, NEIGHBORS - chosen.shape[1])), constant_values=-1)

    def instability(self, neighbors):
        unstable = np.full(len(neighbors), np.inf)
        enough = (neighbors >= 0).sum(axis=1) >= 2
        if not enough.any():
            return unstable
        left, right = np.triu_indices(NEIGHBORS, k=1)
        a, b = neighbors[enough][:, left], neighbors[enough][:, right]
        translation = np.linalg.norm(self.delta_pad_mm[a] - self.delta_pad_mm[b], axis=-1) / self.v_p
        rotation = rotation_distance_deg(self.rel_rotation[a], self.rel_rotation[b]) / self.v_r
        mismatch = (translation + rotation + 5. * (self.closed[a] != self.closed[b])).mean(axis=-1)
        unstable[enough] = np.nanmedian(np.where((a >= 0) & (b >= 0), mismatch, np.nan), axis=1)
        return unstable

    def instability_at(self, a, q):
        return float(self.instability(self.nearest(np.asarray(a)[None], [q]))[0])

    def preceding_open(self, node):
        indices = self.by_trial[self.trial[node]]
        lo, hi = np.searchsorted(self.row[indices], [self.row[node] - BACK_ROWS, self.row[node] + 1])
        window = indices[lo:hi]
        return window[~self.closed[window, 0]]


def load_stability(graph, path):
    saved = load_npz(path)
    if str(saved["pack_manifest_sha256"].item()) != graph.manifest_sha256:
        raise ValueError("Stability graph pack manifest SHA256 mismatch")
    values, neighbors = saved["U"], saved["neighbors"]
    n = len(graph.q)
    if (values.shape != (n,) or neighbors.shape != (n, NEIGHBORS)
            or np.any(np.isnan(values)) or np.any(values < 0) or not np.issubdtype(neighbors.dtype, np.integer)
            or np.any((neighbors < -1) | (neighbors >= n))):
        raise ValueError("Invalid stability arrays")
    return values, neighbors


def build_stability(pack_dir, out_path):
    graph, path = ReentryGraph(pack_dir), Path(out_path)
    if path.is_file():
        saved = load_npz(path)
        if str(saved["pack_manifest_sha256"].item()) == graph.manifest_sha256:
            load_stability(graph, path)
            return False
    neighbors = np.empty((len(graph.q), NEIGHBORS), dtype=np.int32)
    values = np.empty(len(graph.q), dtype=np.float64)
    for start in range(0, len(graph.q), BLOCK):
        block = slice(start, start + BLOCK)
        neighbors[block] = graph.nearest(graph.a[block], graph.q[block], graph.trial[block])
        values[block] = graph.instability(neighbors[block])
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, U=values, neighbors=neighbors, pack_manifest_sha256=graph.manifest_sha256)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


@dataclass(frozen=True)
class ReentryCandidate:
    node: int
    target_node: int
    trial: str
    row_j: int
    row_target: int
    rewind_s: float
    match_rows: float
    move_rows: float
    move_mm: float
    move_deg: float
    instability_rows: float
    score_rows: float

    def summary(self):
        return {key: val for key, val in vars(self).items() if key not in {"node", "target_node"}}


@dataclass(frozen=True)
class Plan:
    target_q7: np.ndarray
    T_target: np.ndarray
    candidate: ReentryCandidate
    top5: tuple
    elapsed_ms: float

    def summary(self):
        return {**self.candidate.summary(), "target_q7": self.target_q7.tolist(), "T_target": self.T_target.tolist(),
                "top5": [candidate.summary() for candidate in self.top5], "elapsed_ms": self.elapsed_ms}


def target_pose(graph, offset, current, node, target_node):
    pose = np.eye(4)
    pose[:3, :3] = current[:3, :3] @ (graph.rotation[node].T @ graph.rotation[target_node])
    pad = current[:3, 3] + current[:3, :3] @ offset + (graph.pad[target_node] - graph.pad[node])
    pose[:3, 3] = pad - pose[:3, :3] @ offset
    return pose


def relative_motion(graph, node, targets):
    moves = np.linalg.norm(graph.pad[targets] - graph.pad[node], axis=-1) * 1000.
    angles = rotation_distance_deg(graph.rotation[node], graph.rotation[targets])
    return moves, angles, moves / graph.v_p + angles / graph.v_r


def solve_ranked(kin, lo, hi, graph, offset, ranked, q29_now, T_hand_now, started, timeout_s):
    for candidate in ranked[:IK_LIMIT]:
        if timeout_s is not None and time.perf_counter() - started >= timeout_s:
            return None, {"reason": "plan_timeout", "elapsed_ms": (time.perf_counter() - started) * 1000.}
        pose = target_pose(graph, offset, T_hand_now, candidate.node, candidate.target_node)
        solution = kin.ik_right_arm(q29_now, pose)
        q = solution.q_arm7
        if not solution.failed and np.all((lo <= q) & (q <= hi)):
            elapsed = (time.perf_counter() - started) * 1000.
            if timeout_s is not None and elapsed >= timeout_s * 1000.:
                return None, {"reason": "plan_timeout", "elapsed_ms": elapsed}
            return Plan(q, pose, candidate, tuple(ranked[:5]), elapsed), {"reason": "graph_target"}
    return None, {"reason": "ik_failed_all", "elapsed_ms": (time.perf_counter() - started) * 1000.}


class GraphReentry:
    def __init__(self, pack_dir, stability_path, kin, o_f_tip, joint_lo, joint_hi):
        self.graph = ReentryGraph(pack_dir)
        self.U, _ = load_stability(self.graph, stability_path)
        self.stability_sha256 = sha256_file(Path(stability_path))
        self.kin, self.offset = kin, np.asarray(o_f_tip, dtype=float)
        self.lo, self.hi = np.asarray(joint_lo), np.asarray(joint_hi)
        if not np.array_equal(self.offset, self.graph.offset):
            raise ValueError("Graph and runtime pad offsets differ")

    def candidates(self, a, neighbors):
        graph = self.graph
        candidates = []
        for node in neighbors:
            match = graph.kappa * float(np.linalg.norm(a - graph.a[node]))
            targets = graph.preceding_open(node)
            targets = targets[np.isfinite(self.U[targets])]
            moves, angles, costs = relative_motion(graph, node, targets)
            for target, mm, deg, cost in zip(targets, moves, angles, costs, strict=True):
                move = float(cost)
                unstable = float(self.U[target])
                candidates.append(ReentryCandidate(
                    int(node), int(target), str(graph.names[graph.trial[node]]), int(graph.row[node]), int(graph.row[target]),
                    float((graph.row[node] - graph.row[target]) * graph.row_dt_s), match, move, float(mm), float(deg),
                    unstable, match + move + unstable,
                ))
        return sorted(candidates, key=lambda c: (c.score_rows, c.node, c.target_node))

    def target_pose(self, current, candidate):
        return target_pose(self.graph, self.offset, current, candidate.node, candidate.target_node)

    def plan(self, a_now, q_now, q29_now, T_hand_now):
        started = time.perf_counter()
        a = np.asarray(a_now, dtype=float)
        neighbors = self.graph.nearest(a[None], [q_now])[0]
        neighbors = neighbors[neighbors >= 0]
        if not len(neighbors):
            return None, {"reason": "no_q_nodes", "elapsed_ms": (time.perf_counter() - started) * 1000.}
        ranked = self.candidates(a, neighbors)
        return self.solve_ranked(ranked, q29_now, T_hand_now, started)

    def solve_ranked(self, ranked, q29_now, T_hand_now, started, *, timeout_s=PLAN_TIMEOUT_S):
        return solve_ranked(self.kin, self.lo, self.hi, self.graph, self.offset, ranked, q29_now,
                            T_hand_now, started, timeout_s)


def default_stability(pack_dir):
    return Path(pack_dir).resolve().parent / "graph_pack_derived/stability.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-stability")
    build.add_argument("--graph-pack", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    offline = commands.add_parser("offline-check")
    offline.add_argument("--graph-pack", type=Path, required=True)
    diagnose = commands.add_parser("reentry-diag")
    diagnose.add_argument("--graph-pack", type=Path, required=True)
    state = commands.add_parser("state-selftest")
    state.add_argument("--graph-pack", type=Path, required=True)
    support = commands.add_parser("build-support")
    support.add_argument("--graph-pack", type=Path, required=True)
    support.add_argument("--out", type=Path)
    check = commands.add_parser("support-check")
    check.add_argument("--graph-pack", type=Path, required=True)
    judge = commands.add_parser("judge-diag")
    judge.add_argument("--graph-pack", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build-stability":
        started = time.perf_counter()
        built = build_stability(args.graph_pack, args.out)
        print(f"{'Saved' if built else 'Reused'} {args.out} in {time.perf_counter() - started:.2f} s")
    elif args.command == "offline-check":
        from .graph_reentry_offline import offline_check

        offline_check(args.graph_pack)
    elif args.command == "reentry-diag":
        from .graph_reentry_diag import run_diagnostics

        run_diagnostics(args.graph_pack)
    elif args.command == "state-selftest":
        from .graph_state import state_selftest

        state_selftest(args.graph_pack)
    elif args.command == "build-support":
        from .support_reentry import build_support, default_support

        build_support(args.graph_pack, args.out or default_support(args.graph_pack))
    elif args.command == "judge-diag":
        from .graph_judge_diag import judge_diag

        judge_diag(args.graph_pack)
    else:
        from .support_reentry_offline import support_check

        support_check(args.graph_pack)


if __name__ == "__main__":
    main()
