"""Select five-waypoint policy targets in the measured pelvis frame."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .v2_absolute import transform_from_absolute

EXECUTOR_MODES = ("wp0", "lead", "track")


@dataclass(frozen=True)
class Target:
    k: int
    T_goal: np.ndarray
    grip_rad: float
    ik_solution: Any
    skipped_ks: tuple[int, ...]


class ChunkExecutor:
    def __init__(self, mode, o_f_tip, reach_m=0.015):
        if mode not in EXECUTOR_MODES:
            raise ValueError(f"Unknown chunk executor mode: {mode}")
        self.mode = mode
        self.o_f_tip = np.asarray(o_f_tip, dtype=np.float64).copy()
        if self.o_f_tip.shape != (3,) or not np.isfinite(self.o_f_tip).all():
            raise ValueError("Expected a finite pad offset with shape (3,)")
        if not np.isfinite(reach_m) or reach_m <= 0:
            raise ValueError("Waypoint reach distance must be finite and positive")
        self.reach_m = reach_m
        self.chunk = self.pads = None
        self.k = None
        self.skipped_ks = ()

    def pad(self, transform):
        return transform[..., :3, 3] + transform[..., :3, :3] @ self.o_f_tip

    def _select(self, start, q_now29, ik_fn):
        skipped = []
        for k in range(start, 1 if self.mode == "wp0" else 5):
            pose = transform_from_absolute(self.chunk[k])
            solution = ik_fn(q_now29, pose)
            if self.mode == "wp0" or not solution.failed:
                self.k = k
                self.skipped_ks = tuple(skipped)
                return Target(k, pose, float(self.chunk[k, 9]), solution, self.skipped_ks)
            skipped.append(k)
        self.skipped_ks = tuple(skipped)
        return None

    def new_plan(self, chunk, q_now29, ik_fn, *, T_hand_now=None):
        """Choose a target. The caller supplies measured FK for track mode."""
        if np.shape(chunk) != (5, 10) or not np.isfinite(chunk).all():
            raise ValueError("Expected a finite (5, 10) action chunk")
        self.chunk = np.asarray(chunk).copy()
        self.k = None
        start = 0 if self.mode == "wp0" else 1
        if self.mode == "track":
            if T_hand_now is None:
                raise ValueError("Track mode needs the current hand pose")
            self.pads = self.pad(transform_from_absolute(self.chunk))
            nearest = np.argmin(np.linalg.norm(self.pads - self.pad(T_hand_now), axis=1))
            start = min(int(nearest) + 1, 4)
        return self._select(start, q_now29, ik_fn)

    def tick(self, q_now29, T_hand_now, ik_fn):
        self.skipped_ks = ()
        if self.mode != "track" or self.k is None or self.k == 4:
            return None
        if np.linalg.norm(self.pads[self.k] - self.pad(T_hand_now)) > self.reach_m:
            return None
        return self._select(self.k + 1, q_now29, ik_fn)
