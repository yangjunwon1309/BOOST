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


@dataclass(frozen=True)
class TrackTuning:
    grip_threshold: float
    grip_reach_m: float = .015
    reverse_angle_deg: float = 120.
    min_progress_m: float = .005


class ChunkExecutor:
    def __init__(self, mode, o_f_tip, reach_m=0.015, *, track_tuning=None):
        if mode not in EXECUTOR_MODES:
            raise ValueError(f"Unknown chunk executor mode: {mode}")
        self.mode = mode
        self.o_f_tip = np.asarray(o_f_tip, dtype=np.float64).copy()
        if self.o_f_tip.shape != (3,) or not np.isfinite(self.o_f_tip).all():
            raise ValueError("Expected a finite pad offset with shape (3,)")
        if not np.isfinite(reach_m) or reach_m <= 0:
            raise ValueError("Waypoint reach distance must be finite and positive")
        self.reach_m = reach_m
        self.track_tuning = track_tuning
        self.chunk = self.pads = None
        self.k = None
        self.skipped_ks = ()
        self.replan_status = None
        self._issued_error = None
        self._deferred_replan = False

    def pad(self, transform):
        return transform[..., :3, 3] + transform[..., :3, :3] @ self.o_f_tip

    def _select(self, start, q_now29, ik_fn, stop=None):
        skipped = []
        if stop is None:
            stop = 1 if self.mode == "wp0" else 5
        for k in range(start, stop):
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
        if self.mode == "track" and T_hand_now is None:
            raise ValueError("Track mode needs the current hand pose")
        old_chunk, old_pads, old_k = self.chunk, self.pads, self.k
        self.chunk = np.asarray(chunk).copy()
        self.k = None
        start = 0 if self.mode == "wp0" else 1
        if self.mode == "track":
            self.pads = self.pad(transform_from_absolute(self.chunk))
            hand_pad = self.pad(T_hand_now)
            nearest = np.argmin(np.linalg.norm(self.pads - hand_pad, axis=1))
            start = min(int(nearest) + 1, 4)
        target = self._select(start, q_now29, ik_fn)
        self.replan_status = "accepted" if target is not None else "ik_failed"
        if self.mode != "track" or self.track_tuning is None:
            return target
        if old_k is not None and target is not None and not self._deferred_replan:
            tuning = self.track_tuning
            old_vector = old_pads[old_k] - hand_pad
            new_vector = self.pads[target.k] - hand_pad
            old_error, new_error = np.linalg.norm(old_vector), np.linalg.norm(new_vector)
            same_grip = ((old_chunk[old_k, 9] < tuning.grip_threshold) == (target.grip_rad < tuning.grip_threshold))
            reverse_limit = old_error * new_error * np.cos(np.deg2rad(tuning.reverse_angle_deg))
            if (same_grip and old_error > self.reach_m and new_error >= self.reach_m
                    and self._issued_error - old_error >= tuning.min_progress_m
                    and np.dot(old_vector, new_vector) <= reverse_limit):
                target = None
                self._deferred_replan = True
                self.replan_status = "deferred_reverse"
        if target is None:
            self.chunk, self.pads, self.k = old_chunk, old_pads, old_k
        else:
            self._deferred_replan = False
            self._issued_error = np.linalg.norm(self.pads[target.k] - hand_pad)
        return target

    def tick(self, q_now29, T_hand_now, ik_fn):
        self.skipped_ks = ()
        if self.mode != "track" or self.k is None or self.k == 4:
            return None
        hand_pad = self.pad(T_hand_now)
        error = np.linalg.norm(self.pads[self.k] - hand_pad)
        if error > self.reach_m:
            return None
        start, stop = self.k + 1, 5
        tuning = self.track_tuning
        if tuning is not None and error > tuning.grip_reach_m:
            closed = self.chunk[self.k, 9] < tuning.grip_threshold
            grip_changes = np.flatnonzero((self.chunk[start:, 9] < tuning.grip_threshold) != closed)
            if grip_changes.size:
                stop = start + int(grip_changes[0])
        target = self._select(start, q_now29, ik_fn, stop=stop)
        if target is not None and tuning is not None:
            self._issued_error = np.linalg.norm(self.pads[target.k] - hand_pad)
        return target
