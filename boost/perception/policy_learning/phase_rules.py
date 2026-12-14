"""Shared HSV parcel-pixel rules and temporal phase estimator for gray v4."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


PHASE_NAMES = {0: "A", 1: "C", 2: "P", 3: "E", -1: "MISSING"}


def hsv_parcel_mask(rgb: np.ndarray, color_model: dict) -> np.ndarray:
    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"RGB input must be uint8 HxWx3, got {image.shape}/{image.dtype}")
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    lower = np.asarray(color_model["lower_hsv"], dtype=np.float32)
    upper = np.asarray(color_model["upper_hsv"], dtype=np.float32)
    if lower.shape != (3,) or upper.shape != (3,) or np.any(lower > upper):
        raise ValueError("HSV color bounds must be ordered three-vectors")
    return np.all((hsv >= lower) & (hsv <= upper), axis=2)


def pixel_fractions(head_rgb: np.ndarray, wrist_rgb: np.ndarray,
                    color_model: dict, thresholds: dict, masks: dict) -> dict:
    wrist = hsv_parcel_mask(wrist_rgb, color_model)
    head = hsv_parcel_mask(head_rgb, color_model)
    mask_r = np.asarray(masks["mask_R"], dtype=bool)
    mask_l = np.asarray(masks["mask_L"], dtype=bool)
    if mask_r.shape != head.shape or mask_l.shape != head.shape:
        raise ValueError("head masks must match the 256x192 head view")
    f_w = float(wrist.mean())
    f_r = float(head[mask_r].mean()) if np.any(mask_r) else 0.0
    f_l = float(head[mask_l].mean()) if np.any(mask_l) else 0.0
    t_w, t_r, t_l = (float(thresholds[key]) for key in ("t_W", "t_R", "t_L"))
    if f_r >= t_r and f_l < t_l:
        head_region = "R"
    elif f_l >= t_l and f_r < t_r:
        head_region = "L"
    elif f_r >= t_r and f_l >= t_l:
        head_region = "R" if (f_r / max(t_r, 1e-12)) >= (f_l / max(t_l, 1e-12)) else "L"
    else:
        head_region = "N"
    return {"f_W": f_w, "f_R": f_r, "f_L": f_l,
            "W": bool(f_w >= t_w), "H": head_region}


def _raw_phase(head: str, wrist: bool, closed: bool, previous: int) -> int:
    if closed:
        return 1 if wrist else 0
    if head == "R":
        return 0
    if head == "L":
        return 2 if wrist else 3
    if head == "N" and wrist:
        return previous
    return -1


@dataclass
class PhaseEstimator:
    """Apply the v4 raw rules, allowed transitions, and consecutive-decision gate."""

    phase: int | None = None
    pending: int | None = None
    pending_count: int = 0

    _ALLOWED = {
        0: {1},
        1: {2, 0},
        2: {3},
        3: {0},
    }

    def update(self, head: str, wrist: bool, closed: bool) -> int:
        if head not in {"R", "L", "N"}:
            raise ValueError(f"unknown head region: {head!r}")
        current_for_raw = -1 if self.phase is None else int(self.phase)
        raw = _raw_phase(head, bool(wrist), bool(closed), current_for_raw)
        if self.phase is None:
            self.phase = raw
            if raw >= 0:
                self.last_concrete = raw
            self.pending = None
            self.pending_count = 0
            return raw
        current = int(self.phase)
        if raw == current:
            self.pending = None
            self.pending_count = 0
            return current

        # MISSING is an observation gap, not a new task stage. Resume only if the
        # new raw stage is allowed from the last concrete stage; before any
        # concrete stage has been seen, accept a stable non-missing observation.
        source_phase = current
        if current == -1:
            source_phase = self._last_concrete_phase
            if source_phase is None:
                allowed = raw >= 0
            else:
                allowed = raw == source_phase or raw in self._ALLOWED.get(source_phase, set())
        else:
            allowed = raw == -1 or raw in self._ALLOWED.get(current, set())
        if not allowed:
            self.pending = None
            self.pending_count = 0
            return current

        if self.pending == raw:
            self.pending_count += 1
        else:
            self.pending = raw
            self.pending_count = 1
        needed = 5 if raw == -1 else 2
        if self.pending_count >= needed:
            self.phase = raw
            if raw >= 0:
                self.last_concrete = raw
            self.pending = None
            self.pending_count = 0
        return int(self.phase)

    @property
    def _last_concrete_phase(self) -> int | None:
        # The current estimator only needs one missing span. This member is
        # stored dynamically by update via _remember_concrete below.
        return getattr(self, "last_concrete", None)

    def remember(self) -> None:
        if self.phase is not None and self.phase >= 0:
            self.last_concrete = int(self.phase)


def estimate_phase_sequence(head: np.ndarray, wrist: np.ndarray, closed: np.ndarray) -> np.ndarray:
    head = np.asarray(head)
    wrist = np.asarray(wrist, dtype=bool)
    closed = np.asarray(closed, dtype=bool)
    if head.shape != wrist.shape or head.shape != closed.shape or head.ndim != 1:
        raise ValueError("head, wrist, and closed sequences must be equal one-dimensional arrays")
    estimator = PhaseEstimator()
    out = np.empty(len(head), dtype=np.int8)
    for index, (h, w, c) in enumerate(zip(head, wrist, closed, strict=True)):
        out[index] = estimator.update(str(h), bool(w), bool(c))
        estimator.remember()
    return out
