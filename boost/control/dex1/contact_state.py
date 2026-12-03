"""Scalar command-following contact estimates for Dex1-1 grippers."""

from __future__ import annotations

import math
from typing import Any


def _finite_scalar(value: Any, *, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite scalar") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite scalar")
    return result


class Dex1ContactStateEstimator:
    """Debounce positive measured-minus-commanded gripper error."""

    def __init__(
        self,
        *,
        tau_on: float = 0.12,
        tau_off: float = 0.06,
        minimum_duration_s: float = 0.10,
        stale_after_s: float = 0.25,
    ) -> None:
        values = (tau_on, tau_off, minimum_duration_s, stale_after_s)
        if not all(math.isfinite(float(value)) and float(value) >= 0.0 for value in values):
            raise ValueError("contact thresholds and durations must be finite and nonnegative")
        if tau_off > tau_on or stale_after_s <= 0.0:
            raise ValueError("contact requires tau_off <= tau_on and positive stale_after_s")
        self.tau_on = float(tau_on)
        self.tau_off = float(tau_off)
        self.minimum_duration_s = float(minimum_duration_s)
        self.stale_after_s = float(stale_after_s)
        self._q_cmd: float | None = None
        self._command_time: float | None = None
        self._q_meas: float | None = None
        self._dq_meas: float | None = None
        self._tau_est: float | None = None
        self._state_time: float | None = None
        self._contact = False
        self._pending_since: float | None = None
        self._contact_started: float | None = None
        self._contact_intervals = 0
        self._contact_time_s = 0.0

    def update_command(self, q_cmd: float, t: float) -> None:
        self._q_cmd = _finite_scalar(q_cmd, name="q_cmd")
        self._command_time = _finite_scalar(t, name="t")

    def update_state(self, q: float, dq: float, tau_est: float, t: float) -> None:
        self._q_meas = _finite_scalar(q, name="q")
        self._dq_meas = _finite_scalar(dq, name="dq")
        self._tau_est = _finite_scalar(tau_est, name="tau_est")
        self._state_time = _finite_scalar(t, name="t")
        self._update_contact(self._state_time)

    def _fresh(self, now: float) -> bool:
        return bool(
            self._command_time is not None
            and self._state_time is not None
            and now - self._command_time <= self.stale_after_s
            and now - self._state_time <= self.stale_after_s
        )

    def _update_contact(self, now: float) -> None:
        if self._q_cmd is None or self._q_meas is None or not self._fresh(now):
            self._pending_since = None
            return
        error = self._q_meas - self._q_cmd
        transition = error < self.tau_off if self._contact else error > self.tau_on
        if not transition:
            self._pending_since = None
            return
        if self._pending_since is None:
            self._pending_since = now
        if now - self._pending_since < self.minimum_duration_s:
            return

        self._pending_since = None
        self._contact = not self._contact
        if self._contact:
            self._contact_started = now
            self._contact_intervals += 1
        elif self._contact_started is not None:
            self._contact_time_s += max(0.0, now - self._contact_started)
            self._contact_started = None

    def snapshot(self, now: float) -> dict[str, Any]:
        now = _finite_scalar(now, name="now")
        command_age = (
            None if self._command_time is None else max(0.0, now - self._command_time)
        )
        state_age = None if self._state_time is None else max(0.0, now - self._state_time)
        available = self._fresh(now)
        if not available:
            self._pending_since = None
        error = (
            None
            if not available or self._q_cmd is None or self._q_meas is None
            else self._q_meas - self._q_cmd
        )
        return {
            "available": available,
            "cmd_age_ms": None if command_age is None else command_age * 1000.0,
            "state_age_ms": None if state_age is None else state_age * 1000.0,
            "channels": ["gripper"],
            "q_cmd": None if self._q_cmd is None else [self._q_cmd],
            "q_meas": None if self._q_meas is None else [self._q_meas],
            "dq_meas": None if self._dq_meas is None else [self._dq_meas],
            "tau_est": None if self._tau_est is None else [self._tau_est],
            "err": None if error is None else [error],
            "fingers": ["gripper"],
            "contact_raw": [None if error is None else error > self.tau_on],
            "contact": [self._contact if available else None],
        }

    def summary(self, now: float) -> dict[str, dict[str, float | int]]:
        now = _finite_scalar(now, name="now")
        contact_time = self._contact_time_s
        if self._contact_started is not None:
            contact_time += max(0.0, now - self._contact_started)
        return {
            "gripper": {
                "contact_intervals": self._contact_intervals,
                "contact_time_s": contact_time,
            }
        }
