"""Graph-supported post-processing of a Dex1 grasp. No transport or model I/O."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from boost.perception.policy_learning.grasp_support_pack import GRIP_EPS, sha256


@dataclass(frozen=True)
class RecoveryConfig:
    grip_eps: float = GRIP_EPS
    resp_s: float = .5
    resp_drop: float = .15
    resp_lead: float = .10
    dq_still: float = .12
    still_s: float = .20
    settle_max_s: float = 2.
    open_max_s: float = 1.5
    back_s: float = 1.
    back_window_s: float = 4.
    back_speed: float = .5
    reach_rad: float = .045
    back_settle_s: float = 1.
    retries: int | None = 2
    hold_q_pct: float = 5.
    drop_s: float = .20
    hand_age_ms: float = 100.
    min_back_s: float = .20


@dataclass(frozen=True)
class HoldBand:
    hold_q_pct: float
    q_hold_lo_pct: float
    q_lo: float
    q_hi: float

    @classmethod
    def from_demo(cls, q, config, summary_p5):
        q = np.asarray(q, dtype=np.float64)
        if not q.size or not np.isfinite(q).all():
            raise ValueError("Grasp support pack has no valid hold q range")
        if not np.isclose(np.percentile(q, 5), summary_p5, rtol=0., atol=1e-6):
            raise ValueError("Grasp support hold q p5 does not match summary.json")
        if not 0 <= config.hold_q_pct <= 50:
            raise ValueError("hold_q_pct must be in [0, 50]")
        lower = float(np.percentile(q, config.hold_q_pct))
        return cls(config.hold_q_pct, lower, lower - config.grip_eps, float(q.max()) + config.grip_eps)

    def classify(self, q):
        if q < self.q_lo:
            return "below_hold_band"
        if q > self.q_hi:
            return "above_hold_band"
        return "held"


@dataclass(frozen=True)
class Sample:
    t: int
    q: float
    dq: float
    hand_age_ms: float
    applied: float
    path_close: bool
    arm_q7: np.ndarray
    pad: np.ndarray
    camera_ns: int | None = None


@dataclass(frozen=True)
class Override:
    state: str
    arm: np.ndarray | None
    close: bool
    fault: str | None = None


class GraspSupport:
    def __init__(self, support_dir, readout_data, *, common_path):
        root = Path(support_dir)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if set(manifest) != {"config.json", "rows_grip.npz"}:
            raise ValueError("Grasp support pack manifest has unexpected entries")
        for name, digest in manifest.items():
            if sha256(root / name) != digest:
                raise ValueError(f"Grasp support pack digest mismatch: {name}")
        self.config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.manifest = manifest
        if sha256(common_path) != self.config["input_sha256"]["common.npz"]:
            raise ValueError("Grasp support pack references a different readout common.npz")
        with np.load(root / "rows_grip.npz", allow_pickle=False) as source:
            index = {name: source[name] for name in source.files}
        for key in ("trial", "row_id", "trial_names"):
            if not np.array_equal(index[key], readout_data[key]):
                raise ValueError(f"Grasp support pack row order differs: {key}")
        self.trial = index["trial"]
        self.names = index["trial_names"][self.trial]
        self.q = index["q"]
        self.align = readout_data["align"]
        self.masks = {"hold": index["hold_mask"], "approach": index["approach_mask"]}
        if self.q.shape != self.trial.shape or any(m.shape != self.q.shape for m in self.masks.values()):
            raise ValueError("Grasp support pack shape mismatch")
        if (self.config["grip_eps"] != GRIP_EPS or not np.isfinite(self.q).all()
                or not 0 < self.config["tau"] <= self.config["tau_hold"]
                or not 0 < self.config["q_open_ok"] <= 5.6
                or self.config["theta"] != float(readout_data["theta"])):
            raise ValueError("Grasp support pack calibration mismatch")

    def evaluate(self, a, q, kind, *, exclude_trial=None, neighbors=None):
        mask = self.masks[kind] & (np.abs(self.q - q) < self.config["grip_eps"])
        if exclude_trial is not None:
            mask &= self.names != exclude_trial
        indices = np.flatnonzero(mask)
        radius = self.config["tau_hold" if kind == "hold" else "tau"]
        if a is not None:
            aligned = np.asarray(a, dtype=np.float32)
            if aligned.shape != (128,) or not np.isfinite(aligned).all():
                raise ValueError("Invalid grasp-support align feature")
            distances = np.linalg.norm(self.align[indices] - aligned, axis=1)
        elif neighbors is not None:
            filtered = [(item["row_index"], item["distance"]) for item in neighbors
                        if 0 <= item["row_index"] < len(mask) and mask[item["row_index"]]
                        and np.isfinite(item["distance"])]
            indices = np.asarray([i for i, _ in filtered], dtype=int)
            distances = np.asarray([d for _, d in filtered], dtype=float)
        else:
            distances = np.empty(0)
        matched = indices[distances <= radius] if len(distances) else np.empty(0, dtype=int)
        return {
            "q_rows": int(mask.sum()), "q_trials": int(len(np.unique(self.trial[mask]))),
            "rows": len(matched), "trials": len(np.unique(self.trial[matched])),
            "d_min": float(distances.min()) if len(distances) else None,
        }


def seconds(now, then):
    return (now - then) / 1e9


class EmptyGraspRecovery:
    def __init__(self, config, support, hold_band):
        self.config = config
        self.support = support
        self.hold_band = hold_band
        self.q_open_ok = support.config["q_open_ok"]
        self.reset()

    def reset(self):
        self.state = "RUN"
        self.fault = None
        self.resume_ns = None
        self.retries_used = 0
        self.last_grip = None
        self.last_t = None
        self.target = None
        self.close_ns = self.response_ns = self.settle_ns = self.still_ns = self.drop_ns = None
        self.holding = False
        self.decisions = deque(maxlen=256)
        self.events = []
        self.still_q = []
        self.back_choice = None
        self.back_duration = None
        self.close_pad_error_mm = None
        self.close_decision_index = None

    def _transition(self, state, t, reason):
        self.events.append({"type": "grasp_guard_transition", "obs_ns": t, "from": self.state,
                            "state": state, "reason": reason, "retries_used": self.retries_used})
        self.state, self.since = state, t

    def stop(self, t, reason):
        if self.state != "STOP":
            self.fault = f"grasp_guard: {reason}"
            self._transition("STOP", t, reason)

    def drain_events(self):
        events, self.events = self.events, []
        return events

    def record_decision(self, info):
        self.decisions.append(info)

    def _pick_back(self, t):
        eligible = [row for row in self.decisions if not row["right_grip"] and row["q"] >= self.q_open_ok
                    and self.config.back_s <= seconds(t, row["t"]) <= self.config.back_window_s]
        supported = [row for row in eligible if row.get("approach_support") is True]
        return (supported or eligible)[-1] if eligible else None

    def on_published(self, t, right_grip, target_q7, decision_info):
        self.target = np.asarray(target_q7).copy()
        was_closed = self.last_grip
        self.last_grip = right_grip
        if not right_grip:
            self.holding = False
            self.drop_ns = None
            return
        if self.state != "RUN" or was_closed or (was_closed is None and decision_info["q"] < self.q_open_ok):
            return
        self.close_ns, self.q_close = t, decision_info["q"]
        self.close_pad_error_mm = decision_info.get("pad_error_mm")
        self.close_decision_index = decision_info.get("decision_index")
        self.response_ns = self.settle_ns = self.still_ns = self.drop_ns = None
        self.still_q.clear()
        self.back_choice = self._pick_back(t)
        self._transition("CLOSE", t, "close published")

    def _failure(self, t, reason, *, stop_reason=None):
        self.holding = False
        self.drop_ns = None
        limit = self.config.retries
        if limit is not None and self.retries_used >= limit:
            self.stop(t, f"{stop_reason or reason} after {self.retries_used} retries")
        else:
            self._transition("OPEN", t, reason)

    def _resume(self, t, reason):
        self.retries_used += 1
        self.resume_ns = t
        self.last_grip = False
        self._transition("RUN", t, reason)

    def _classify_settled(self, sample):
        reason = self.hold_band.classify(self.q_s)
        held = reason == "held"
        event = {
            "type": "grasp_guard_classify", "obs_ns": sample.t, "t_close": self.close_ns,
            "decision_index": self.close_decision_index, "view_floor_ns": self.view_floor_ns,
            "q_close": self.q_close, "q_s": self.q_s, "response_ns": self.response_ns,
            "settle_ns": self.settle_ns, "settle_timeout": self.settle_timeout, "classification": reason,
            "q_lo": self.hold_band.q_lo, "q_hi": self.hold_band.q_hi, "hold_q_pct": self.hold_band.hold_q_pct,
            "held": held, "view": None,
            "close_pad_error_mm": self.close_pad_error_mm, "settle_pad_error_mm": self.settle_pad_error_mm,
        }
        self.events.append(event)
        if held:
            self.holding = True
            self._transition("RUN", sample.t, reason)
        else:
            self._failure(sample.t, reason, stop_reason="grasp not supported")
        event.update(state=self.state, retries_used=self.retries_used, retry_limit=self.config.retries)

    def _enter_back(self, sample):
        row = self.back_choice
        if row is None:
            self.events.append({"type": "grasp_guard_back", "obs_ns": sample.t, "back": "none"})
            self._resume(sample.t, "back: none")
            return
        self.back_start = sample.arm_q7.copy()
        self.back_target = np.asarray(row["arm_q7"]).copy()
        self.back_duration = max(float(np.max(np.abs(self.back_target - self.back_start))) /
                                 self.config.back_speed, self.config.min_back_s)
        self.events.append({
            "type": "grasp_guard_back", "obs_ns": sample.t, "decision_index": row["decision_index"],
            "source_ns": row["t"], "q_back": self.back_target.tolist(),
            "approach_support": row.get("approach_support") is True,
            "pad_distance_mm": float(np.linalg.norm(sample.pad - row["pad"]) * 1000),
            "duration_s": self.back_duration,
        })
        self._transition("BACK", sample.t, "returning to recorded open approach")

    def still_duration(self, t):
        return seconds(min(t, self.settle_ns) if self.settle_ns is not None else t, self.still_ns) if self.still_ns is not None else 0.

    def step(self, sample, *, pad_error_mm=None):
        cfg = self.config
        t = sample.t
        new_sample = self.last_t is None or t > self.last_t
        usable = new_sample and sample.hand_age_ms <= cfg.hand_age_ms
        if new_sample:
            self.last_t = t

        if self.state == "RUN":
            if not (self.holding and self.last_grip):
                return None
            if usable and sample.q < self.q_s - cfg.grip_eps:
                self.drop_ns = t if self.drop_ns is None else self.drop_ns
                if seconds(t, self.drop_ns) >= cfg.drop_s:
                    self._failure(t, "drop")
            elif new_sample:
                self.drop_ns = None
        if self.state == "CLOSE":
            elapsed = seconds(t, self.close_ns)
            if self.response_ns is None:
                if usable and sample.path_close and (self.q_close - sample.q >= cfg.resp_drop
                                                       or sample.q - sample.applied >= cfg.resp_lead):
                    self.response_ns = t
                elif elapsed >= cfg.resp_s:
                    self.stop(t, "close not delivered")
            if self.state == "CLOSE" and self.settle_ns is None and self.response_ns is not None and new_sample:
                if usable and abs(sample.dq) <= cfg.dq_still:
                    self.still_ns = t if self.still_ns is None else self.still_ns
                    self.still_q.append(sample.q)
                else:
                    self.still_ns = None
                    self.still_q.clear()
                still = self.still_duration(t) >= cfg.still_s
                if usable and (still or elapsed >= cfg.settle_max_s):
                    self.settle_ns = t
                    self.settle_timeout = not still
                    self.view_floor_ns = self.still_ns if still else t
                    self.q_s = float(np.mean(self.still_q)) if still else sample.q
                    self.settle_pad_error_mm = pad_error_mm
                    self._classify_settled(sample)
        elif self.state == "OPEN":
            if usable and sample.q >= self.q_open_ok:
                self._enter_back(sample)
            elif seconds(t, self.since) >= cfg.open_max_s:
                self.stop(t, "reopen failed")
        if self.state == "BACK":
            elapsed = seconds(t, self.since)
            fraction = min(1., elapsed / self.back_duration)
            self.target = self.back_start + fraction * (self.back_target - self.back_start)
            if fraction >= 1. and (np.max(np.abs(sample.arm_q7 - self.back_target)) <= cfg.reach_rad
                                   or elapsed >= self.back_duration + cfg.back_settle_s):
                self._resume(t, "back complete; infer a fresh chunk")
        if self.state == "STOP":
            return Override("STOP", None, False, self.fault)
        if self.state == "RUN":
            return None
        return Override(self.state, self.target, self.state == "CLOSE")
