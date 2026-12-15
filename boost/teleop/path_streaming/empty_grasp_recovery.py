"""Graph-supported post-processing of a Dex1 grasp. No transport or model I/O."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from boost.perception.policy_learning.grasp_support_pack import GRIP_EPS, sha256
from .graph_reentry import PLAN_TIMEOUT_S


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
    parcel_drag: bool = False
    drag_min_plan_m: float = .025
    drag_release_fraction: float = 0.
    reentry: str = "history"


DRAG_STATES = ("DRAG_WAIT", "DRAG_MOVE")
DRAG_MAX_M = .040
DRAG_MIN_M = .018
DRAG_MAX_Z_M = .015
DRAG_WAIT_S = .65
DRAG_MAX_EVIDENCE_AGE_NS = 150_000_000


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


@dataclass(frozen=True)
class DragPlan:
    start_q: np.ndarray
    end_q: np.ndarray
    distance_m: float
    duration_s: float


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
        self.plan_since = None
        self.close_pad_error_mm = None
        self.close_decision_index = None
        self.drag_attempted = False
        self.drag_plan = None
        self.drag_pad_start = None
        self.drag_evidence = None
        self.drag_votes = 0
        self.regrasp_anchor = None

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
        return (supported or eligible)[-1] if eligible else self.regrasp_anchor

    def on_published(self, t, right_grip, target_q7, decision_info):
        self.target = np.asarray(target_q7).copy()
        was_closed = self.last_grip
        self.last_grip = right_grip
        if not right_grip:
            if self.holding:
                self.drag_attempted = False
                self.regrasp_anchor = None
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
        elif (reason == "below_hold_band" and self.config.parcel_drag and not self.drag_attempted
              and not self.settle_timeout and sample.path_close and self.settle_pad_error_mm is not None
              and self.settle_pad_error_mm <= 35. and -.10 <= sample.pad[2] <= .075):
            self.drag_attempted = True
            self.drag_plan = None
            self.drag_evidence = None
            self.drag_votes = 0
            self.target = sample.arm_q7.copy()
            self._transition("DRAG_WAIT", sample.t, "check planar drag")
        else:
            self._failure(sample.t, reason, stop_reason="grasp not supported")
        event.update(state=self.state, retries_used=self.retries_used, retry_limit=self.config.retries)

    def begin_drag(self, sample, plan):
        if self.state != "DRAG_WAIT":
            return
        self.drag_pad_start = sample.pad.copy()
        self.drag_plan = plan
        self.target = plan.start_q.copy()
        self._transition("DRAG_MOVE", sample.t, "bounded planar drag")

    def drag_release_m(self):
        return max(DRAG_MIN_M, self.drag_plan.distance_m * self.config.drag_release_fraction)

    def observe_drag(self, evidence):
        if self.state != "DRAG_MOVE" or evidence["capture_ns"] < self.since:
            return
        if self.drag_evidence is not None:
            if evidence["sequence"] <= self.drag_evidence["sequence"]:
                return
            if evidence["capture_ns"] - self.drag_evidence["capture_ns"] > DRAG_MAX_EVIDENCE_AGE_NS:
                self.drag_votes = 0
        self.drag_evidence = evidence
        self.drag_votes = self.drag_votes + 1 if evidence["confirmed"] else 0

    def finish_drag(self, sample, reason, *, accepted=False, plan_detail=None):
        if self.state not in DRAG_STATES:
            return
        delta = sample.pad - self.drag_pad_start if self.state == "DRAG_MOVE" else np.zeros(3)
        self.events.append({
            "type": "grasp_guard_drag", "obs_ns": sample.t, "t_close": self.close_ns,
            "decision_index": self.close_decision_index, "accepted": accepted, "reason": reason,
            "q_s": self.q_s, "pad_delta_mm": (delta * 1e3).tolist(),
            "evidence": self.drag_evidence, "votes": self.drag_votes, "retries_used": self.retries_used,
            "plan_detail": plan_detail,
            "plan_distance_mm": self.drag_plan.distance_m * 1e3 if self.drag_plan is not None else None,
            "release_distance_mm": self.drag_release_m() * 1e3 if self.drag_plan is not None else None,
        })
        self.target = sample.arm_q7.copy()
        if accepted:
            self.decisions.clear()
            self.back_choice = None
            self._transition("REGRASP_OPEN", sample.t, "parcel moved; open at new position")
        else:
            self._failure(sample.t, "below_hold_band", stop_reason="grasp not supported")

    def _enter_back(self, sample):
        row = self.back_choice
        if row is None:
            self.events.append({"type": "grasp_guard_back", "obs_ns": sample.t, "back": "none"})
            self._resume(sample.t, "back: none")
            return
        self._set_back_target(sample, row["arm_q7"])
        self.events.append({
            "type": "grasp_guard_back", "obs_ns": sample.t, "decision_index": row["decision_index"],
            "source_ns": row["t"], "q_back": self.back_target.tolist(),
            "approach_support": row.get("approach_support") is True,
            "pad_distance_mm": float(np.linalg.norm(sample.pad - row["pad"]) * 1000),
            "duration_s": self.back_duration,
        })
        self._transition("BACK", sample.t, "returning to recorded open approach")

    def _set_back_target(self, sample, target_q7):
        self.back_start = sample.arm_q7.copy()
        self.back_target = np.asarray(target_q7).copy()
        self.back_duration = max(float(np.max(np.abs(self.back_target - self.back_start))) /
                                 self.config.back_speed, self.config.min_back_s)

    def _log_reentry(self, sample, reason, info):
        self.events.append({"type": "grasp_guard_reentry", "obs_ns": sample.t, "mode": self.config.reentry,
                            "reason": reason, "vision_obs_ns": None, "a": None, "graph_state": None, **info})
        self.plan_since = None

    def enter_back_target(self, sample, target_q7, info, *, reason=None):
        if self.state != "PLAN":
            raise ValueError("A graph target requires PLAN state")
        self._set_back_target(sample, target_q7)
        self.target = self.back_start.copy()
        self._log_reentry(sample, reason or f"{self.config.reentry}_target", info)
        self._transition("BACK", sample.t, "returning to graph approach")

    def plan_failed(self, sample, reason, info=None):
        if self.state != "PLAN":
            raise ValueError("Graph fallback requires PLAN state")
        if self.config.reentry == "support":
            details = (info or {}) | {"in_place": True, "target_q7": sample.arm_q7.tolist(), "move_mm": 0.,
                                      "move_deg": 0., "dz_mm": 0., "rewind_s": 0.}
            self.enter_back_target(sample, sample.arm_q7, details, reason=reason)
        else:
            self._log_reentry(sample, reason, info or {})
            self._enter_back(sample)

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
                if cfg.reentry in ("graph", "support"):
                    self.plan_since = t
                    self.target = sample.arm_q7.copy()
                    self._transition("PLAN", t, "find graph approach")
                else:
                    self._enter_back(sample)
            elif seconds(t, self.since) >= cfg.open_max_s:
                self.stop(t, "reopen failed")
        elif self.state == "PLAN":
            self.target = sample.arm_q7.copy()
            if seconds(t, self.plan_since) >= PLAN_TIMEOUT_S:
                self.plan_failed(sample, "plan_timeout")
        elif self.state == "DRAG_WAIT":
            if not sample.path_close or not usable:
                self.finish_drag(sample, "gripper_not_ready")
            elif seconds(t, self.since) >= DRAG_WAIT_S:
                self.finish_drag(sample, "no_fresh_plan_or_parcel_reference")
        elif self.state == "DRAG_MOVE":
            elapsed = seconds(t, self.since)
            delta = sample.pad - self.drag_pad_start
            xy = float(np.linalg.norm(delta[:2]))
            evidence = self.drag_evidence
            if (not usable or not sample.path_close or abs(delta[2]) > DRAG_MAX_Z_M
                    or xy > DRAG_MAX_M + .012):
                self.finish_drag(sample, "probe_bounds_or_gripper")
            elif (xy >= self.drag_release_m() and self.drag_votes >= 2 and evidence is not None
                  and 0 <= t - evidence["capture_ns"] <= DRAG_MAX_EVIDENCE_AGE_NS):
                self.finish_drag(sample, "parcel_motion_confirmed", accepted=True)
            elif elapsed >= self.drag_plan.duration_s + .45:
                self.finish_drag(sample, "parcel_motion_unconfirmed")
            elif seconds(t, evidence["capture_ns"] if evidence is not None else self.since) > .35:
                self.finish_drag(sample, "head_evidence_stale")
            else:
                u = min(1., elapsed / self.drag_plan.duration_s)
                fraction = u ** 3 * (10. + u * (-15. + 6. * u))
                self.target = self.drag_plan.start_q + fraction * (self.drag_plan.end_q - self.drag_plan.start_q)
        elif self.state == "REGRASP_OPEN":
            if usable and not sample.path_close and sample.q >= self.q_open_ok:
                self.regrasp_anchor = {"arm_q7": sample.arm_q7.copy(), "pad": sample.pad.copy(),
                                       "decision_index": self.close_decision_index, "t": t,
                                       "approach_support": False}
                self.resume_ns = t
                self.last_grip = False
                self._transition("RUN", t, "regrasp at relocated parcel")
            elif seconds(t, self.since) >= cfg.open_max_s:
                self.stop(t, "reopen failed after parcel drag")
        if self.state == "BACK":
            elapsed = seconds(t, self.since)
            fraction = min(1., elapsed / self.back_duration)
            self.target = self.back_start + fraction * (self.back_target - self.back_start)
            if fraction >= 1. and (np.max(np.abs(sample.arm_q7 - self.back_target)) <= cfg.reach_rad
                                   or elapsed >= self.back_duration + cfg.back_settle_s):
                self._resume(t, "back complete; infer a fresh chunk")
        return self.command()

    def command(self):
        if self.state == "STOP":
            return Override("STOP", None, False, self.fault)
        if self.state == "RUN":
            return None
        return Override(self.state, self.target, self.state == "CLOSE" or self.state in DRAG_STATES)
