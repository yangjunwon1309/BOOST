"""Optional pre-lift recovery for a Dex1 that closes to its empty endpoint."""

from collections import deque
from dataclasses import dataclass

import numpy as np

EMPTY_TOLERANCE = .015
STILL_DQ = .12
CONFIRM_NS = 200_000_000
CHECK_NS = 800_000_000
MAX_SAMPLE_GAP_NS = 120_000_000
RETREAT_TIMEOUT_NS = 2_500_000_000
REOPEN_TIMEOUT_NS = 1_500_000_000
CLOSE_CMD_MAX = .05
OPEN_CMD_MIN = 5.35
OPEN_Q_MIN = 5.20
REACHED_RAD = .045
MAX_APPROACH_RAD = .35
MAX_APPROACH_M = .08
MAX_RETREAT_VELOCITY = .35


@dataclass(frozen=True)
class RecoveryCommand:
    arm: np.ndarray
    close: bool
    phase: str


class EmptyGraspRecovery:
    def __init__(self, empty_q):
        self.empty_q = empty_q
        self.reset()

    def reset(self):
        self.phase = "policy"
        self.events = []
        self.approach = deque(maxlen=16)
        self.retry_used = False
        self.last_obs_ns = None
        self.since_ns = 0
        self.evidence_since_ns = None
        self.contact_since_ns = None
        self.close_ack = False
        self.route = deque()
        self.arm = None
        self.closing_position = None
        self.resume_ns = None
        self.open_seen_ns = None
        self.was_closed = False
        self.fault = None

    @property
    def active(self):
        return self.phase != "policy"

    def _transition(self, phase, now_ns, reason):
        self.phase, self.since_ns = phase, now_ns
        self.events.append({"phase": phase, "reason": reason, "obs_ns": now_ns})

    def drain_events(self):
        events, self.events = self.events, []
        return events

    def abort(self, now_ns, reason):
        if self.active and self.phase != "blocked":
            self.fault = reason
            self._transition("blocked", now_ns, reason)

    def begin_close(self, now_ns, arm, position, target, target_position, close):
        """Called only for a policy plan that has passed its normal checks."""
        rising = close and not self.was_closed
        self.was_closed = close
        if not rising or self.active:
            return
        candidates = []
        for waypoint in reversed(self.approach):
            stamp, old_arm, old_position = waypoint
            if (not 0 <= now_ns - stamp <= 450_000_000
                    or max(np.max(np.abs(arm - old_arm)), np.max(np.abs(target - old_arm))) > MAX_APPROACH_RAD
                    or max(np.linalg.norm(position - old_position), np.linalg.norm(target_position - old_position)) > MAX_APPROACH_M):
                break
            candidates.append(waypoint)
        # Require a measured waypoint that is actually behind the hand, not the closure pose.
        anchor = next((wp for wp in candidates if now_ns - wp[0] >= 120_000_000
                       and np.linalg.norm(position - wp[2]) >= .008), None)
        if anchor is None and not self.retry_used:
            self.approach.clear()
            self.events.append({"phase": "policy", "reason": "no nearby open approach for recovery", "obs_ns": now_ns})
            return
        if anchor is not None:
            self.route = deque(wp for wp in candidates if wp[0] >= anchor[0])
        else:
            # The second close still needs verification, even when the new
            # approach is too short to provide another retreat path.
            self.route.clear()
        self.arm = target.copy()
        self.closing_position = target_position.copy()
        self.close_ack = False
        self.evidence_since_ns = None
        self.contact_since_ns = None
        self.approach.clear()
        self._transition("verify", now_ns, "first close after measured open approach")

    def observe(self, now_ns, arm, position, hand, applied, path_closed, *, fresh, camera_ns, override=False):
        if self.last_obs_ns is not None and now_ns <= self.last_obs_ns:
            return None
        dt_ns = None if self.last_obs_ns is None else now_ns - self.last_obs_ns
        self.last_obs_ns = now_ns
        if self.phase == "blocked":
            return None
        if override or not fresh or (self.active and dt_ns is not None and dt_ns > MAX_SAMPLE_GAP_NS):
            self.approach.clear()
            self.abort(now_ns, "manual grip override or stale recovery input")
            return None

        jaw, dq = hand
        opened = not path_closed and applied >= OPEN_CMD_MIN and jaw >= OPEN_Q_MIN
        if self.phase == "policy":
            if not self.was_closed and opened:
                self.approach.append((now_ns, arm.copy(), position.copy()))
            return None

        if self.phase == "verify":
            reached = np.max(np.abs(self.arm - arm)) <= REACHED_RAD
            applied_closed = path_closed and abs(applied) <= CLOSE_CMD_MAX
            if self.close_ack and not applied_closed:
                self.abort(now_ns, "close command was lost during empty-grasp verification")
                return None
            self.close_ack |= applied_closed
            stable = reached and applied_closed and abs(dq) <= STILL_DQ
            near_empty = abs(jaw - self.empty_q) <= EMPTY_TOLERANCE
            contact = jaw > self.empty_q + 2 * EMPTY_TOLERANCE and jaw < 4.0
            self.evidence_since_ns = self._dwell(now_ns, self.evidence_since_ns, stable and near_empty)
            self.contact_since_ns = self._dwell(now_ns, self.contact_since_ns, stable and contact)
            if self.evidence_since_ns is not None and now_ns - self.evidence_since_ns >= CONFIRM_NS:
                if self.retry_used:
                    self.abort(now_ns, "empty grasp after the one retry")
                    return None
                self.retry_used = True
                self._transition("retreat", now_ns, "measured empty closure confirmed")
            elif self.contact_since_ns is not None and now_ns - self.contact_since_ns >= CONFIRM_NS:
                self.retry_used = False
                self._transition("policy", now_ns, "measured closure away from empty endpoint")
                return None
            elif now_ns - self.since_ns >= CHECK_NS:
                if not (reached and self.close_ack):
                    self.abort(now_ns, "closing target or applied closing command not confirmed")
                else:
                    self._transition("policy", now_ns, "grasp quality inconclusive; continue policy")
                return None
            else:
                return RecoveryCommand(self.arm, True, "verify")

        if self.phase == "retreat":
            if now_ns - self.since_ns >= RETREAT_TIMEOUT_NS:
                self.abort(now_ns, "retreat timed out")
                return None
            if (not path_closed or abs(applied) > CLOSE_CMD_MAX
                    or np.linalg.norm(position - self.closing_position) > MAX_APPROACH_M):
                self.abort(now_ns, "retreat left the verified grasp region or lost closed command")
                return None
            while self.route:
                _, waypoint, waypoint_position = self.route[0]
                if (np.max(np.abs(waypoint - arm)) <= REACHED_RAD
                        and np.linalg.norm(waypoint_position - position) <= .010):
                    self.route.popleft()
                else:
                    step = MAX_RETREAT_VELOCITY * min(dt_ns or 0, MAX_SAMPLE_GAP_NS) / 1e9
                    self.arm = self.arm + np.clip(waypoint - self.arm, -step, step)
                    if np.max(np.abs(self.arm - arm)) > MAX_APPROACH_RAD:
                        self.abort(now_ns, "retreat tracking exceeded the local approach range")
                        return None
                    return RecoveryCommand(self.arm, True, "retreat")
            self._transition("reopen", now_ns, "returned to measured pre-grasp position")

        self.open_seen_ns = self._dwell(now_ns, self.open_seen_ns, opened)
        if self.open_seen_ns is not None and camera_ns >= self.open_seen_ns:
            self.was_closed = False
            self.resume_ns = now_ns
            self.open_seen_ns = None
            self.approach.append((now_ns, arm.copy(), position.copy()))
            self._transition("policy", now_ns, "gripper open with new images; infer a new approach")
            return None
        if now_ns - self.since_ns >= REOPEN_TIMEOUT_NS:
            self.abort(now_ns, "measured reopening or new images timed out")
            return None
        return RecoveryCommand(self.arm, False, "reopen")

    @staticmethod
    def _dwell(now_ns, previous, condition):
        if condition:
            return previous if previous is not None else now_ns
        return None
