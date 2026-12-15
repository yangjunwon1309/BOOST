"""Local GC plan contract and the PATH-side command gate."""

import hashlib
import json
import logging
from pathlib import Path
import uuid
import xml.etree.ElementTree as ET

import numpy as np
import yaml
import zmq

from boost.io.path_transport.g1_direct_protocol import ARM_COUNT, ARM_START, validate_arm_smoothing_tau

ROOT = Path(__file__).resolve().parents[3]
URDF = ROOT / "assets/robot/g1_29dof_with_dex1.urdf"
CONFIG = ROOT / "configs/teleop/gc_v2_real.yaml"
PERIOD_NS = 200_000_000
HANDOFF_NS = 90_000_000
RIGHT = slice(22, 29)
LEFT = slice(15, 22)
PLAN_SCHEMA = "path.gc_v2.plan.v1"
MOTION_PROFILES = ("conservative", "responsive", "direct", "raw")
DIRECT_IDLE_NS = 320_000_000
RAW_TIMEOUT_MS = 1000
RAW_TIMEOUT_NS = RAW_TIMEOUT_MS * 1_000_000
READY_STATE_MAX_AGE_US = 200_000
ARM_JOINTS = slice(ARM_START, ARM_START + ARM_COUNT)
QUINTIC_PEAK_VELOCITY = 1.875
QUINTIC_PEAK_ACCELERATION = 10 / np.sqrt(3)


def load_config(path, motion_profile="conservative"):
    config = yaml.safe_load(CONFIG.read_text())
    overrides = {}
    if Path(path) != CONFIG:
        overrides = yaml.safe_load(Path(path).read_text())
        config.update(overrides)
    raw = motion_profile == "raw"
    faster = motion_profile in ("responsive", "direct")
    if faster:
        for key, limit in (("max_velocity_rad_s", .60), ("max_acceleration_rad_s2", 6.0)):
            config[key] = overrides.get(key, limit)
    elif motion_profile not in ("conservative", "raw"):
        raise ValueError(f"unknown motion profile: {motion_profile}")
    for key in ("plan_endpoint", "feedback_endpoint"):
        if not config[key].startswith("tcp://127.0.0.1:"):
            raise ValueError(f"{key} must bind to the Thor loopback interface")
    for key, limit in (("camera_max_age_ms", 100), ("camera_skew_ms", 60),
                       ("state_max_age_ms", 40), ("decision_deadline_ms", 200),
                       ("max_tracking_error_rad", .12),
                       ("max_velocity_rad_s", .60 if faster else .35),
                       ("max_acceleration_rad_s2", 6. if faster else 2.)):
        if raw and key in ("camera_max_age_ms", "state_max_age_ms", "decision_deadline_ms"):
            config[key] = RAW_TIMEOUT_MS
        elif not 0 < config[key] <= limit:
            raise ValueError(f"{key} must be positive and at most {limit}")
    if not .01 <= config["joint_margin_rad"] <= .1:
        raise ValueError("joint_margin_rad must be between .01 and .1")
    if not 0 < config["grip_close_rad"] < config["grip_open_rad"] < 5.4:
        raise ValueError("expected ordered Dex1 hysteresis thresholds within its stroke")
    if type(config["grip_confirm_decisions"]) is not int or config["grip_confirm_decisions"] < 2:
        raise ValueError("require at least two grip confirmations")
    config["direct_updates"] = motion_profile in ("direct", "raw")
    if raw:
        config["raw"] = True
    else:
        config.pop("raw", None)
    return config


def socket_latest(context, kind, endpoint):
    socket = context.socket(kind)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.CONFLATE, 1)
    if kind == zmq.PUB:
        socket.bind(endpoint)
    else:
        socket.setsockopt(zmq.SUBSCRIBE, b"")
        socket.connect(endpoint)
    return socket


def receive(socket):
    try:
        return json.loads(socket.recv(zmq.NOBLOCK))
    except (zmq.Again, ValueError, UnicodeError):
        return None


def send(socket, payload):
    socket.send_json(payload, allow_nan=False)


def config_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def right_limits():
    model = ET.parse(URDF)
    names = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
             "wrist_roll", "wrist_pitch", "wrist_yaw")
    limits = [model.find(f"./joint[@name='right_{name}_joint']/limit") for name in names]
    return np.array([[float(limit.attrib[k]) for k in ("lower", "upper")] for limit in limits]).T


def blend(t):
    return t**3 * (10.0 + t * (-15.0 + 6.0 * t))


def make_points(start, end):
    return start + blend(np.arange(1, 6, dtype=float)[:, None] / 5) * (end - start)


def max_move(config):
    # Peak first and second derivatives of the unit quintic.
    return min(config["max_velocity_rad_s"] * .2 / QUINTIC_PEAK_VELOCITY,
               config["max_acceleration_rad_s2"] * .2**2 / QUINTIC_PEAK_ACCELERATION)


def max_direct_move(config, policy):
    return config["max_velocity_rad_s"] * (.04 if policy in ("bc", "bc_v3") else .10)


class PolicyGate:
    def __init__(self, context, config):
        self.config = config
        self.raw = config.get("raw", False)
        self.config_id = config_id(config)
        self.inbox = socket_latest(context, zmq.SUB, config["plan_endpoint"])
        self.outbox = socket_latest(context, zmq.PUB, config["feedback_endpoint"])
        margin = config["joint_margin_rad"]
        self.lo, self.hi = right_limits()
        self.lo += margin
        self.hi -= margin
        self.mode = "idle"
        self.session = None
        self.policy = None
        self.anchor = None
        self.anchor_sequence = -1
        self.recovery_sequence = -1
        self.left = None
        self.base_q = None
        self.base_quat = None
        self.left_grip = False
        self.right_grip = False
        self.plan = None
        self.queued = None
        self.sequence = -1
        self.armed_ns = 0
        self.last_episode_end = None
        self.grip_candidate = None
        self.grip_count = 0
        self.grip_override = None
        self.paused = False
        self.last_publish_ns = 0
        self.fault = None
        self.ready = None
        self.last_measured_q = None
        self.arm_smoothing_tau = None
        self.ready_return = None
        self.ready_reached = False

    def stop(self, reason, *, ended_ns=None, end_key=None):
        if self.mode == "policy" and ended_ns is not None:
            self.last_episode_end = {
                "session": self.session, "start_ns": self.armed_ns, "end_ns": ended_ns,
                "end_key": end_key, "end_reason": reason or "return_ready",
            }
        self.mode = "idle"
        self.session = None
        self.policy = None
        self.plan = self.queued = None
        self.grip_override = None
        self.paused = False
        self.fault = reason
        self.arm_smoothing_tau = None
        self.ready_return = None
        self.ready_reached = False

    def return_to_ready(self, q, target, robot_age_us, now_ns, current_grips):
        if q is None or not np.isfinite(q).all() or not 0 <= robot_age_us <= READY_STATE_MAX_AGE_US:
            raise ValueError("waiting for fresh G1 joint state")
        if current_grips is None:
            ready = self.ready
            if ready is not None and 0 <= now_ns - ready["time_ns"] <= READY_STATE_MAX_AGE_US * 1000:
                current_grips = ready.get("hand_grips")
            if (not isinstance(current_grips, list) or len(current_grips) != 2
                    or any(type(bit) is not bool for bit in current_grips)):
                raise ValueError("waiting for fresh Dex1 open/close commands")

        start, end = q[ARM_JOINTS].copy(), target[ARM_JOINTS].copy()
        distance = float(np.max(np.abs(end - start)))
        duration = max(PERIOD_NS / 1e9,
                       QUINTIC_PEAK_VELOCITY * distance / self.config["max_velocity_rad_s"],
                       np.sqrt(QUINTIC_PEAK_ACCELERATION * distance / self.config["max_acceleration_rad_s2"]))
        self.stop(None, ended_ns=now_ns, end_key="z")
        self.mode = "return_ready"
        self.left_grip, self.right_grip = current_grips
        self.ready_return = start, end, now_ns, int(np.ceil(duration * 1e9))
        return duration

    def _tick_ready_return(self, q, robot_age_us, now_ns):
        if q is None or not np.isfinite(q).all() or not 0 <= robot_age_us <= READY_STATE_MAX_AGE_US:
            self.stop("G1 joint state stale during ready return")
            return None
        start, end, started_ns, duration_ns = self.ready_return
        phase = float(np.clip((now_ns - started_ns) / duration_ns, 0.0, 1.0))
        self.ready_reached = phase >= 1.0
        command = q.copy()
        command[ARM_JOINTS] = end if self.ready_reached else start + blend(phase) * (end - start)
        return command

    def arm(self, q, base_quat, now_ns, current_grips):
        if self.mode == "return_ready" and not self.ready_reached:
            raise ValueError("arms are still returning to Q_READY")
        ready = self.ready
        max_age_ns = RAW_TIMEOUT_NS if self.raw else 200_000_000
        if ready is None or not 0 <= now_ns - ready["time_ns"] <= max_age_ns:
            raise ValueError("GC publisher is not ready or its configuration differs")
        policy = ready.get("policy", "gc")
        if policy not in ("gc", "bc", "gc_abs", "bc_v3", "gc_v3"):
            raise ValueError("unsupported policy for PATH")
        if current_grips is None:
            current_grips = ready.get("hand_grips")
            if (not isinstance(current_grips, list) or len(current_grips) != 2
                    or any(type(bit) is not bool for bit in current_grips)):
                raise ValueError("waiting for fresh Dex1 open/close commands")
        self.anchor = q[RIGHT].copy()
        self.anchor_sequence = -1
        self.recovery_sequence = -1
        self.left = q[LEFT].copy()
        if self.raw:
            self.last_measured_q = q.copy()
        self.base_q = q[:15].copy()
        self.base_quat = np.asarray(base_quat).copy()
        self.left_grip, self.right_grip = current_grips
        self.plan = self.queued = None
        self.sequence = -1
        self.last_publish_ns = 0
        self.grip_candidate = None
        self.grip_count = 0
        self.grip_override = None
        self.paused = False
        self.armed_ns = now_ns
        self.session = uuid.uuid4().hex
        self.policy = policy
        self.mode = "policy"
        self.fault = None
        self.arm_smoothing_tau = None
        self.ready_return = None
        self.ready_reached = False

    def set_grip_override(self, value):
        self.grip_override = value
        self.grip_candidate = None
        self.grip_count = 0
        if value is not None:
            self.right_grip = value

    def _pause(self, reason, q=None):
        """Discard motion with an invalid basis and wait for a fresh proposal."""
        self.plan = self.queued = None
        if self.raw:
            if not self.paused or self.anchor is None:
                self.anchor = q[RIGHT].copy() if q is not None else None
            self.paused = True
            self.fault = reason
            self.arm_smoothing_tau = None
            return
        moved = q is not None and self.anchor is not None and np.max(np.abs(
            np.r_[q[RIGHT] - self.anchor, q[LEFT] - self.left]
        )) > self.config["max_tracking_error_rad"]
        if not self.paused or self.anchor is None or moved:
            self.recovery_sequence -= 1
            self.anchor_sequence = self.recovery_sequence
            self.anchor = None
            if q is not None:
                self.anchor = np.clip(q[RIGHT], self.lo, self.hi)
                self.left = q[LEFT].copy()
        self.paused = True
        self.fault = reason

    def _rigid_body_valid(self, q, base_quat, base_gyro, robot_age_us):
        if q is None or not np.isfinite(q).all() or not 0 <= robot_age_us <= self.config["state_max_age_ms"] * 1000:
            raise ValueError("G1 joint state stale")
        if (not np.isfinite(np.r_[base_quat, base_gyro]).all()
                or np.linalg.norm(base_gyro) > .35
                or np.max(np.abs(q[:15] - self.base_q)) > .10):
            raise ValueError("standing posture changed")
        quat_dot = abs(np.dot(base_quat, self.base_quat))
        quat_dot /= max(np.linalg.norm(base_quat) * np.linalg.norm(self.base_quat), 1e-9)
        if quat_dot < np.cos(np.deg2rad(5) / 2):
            raise ValueError("pelvis orientation changed")

    def _decode(self, msg, now_ns):
        if not isinstance(msg, dict) or msg.get("session") != self.session:
            return None
        if msg.get("fault"):
            raise ValueError(str(msg["fault"])[:150])
        if msg.get("policy", "gc") != self.policy:
            raise ValueError("unexpected policy for this PATH session")
        seq = msg["sequence"]
        obs = msg["obs_ns"]
        expires = msg["expires_ns"]
        if msg.get("schema") != PLAN_SCHEMA or any(type(x) is not int for x in (seq, obs, expires)):
            raise ValueError("invalid plan schema")
        if seq <= self.sequence:
            return None
        anchor_sequence = self.plan["sequence"] if self.plan else self.anchor_sequence
        if msg.get("anchor_sequence", anchor_sequence) != anchor_sequence:
            # A new segment can begin while the next inference is running.
            # A proposal built from the previous endpoint cannot be applied.
            return None
        deadline = int(self.config["decision_deadline_ms"] * 1e6)
        if not self.armed_ns <= obs <= now_ns <= obs + deadline or expires != obs + deadline:
            raise ValueError("plan observation expired")
        start = np.asarray(msg["start_q"], dtype=float)
        direct = self.config["direct_updates"]
        points = (np.asarray(msg["target_q"], dtype=float)[None, :]
                  if direct else np.asarray(msg["q_right_rad"], dtype=float))
        grip = float(msg["grip_rad"])
        if (start.shape != (7,) or points.shape != (1 if direct else 5, 7)
                or not np.isfinite(np.r_[start, points.ravel(), grip]).all()):
            raise ValueError("invalid plan values")
        end = points[-1]
        if np.any(np.r_[start[None], points] < self.lo) or np.any(np.r_[start[None], points] > self.hi):
            raise ValueError("plan outside joint margin")
        maximum = max_direct_move(self.config, self.policy) if direct else max_move(self.config)
        if np.max(np.abs(end - start)) > maximum + 1e-8:
            raise ValueError("plan exceeds velocity or acceleration limit")
        if not direct and not np.allclose(points, make_points(start, end), atol=1e-8, rtol=0):
            raise ValueError("unexpected interpolation")
        if self.policy in ("gc", "gc_abs", "bc_v3", "gc_v3") and not (0 <= float(msg["ik_position_m"]) <= .001
                                       and 0 <= float(msg["ik_rotation_rad"]) <= np.deg2rad(.5)):
            raise ValueError("IK residual exceeds tolerance")
        reference = self.plan["end"] if self.plan else self.anchor
        if not np.allclose(reference, start, atol=1e-5, rtol=0):
            raise ValueError("plan does not match the PATH reference")
        self.sequence = seq
        return {"start": start, "end": end, "expires": expires, "grip": grip,
                "accepted_ns": now_ns, "sequence": seq}

    def _update_grip(self, grip):
        if self.grip_override is not None:
            return
        proposed = self.right_grip
        if grip <= self.config["grip_close_rad"]:
            proposed = True
        elif grip >= self.config["grip_open_rad"]:
            proposed = False
        if proposed == self.right_grip:
            self.grip_candidate = None
            self.grip_count = 0
            return
        self.grip_count = self.grip_count + 1 if proposed == self.grip_candidate else 1
        self.grip_candidate = proposed
        if self.grip_count >= self.config["grip_confirm_decisions"]:
            self.right_grip = proposed
            self.grip_candidate = None
            self.grip_count = 0

    def tick(self, q, base_quat, base_gyro, robot_age_us, now_ns):
        msg = receive(self.inbox)
        if (isinstance(msg, dict) and msg.get("ready") is True
                and msg.get("config_id") == self.config_id and type(msg.get("time_ns")) is int):
            self.ready = msg
        if self.mode == "return_ready":
            command = self._tick_ready_return(q, robot_age_us, now_ns)
            self._send_feedback(now_ns)
            return command
        if self.raw:
            command = self._tick_raw(msg, q, robot_age_us, now_ns) if self.mode == "policy" else None
            self._send_feedback(now_ns)
            return command
        command = None
        if self.mode == "policy":
            usable_state = False
            try:
                self._rigid_body_valid(q, base_quat, base_gyro, robot_age_us)
                usable_state = True
                if self.anchor is None:
                    self.anchor = np.clip(q[RIGHT], self.lo, self.hi)
                    self.left = q[LEFT].copy()
                candidate = self._decode(msg, now_ns)
                if self.config["direct_updates"]:
                    if candidate is not None:
                        error = np.r_[q[LEFT] - self.left, q[RIGHT] - candidate["end"]]
                        if np.max(np.abs(error)) > self.config["max_tracking_error_rad"]:
                            raise ValueError(f"arms exceeded tracking error limit ({np.max(np.abs(error)):.3f} rad)")
                        self.anchor = candidate["end"]
                        self.anchor_sequence = candidate["sequence"]
                        self.last_publish_ns = now_ns
                        self._update_grip(candidate["grip"])
                        self.fault = None
                        self.paused = False
                    else:
                        deadline = (self.last_publish_ns + DIRECT_IDLE_NS if self.last_publish_ns
                                    else self.armed_ns + 700_000_000)
                        if not self.paused and now_ns > deadline:
                            raise ValueError("waiting for a fresh policy target")
                    if self.last_publish_ns or self.paused or self.grip_override is not None:
                        error = np.r_[q[LEFT] - self.left, q[RIGHT] - self.anchor]
                        if np.max(np.abs(error)) > self.config["max_tracking_error_rad"]:
                            raise ValueError(f"arms exceeded tracking error limit ({np.max(np.abs(error)):.3f} rad)")
                        command = q.copy()
                        command[LEFT], command[RIGHT] = self.left, self.anchor
                    self._send_feedback(now_ns)
                    return command
                if candidate is not None:
                    self.queued = candidate
                if self.plan and now_ns >= self.plan["start_ns"] + PERIOD_NS:
                    self.anchor = self.plan["end"]
                    self.anchor_sequence = self.plan["sequence"]
                    self.last_publish_ns = self.plan["start_ns"] + PERIOD_NS
                    self.plan = None
                if self.plan is None and self.queued is not None:
                    if now_ns > self.queued["expires"]:
                        raise ValueError("queued plan expired before first use")
                    self.plan = self.queued
                    self.queued = None
                    # Preserve the preceding segment's deadline when the next
                    # plan was waiting at that boundary. Starting every segment
                    # on the next 50 Hz tick accumulates scheduling jitter.
                    boundary = self.last_publish_ns
                    accepted = self.plan["accepted_ns"]
                    if accepted <= boundary and now_ns - boundary <= 40_000_000:
                        self.plan["start_ns"] = boundary
                    else:
                        self.plan["start_ns"] = now_ns
                    self._update_grip(self.plan["grip"])
                    self.paused = False
                    self.fault = None
                if self.plan is not None:
                    u = np.clip((now_ns - self.plan["start_ns"]) / PERIOD_NS, 0, 1)
                    right = self.plan["start"] + blend(u) * (self.plan["end"] - self.plan["start"])
                else:
                    timeout = self.last_publish_ns + HANDOFF_NS if self.last_publish_ns else self.armed_ns + 700_000_000
                    if not self.paused and now_ns > timeout:
                        raise ValueError("no fresh GC plan")
                    right = self.anchor
                tracking = np.r_[q[LEFT] - self.left, q[RIGHT] - right]
                if np.max(np.abs(tracking)) > self.config["max_tracking_error_rad"]:
                    raise ValueError("arms exceeded tracking error limit")
                if self.plan is not None or self.last_publish_ns or self.paused or self.grip_override is not None:
                    command = q.copy()
                    command[LEFT], command[RIGHT] = self.left, right
            except (IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
                self._pause(str(exc), q if usable_state else None)
                if not usable_state:
                    self.anchor = None
        self._send_feedback(now_ns)
        return command

    def _tick_raw(self, msg, q, robot_age_us, now_ns):
        usable = q is not None and np.isfinite(q).all()
        if usable:
            self.last_measured_q = q.copy()
        if not usable or robot_age_us > RAW_TIMEOUT_MS * 1000:
            self._pause("G1 joint state stale or invalid", self.last_measured_q)
        elif isinstance(msg, dict) and msg.get("session") == self.session and msg.get("fault"):
            self._pause(str(msg["fault"])[:150], q)
        else:
            candidate = self._decode_raw(msg, now_ns)
            if candidate is not None:
                self.sequence, self.anchor, grip, self.arm_smoothing_tau = candidate
                self.anchor_sequence = self.sequence
                self.last_publish_ns = now_ns
                if self.grip_override is None:
                    self.right_grip = grip
                self.paused, self.fault = False, None
            elif (now_ns - (self.last_publish_ns or self.armed_ns) > RAW_TIMEOUT_NS
                  and not (self.paused and (self.fault or "").startswith("grasp_guard:"))):
                self._pause("waiting for a fresh policy target", q)
        if self.last_publish_ns or self.paused or self.grip_override is not None:
            command = self.last_measured_q.copy()
            command[LEFT], command[RIGHT] = self.left, self.anchor
            return command
        return None

    def _decode_raw(self, msg, now_ns):
        if (not isinstance(msg, dict) or msg.get("session") != self.session
                or msg.get("policy", "gc") != self.policy or msg.get("schema") != PLAN_SCHEMA):
            return None
        seq, obs, expires = (msg.get(key) for key in ("sequence", "obs_ns", "expires_ns"))
        if (any(type(x) is not int for x in (seq, obs, expires)) or seq <= self.sequence
                or not self.armed_ns <= obs <= now_ns <= expires or expires != obs + RAW_TIMEOUT_NS):
            return None
        try:
            target = np.asarray(msg["target_q"], dtype=float)
            grip = msg["right_grip"]
            arm_smoothing_tau = msg.get("arm_smoothing_tau")
            if arm_smoothing_tau is not None:
                arm_smoothing_tau = validate_arm_smoothing_tau(arm_smoothing_tau)
            if (target.shape != (7,) or not np.isfinite(target).all() or type(grip) is not bool
                    or not np.isfinite(float(msg["grip_rad"]))):
                return None
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        clipped = np.clip(target, self.lo, self.hi)
        if not np.array_equal(target, clipped):
            logging.getLogger(__name__).warning("Clipped raw right-arm target at joint margins (plan %d)", seq)
        return seq, clipped, grip, arm_smoothing_tau

    def _send_feedback(self, now_ns):
        send(self.outbox, {
            "mode": self.mode, "session": self.session, "fault": self.fault,
            "policy": self.policy,
            "time_ns": now_ns,
            "episode_start_ns": self.armed_ns if self.mode == "policy" else None,
            "last_episode_end": self.last_episode_end,
            "anchor": (self.plan["end"] if self.plan else self.anchor).tolist()
            if self.mode == "policy" and self.anchor is not None else None,
            "anchor_sequence": self.plan["sequence"] if self.plan else self.anchor_sequence,
            "left": self.left.tolist() if self.mode == "policy" else None,
            "moves_after_ns": self.plan["start_ns"] + PERIOD_NS if self.plan else now_ns,
            "grip": [self.left_grip, self.right_grip],
            "grip_override": self.grip_override,
            "arm_lpf_override_supported": self.raw,
            "arm_smoothing_tau": self.arm_smoothing_tau,
        })

    def close(self):
        self.inbox.close()
        self.outbox.close()
