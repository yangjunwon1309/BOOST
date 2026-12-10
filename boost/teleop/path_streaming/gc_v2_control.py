"""Local GC plan contract and the PATH-side command gate."""

import hashlib
import json
from pathlib import Path
import uuid
import xml.etree.ElementTree as ET

import numpy as np
import yaml
import zmq

ROOT = Path(__file__).resolve().parents[3]
URDF = ROOT / "assets/robot/g1_29dof_with_dex1.urdf"
CONFIG = ROOT / "configs/teleop/gc_v2_real.yaml"
PERIOD_NS = 200_000_000
HANDOFF_NS = 90_000_000
RIGHT = slice(22, 29)
LEFT = slice(15, 22)
PLAN_SCHEMA = "path.gc_v2.plan.v1"
MOTION_PROFILES = ("conservative", "responsive")


def load_config(path, motion_profile="conservative"):
    config = yaml.safe_load(CONFIG.read_text())
    overrides = {}
    if Path(path) != CONFIG:
        overrides = yaml.safe_load(Path(path).read_text())
        config.update(overrides)
    if motion_profile == "responsive":
        for key, limit in (("max_velocity_rad_s", .60), ("max_acceleration_rad_s2", 6.0)):
            config[key] = overrides.get(key, limit)
    elif motion_profile != "conservative":
        raise ValueError(f"unknown motion profile: {motion_profile}")
    for key in ("plan_endpoint", "feedback_endpoint"):
        if not config[key].startswith("tcp://127.0.0.1:"):
            raise ValueError(f"{key} must bind to the Thor loopback interface")
    for key, limit in (("camera_max_age_ms", 100), ("camera_skew_ms", 60),
                       ("state_max_age_ms", 40), ("decision_deadline_ms", 200),
                       ("max_tracking_error_rad", .12),
                       ("max_velocity_rad_s", .60 if motion_profile == "responsive" else .35),
                       ("max_acceleration_rad_s2", 6. if motion_profile == "responsive" else 2.)):
        if not 0 < config[key] <= limit:
            raise ValueError(f"{key} must be positive and at most {limit}")
    if not .01 <= config["joint_margin_rad"] <= .1:
        raise ValueError("joint_margin_rad must be between .01 and .1")
    if not 0 < config["grip_close_rad"] < config["grip_open_rad"] < 5.4:
        raise ValueError("expected ordered Dex1 hysteresis thresholds within its stroke")
    if type(config["grip_confirm_decisions"]) is not int or config["grip_confirm_decisions"] < 2:
        raise ValueError("require at least two grip confirmations")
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
    return min(config["max_velocity_rad_s"] * .2 / 1.875,
               config["max_acceleration_rad_s2"] * .2**2 / (10 / np.sqrt(3)))


class PolicyGate:
    def __init__(self, context, config):
        self.config = config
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
        self.left = None
        self.base_q = None
        self.base_quat = None
        self.left_grip = False
        self.right_grip = False
        self.plan = None
        self.queued = None
        self.sequence = -1
        self.armed_ns = 0
        self.grip_candidate = None
        self.grip_count = 0
        self.last_publish_ns = 0
        self.fault = None
        self.ready = None

    def stop(self, reason):
        self.mode = "idle"
        self.session = None
        self.policy = None
        self.plan = self.queued = None
        self.fault = reason

    def arm(self, q, base_quat, now_ns, current_grips):
        ready = self.ready
        if ready is None or not 0 <= now_ns - ready["time_ns"] <= 200_000_000:
            raise ValueError("GC publisher is not ready or its configuration differs")
        policy = ready.get("policy", "gc")
        if policy not in ("gc", "bc"):
            raise ValueError("unsupported policy for PATH")
        if current_grips is None:
            current_grips = ready.get("hand_grips")
            if (not isinstance(current_grips, list) or len(current_grips) != 2
                    or any(type(bit) is not bool for bit in current_grips)):
                raise ValueError("waiting for fresh Dex1 open/close commands")
        self.anchor = q[RIGHT].copy()
        self.anchor_sequence = -1
        self.left = q[LEFT].copy()
        self.base_q = q[:15].copy()
        self.base_quat = np.asarray(base_quat).copy()
        self.left_grip, self.right_grip = current_grips
        self.plan = self.queued = None
        self.sequence = -1
        self.last_publish_ns = 0
        self.grip_candidate = None
        self.grip_count = 0
        self.armed_ns = now_ns
        self.session = uuid.uuid4().hex
        self.policy = policy
        self.mode = "policy"
        self.fault = None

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
        points = np.asarray(msg["q_right_rad"], dtype=float)
        grip = float(msg["grip_rad"])
        if start.shape != (7,) or points.shape != (5, 7) or not np.isfinite(np.r_[start, points.ravel(), grip]).all():
            raise ValueError("invalid plan values")
        end = points[-1]
        if np.any(np.r_[start[None], points] < self.lo) or np.any(np.r_[start[None], points] > self.hi):
            raise ValueError("plan outside joint margin")
        if np.max(np.abs(end - start)) > max_move(self.config) + 1e-8:
            raise ValueError("plan exceeds velocity or acceleration limit")
        if not np.allclose(points, make_points(start, end), atol=1e-8, rtol=0):
            raise ValueError("unexpected interpolation")
        if self.policy == "gc" and not (0 <= float(msg["ik_position_m"]) <= .001
                                       and 0 <= float(msg["ik_rotation_rad"]) <= np.deg2rad(.5)):
            raise ValueError("IK residual exceeds tolerance")
        reference = self.plan["end"] if self.plan else self.anchor
        if not np.allclose(reference, start, atol=1e-5, rtol=0):
            raise ValueError("plan does not match the PATH reference")
        self.sequence = seq
        return {"start": start, "end": end, "expires": expires, "grip": grip,
                "accepted_ns": now_ns, "sequence": seq}

    def _update_grip(self, grip):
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
        command = None
        if self.mode == "policy":
            try:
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
                candidate = self._decode(msg, now_ns)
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
                if self.plan is not None:
                    u = np.clip((now_ns - self.plan["start_ns"]) / PERIOD_NS, 0, 1)
                    right = self.plan["start"] + blend(u) * (self.plan["end"] - self.plan["start"])
                else:
                    timeout = self.last_publish_ns + HANDOFF_NS if self.last_publish_ns else self.armed_ns + 700_000_000
                    if now_ns > timeout:
                        raise ValueError("no fresh GC plan")
                    right = self.anchor
                tracking = np.r_[q[LEFT] - self.left, q[RIGHT] - right]
                if np.max(np.abs(tracking)) > self.config["max_tracking_error_rad"]:
                    raise ValueError("arms exceeded tracking error limit")
                if self.plan is not None or self.last_publish_ns:
                    command = q.copy()
                    command[LEFT], command[RIGHT] = self.left, right
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                self.stop(str(exc))
        send(self.outbox, {
            "mode": self.mode, "session": self.session, "fault": self.fault,
            "policy": self.policy,
            "time_ns": now_ns,
            "anchor": None if self.mode != "policy" else (
                self.plan["end"] if self.plan else self.anchor
            ).tolist(),
            "anchor_sequence": self.plan["sequence"] if self.plan else self.anchor_sequence,
            "left": self.left.tolist() if self.mode == "policy" else None,
            "moves_after_ns": self.plan["start_ns"] + PERIOD_NS if self.plan else now_ns,
            "grip": [self.left_grip, self.right_grip],
        })
        return command

    def close(self):
        self.inbox.close()
        self.outbox.close()
