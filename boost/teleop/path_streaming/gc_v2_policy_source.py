"""Run GC v2 on live G1 observations. Shadow mode is the default."""

import argparse
import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

import cv2
import lcm
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import zmq

from boost.io.path_transport.g1_direct_protocol import (
    ROBOT_STATE_CHANNEL, unpack_robot_state, validate_arm_smoothing_tau,
)
from boost.io.teleimager_config import load_teleimager_config
from boost.perception.image_graph_theia_t.embedding import _forward_batch, _prepare_image, _read_image_index, _safe_image_path
from boost.perception.policy_learning.gc_v2_inference import PolicyInference
from boost.perception.policy_learning.chunk_executor import ChunkExecutor, EXECUTOR_MODES, TrackTuning
from boost.perception.policy_learning.chunk_select import select_continuous
from boost.perception.policy_learning.decision_readout import DecisionReadout
from boost.perception.policy_learning.gray_real_bundle import verify_bundle
from boost.perception.policy_learning.gray_real_bundle_v3 import verify_bundle as verify_bundle_v3
from boost.perception.policy_learning.ik import G1Dex1Model
from boost.perception.policy_learning.v2_absolute import (
    absolute_pose_errors, rotation6_to_matrix, transform_from_absolute,
)
from boost.perception.policy_learning.v3_head import head_view_bgr
from .gc_v2_control import (
    CONFIG, LEFT, MOTION_PROFILES, PLAN_SCHEMA, RAW_TIMEOUT_NS, RIGHT, ROOT, URDF, config_id, load_config,
    make_points, max_direct_move, max_move, receive, right_limits, send, socket_latest,
)
from .gc_v2_workspace import Workspace
from .empty_grasp_recovery import (
    DRAG_MAX_M, DRAG_MIN_M, DRAG_STATES, DragPlan, EmptyGraspRecovery, GraspSupport, HoldBand, RecoveryConfig, Sample,
)
from .grasp_guard_capture import GraspGuardCapture
from .graph_reentry import GraphReentry, PLAN_TIMEOUT_S, default_stability
from .graph_state import POOLED_FILE, PooledLog, PTransform, state_record
from .support_reentry import SupportReentry, default_support
from .parcel_drag_vision import HeadProjection, ParcelDragObserver
from .real_policy_episodes import PolicyEpisodeRecorder

CAMERAS = ("head_camera", "right_wrist_camera")
TICK_NS = 40_000_000
FAST_TRACK_TICK_NS = 20_000_000
FAST_TRACK_REACH_MM = 17.
GC_POLICIES = ("gc", "gc_abs", "gc_v3")
RAW_GC_TRACK = ("gc_v3", "track", "raw")
RAW_GC_TRACK_FLOW_HZ = 6.25
RAW_GC_TRACK_FLOW_TICKS = {5.: 5, 6.25: 4, 8.33: 3}
DATA_ROOT = Path(os.environ.get("BOOST_EVAL_DATA", "/home/url/data/boost"))


class Measurements:
    def __init__(self, lcm_url, state_channel, interface, raw=False):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_

        self.bus = lcm.LCM(lcm_url)
        subscription = self.bus.subscribe(state_channel, self.on_robot)
        subscription.set_queue_capacity(1)
        self.robot = None
        self.raw = raw
        self.hands = {}
        self.commands = {}
        self.stop = threading.Event()
        self.subscribers = []
        ChannelFactoryInitialize(0, interface)
        for side in ("left", "right"):
            for key, target, msg_type in (
                ("state", self.hands, MotorStates_), ("cmd", self.commands, MotorCmds_)
            ):
                subscriber = ChannelSubscriber(f"rt/dex1/{side}/{key}", msg_type)
                subscriber.Init(self.hand_callback(target, side, key), 1)
                self.subscribers.append(subscriber)
        self.thread = threading.Thread(target=self.read_robot, daemon=True)
        self.thread.start()

    def on_robot(self, _channel, data):
        try:
            state = unpack_robot_state(data)
        except ValueError:
            return
        if self.robot and state.lowstate_sequence == self.robot[1].lowstate_sequence:
            return
        state_values = (state.q, state.dq) if self.raw else (state.q, state.dq, state.base_quat_wxyz, state.base_gyro)
        if not np.isfinite(np.concatenate(state_values)).all():
            return
        self.robot = time.monotonic_ns(), state

    def read_robot(self):
        while not self.stop.is_set():
            self.bus.handle_timeout(20)

    @staticmethod
    def hand_callback(target, side, key):
        def callback(msg):
            try:
                motor = (msg.states if key == "state" else msg.cmds)[0]
                values = (float(motor.q), float(motor.dq)) if key == "state" else (float(motor.q),)
                if np.isfinite(values).all():
                    target[side] = time.monotonic_ns(), values
            except (AttributeError, IndexError, TypeError, ValueError):
                pass
        return callback

    def close(self):
        self.stop.set()
        self.thread.join(timeout=.2)
        for subscriber in self.subscribers:
            subscriber.Close()


class CameraClocks:
    """Periodically align remote monotonic capture stamps to Thor monotonic time."""

    def __init__(self, hosts):
        self.hosts = hosts
        self.offsets = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.refresh, daemon=True)
        self.thread.start()

    def refresh(self):
        from teleimager.clock_sync import calibrate_camera_clock

        remote_hosts = set(self.hosts.values()) - {"localhost", "127.0.0.1"}
        while not self.stop.is_set():
            for host in remote_hosts:
                wall_mono_offset = time.time_ns() - time.monotonic_ns()
                try:
                    sample = calibrate_camera_clock(host, samples=5, timeout_ms=650)
                    if sample.uncertainty_us > 20_000:
                        raise ValueError(f"clock uncertainty {sample.uncertainty_us} us")
                    if abs(time.time_ns() - time.monotonic_ns() - wall_mono_offset) > 2_000_000:
                        raise ValueError("Thor wall clock changed during sync")
                    offset = sample.client_wall_time_us * 1000 - wall_mono_offset - sample.server_monotonic_time_ns
                    wall_offset = offset + sample.server_monotonic_time_ns - sample.server_wall_time_us * 1000
                    self.offsets[host] = offset, wall_offset, sample.uncertainty_us * 1000, time.monotonic_ns()
                except (RuntimeError, ValueError) as exc:
                    self.offsets.pop(host, None)
                    print(f"[GC] {host} clock: {exc}", flush=True)
            self.stop.wait(15)

    def map(self, name, frame, now_ns):
        host = self.hosts[name]
        if host in {"localhost", "127.0.0.1"}:
            return frame.capture_monotonic_time_ns, 0
        offset, _, uncertainty, _ = self.sync(host, now_ns)
        return frame.capture_monotonic_time_ns + offset, uncertainty

    def sync(self, host, now_ns):
        sync = self.offsets.get(host)
        if not sync or now_ns - sync[3] > 25_000_000_000:
            raise ValueError(f"clock unavailable for {host}")
        return sync

    def robot_stamp(self, message, now_ns):
        # GST1's G1 bridge timestamp is Unix microseconds from the same PC2
        # which serves the right wrist. TIM2 itself carries a monotonic stamp.
        _, wall_offset, uncertainty, _ = self.sync(self.hosts["right_wrist_camera"], now_ns)
        return message.timestamp_us * 1000 + wall_offset, uncertainty

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)


class FramePairUnavailable(ValueError):
    """Both feeds are fresh but no pair fits the synchronization limit yet."""


class StaleInput(ValueError):
    pass


class CameraFrameBuffer:
    def __init__(self):
        self.frames = {name: deque(maxlen=8) for name in CAMERAS}
        self.lock = threading.Lock()

    def append(self, name, frame):
        with self.lock:
            frames = self.frames[name]
            if frames and (frame.sequence < frames[-1].sequence
                           or frame.capture_monotonic_time_ns < frames[-1].capture_monotonic_time_ns):
                frames.clear()
            frames.append(frame)

    def snapshot(self):
        with self.lock:
            return tuple(tuple(self.frames[name]) for name in CAMERAS)


def match_camera_frames(buffers, clocks, cfg, previous_sequences, now):
    raw = cfg.get("raw", False)
    max_age_ns = int(cfg["camera_max_age_ms"] * 1e6)
    max_skew_ns = int(cfg["camera_skew_ms"] * 1e6)
    candidates = []
    for name, frames, old_seq in zip(CAMERAS, buffers, previous_sequences, strict=True):
        if not frames:
            raise ValueError(f"waiting for {name} TIM2")
        if frames[-1].sequence < old_seq:
            raise ValueError(f"{name} camera feed restarted")
        if raw and now - frames[-1].receive_monotonic_ns > max_age_ns:
            raise StaleInput(f"{name} TIM2 receive age {(now - frames[-1].receive_monotonic_ns) / 1e6:.1f} ms")
        fresh = []
        mapped_ages = []
        for frame in frames:
            if frame.sequence < old_seq or not 0 <= now - frame.receive_monotonic_ns <= max_age_ns:
                continue
            stamp, uncertainty = clocks.map(name, frame, now)
            age = now - stamp
            mapped_ages.append(age)
            if -uncertainty <= age <= max_age_ns - uncertainty:
                fresh.append((frame, stamp, uncertainty, age))
        if not fresh:
            if raw and mapped_ages and min(mapped_ages) > max_age_ns:
                raise StaleInput(f"{name} TIM2 capture age {min(mapped_ages) / 1e6:.1f} ms")
            raise ValueError(f"{name} camera missing or stale")
        candidates.append(fresh)
    pairs = [(head, wrist) for head in candidates[0] for wrist in candidates[1]
             if abs(head[1] - wrist[1]) + head[2] + wrist[2] <= max_skew_ns]
    if not pairs:
        latest_skew = abs(candidates[0][-1][1] - candidates[1][-1][1]) / 1e6
        raise FramePairUnavailable(f"waiting for aligned cameras (latest skew {latest_skew:.1f} ms)")
    head, wrist = max(pairs, key=lambda pair: (
        abs(pair[0][1] - pair[1][1]) + pair[0][2] + pair[1][2] <= 40_000_000,
        min(pair[0][1], pair[1][1]), -abs(pair[0][1] - pair[1][1])
    ))
    return [head[0], wrist[0]], [head[3] / 1e6, wrist[3] / 1e6], abs(head[1] - wrist[1]) / 1e6


def measured_snapshot(measurements, clocks, cfg, camera_buffer=None):
    robot = measurements.robot
    hand = measurements.hands.get("right")
    command = measurements.commands.get("right")
    buffers = camera_buffer.snapshot() if camera_buffer is not None else None
    now = time.monotonic_ns()
    max_state = cfg["state_max_age_ms"] * 1e6
    raw = cfg.get("raw", False)
    state_ages = {}
    for label, item in (("G1", robot), ("right Dex1", hand), ("right Dex1 command", command)):
        if item is not None:
            state_ages[label] = (now - item[0]) / 1e6
            if raw and now - item[0] > max_state:
                raise StaleInput(f"{label} receive age {state_ages[label]:.1f} ms")
        if item is None or not 0 <= now - item[0] <= max_state:
            raise ValueError(f"{label} missing or stale")
    robot_stamp, uncertainty = clocks.robot_stamp(robot[1], now)
    if raw and now - robot_stamp > max_state:
        raise StaleInput(f"G1 bridge timestamp age {(now - robot_stamp) / 1e6:.1f} ms")
    if not -uncertainty <= now - robot_stamp <= max_state - uncertainty:
        raise ValueError("G1 bridge timestamp outside freshness limit")
    state_ages["G1 bridge"] = (now - robot_stamp) / 1e6
    return now, robot[1], hand[1], command[1][0], state_ages, buffers


def snapshot(measurements, camera_buffer, clocks, cfg, previous_sequences):
    now, robot, hand, applied, state_ages, buffers = measured_snapshot(measurements, clocks, cfg, camera_buffer)
    frames, ages, skew_ms = match_camera_frames(buffers, clocks, cfg, previous_sequences, now)
    return now, robot, hand, applied, frames, ages, skew_ms, state_ages


class ObservationFeed:
    def __init__(self, measurements, cameras, clocks, config):
        self.args = measurements, cameras, clocks, config
        self.samples = ()
        self.error = ValueError("waiting for observations")
        self.invalid_since_ns = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.collect, daemon=True)
        self.thread.start()

    def collect(self):
        cached = deque(maxlen=6)
        sequences = [-1, -1]
        deadline = time.monotonic_ns()
        while not self.stop.is_set():
            try:
                observation = snapshot(*self.args, sequences)
                sequences = [frame.sequence for frame in observation[4]]
                if cached and observation[0] - cached[-1][0] > 65_000_000:
                    cached.clear()
                cached.append(observation)
                with self.lock:
                    self.samples = tuple(cached)
                    self.error = None
            except ValueError as exc:
                cached.clear()
                temporary = isinstance(exc, FramePairUnavailable)
                if not temporary:
                    sequences = [-1, -1]
                with self.lock:
                    self.samples = ()
                    self.error = exc
                    if not temporary:
                        self.invalid_since_ns = time.monotonic_ns()
            deadline = max(deadline + TICK_NS, time.monotonic_ns())
            self.stop.wait(max(0, (deadline - time.monotonic_ns()) / 1e9))

    def latest(self):
        with self.lock:
            return self.samples, self.error, self.invalid_since_ns

    def close(self):
        self.stop.set()
        self.thread.join(timeout=.2)


def proprio(robot, hand, transform):
    return np.r_[robot.q[RIGHT], robot.dq[RIGHT], robot.q[12:15], hand,
                 transform[:3, 3], transform[:3, :2].T.reshape(6)].astype(np.float32)


def image_pair(frames, rotation):
    images = [frame.bgr for frame in frames]
    if any(image is None for image in images):
        raise ValueError("invalid TIM2 JPEG")
    if rotation == 180:
        images[0] = cv2.rotate(images[0], cv2.ROTATE_180)
    prepared = [_prepare_image(image, camera) for image, camera in zip(images, ("head", "right_wrist"), strict=True)]
    if any(image is None for image in prepared):
        raise ValueError("unexpected camera dimensions")
    return prepared


def readout_pooled_pair(frames, rotation, encoder):
    head_bgr = frames[0].bgr
    if rotation == 180:
        head_bgr = cv2.rotate(head_bgr, cv2.ROTATE_180)
    head_tiny = _prepare_image(head_bgr, "head")
    wrist_tiny = _prepare_image(frames[1].bgr, "right_wrist")
    if head_tiny is None or wrist_tiny is None:
        raise ValueError("invalid head/right-wrist image dimensions for readout")
    return _forward_batch(encoder, [head_tiny, wrist_tiny])


def reentry_feature(frames, rotation, encoder, readout):
    pooled = readout_pooled_pair(frames, rotation, encoder)
    return pooled, readout._align_feature(pooled)


def paired_capture_ns(stamp, ages):
    return stamp - round(max(ages) * 1e6)


class OpenStateCapture:
    def __init__(self, mode, ptransform, binary, pad_offset, log):
        self.mode, self.ptransform, self.binary, self.pad_offset = mode, ptransform, binary, pad_offset
        self.log = log
        self.pending = self.job = None

    def opened(self, session, stamp):
        self.pending = (session, stamp)

    def failed(self, key, sample, exc):
        self.pending = None
        self.log({"type": "grasp_guard_open_state_error", "session": key[0], "obs_ns": sample.t,
                  "t_open_done": key[1], "error": str(exc)})

    def finish(self, key, features, capture_ns, sample, q29, pose):
        if self.pending != key:
            return None
        pooled, a = features
        try:
            record = state_record(pooled, a, self.ptransform, self.binary, sample.q, sample.dq, q29, pose,
                                  self.pad_offset, capture_ns)
        except (ValueError, RuntimeError, ArithmeticError, OSError) as exc:
            self.failed(key, sample, exc)
            return None
        self.pending = None
        self.log({"type": "grasp_guard_open_state", "session": key[0], "obs_ns": sample.t,
                  "t_open_done": key[1], "mode": self.mode, "graph_state": record})
        return record

    def tick(self, session, sample, history, q29, pose, worker, feature_inputs, *, planning):
        if self.pending is not None and self.pending[0] != session:
            self.pending = None
        if self.job is not None and self.job[1].done():
            key, future, capture_ns = self.job
            self.job = None
            if self.pending == key:
                try:
                    self.finish(key, future.result(), capture_ns, sample, q29, pose)
                except (ValueError, RuntimeError, ArithmeticError, OSError) as exc:
                    self.failed(key, sample, exc)
        if self.pending is None or self.job is not None or planning:
            return
        for stamp, _, _, _, frames, ages, *_ in history:
            capture_ns = paired_capture_ns(stamp, ages)
            if capture_ns > self.pending[1]:
                self.job = self.pending, worker.submit(reentry_feature, frames, *feature_inputs), capture_ns
                return


def advance_graph_reentry(job, recovery, planner, worker, session, sample, history, q29, pose, feature_inputs,
                          open_capture=None):
    key = session, recovery.plan_since
    if job is not None and job[1].done():
        key_sent, future, capture_ns = job
        job = None
        active = recovery.state == "PLAN" and key_sent == key
        if active or (open_capture is not None and key_sent[0] == session and open_capture.pending == key_sent):
            evidence = {"vision_obs_ns": capture_ns}
            try:
                features = future.result()
                graph_state = (open_capture.finish(key_sent, features, capture_ns, sample, q29, pose)
                               if open_capture is not None else None)
                if not active:
                    return None
                _, a = features
                evidence["a"] = a.tolist()
                if graph_state is not None:
                    evidence["graph_state"] = graph_state
                if recovery.config.reentry == "support":
                    if graph_state is None:
                        recovery.plan_failed(sample, "no_graph_state", evidence)
                        return None
                    plan, info = planner.plan(graph_state, q29, pose)
                else:
                    plan, info = planner.plan(a, sample.q, q29, pose)
            except (ValueError, RuntimeError, ArithmeticError, OSError) as exc:
                if active:
                    if recovery.config.reentry == "support":
                        recovery.plan_failed(sample, "feature_or_plan_failed", evidence | {"error": str(exc)})
                    else:
                        recovery.plan_failed(sample, f"graph planning failed: {exc}", evidence)
                return None
            if time.monotonic_ns() - recovery.plan_since >= PLAN_TIMEOUT_S * 1e9:
                timeout_info = ({"live": plan.live if plan is not None else info.get("live")}
                                if recovery.config.reentry == "support" else {})
                recovery.plan_failed(sample, "plan_timeout", evidence | timeout_info)
            elif plan is None:
                diagnostics = {k: v for k, v in info.items() if k != "reason"} if recovery.config.reentry == "support" else {}
                recovery.plan_failed(sample, info["reason"], evidence | diagnostics)
            else:
                recovery.enter_back_target(sample, plan.target_q7, evidence | plan.summary())
            return None
    if job is None and recovery.state == "PLAN" and history:
        stamp, _, _, _, frames, ages, *_ = history[-1]
        # Both images must have been captured after the gripper opened.
        capture_ns = paired_capture_ns(stamp, ages)
        if capture_ns > recovery.plan_since:
            future = worker.submit(reentry_feature, frames, *feature_inputs)
            job = key, future, capture_ns
    return job


def predict_continuous_chunk(inference, state, previous, valid, select_input, noise):
    eps, prev, source_ns, pad_offset = select_input
    initial = np.concatenate((np.zeros((1, 50), dtype=np.float32), noise * eps))
    condition = np.repeat(state[None], len(initial), axis=0)

    started = time.perf_counter()
    batch = inference.sample_v3(condition, previous, valid, initial=initial)
    zero_chunk, samples = batch[0], batch[1:]
    prev_chunk, dt_s = (None, 0.) if prev is None else (prev[0], (source_ns - prev[1]) / 1e9)
    info = select_continuous(samples, zero_chunk, prev_chunk, dt_s, pad_offset)
    info["select_ms"] = (time.perf_counter() - started) * 1000.
    index = info["index"]
    info["J_sel_mm"] = info["score_mm"][index] if info["mode"] == "continuity" else None
    info["score_mm"] = [round(score, 3) for score in info["score_mm"]]
    info["zero_chunk"] = zero_chunk.tolist()
    return samples[index], info


class LivePolicyVision:
    def __init__(self, inference, rotation, preview_path, chunk_select_noise=1.0):
        self.inference = inference
        self.rotation = rotation
        self.preview_path = preview_path
        self.chunk_select_noise = chunk_select_noise
        self.key = None
        self.encoded = None

    def predict(self, frames, measured, previous, valid, vision_epoch, readout_engine=None, select_input=None):
        started = time.monotonic_ns()
        key = (vision_epoch, tuple((frame.sequence, frame.capture_monotonic_time_ns) for frame in frames))
        if key != self.key:
            if self.inference.is_v3:
                head_bgr = frames[0].bgr
                if self.rotation == 180:
                    head_bgr = cv2.rotate(head_bgr, cv2.ROTATE_180)
                head_rgb = head_view_bgr(head_bgr)
                wrist_rgb = _prepare_image(frames[1].bgr, "right_wrist")
                if wrist_rgb is None:
                    raise ValueError("invalid right-wrist camera dimensions")
                if self.key is None or self.key[0] != vision_epoch:
                    padding = wrist_rgb.shape[0] - head_rgb.shape[0]
                    head_preview = cv2.copyMakeBorder(head_rgb, padding // 2, padding - padding // 2,
                                                      0, 0, cv2.BORDER_CONSTANT)
                    preview = cv2.cvtColor(np.hstack((head_preview, wrist_rgb)), cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(self.preview_path), preview)
                self.encoded = self.inference.encode_v3(head_rgb, wrist_rgb)
            else:
                images = image_pair(frames, self.rotation)
                if self.key is None or self.key[0] != vision_epoch:
                    preview = np.hstack([cv2.cvtColor(image, cv2.COLOR_RGB2BGR) for image in images])
                    cv2.imwrite(str(self.preview_path), preview)
                self.encoded = self.inference.encode(images)
            self.key = key
        encode_ms = (time.monotonic_ns() - started) / 1e6
        state = self.inference.state(self.encoded, measured)
        select_info = None
        if select_input is None:
            action = self.inference.predict(state, previous, valid)
        else:
            action, select_info = predict_continuous_chunk(
                self.inference, state, previous, valid, select_input, self.chunk_select_noise,
            )
        pooled = align = error = None
        readout_prep_ms = 0.
        if readout_engine is not None:
            started = time.perf_counter()
            try:
                pooled = readout_pooled_pair(frames, self.rotation, self.inference.encoder)
                align = readout_engine._align_feature(pooled)
            except Exception as exc:
                error = str(exc)
            readout_prep_ms = (time.perf_counter() - started) * 1000.
        return state, action, encode_ms, pooled, align, error, readout_prep_ms, select_info


def policy_history(kin, history, history_floor, gc, ee, applied_grip):
    previous = np.zeros(7, dtype=np.float32)
    valid = gc and len(history) == 6 and history[0][0] >= history_floor
    if valid:
        delta = np.linalg.inv(kin.forward(history[0][1].q)) @ ee
        previous[:] = np.r_[delta[:3, 3], Rotation.from_matrix(delta[:3, :3]).as_rotvec(), applied_grip]
    return previous, valid


def waypoint_poll_ns(policy, executor, motion_profile, track_hz=None):
    if (policy, executor, motion_profile) == RAW_GC_TRACK and track_hz != 25:
        return FAST_TRACK_TICK_NS
    return TICK_NS


def policy_flow_hz(policy, executor, motion_profile, flow_hz=None):
    if (policy, executor, motion_profile) == RAW_GC_TRACK:
        selected = RAW_GC_TRACK_FLOW_HZ if flow_hz is None else flow_hz
        return 1e9 / (TICK_NS * RAW_GC_TRACK_FLOW_TICKS[selected])
    return 5. if policy in GC_POLICIES else 25.


def current_hand_grips(measurements, now_ns, max_age_ns=TICK_NS):
    grips = []
    for side in ("left", "right"):
        hand = measurements.hands.get(side)
        command = measurements.commands.get(side)
        if any(item is None or not 0 <= now_ns - item[0] <= max_age_ns for item in (hand, command)):
            return None
        position = command[1][0]
        if abs(position) <= .05:
            grips.append(True)
        elif abs(position - 5.4) <= .05:
            grips.append(False)
        else:
            return None
    return grips


def check_collector_age(now_ns, obs_ns, raw):
    age_ns = now_ns - obs_ns
    if raw and age_ns > RAW_TIMEOUT_NS:
        raise StaleInput(f"observation collector stalled ({age_ns / 1e6:.1f} ms)")
    if not raw and age_ns > 60_000_000:
        raise ValueError("observation collector stalled")


def report_raw_rejection(publisher, log, session, now, error, input_ages, *, emit_fault=True):
    if emit_fault and session and isinstance(error, StaleInput):
        send(publisher, {"session": session, "fault": str(error)})
    log({"type": "reject", "time_ns": now, "session": session,
         "reason": str(error), "input_age_ms": input_ages})


def make_workspace(kin, cfg, publish):
    if cfg.get("raw", False):
        return None
    return Workspace(kin, cfg["workspace"]) if publish or cfg["workspace"] else None


def finite_float(value):
    return float(value) if np.isfinite(value) else None


def raw_target(target_q, lo, hi, elapsed_ms, deadline_ms):
    if target_q.shape != (7,) or not np.isfinite(target_q).all():
        raise ValueError("non-finite or malformed arm target")
    return np.clip(target_q, lo, hi), elapsed_ms <= deadline_ms


class PolicyArmSmoothing:
    """Select the G1 LPF on open-hand approaches and keep it out of release/return."""

    def __init__(self, base_tau, approach_tau):
        self.base_tau = base_tau
        self.approach_tau = approach_tau
        self.approaching = True

    def select(self, *, closing, hand_open, close_ahead=False, recovery=False, grip_override=None):
        if self.approach_tau is None or recovery:
            return "base", self.base_tau
        if grip_override is not None:
            if grip_override:
                self.approaching = False
            return "base", self.base_tau
        if closing:
            self.approaching = False
        elif hand_open and close_ahead:
            self.approaching = True
        if self.approaching and hand_open:
            return "approach", self.approach_tau
        return "base", self.base_tau


def guard_tick_record(recovery, sample, session, seq, published, pad_error):
    return {
        "type": "grasp_guard", "session": session, "state": recovery.state, "obs_ns": sample.t,
        "since_close_s": (sample.t - recovery.close_ns) / 1e9 if recovery.close_ns is not None else None,
        "q": sample.q, "dq": sample.dq, "grip_q_dq": [sample.q, sample.dq],
        "hand_age_ms": sample.hand_age_ms, "applied_grip_rad": sample.applied,
        "path_close": bool(sample.path_close), "response": recovery.response_ns is not None,
        "still_s": recovery.still_duration(sample.t), "seq": seq, "published": published,
        "joint_error_rad": (float(np.max(np.abs(sample.arm_q7 - recovery.target)))
                            if recovery.target is not None else None),
        "pad_error_mm": pad_error, "camera_ns": sample.camera_ns,
    }


def planar_drag_plan(action, threshold, kin, q, hand_pose, offset, lo, hi, recovery_config):
    poses = transform_from_absolute(action)
    pads = poses[:, :3, 3] + poses[:, :3, :3] @ offset
    hand_pad = hand_pose[:3, 3] + hand_pose[:3, :3] @ offset
    start = q[RIGHT].copy()
    if not np.all((start >= lo) & (start <= hi)):
        return None, "start_outside_joint_margin"
    nearest = int(np.argmin(np.linalg.norm(pads - hand_pad, axis=1)))
    if action[nearest, 9] >= threshold:
        return None, "nearest_waypoint_open"
    if np.linalg.norm(pads[nearest] - hand_pad) > .045:
        return None, "nearest_waypoint_over_45_mm"
    candidates = []
    reason = "insufficient_planar_travel"
    for k in range(nearest + 1, len(action)):
        delta = pads[k] - hand_pad
        if action[k, 9] >= threshold:
            reason = "plan_opens_before_planar_travel"
            break
        if abs(delta[2]) > .028:
            reason = "plan_lifts_over_28_mm"
            break
        distance = float(np.linalg.norm(delta[:2]))
        if distance < recovery_config.drag_min_plan_m:
            continue
        direction = delta[:2] / distance
        if candidates and np.dot(direction, candidates[0][1]) < .8:
            break
        candidates.append((distance, direction))
    if not candidates:
        return None, reason
    if recovery_config.drag_release_fraction > 0.:
        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    for distance, direction in candidates:
        move = min(distance, DRAG_MAX_M)
        target = hand_pose.copy()
        target[:2, 3] += direction * move
        solution = kin.ik_right_arm(q, target)
        end = np.asarray(solution.q_arm7, dtype=float)
        span = float(np.max(np.abs(end - start)))
        if (solution.failed or not np.isfinite(end).all() or not np.all((end >= lo) & (end <= hi))
                or span > .28):
            continue
        # Quintic peak velocity and acceleration bounds for the probe.
        duration = max(1.875 * move / .06, 1.875 * span / .35, np.sqrt(5.774 * span / 2.), .40)
        return DragPlan(start, end.copy(), move, duration), None
    return None, "probe_ik_or_joint_limit"


def log_policy_readout(engine, inference, noise, record, t_s, pose, state, previous, valid, action, pooled, align,
                       prep_ms, log):
    started = time.perf_counter()
    decision_index, obs = record["decision_index"], record["obs_ns"]
    executor_k = record.get("executor_k")
    try:
        noise_sampler = None
        if noise:
            def noise_sampler(seed, count):
                generator = torch.Generator(device=inference.device)
                generator.manual_seed(int(seed))
                initial = torch.randn((count, 50), generator=generator, device=inference.device, dtype=torch.float32)
                states = np.repeat(state[None, :], count, axis=0)
                previous_batch = np.repeat(previous[None, :], count, axis=0)
                valid_batch = np.full(count, float(bool(valid)), dtype=np.float32)
                return inference.sample_v3(states, previous_batch, valid_batch, initial=initial)

        value, _ = engine.step(t_s=t_s, action_chunk=action, current_hand_pose=pose, h=state[:128],
                               pooled_pair=pooled, noise_sampler=noise_sampler, executor_k=executor_k,
                               align_feature=align)
        value["readout_ms"] = prep_ms + (time.perf_counter() - started) * 1000.
        line = engine.format_line(value)
        if executor_k is not None:
            skipped_ks = record["skipped_ks"]
            value.update(executor_k=executor_k, skipped_ks=skipped_ks)
            target_u = value["target_graph_exec"]["u_p50"]
            target_text = f"{target_u:.2f}" if target_u is not None else "—"
            line += f" | exec=k{executor_k}({record['executor_mode']}) skipped={list(skipped_ks)} tgt(k) u={target_text}"
        if "guard_state" in record:
            line += f" guard={record['guard_state']}"
        log({"type": "decision_readout", "decision_index": decision_index, "obs_ns": obs, "readout": value})
        print(line, flush=True)
        return value["readout_ms"]
    except Exception as exc:
        log({"type": "decision_readout_error", "decision_index": decision_index, "obs_ns": obs, "error": str(exc)})
        print(f"[GC] decision readout error: {exc}", flush=True)
        return None


def run_live(args, cfg, inference, kin, workspace, log, log_dir):
    from teleop.utils.recording_image_client import RecordingImageClient

    recovery = (EmptyGraspRecovery(args.recovery_config, args.grasp_support, args.hold_band)
                if args.grasp_support is not None and args.publish else None)
    context = zmq.Context.instance()
    gc = inference.policy in GC_POLICIES
    raw = cfg.get("raw", False)
    direct = cfg["direct_updates"]
    flow_hz = policy_flow_hz(inference.policy, args.executor, args.motion_profile, args.flow_hz)
    decision_period_ns = round(1e9 / flow_hz)
    poll_ns = waypoint_poll_ns(inference.policy, args.executor, args.motion_profile, args.track_hz)
    fast_track = poll_ns == FAST_TRACK_TICK_NS
    track_tuning = TrackTuning(args.grip_threshold) if fast_track else None
    camera_cfg, hosts, _, _ = load_teleimager_config(args.relay_config, CAMERAS)
    for camera in CAMERAS:
        if not camera_cfg.get(camera, {}).get("enable_recording_zmq"):
            raise ValueError(f"enable TIM2 recording frames for {camera}")
    with ExitStack() as stack:
        binary = stack.enter_context(PooledLog(log_dir))
        ptransform = getattr(args, "ptransform", None)
        camera_buffer = CameraFrameBuffer()
        cameras = RecordingImageClient(
            hosts, camera_cfg, cameras=CAMERAS, decode_cameras=CAMERAS,
            frame_callback=camera_buffer.append, subscriber_hwm=4,
        )
        stack.callback(cameras.close)
        clocks = CameraClocks(hosts)
        stack.callback(clocks.close)
        measurements = Measurements(args.lcm_url, args.state_channel, args.dds_interface, raw)
        stack.callback(measurements.close)
        observations = ObservationFeed(measurements, camera_buffer, clocks, cfg)
        stack.callback(observations.close)
        publisher = feedback_socket = episodes = None
        if args.publish:
            publisher = socket_latest(context, zmq.PUB, cfg["plan_endpoint"])
            stack.callback(publisher.close)
            feedback_socket = socket_latest(context, zmq.SUB, cfg["feedback_endpoint"])
            stack.callback(feedback_socket.close)
        print(f"[{inference.policy.upper()}] {'PATH proposal' if args.publish else 'shadow'}; "
              f"{inference.checkpoint}; cameras={hosts}", flush=True)
        if (inference.policy, args.executor, args.motion_profile) == RAW_GC_TRACK:
            print(f"[GC] Flow {round(flow_hz, 2):g} Hz ({decision_period_ns / 1e6:g} ms), "
                  f"waypoint checks {1e9 / poll_ns:g} Hz", flush=True)
        if args.arm_smoothing_tau is not None:
            print(f"[GC] Requested G1 arm LPF tau={args.arm_smoothing_tau:g}s", flush=True)
        if args.approach_arm_smoothing_tau is not None:
            print(f"[GC] Requested approach G1 arm LPF tau={args.approach_arm_smoothing_tau:g}s", flush=True)
        # Warm CUDA before collecting deadlines.
        if inference.is_v3:
            warm_features = inference.encode_v3(np.zeros((192, 256, 3), np.uint8),
                                                np.zeros((224, 224, 3), np.uint8))
            warm_state = inference.state(warm_features, np.zeros(28, np.float32))
            inference.predict(warm_state, np.zeros(7, np.float32), False)
        else:
            inference.encode([np.zeros((224, 224, 3), np.uint8)] * 2)
            inference.predict(np.zeros(156, np.float32), np.zeros(7, np.float32), False)
        vision = LivePolicyVision(inference, args.head_rotation, log_dir / "policy_input_head_right_wrist.png",
                                  args.chunk_select_noise)
        select_rng = np.random.default_rng(args.chunk_select_seed) if args.chunk_select == "continuity" else None
        reentry = getattr(args, "graph_reentry", None)
        readout_engine = getattr(args, "decision_readout", None)
        open_capture = (OpenStateCapture(recovery.config.reentry, ptransform, binary, args.pad_offset, log)
                        if recovery is not None and readout_engine is not None else None)
        worker = (stack.enter_context(ThreadPoolExecutor(max_workers=1))
                  if fast_track or reentry is not None or open_capture is not None else None)
        reentry_job = None
        flow_job = None
        readout_job = None
        policy_epoch = vision_epoch = 0
        last_track_sequence = None
        latest_feedback = None
        smoothing = PolicyArmSmoothing(args.arm_smoothing_tau, args.approach_arm_smoothing_tau)
        use_arm_lpf_override = args.publish and (
            smoothing.base_tau is not None or smoothing.approach_tau is not None
        )
        last_path_status = None
        last_session = None
        session_began_ns = 0
        readout_clock_start_ns = time.monotonic_ns()
        seq = attempts = 0
        next_decision_ns = 0
        latest_error = None
        last_status = 0
        next_tick = time.monotonic_ns()
        lo, hi = right_limits()
        lo += cfg["joint_margin_rad"]
        hi -= cfg["joint_margin_rad"]
        ready_until_ns = 0
        last_sensor_fault_ns = 0
        dex1_summary = ""
        if recovery is not None:
            def guard_view(frames, q_s, camera_ns):
                pooled = readout_pooled_pair(frames, args.head_rotation, inference.encoder)
                align = readout_engine._align_feature(pooled)
                return {"view_source": "align", "camera_ns": camera_ns, "a": np.round(align, 4).tolist(),
                        "tau": recovery.support.config["tau"], "tau_hold": recovery.support.config["tau_hold"],
                        "graph_state": state_record(pooled, align, ptransform, binary, q_s, None, None, None,
                                                    args.pad_offset, camera_ns),
                        **{kind: recovery.support.evaluate(align, q_s, kind) for kind in ("hold", "approach")}}

            guard_capture = GraspGuardCapture(log_dir / "guard_frames", guard_view, log)
            if fast_track:
                capture_events = []
                capture_job = None
                capture_pending = False
                capture_history_ns = None

                def update_capture(events, history, *, flush=False):
                    for event_session, event in events:
                        guard_capture.add(event_session, event)
                    guard_capture.update(history, flush=flush)
                    return bool(guard_capture.pending)

                def flush_capture():
                    worker.submit(update_capture, capture_events, (), flush=True).result()

                stack.callback(flush_capture)
            else:
                stack.callback(guard_capture.update, (), flush=True)
        readout_every = int(args.readout_every) if readout_engine is not None else 0
        readout_slow_count = 0
        next_readout_ns = 0
        executor = None
        active_chunk_ns = None
        active_decision_index = None
        recovery_session = None
        rate_ns = time.monotonic_ns()
        loop_ticks = track_checks = policy_requests = 0
        drag_observer = None
        if recovery is not None and recovery.config.parcel_drag:
            projectors = [HeadProjection(kin, ROOT / "configs/perception", args.head_rotation, args.pad_offset, eye)
                          for eye in ("head_camera", "head_camera_right")]
            drag_observer = ParcelDragObserver(projectors)
            stack.callback(drag_observer.close)
        if args.publish:
            episodes = PolicyEpisodeRecorder(log_dir, CAMERAS, camera_buffer.snapshot,
                                             clocks.map, args.head_rotation)
            stack.callback(episodes.close)
        while True:
            if fast_track:
                now = time.monotonic_ns()
                if next_tick > now:
                    time.sleep((next_tick - now) / 1e9)
                elif now - next_tick >= poll_ns:
                    next_tick = now
            next_tick += poll_ns
            loop_ticks += 1
            packet = receive(feedback_socket) if feedback_socket is not None else None
            if packet is not None:
                latest_feedback = packet
            now = time.monotonic_ns()
            feedback_age_ns = RAW_TIMEOUT_NS if raw else 90_000_000
            feedback = latest_feedback if latest_feedback and 0 <= now - latest_feedback["time_ns"] <= feedback_age_ns else None
            session = feedback["session"] if feedback is not None and feedback["mode"] == "policy" else None
            if episodes is not None and feedback is not None and packet is not None:
                episodes.observe(feedback, now)
            if args.publish:
                path_status = (feedback["mode"], feedback["fault"], session) if feedback else ("offline", None, None)
                if path_status != last_path_status:
                    log({"type": "path_status", "time_ns": now, "mode": path_status[0],
                         "fault": path_status[1], "session": session})
                    description = f"[GC] PATH {path_status[0]}"
                    if path_status[1]:
                        description += f": {path_status[1]}"
                    print(description, flush=True)
                    last_path_status = path_status
            if session != last_session:
                last_session = session
                session_began_ns = now
                smoothing.approaching = session is None or not feedback["grip"][1]
                next_decision_ns = 0
                executor = None
                active_chunk_ns = None
                policy_epoch += 1
                last_track_sequence = None
            if recovery is not None:
                if session and session != recovery_session:
                    recovery.reset()
                    recovery_session = session
                elif session is None and recovery.state != "RUN":
                    recovery.stop(now, "PATH feedback lost during grasp recovery")
            input_ages = None
            readout_duration = None
            history = ()
            try:
                if session and feedback.get("policy", "gc") != inference.policy:
                    raise ValueError("PATH policy differs from the running inference server")
                history, sensor_error, last_invalid_ns = observations.latest()
                if not raw and session and last_invalid_ns >= session_began_ns and last_invalid_ns > last_sensor_fault_ns:
                    last_sensor_fault_ns = last_invalid_ns
                    raise ValueError(str(sensor_error or "an observation was lost during GC control"))
                proprio_only = (sensor_error is not None and session is not None
                                and recovery is not None and recovery.state != "RUN")
                if sensor_error and not proprio_only:
                    raise sensor_error
                if not raw and session and feedback["anchor"] is None:
                    raise FramePairUnavailable("waiting for a valid PATH joint reference")
                if proprio_only:
                    obs, robot, hand, applied_grip, state_ages, _ = measured_snapshot(measurements, clocks, cfg)
                    now = time.monotonic_ns()
                    frames, ages, skew = [], [], None
                elif fast_track:
                    vision_ns, _, _, _, frames, ages, skew, _ = history[-1]
                    obs, robot, hand, applied_grip, state_ages, _ = measured_snapshot(measurements, clocks, cfg)
                    now = time.monotonic_ns()
                    check_collector_age(now, vision_ns, raw)
                    ages = [age + (obs - vision_ns) / 1e6 for age in ages]
                else:
                    obs, robot, hand, applied_grip, frames, ages, skew, state_ages = history[-1]
                if use_arm_lpf_override:
                    if not robot.arm_lpf_override_supported:
                        raise ValueError("G1 bridge does not advertise arm LPF override. Update and restart the G1 stack.")
                    if feedback is None or not feedback.get("arm_lpf_override_supported"):
                        raise ValueError("Waiting for PATH bridge with raw arm LPF override support")
                input_ages = {**state_ages, **dict(zip(CAMERAS, ages)), "collector": (now - obs) / 1e6}
                check_collector_age(now, obs, raw)
                if feedback:
                    grip_goal = "close" if feedback["grip"][1] else "open"
                    dex1_summary = f" right_grip={grip_goal} dex1_cmd={applied_grip:.2f} dex1_q={hand[0]:.2f}"
                sequences = [frame.sequence for frame in frames]
                recovery_command = None
                guard_sample = None
                pad_error = None
                recovery_enabled = recovery is not None and session is not None
                if recovery_enabled:
                    ee = kin.forward(robot.q)
                    pad = ee[:3, 3] + ee[:3, :3] @ args.pad_offset
                    guard_sample = Sample(
                        obs, hand[0], hand[1], state_ages["right Dex1"] + input_ages["collector"],
                        applied_grip, feedback["grip"][1], robot.q[RIGHT], pad,
                        obs - int(max(ages) * 1e6) if ages else None,
                    )
                    if recovery.target is not None and recovery.state != "RUN":
                        q_target = robot.q.copy()
                        q_target[RIGHT] = recovery.target
                        pose_target = kin.forward(q_target)
                        pad_error = float(np.linalg.norm(pose_target[:3, 3] +
                                                        pose_target[:3, :3] @ args.pad_offset - pad) * 1000.)
                    resume_before = recovery.resume_ns
                    if feedback.get("grip_override") is not None and recovery.state != "RUN":
                        recovery.stop(obs, "operator grip override during recovery")
                    if drag_observer is not None:
                        drag_key = (session, recovery.close_ns)
                        head_sample = None
                        if recovery.state in DRAG_STATES:
                            if max(state_ages["G1"], state_ages["G1 bridge"], state_ages["right Dex1 command"]) > 100.:
                                recovery.stop(obs, "G1/Dex1 state stale during parcel drag")
                            if history:
                                image_obs, image_robot, _, _, image_frames, image_ages, *_ = history[-1]
                                stamp = image_obs - round(image_ages[0] * 1e6)
                                head_sample = (image_frames[0], stamp, image_robot.q)
                            else:
                                head_frames = camera_buffer.snapshot()[0]
                                if head_frames:
                                    frame = head_frames[-1]
                                    try:
                                        stamp, _ = clocks.map(CAMERAS[0], frame, now)
                                        if 0 <= obs - stamp <= 60_000_000:
                                            head_sample = (frame, stamp, robot.q)
                                    except ValueError:
                                        pass
                        evidence = drag_observer.poll(drag_key, recovery.state, head_sample, now)
                        if evidence is not None:
                            recovery.observe_drag(evidence)
                    was_opening = recovery.state == "OPEN"
                    recovery_command = recovery.step(guard_sample, pad_error_mm=pad_error)
                    if open_capture is not None and was_opening and recovery.state in ("BACK", "PLAN", "RUN"):
                        open_capture.opened(session, obs)
                    if reentry is not None:
                        reentry_job = advance_graph_reentry(
                            reentry_job, recovery, reentry, worker, session, guard_sample,
                            () if proprio_only else history, robot.q, ee,
                            (args.head_rotation, inference.encoder, readout_engine), open_capture,
                        )
                        recovery_command = recovery.command()
                    if open_capture is not None:
                        open_capture.tick(session, guard_sample, () if proprio_only else history, robot.q, ee,
                                          worker, (args.head_rotation, inference.encoder, readout_engine),
                                          planning=recovery.state == "PLAN" or reentry_job is not None)
                    if recovery.resume_ns != resume_before:
                        executor = None
                        active_chunk_ns = None
                        smoothing.approaching = True
                        policy_epoch += 1
                        vision_epoch += 1
                        next_decision_ns = 0
                    if recovery_command is not None and recovery_command.fault:
                        ready_until_ns = 0
                        latest_error = recovery_command.fault
                        send(publisher, {"session": session, "fault": recovery_command.fault})
                        record = guard_tick_record(recovery, guard_sample, session, None, False, pad_error)
                        record["g1_q"] = robot.q.tolist()
                        log(record)
                guard_stop = recovery_enabled and recovery.state == "STOP"
                policy_allowed = not recovery_enabled or recovery.state == "RUN"
                drag_wait = (recovery_enabled and recovery.state == "DRAG_WAIT"
                             and drag_observer is not None and drag_observer.reference is not None)
                flow_allowed = policy_allowed or drag_wait
                due = (policy_allowed and not proprio_only and obs >= next_decision_ns
                       and (not session or obs >= session_began_ns))
                flow_source_ns = obs
                pooled_pair = align_feature = readout_error = None
                select_fields = {}
                readout_prep_ms = 0.
                if fast_track:
                    due = False
                    if flow_job is not None and flow_job[0].done():
                        future, job_epoch, job_vision, previous, valid = flow_job
                        flow_job = None
                        if job_epoch == policy_epoch and flow_allowed and not proprio_only:
                            flow_source_ns, _, _, _, flow_frames, flow_ages, flow_skew, _ = job_vision
                            check_collector_age(now, flow_source_ns, raw)
                            (state, action, encode_ms, pooled_pair, align_feature, readout_error,
                             readout_prep_ms, select_info) = future.result()
                            if select_info is not None:
                                select_fields = {"chunk_select": select_info}
                            due = True
                    if (not due and flow_job is None and flow_allowed and not proprio_only
                            and history[-1][0] >= max(next_decision_ns, session_began_ns,
                                                     recovery.since if drag_wait else 0,
                                                     (recovery.resume_ns or 0) if recovery_enabled else 0)):
                        source_ns, source_robot, source_hand, source_grip, source_frames, *_ = history[-1]
                        source_ee = kin.forward(source_robot.q)
                        history_floor = session_began_ns
                        if recovery_enabled and recovery.resume_ns is not None:
                            history_floor = max(history_floor, recovery.resume_ns)
                        previous, valid = policy_history(kin, history, history_floor, gc, source_ee, source_grip)
                        need_readout = recovery_enabled or (readout_every > 0 and source_ns >= next_readout_ns)
                        select_input = None
                        if select_rng is not None:
                            eps = select_rng.standard_normal((args.chunk_select_n, 50)).astype(np.float32)
                            prev = None
                            if executor is not None and executor.chunk is not None:
                                prev = executor.chunk.copy(), active_chunk_ns
                            select_input = eps, prev, source_ns, args.pad_offset
                        future = worker.submit(
                            vision.predict, source_frames, proprio(source_robot, source_hand, source_ee),
                            previous, valid, vision_epoch,
                            readout_engine if need_readout and not drag_wait else None,
                            select_input,
                        )
                        flow_job = future, policy_epoch, history[-1], previous, valid
                        next_decision_ns = source_ns + decision_period_ns - 2_000_000
                        policy_requests += 1
                if due and drag_wait:
                    due = False
                    if flow_source_ns >= recovery.since:
                        plan, reason = planar_drag_plan(
                            action, args.grip_threshold, kin, robot.q, ee, args.pad_offset, lo, hi, recovery.config,
                        )
                        if plan is None:
                            recovery.finish_drag(guard_sample, "no_safe_planar_waypoint", plan_detail=reason)
                        else:
                            recovery.begin_drag(guard_sample, plan)
                        recovery_command = recovery.command()
                        guard_stop = recovery.state == "STOP"
                selected = None
                if not recovery_enabled and (due or (executor is not None and args.executor == "track")):
                    ee = kin.forward(robot.q)
                if policy_allowed and not proprio_only and not due and executor is not None and args.executor == "track":
                    if not fast_track or robot.lowstate_sequence != last_track_sequence:
                        last_track_sequence = robot.lowstate_sequence
                        track_checks += 1
                        selected = executor.tick(robot.q, ee, kin.ik_right_arm)
                if not guard_stop and (due or selected is not None or recovery_command is not None):
                    if due:
                        if not fast_track:
                            next_decision_ns = obs + decision_period_ns - 2_000_000
                            history_floor = session_began_ns if session else 0
                            if recovery_enabled and recovery.resume_ns is not None:
                                history_floor = max(history_floor, recovery.resume_ns)
                            previous, valid = policy_history(kin, history, history_floor, gc, ee, applied_grip)
                            state, action, encode_ms, *_ = vision.predict(
                                frames, proprio(robot, hand, ee), previous, valid, vision_epoch,
                            )
                        if inference.is_v3 and policy_allowed:
                            if executor is None:
                                executor = ChunkExecutor(args.executor, args.pad_offset, args.reach_mm / 1000.,
                                                         track_tuning=track_tuning)
                            selected = executor.new_plan(action, robot.q, kin.ik_right_arm, T_hand_now=ee)
                            last_track_sequence = robot.lowstate_sequence
                            track_checks += int(fast_track)
                            if selected is None:
                                log({"type": "executor_hold", "obs_ns": obs, "session": session,
                                     "decision_index": attempts, "executor_k": None,
                                     "reason": executor.replan_status,
                                     "ik_failed": executor.replan_status == "ik_failed",
                                     "skipped_ks": executor.skipped_ks, "retained_executor_k": executor.k,
                                     "vision_obs_ns": flow_source_ns, "g1_q": robot.q.tolist(),
                                     "chunk": action.tolist(), **select_fields})
                                attempts += 1
                                if args.max_decisions and attempts >= args.max_decisions:
                                    return
                                continue
                            active_chunk_ns = flow_source_ns
                            active_decision_index = attempts
                    solution = None
                    if selected is not None:
                        solution = selected.ik_solution
                    elif inference.policy == "gc_abs":
                        solution = kin.ik_right_arm(robot.q, transform_from_absolute(action))
                    elif gc and due and recovery_command is None:
                        delta = np.eye(4)
                        delta[:3, :3] = Rotation.from_rotvec(action[3:6]).as_matrix()
                        delta[:3, 3] = action[:3]
                        solution = kin.ik_right_arm(robot.q, ee @ delta)
                    if recovery_command is not None:
                        target_q = recovery_command.arm
                    else:
                        target_q = solution.q_arm7 if solution is not None else action[:7]
                    ik_failed = bool(solution.failed) if solution is not None else None
                    if not raw and session is not None:
                        start = np.asarray(feedback["anchor"])
                        left = np.asarray(feedback["left"])
                    else:
                        start, left = robot.q[RIGHT], robot.q[LEFT]
                    if raw:
                        elapsed_ms = (time.monotonic_ns() - (flow_source_ns if due else obs)) / 1e6
                        end, eligible = raw_target(target_q, lo, hi, elapsed_ms, cfg["decision_deadline_ms"])
                        factor = 1.
                    else:
                        limit = max_direct_move(cfg, inference.policy) if direct else max_move(cfg)
                        change = target_q - start
                        factor = min(1., limit / max(np.max(np.abs(change)), 1e-8))
                        end = np.clip(start + factor * change, lo, hi)
                    if direct and not raw:
                        # Stay inside the tracking envelope from the measured pose.
                        # A scalar reduction keeps the path on the verified line.
                        bounded = end - start
                        envelope = cfg["max_tracking_error_rad"] * .85
                        available = envelope - np.sign(bounded) * (start - robot.q[RIGHT])
                        active = np.abs(bounded) > 1e-9
                        tracking_scale = (min(1., max(0., np.min(available[active] / np.abs(bounded[active]))))
                                          if np.any(active) else 1.)
                        end = start + tracking_scale * bounded
                        factor *= tracking_scale
                    points = end[None, :] if direct else make_points(start, end)
                    if workspace is not None:
                        workspace.check(robot.q, left, start, end)
                    if not raw:
                        elapsed_ms = (time.monotonic_ns() - obs) / 1e6
                        eligible = (not ik_failed and elapsed_ms <= cfg["decision_deadline_ms"]
                                    and np.all(start >= lo) and np.all(start <= hi))
                    ik_fields = {
                        "ik_failed": ik_failed, "ik_position_m": finite_float(solution.position_error_m),
                        "ik_rotation_rad": finite_float(solution.rotation_error_rad), "ik_q": target_q.tolist(),
                    } if solution is not None else {}
                    executor_fields = ({"executor_k": selected.k, "skipped_ks": selected.skipped_ks}
                                       if selected is not None else {})
                    if recovery_command is not None:
                        grip = 0. if recovery_command.close else 5.4
                    else:
                        grip = selected.grip_rad if selected is not None else float(action[-1])
                    grip_fields = ({"grip_rad": grip, "right_grip": grip < args.grip_threshold}
                                   if raw else {"grip_rad": float(np.clip(grip, 0, 5.4))})
                    decision_record = {
                        "type": "decision" if due else "executor_tick",
                        "decision_index": attempts if due else active_decision_index,
                        **(select_fields if due else {}),
                        **({"vision_obs_ns": flow_source_ns} if fast_track and due else {}),
                        **({"published": False, "guard_state": recovery.state} if recovery_enabled else {}),
                        "obs_ns": obs, "session": session, "policy": inference.policy,
                        "sequences": [frame.sequence for frame in flow_frames] if fast_track and due else sequences,
                        "camera_age_ms": ([age + (obs - flow_source_ns) / 1e6 for age in flow_ages]
                                          if fast_track and due else ages),
                        "camera_skew_ms": flow_skew if fast_track and due else skew,
                        "input_age_ms": input_ages,
                        "g1_q": robot.q.tolist(), "grip_q_dq": hand, "applied_grip_rad": applied_grip,
                        **({"state": state.tolist(), "mprev": int(valid), "previous": previous.tolist(),
                            ("chunk" if inference.is_v3 else "goal" if inference.policy == "gc_abs" else "z" if gc else "action"): action.tolist()}
                           if due else {}),
                        **ik_fields, "target_q": target_q.tolist(), "motion_scale": factor,
                        "limited_q": end.tolist(), "encoder_ms": encode_ms if due else None, "elapsed_ms": elapsed_ms,
                        "plan_q": points.tolist(), "path_grip": feedback["grip"] if feedback else None,
                        "eligible": bool(eligible),
                        **grip_fields, **executor_fields,
                    }
                    attempts += int(due)
                    if raw and not eligible:
                        log(decision_record)
                        raise ValueError(f"decision deadline exceeded ({elapsed_ms:.1f} ms)")
                    if session and not eligible:
                        log(decision_record)
                        raise ValueError("IK, joint margin or inference deadline rejected the plan")
                    if eligible:
                        ready_until_ns = obs + int(cfg["decision_deadline_ms"] * 1e6)
                    else:
                        ready_until_ns = 0
                    if session:
                        _, sensor_error, last_invalid_ns = observations.latest()
                        if not raw and last_invalid_ns >= session_began_ns and last_invalid_ns > last_sensor_fault_ns:
                            last_sensor_fault_ns = last_invalid_ns
                            log(decision_record)
                            raise ValueError(str(sensor_error or "observation lost during inference"))
                        if sensor_error and not proprio_only:
                            log(decision_record)
                            raise sensor_error
                        lpf_record = {}
                        tau = None
                        if use_arm_lpf_override:
                            close_ahead = (selected is not None and executor is not None
                                           and bool(np.any(executor.chunk[selected.k + 1:, 9] < args.grip_threshold)))
                            phase, tau = smoothing.select(
                                closing=grip_fields["right_grip"],
                                hand_open=not feedback["grip"][1] and hand[0] >= args.grip_threshold,
                                close_ahead=close_ahead, recovery=recovery_command is not None,
                                grip_override=feedback.get("grip_override"),
                            )
                            lpf_record = {"arm_lpf_phase": phase, "arm_smoothing_tau": tau}
                            decision_record.update(lpf_record)
                        seq += 1
                        send(publisher, {
                            "schema": PLAN_SCHEMA, "session": session, "sequence": seq, "policy": inference.policy,
                            "anchor_sequence": feedback.get("anchor_sequence", -1),
                            "obs_ns": obs, "expires_ns": ready_until_ns, "start_q": start.tolist(),
                            **({"target_q": end.tolist()} if direct else {"q_right_rad": points.tolist()}),
                            **grip_fields,
                            **({"arm_smoothing_tau": tau} if tau is not None else {}),
                            **ik_fields, **executor_fields,
                            **({"guard_state": recovery.state} if recovery_enabled else {}),
                        })
                        if fast_track or recovery_enabled:
                            decision_record["published"] = True
                        if recovery_enabled and recovery_command is None:
                            q_at_target = robot.q.copy()
                            q_at_target[RIGHT] = end
                            target_pose = kin.forward(q_at_target)
                            target_pad = target_pose[:3, 3] + target_pose[:3, :3] @ args.pad_offset
                            if feedback.get("grip_override") is None:
                                close_before = recovery.close_ns
                                recovery.on_published(obs, grip_fields["right_grip"], end, {
                                    "q": hand[0], "pad_error_mm": float(np.linalg.norm(target_pad - guard_sample.pad) * 1000.),
                                    "decision_index": decision_record["decision_index"],
                                })
                                if recovery.close_ns != close_before:
                                    policy_epoch += 1
                        if recovery_enabled and recovery_command is not None:
                            q_at_target = robot.q.copy()
                            q_at_target[RIGHT] = end
                            target_pose = kin.forward(q_at_target)
                            target_pad = target_pose[:3, 3] + target_pose[:3, :3] @ args.pad_offset
                            guard_error = float(np.linalg.norm(target_pad - guard_sample.pad) * 1000.)
                            guard_log = guard_tick_record(recovery, guard_sample, session, seq, True, guard_error)
                            guard_log.update({"g1_q": robot.q.tolist(), "limited_q": end.tolist(),
                                              "right_grip": recovery_command.close,
                                              "grip_rad": grip_fields["grip_rad"], **lpf_record})
                            log(guard_log)
                    # The fast path prepares pooled features on the worker. The legacy path does it here.
                    readout_due = (due and readout_engine is not None and readout_every > 0
                                   and inference.is_v3 and obs >= next_readout_ns)
                    if readout_error is not None and due:
                        log({"type": "decision_readout_error", "obs_ns": obs,
                             "decision_index": decision_record["decision_index"], "error": readout_error})
                    if not fast_track and (readout_due or (recovery_enabled and due)):
                        started = time.perf_counter()
                        try:
                            pooled_pair = readout_pooled_pair(frames, args.head_rotation, inference.encoder)
                            if recovery_enabled:
                                align_feature = readout_engine._align_feature(pooled_pair)
                        except Exception as exc:
                            log({"type": "decision_readout_error", "obs_ns": obs,
                                 "decision_index": decision_record["decision_index"], "error": str(exc)})
                        readout_prep_ms = (time.perf_counter() - started) * 1000.
                    if recovery_enabled:
                        if due:
                            approach = recovery.support.evaluate(align_feature, hand[0], "approach")
                            hold = recovery.support.evaluate(align_feature, hand[0], "hold")
                            decision_record.update({"guard_support": {"approach": approach, "hold": hold},
                                                    "a": np.round(align_feature, 4).tolist()
                                                    if align_feature is not None else None})
                            if decision_record["published"]:
                                recovery.record_decision({
                                    "t": obs, "arm_q7": robot.q[RIGHT].copy(), "pad": guard_sample.pad,
                                    "q": hand[0], "right_grip": grip_fields["right_grip"],
                                    "decision_index": decision_record["decision_index"],
                                    "approach_support": approach["rows"] > 0 if align_feature is not None else None,
                                })
                    if due and pooled_pair is not None:
                        try:
                            a_for_log = align_feature
                            if a_for_log is None and readout_engine is not None:
                                a_for_log = readout_engine._align_feature(pooled_pair)
                            capture_ns = (paired_capture_ns(flow_source_ns, flow_ages) if fast_track
                                          else paired_capture_ns(obs, ages))
                            decision_record["graph_state"] = state_record(
                                pooled_pair, a_for_log, ptransform, binary, *hand, robot.q, ee, args.pad_offset, capture_ns,
                            )
                        except (ValueError, RuntimeError, ArithmeticError, OSError) as exc:
                            log({"type": "graph_state_error", "session": session, "obs_ns": obs, "error": str(exc)})
                    if due or selected is not None:
                        log(decision_record)
                    if readout_due and pooled_pair is not None and readout_job is None:
                        readout_args = (
                            readout_engine, inference, args.readout_noise == "on",
                            {**decision_record, "executor_mode": args.executor},
                            (flow_source_ns - readout_clock_start_ns) / 1e9, ee, state, previous, valid, action,
                            pooled_pair, align_feature, readout_prep_ms, log,
                        )
                        if fast_track:
                            readout_job = worker.submit(log_policy_readout, *readout_args)
                        else:
                            readout_duration = log_policy_readout(*readout_args)
                        next_readout_ns = obs + 200_000_000 * readout_every
                    latest_error = None
                if publisher is not None and session is None and time.monotonic_ns() <= ready_until_ns:
                    send(publisher, {
                        "ready": True, "config_id": config_id(cfg), "time_ns": obs, "policy": inference.policy,
                        "hand_grips": current_hand_grips(measurements, time.monotonic_ns(), RAW_TIMEOUT_NS if raw else TICK_NS),
                    })
            except FramePairUnavailable as exc:
                policy_epoch += 1
                if session and recovery is not None and recovery.state != "RUN":
                    recovery.stop(now, str(exc))
                    send(publisher, {"session": session, "fault": recovery.fault})
                executor = None
                active_chunk_ns = None
                ready_until_ns = 0
                if raw:
                    guard_fault = recovery.fault if session and recovery is not None else None
                    report_raw_rejection(publisher, log, session, now, exc, input_ages, emit_fault=not guard_fault)
                    latest_error = guard_fault or str(exc)
                else:
                    next_decision_ns = 0
                    if str(exc) != latest_error:
                        latest_error = str(exc)
                        log({"type": "camera_pair_wait", "time_ns": now, "session": session, "reason": latest_error})
            except Exception as exc:
                policy_epoch += 1
                if session and recovery is not None and recovery.state != "RUN":
                    recovery.stop(now, str(exc))
                    send(publisher, {"session": session, "fault": recovery.fault})
                executor = None
                active_chunk_ns = None
                ready_until_ns = 0
                if raw:
                    guard_fault = recovery.fault if session and recovery is not None else None
                    report_raw_rejection(publisher, log, session, now, exc, input_ages, emit_fault=not guard_fault)
                    latest_error = guard_fault or str(exc)
                else:
                    if not isinstance(exc, (ValueError, RuntimeError, ArithmeticError)):
                        raise
                    if session:
                        send(publisher, {"session": session, "fault": str(exc)})
                    if str(exc) != latest_error:
                        latest_error = str(exc)
                        log({"type": "reject", "time_ns": now, "session": session, "reason": latest_error})
            finally:
                if recovery is not None:
                    for event in recovery.drain_events():
                        if event["type"] == "grasp_guard_classify":
                            if fast_track:
                                capture_events.append((session, event))
                            else:
                                guard_capture.add(session, event)
                            continue
                        log({"session": session, **event})
                        if event["type"] == "grasp_guard_transition":
                            limit = recovery.config.retries
                            print(f"[GUARD] {event['from']}→{event['state']} {event['reason']} "
                                  f"(retry {event['retries_used']}/{limit if limit is not None else 'unlimited'})",
                                  flush=True)
                        elif event["type"] == "grasp_guard_back":
                            print(f"[GUARD] BACK {event.get('decision_index', 'none')} "
                                  f"approach={event.get('approach_support')} T={event.get('duration_s')}", flush=True)
                        elif event["type"] == "grasp_guard_drag":
                            detail = event["plan_detail"]
                            print(f"[GUARD] drag {event['reason']}{' (' + detail + ')' if detail else ''}",
                                  flush=True)
                    if fast_track:
                        if capture_job is not None and capture_job.done():
                            capture_pending = capture_job.result()
                            capture_job = None
                        history_ns = history[-1][0] if history else None
                        if capture_job is None and (capture_events or (capture_pending and history_ns != capture_history_ns)):
                            capture_job = worker.submit(update_capture, capture_events, history)
                            capture_events = []
                            capture_history_ns = history_ns
                    else:
                        guard_capture.update(history)
            if readout_job is not None and readout_job.done():
                readout_duration = readout_job.result()
                readout_job = None
            if readout_duration is not None and readout_duration > 80.0:
                readout_slow_count += 1
                if readout_slow_count >= 5:
                    readout_every *= 2
                    readout_slow_count = 0
                    print(f"[decision readout] readout_ms exceeded 80 ms five times; "
                          f"readout-every increased to {readout_every}", flush=True)
                    log({"type": "readout_rate_limited", "obs_ns": now, "readout_every": readout_every})
                    next_readout_ns = now + 200_000_000 * readout_every
            if fast_track and now - rate_ns >= 1_000_000_000:
                duration = (now - rate_ns) / 1e9
                log({"type": "track_rate", "time_ns": now, "session": session, "loop_hz": loop_ticks / duration,
                     "checks_hz": track_checks / duration, "flow_requests_hz": policy_requests / duration})
                rate_ns = now
                loop_ticks = track_checks = policy_requests = 0
            if now - last_status >= 1_000_000_000:
                print(f"[{inference.policy.upper()}] decisions={attempts} session={session or '-'} "
                      f"status={latest_error or 'observing'}{dex1_summary if feedback and not latest_error else ''}",
                      flush=True)
                last_status = now
            if args.max_decisions and attempts >= args.max_decisions:
                return
            if not fast_track:
                sleep_ns = next_tick - time.monotonic_ns()
                if sleep_ns > 0:
                    time.sleep(sleep_ns / 1e9)
                elif sleep_ns < -poll_ns:
                    next_tick = time.monotonic_ns()


def verify_recorded(args, inference, log_dir):
    """Recreate four archived observations in live two-image batches."""
    identity = json.loads(args.verify_recorded.read_text())
    data = DATA_ROOT / "path_wrist_experiments" / f"box_parcel_{args.dataset}"
    jpegtran = args.input / "preflight_tools/local/usr/bin/jpegtran"
    gray = args.dataset == "gray"
    if gray and not jpegtran.is_file():
        jpegtran = Path(shutil.which("jpegtran") or DATA_ROOT / "boost_eval_in/preflight_tools/local/usr/bin/jpegtran")
    results = []
    if gray:
        if len(identity["rows"]) != 4 or len({row["global_row"] for row in identity["rows"]}) != 4:
            raise ValueError("Gray identity must contain four distinct held-out rows")
    else:
        with np.load(args.input / "policy_v2/data/rows.npz") as rows:
            states, raw, previous, valid = (rows[k] for k in ("states", "state_raw", "zhat_raw", "mprev"))
    from boost.perception.image_graph_theia_t.embedding import _read_image_index
    for row in identity["rows"]:
        trial = data / row["trial"]
        index = _read_image_index(trial / "images_index.csv")
        images = []
        image_matches = {}
        for camera, sequence in row["exact_training_sequences"].items():
            entry = next(x for x in index[camera] if int(x["frame_sequence"]) == sequence)
            path = trial / entry["image_file"]
            if gray:
                payload = path.read_bytes()
                expected = row["training_image_sha256"][camera]
                if camera == "head" and hashlib.sha256(payload).hexdigest() != expected:
                    payload = subprocess.check_output([str(jpegtran), "-rotate", "180", "-perfect", "-copy", "all", str(path)])
                image_matches[camera] = hashlib.sha256(payload).hexdigest() == expected
            else:
                payload = (subprocess.check_output([str(jpegtran), "-rotate", "180", "-perfect", str(path)])
                           if camera == "head" else path.read_bytes())
            images.append((camera, _prepare_image(cv2.imdecode(
                np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR
            ), camera)))
        by_camera = dict(images)
        features = inference.encode([by_camera[c] for c in ("head", "right_wrist")])
        i = row["global_row"]
        if gray:
            saved = row["reference"]
            ref_state, raw_proprio, history = (np.asarray(saved[k], dtype=np.float32)
                                               for k in ("state", "proprio", "previous"))
            has_history = bool(saved["valid"])
        else:
            ref_state, raw_proprio, history, has_history = states[i], raw[i, 128:], previous[i], bool(valid[i])
        actual = inference.state(features, raw_proprio)
        pred = inference.predict(actual, history, has_history)
        reference = inference.predict(ref_state, history, has_history)
        diff = np.abs(actual - ref_state)
        result = {
            "pair": row["pair"], "max_state": float(diff.max()),
            "block_max": [float(x.max()) for x in (diff[:64], diff[64:128], diff[128:])],
            "grip_delta_rad": float(abs(reference[-1] - pred[-1])),
        }
        if gray:
            result.update(trial=row["trial"], global_row=i, training_jpeg_sha256_match=image_matches)
        if inference.policy == "gc_abs":
            ref_goal, pred_goal = map(transform_from_absolute, (reference, pred))
            rotation = Rotation.from_matrix(ref_goal[:3, :3].T @ pred_goal[:3, :3])
            result.update(goal_position_mm=float(np.linalg.norm(ref_goal[:3, 3] - pred_goal[:3, 3]) * 1000),
                          goal_rotation_deg=float(np.rad2deg(rotation.magnitude())))
        elif inference.policy == "gc":
            rotation = Rotation.from_rotvec(reference[3:6]).inv() * Rotation.from_rotvec(pred[3:6])
            result.update(goal_position_mm=float(np.linalg.norm(reference[:3] - pred[:3]) * 1000),
                          goal_rotation_deg=float(np.rad2deg(rotation.magnitude())))
        else:
            result["arm_delta_rad"] = float(np.max(np.abs(reference[:7] - pred[:7])))
        results.append(result)
    limits = {"max_state": .05}
    if inference.policy in ("gc", "gc_abs"):
        limits.update(goal_position_mm=1., goal_rotation_deg=.5)
    else:
        limits.update(arm_delta_rad=.005, grip_delta_rad=.01)
    passed = all(all(r[key] <= limit for key, limit in limits.items()) for r in results)
    report = {"passed": passed, "rows": results}
    (log_dir / "recorded_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit("Recorded observation equivalence failed")


def recorded_executor_targets(args, kin, action, proprioception):
    # Only waist and right-arm joints affect FK of the right hand in pelvis coordinates.
    q = np.zeros(29, dtype=np.float64)
    q[12:15] = proprioception[14:17]
    q[RIGHT] = proprioception[:7]
    pose = kin.forward(q)
    results = {}
    for mode in EXECUTOR_MODES:
        executor = ChunkExecutor(mode, args.pad_offset, args.reach_mm / 1000.)
        target = executor.new_plan(action, q, kin.ik_right_arm, T_hand_now=pose)
        results[mode] = {
            "executor_k": target.k if target else None,
            "skipped_ks": executor.skipped_ks,
            "ik_failed": target is None or bool(target.ik_solution.failed),
            "ik_position_mm": (finite_float(target.ik_solution.position_error_m * 1000.)
                               if target else None),
            "ik_rotation_deg": (finite_float(np.degrees(target.ik_solution.rotation_error_rad))
                                if target else None),
        }
    return results


def verify_recorded_v3(args, inference, log_dir):
    identity = json.loads(args.verify_recorded.read_text(encoding="utf-8"))
    if len(identity.get("rows", [])) != 4:
        raise ValueError("Gray v3 identity must contain four held-out rows")
    configured = os.environ.get("BOOST_GRAY_DATA_ROOT")
    candidates = [Path(configured)] if configured else []
    candidates.extend((Path("/home/url/data/boost/box_parcel_gray"),
                       Path("/media/yjw/Extreme SSD/box_parcel_gray")))
    data_root = next((path for path in candidates if path and path.is_dir()), None)
    if data_root is None:
        raise FileNotFoundError("Gray dataset not found; set BOOST_GRAY_DATA_ROOT to its trial directory")
    jpegtran = shutil.which("jpegtran") or "/home/url/data/boost/boost_eval_in/preflight_tools/local/usr/bin/jpegtran"
    from boost.perception.image_graph_theia_t.embedding import _read_image_index

    kin = G1Dex1Model()
    results = []
    for row in identity["rows"]:
        trial_dir = data_root / row["trial"]
        entries = _read_image_index(trial_dir / "images_index.csv")
        images = {}
        input_sha_matches = {}
        for camera in ("head", "right_wrist"):
            sequence = int(row["exact_training_sequences"][camera])
            entry = next(item for item in entries[camera] if int(item["frame_sequence"]) == sequence)
            path = trial_dir / entry["image_file"]
            payload = path.read_bytes()
            expected = row["training_image_sha256"][camera]
            if hashlib.sha256(payload).hexdigest() != expected and camera == "head":
                rotated = subprocess.check_output([jpegtran, "-rotate", "180", "-perfect", "-copy", "all", str(path)])
                if hashlib.sha256(rotated).hexdigest() == expected:
                    payload = rotated
            input_sha_matches[camera] = hashlib.sha256(payload).hexdigest() == expected
            if not input_sha_matches[camera]:
                raise ValueError(f"identity image SHA256 mismatch: {row['trial']}/{camera}/{sequence}")
            decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError(f"cannot decode identity image: {row['trial']}/{camera}/{sequence}")
            if camera == "head":
                images[camera] = head_view_bgr(decoded)
            else:
                images[camera] = _prepare_image(decoded, "right_wrist")
        if images["right_wrist"] is None:
            raise ValueError("identity right-wrist image has unexpected dimensions")
        features = inference.encode_v3(images["head"], images["right_wrist"])
        reference = row["reference"]
        state = inference.state(features, np.asarray(reference["proprio"], dtype=np.float32))
        predicted = inference.predict(state, np.asarray(reference["previous"], dtype=np.float32),
                                      bool(reference["valid"]))
        expected = np.asarray(row["baseline_output"][inference.policy], dtype=np.float32).reshape(5, 10)
        pos, rot = absolute_pose_errors(predicted[0], expected[0, :3], expected[0, 3:9])
        result = {
            "trial": row["trial"], "global_row": int(row["global_row"]),
            "training_image_sha256_match": input_sha_matches,
            "waypoint1_position_mm": float(pos), "waypoint1_rotation_deg": float(rot),
            "waypoint1_grip_abs_error_rad": float(abs(predicted[0, 9] - expected[0, 9])),
            "executor_targets": recorded_executor_targets(args, kin, predicted, reference["proprio"]),
        }
        results.append(result)
    passed = all(item["waypoint1_position_mm"] <= 1.0 and
                 item["waypoint1_rotation_deg"] <= 0.5 and
                 item["waypoint1_grip_abs_error_rad"] <= 0.01 for item in results)
    report = {"passed": passed, "policy": inference.policy, "rows": results,
              "limits": {"position_mm": 1.0, "rotation_deg": 0.5, "grip_rad": 0.01}}
    (log_dir / "recorded_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise SystemExit("Gray v3 recorded input equivalence failed")


def readout_identity_frames(identity_row, data_root, jpegtran):
    trial_name = str(identity_row["trial"])
    trial_dir = data_root / trial_name
    image_entries = _read_image_index(trial_dir / "images_index.csv")
    prepared = {}
    for camera in ("head", "right_wrist"):
        sequence = int(identity_row["exact_training_sequences"][camera])
        entry = next(item for item in image_entries[camera] if int(item["frame_sequence"]) == sequence)
        image_path = _safe_image_path(trial_dir, entry["image_file"])
        payload = image_path.read_bytes()
        expected = identity_row["training_image_sha256"][camera]
        if hashlib.sha256(payload).hexdigest() != expected and camera == "head":
            rotated = subprocess.check_output([
                jpegtran, "-rotate", "180", "-perfect", "-copy", "all", str(image_path),
            ])
            if hashlib.sha256(rotated).hexdigest() == expected:
                payload = rotated
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"readout selftest image hash mismatch: {trial_name}/{camera}/{sequence}")
        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError(f"readout selftest image decode failed: {trial_name}/{camera}/{sequence}")
        prepared[camera] = decoded
    return prepared


def run_readout_selftest(args, inference, readout: DecisionReadout) -> dict:
    """Run the shared readout on the four bundled identity observations only."""
    identity = json.loads((args.input / "identity.json").read_text(encoding="utf-8"))
    if len(identity.get("rows", [])) != 4:
        raise ValueError("Gray v3 readout selftest needs exactly four identity rows")
    data_root_candidates = []
    if os.environ.get("BOOST_GRAY_DATA_ROOT"):
        data_root_candidates.append(Path(os.environ["BOOST_GRAY_DATA_ROOT"]))
    data_root_candidates.extend((
        DATA_ROOT / "box_parcel_gray",
        Path("/media/yjw/Extreme SSD/box_parcel_gray"),
        Path("/home/yjw/data/boost/box_parcel_gray"),
    ))
    data_root = next((path for path in data_root_candidates if path.is_dir()), None)
    if data_root is None:
        raise FileNotFoundError("gray dataset is missing for readout selftest; set BOOST_GRAY_DATA_ROOT")
    with np.load(readout.root / "common.npz", allow_pickle=False) as saved:
        common = {key: saved[key].copy() for key in saved.files}
    trial_names = common["trial_names"].astype(str)
    row_lookup = {
        (str(trial_names[int(trial)]), int(row_id)): index
        for index, (trial, row_id) in enumerate(zip(common["trial"], common["row_id"], strict=True))
    }
    kin = G1Dex1Model()
    elapsed_values = []
    rows_result = []
    jpegtran = shutil.which("jpegtran") or str(
        args.input / "preflight_tools/local/usr/bin/jpegtran"
    )
    for identity_row in identity["rows"]:
        trial_name = str(identity_row["trial"])
        row_id = int(identity_row["source_row"])
        index = row_lookup.get((trial_name, row_id))
        if index is None:
            # Older identity manifests store the policy row index in global_row.
            index = int(identity_row["global_row"])
        prepared = readout_identity_frames(identity_row, data_root, jpegtran)

        head_view_rgb = head_view_bgr(prepared["head"])
        wrist_rgb = _prepare_image(prepared["right_wrist"], "right_wrist")
        head_tiny = _prepare_image(prepared["head"], "head")
        if wrist_rgb is None or head_tiny is None:
            raise ValueError(f"readout selftest image dimensions differ: {trial_name}/{row_id}")
        state_features = inference.encode_v3(head_view_rgb, wrist_rgb)
        proprio = np.asarray(identity_row["reference"]["proprio"], dtype=np.float32)
        state = inference.state(state_features, proprio)
        previous = np.asarray(identity_row["reference"]["previous"], dtype=np.float32)
        valid = bool(identity_row["reference"]["valid"])
        action = inference.predict_v3(state, previous, valid)
        pooled = _forward_batch(inference.encoder, [head_tiny, wrist_rgb]).astype(np.float32)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rotation6_to_matrix(proprio[22:28])
        pose[:3, 3] = proprio[19:22]

        noise_sampler = None
        if args.readout_noise == "on":
            def noise_sampler(seed: int, count: int) -> np.ndarray:
                generator = torch.Generator(device=inference.device)
                generator.manual_seed(int(seed))
                initial = torch.randn((count, 50), generator=generator,
                                      device=inference.device, dtype=torch.float32)
                return inference.sample_v3(
                    np.repeat(state[None, :], count, axis=0),
                    np.repeat(previous[None, :], count, axis=0),
                    np.full(count, float(valid), dtype=np.float32), initial=initial,
                )

        trial_id = int(common["trial"][index])
        trial_rows = np.flatnonzero(common["trial"] == trial_id)
        start_ns = int(np.min(common["time_ns"][trial_rows]))
        t_s = float((int(common["time_ns"][index]) - start_ns) / 1e9)
        started = time.perf_counter()
        feature = readout._align_feature(pooled) if args.grasp_support is not None else None
        result, _ = readout.step(
            t_s=t_s, action_chunk=action, current_hand_pose=pose,
            h=state[:128], pooled_pair=pooled, noise_sampler=noise_sampler,
            exclude_trial=trial_name, align_feature=feature,
        )
        result["readout_ms"] = (time.perf_counter() - started) * 1000.0
        print(readout.format_line(result), flush=True)
        elapsed_values.append(float(result["readout_ms"]))
        rows_result.append({"trial": trial_name, "row_id": row_id,
                            "readout_ms": result["readout_ms"],
                            "now_graph_u_p50": result["now_graph"]["u_p50"],
                            "demo_close": result["demo_close"],
                            "target_close_wp0_ratio": result["target_graph"]["close_wp0_ratio"],
                            "executor_targets": recorded_executor_targets(args, kin, action, proprio),
                            **({"grasp_support": {
                                "phase": int(common["phase"][index]), "q": float(proprio[17]),
                                **{kind: args.grasp_support.evaluate(feature, proprio[17],
                                                                      kind, exclude_trial=trial_name)
                                   for kind in ("hold", "approach")},
                            }} if args.grasp_support is not None else {})})
    summary = {
        "passed": True, "rows": rows_result,
        "readout_ms_p50": float(np.percentile(elapsed_values, 50)),
        "readout_ms_p90": float(np.percentile(elapsed_values, 90)),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def check_chunk_selection(args, inference, state):
    rng = np.random.default_rng(args.chunk_select_seed)
    previous = np.zeros(7, dtype=np.float32)

    def sample(prev, source_ns):
        eps = rng.standard_normal((args.chunk_select_n, 50)).astype(np.float32)
        return predict_continuous_chunk(inference, state, previous, False,
                                        (eps, prev, source_ns, args.pad_offset), args.chunk_select_noise)

    first, first_info = sample(None, 0)
    prev = first, 0
    second, second_info = sample(prev, 160_000_000)
    batch_shape = (args.chunk_select_n + 1, *first.shape)
    for chunk, info, mode in ((first, first_info, "first"), (second, second_info, "continuity")):
        finite = bool(np.isfinite(chunk).all())
        if chunk.shape != (5, 10) or not finite or info["mode"] != mode:
            raise ValueError("chunk selection artifact check failed")
        print(f"[chunk-select] batch={batch_shape}, output={chunk.shape}, finite={finite}, mode={info['mode']}, "
              f"overlap_k={info['overlap_k']}")
    timings = [sample(prev, 160_000_000)[1]["select_ms"] for _ in range(100)]
    p50, p95 = np.percentile(timings, [50, 95])
    print(f"[chunk-select] 100 batches and selections: p50={p50:.3f} ms, p95={p95:.3f} ms")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("gc", "bc", "gc_abs", "bc_v3", "gc_v3"), default="gc")
    parser.add_argument("--dataset", choices=("orange", "gray"), default="orange")
    parser.add_argument("-ckpt", "--ckpt", default="100000", help="EMA training step or checkpoint .pt path")
    parser.add_argument("--motion-profile", choices=MOTION_PROFILES, default="conservative",
                        help="Real motion limits. Must match PATH when publishing.")
    parser.add_argument("--arm-smoothing-tau", type=validate_arm_smoothing_tau, metavar="SECONDS",
                        help="Override G1 DreamWaQ arm LPF during raw policy control (0 disables it)")
    parser.add_argument("--approach-arm-smoothing-tau", type=validate_arm_smoothing_tau, metavar="SECONDS",
                        help="G1 arm LPF for open-hand approaches, in seconds (default: use the base LPF)")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--input", type=Path, default=DATA_ROOT / "boost_eval_in")
    parser.add_argument("--encoder", type=Path, default=DATA_ROOT / "theia_sim_real_check/model")
    parser.add_argument("--head-encoder", type=Path, help="Theia-base model used by gray v3 policies")
    parser.add_argument("--relay-config", default=os.environ.get("BOOST_TELEIMAGER_RELAY_CONFIG",
                                                               "configs/teleop/teleimager_relay.yaml"))
    parser.add_argument("--lcm-url", default=os.environ.get("PATH_LCM_URL", "udpm://239.255.76.67:7667?ttl=1"))
    parser.add_argument("--state-channel", default=os.environ.get("PATH_LCM_STATE_CHANNEL", ROBOT_STATE_CHANNEL))
    parser.add_argument("--dds-interface", default=os.environ.get("DEX1_DDS_INTERFACE", "eth0"))
    parser.add_argument("--executor", choices=EXECUTOR_MODES, default=None)
    parser.add_argument("--track-hz", type=int, choices=(25, 50),
                        help="GC v3 raw track waypoint check rate (default: 50)")
    parser.add_argument("--flow-hz", type=float, choices=tuple(RAW_GC_TRACK_FLOW_TICKS),
                        help=f"GC v3 raw track chunk inference rate (default: {RAW_GC_TRACK_FLOW_HZ:g}; 8.33 is 120 ms)")
    parser.add_argument("--chunk-select", choices=("off", "continuity"), default="off",
                        help="Select the sampled GC chunk that continues the accepted chunk")
    parser.add_argument("--chunk-select-n", type=int, default=16,
                        help="Number of Gaussian samples for chunk selection (default: 16)")
    parser.add_argument("--chunk-select-noise", type=float, default=1.0,
                        help="Scale of the Gaussian initial Flow noise (default: 1.0)")
    parser.add_argument("--chunk-select-seed", type=int, default=0,
                        help="Random seed for the chunk selection samples (default: 0)")
    parser.add_argument("--reach-mm", type=float, default=None,
                        help="Waypoint reach distance in mm (default: 17 at 50 Hz raw track, otherwise 15)")
    parser.add_argument("--empty-grasp-recovery", action="store_true",
                        help="Enable grasp verification against the demo hold q band and recovery")
    parser.add_argument("--parcel-drag-recovery", action="store_true",
                        help="Verify short gray-parcel movements with the head camera before regrasping")
    parser.add_argument("--parcel-drag-min-planar-mm", type=float,
                        help="Minimum planned horizontal travel for a drag probe (18–40 mm, default 25)")
    parser.add_argument("--parcel-drag-release-fraction", type=float,
                        help="Wait for this fraction of the bounded probe before opening (0–1, default 0; 18 mm floor)")
    parser.add_argument("--grasp-retries", type=int, metavar="N",
                        help=f"Retry limit per PATH session (default: {RecoveryConfig.retries}, "
                             "0: no retries, -1: unlimited); requires --empty-grasp-recovery")
    parser.add_argument("--grasp-hold-q-pct", type=float, metavar="PCT",
                        help=f"Demo hold q percentile for the lower bound (0–50; default: {RecoveryConfig.hold_q_pct:g}); "
                             "requires --empty-grasp-recovery")
    parser.add_argument("--grasp-support-dir", type=Path, help="defaults to grasp_support beside the readout pack")
    parser.add_argument("--recovery-reentry", choices=("history", "graph", "support"), default="history",
                        help="Choose the approach to revisit after a failed grasp")
    parser.add_argument("--graph-pack", type=Path, help="Verified demonstration graph for state logging and reentry")
    parser.add_argument("--head-rotation", type=int, choices=(0, 180),
                        help="Additional whole-frame rotation before the training crop")
    parser.add_argument("--readout-dir", type=Path,
                        help="shared decision-readout pack directory (defaults beside --input)")
    parser.add_argument("--readout-every", type=int, default=1,
                        help="emit decision readout every N 0.2 s intervals; 0 disables it")
    parser.add_argument("--readout-noise", choices=("on", "off"), default="on",
                        help="include eight Gaussian-initialized flow samples in decision readout")
    parser.add_argument("--readout-selftest", action="store_true",
                        help="run the shared readout on the four bundled identity rows and exit")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--publish", action="store_true", help="Offer plans to a separately armed PATH terminal")
    parser.add_argument("--max-decisions", type=int)
    offline = parser.add_mutually_exclusive_group()
    offline.add_argument("--check-artifacts", action="store_true", help="Load and run the checkpoint without live subscriptions")
    offline.add_argument("--verify-recorded", type=Path, help="Recompute archived observations listed in identity.json")
    args = parser.parse_args(argv)
    if (args.executor is not None or args.reach_mm is not None) and args.policy not in ("bc_v3", "gc_v3"):
        parser.error("--executor and --reach-mm require bc_v3 or gc_v3")
    args.executor = args.executor or "wp0"
    if ((args.track_hz is not None or args.flow_hz is not None)
            and (args.policy, args.executor, args.motion_profile) != RAW_GC_TRACK):
        parser.error("--track-hz and --flow-hz require --policy gc_v3 --executor track --motion-profile raw")
    poll_ns = waypoint_poll_ns(args.policy, args.executor, args.motion_profile, args.track_hz)
    if args.chunk_select == "continuity" and (
        (args.policy, args.executor, args.motion_profile) != RAW_GC_TRACK or poll_ns != FAST_TRACK_TICK_NS
    ):
        parser.error("--chunk-select continuity requires --policy gc_v3 --executor track --motion-profile raw at 50 Hz")
    if args.chunk_select_n < 1:
        parser.error("--chunk-select-n must be positive")
    if not np.isfinite(args.chunk_select_noise) or args.chunk_select_noise < 0:
        parser.error("--chunk-select-noise must be finite and non-negative")
    if args.chunk_select_seed < 0:
        parser.error("--chunk-select-seed must be non-negative")
    if args.reach_mm is None:
        args.reach_mm = FAST_TRACK_REACH_MM if poll_ns == FAST_TRACK_TICK_NS else 15.
    if not np.isfinite(args.reach_mm) or args.reach_mm <= 0:
        parser.error("--reach-mm must be finite and positive")
    if args.readout_every < 0:
        parser.error("--readout-every must be non-negative")
    offline_mode = args.check_artifacts or args.verify_recorded is not None or args.readout_selftest
    if args.empty_grasp_recovery and (args.dataset != "gray" or args.policy not in ("bc_v3", "gc_v3")
                                      or (not offline_mode and args.motion_profile != "raw")):
        parser.error("--empty-grasp-recovery requires gray v3 and, for live operation, --motion-profile raw")
    if args.parcel_drag_recovery and (
        not args.empty_grasp_recovery or (args.policy, args.executor, args.motion_profile) != RAW_GC_TRACK
        or poll_ns != FAST_TRACK_TICK_NS
    ):
        parser.error("--parcel-drag-recovery requires gray gc_v3 raw track at 50 Hz with --empty-grasp-recovery")
    if not args.parcel_drag_recovery and (
        args.parcel_drag_min_planar_mm is not None or args.parcel_drag_release_fraction is not None
    ):
        parser.error("parcel drag thresholds require --parcel-drag-recovery")
    if args.parcel_drag_min_planar_mm is not None and not (
        DRAG_MIN_M * 1000 <= args.parcel_drag_min_planar_mm <= DRAG_MAX_M * 1000
    ):
        parser.error("--parcel-drag-min-planar-mm must be in [18, 40]")
    if args.parcel_drag_release_fraction is not None and not 0 <= args.parcel_drag_release_fraction <= 1:
        parser.error("--parcel-drag-release-fraction must be in [0, 1]")
    if not args.empty_grasp_recovery and (args.grasp_retries is not None or args.grasp_hold_q_pct is not None):
        parser.error("--grasp-retries and --grasp-hold-q-pct require --empty-grasp-recovery")
    if args.recovery_reentry in ("graph", "support") and (not args.empty_grasp_recovery or args.graph_pack is None):
        parser.error(f"--recovery-reentry {args.recovery_reentry} requires --empty-grasp-recovery and --graph-pack")
    if args.recovery_reentry == "support" and not default_support(args.graph_pack).is_file():
        parser.error(f"support artifact is missing: {default_support(args.graph_pack)}")
    if args.grasp_retries is not None and args.grasp_retries < -1:
        parser.error("--grasp-retries must be -1 or a non-negative integer")
    if args.grasp_hold_q_pct is not None and not 0 <= args.grasp_hold_q_pct <= 50:
        parser.error("--grasp-hold-q-pct must be in [0, 50]")
    args.recovery_config = RecoveryConfig(
        retries=RecoveryConfig.retries if args.grasp_retries is None else
        (None if args.grasp_retries == -1 else args.grasp_retries),
        hold_q_pct=RecoveryConfig.hold_q_pct if args.grasp_hold_q_pct is None else args.grasp_hold_q_pct,
        parcel_drag=args.parcel_drag_recovery,
        drag_min_plan_m=RecoveryConfig.drag_min_plan_m if args.parcel_drag_min_planar_mm is None
        else args.parcel_drag_min_planar_mm / 1000,
        drag_release_fraction=RecoveryConfig.drag_release_fraction if args.parcel_drag_release_fraction is None
        else args.parcel_drag_release_fraction,
        reentry=args.recovery_reentry,
    )
    if args.readout_selftest and (args.dataset != "gray" or args.policy not in ("bc_v3", "gc_v3")):
        parser.error("--readout-selftest requires --dataset gray and a v3 policy")
    if args.readout_selftest and (args.check_artifacts or args.verify_recorded is not None):
        parser.error("--readout-selftest cannot be combined with another offline check")
    if args.arm_smoothing_tau is not None and (args.motion_profile != "raw" or offline_mode):
        parser.error("--arm-smoothing-tau requires live or shadow --motion-profile raw")
    if args.approach_arm_smoothing_tau is not None and (args.motion_profile != "raw" or offline_mode):
        parser.error("--approach-arm-smoothing-tau requires live or shadow --motion-profile raw")
    if not offline_mode and args.head_rotation is None:
        parser.error("set --head-rotation 0 for already upright TIM2 or 180 for the original orientation")
    if args.publish and (offline_mode or args.max_decisions):
        parser.error("--publish is for continuous live operation")
    return args


def main():
    args = parse_args()
    args.ptransform = PTransform(args.graph_pack) if args.graph_pack is not None else None
    poll_ns = waypoint_poll_ns(args.policy, args.executor, args.motion_profile, args.track_hz)
    offline_mode = args.check_artifacts or args.verify_recorded is not None or args.readout_selftest
    cfg = load_config(args.config, args.motion_profile)
    if args.dataset == "gray" and args.policy in ("bc_v3", "gc_v3"):
        args.grip_threshold = verify_bundle_v3(args.input)
    else:
        args.grip_threshold = verify_bundle(args.input) if args.dataset == "gray" else cfg["grip_close_rad"]
    cv2.setNumThreads(1)
    head_encoder = args.head_encoder
    if args.policy in ("bc_v3", "gc_v3") and head_encoder is None:
        head_encoder = args.input / "models/theia-base"
    inference = PolicyInference(args.input, args.encoder, args.ckpt, args.policy,
                                head_encoder_dir=head_encoder)
    readout_dir_was_explicit = args.readout_dir is not None
    if args.readout_dir is None:
        args.readout_dir = args.input.expanduser().resolve().parent / "boost_gray_v3_extra/readout"
    args.readout_dir = args.readout_dir.expanduser().resolve()
    args.pad_offset = np.zeros(3)
    args.decision_readout = None
    needs_readout = args.empty_grasp_recovery or args.readout_selftest or (inference.is_v3 and args.readout_every > 0
                                              and not offline_mode)
    if needs_readout:
        if not (args.readout_dir / "manifest.json").is_file():
            if args.empty_grasp_recovery or args.readout_selftest or readout_dir_was_explicit:
                raise FileNotFoundError(f"decision readout pack is missing: {args.readout_dir}")
            print(f"[decision readout] disabled; pack is missing: {args.readout_dir}", flush=True)
        else:
            args.decision_readout = DecisionReadout(
                args.readout_dir, inference.checkpoint, args.policy, inference.device,
            )
    if args.decision_readout is not None:
        args.pad_offset = args.decision_readout.data["o_f_tip"]
    elif inference.is_v3 and (args.executor == "track" or args.verify_recorded is not None):
        with np.load(args.readout_dir / "common.npz", allow_pickle=False) as pack:
            args.pad_offset = pack["o_f_tip"]
    args.grasp_support = None
    args.hold_band = None
    if args.empty_grasp_recovery:
        support_dir = args.grasp_support_dir or args.readout_dir.parent / "grasp_support"
        args.grasp_support = GraspSupport(support_dir, args.decision_readout.data,
                                          common_path=args.readout_dir / "common.npz")
        summary = json.loads((support_dir / "summary.json").read_text(encoding="utf-8"))
        args.hold_band = HoldBand.from_demo(args.grasp_support.q[args.grasp_support.masks["hold"]],
                                           args.recovery_config, summary["hold_q_percentiles"]["5"])
        print(f"[GUARD] verified support pack {support_dir}", flush=True)
        print(f"[GUARD] band q∈[{args.hold_band.q_lo:.6f},{args.hold_band.q_hi:.6f}] "
              f"(hold p{args.hold_band.hold_q_pct:g}={args.hold_band.q_hold_lo_pct:.6f}"
              f"−{args.recovery_config.grip_eps:g}, max+{args.recovery_config.grip_eps:g})", flush=True)
    if args.readout_selftest:
        run_readout_selftest(args, inference, args.decision_readout)
        return
    kin = G1Dex1Model()
    args.graph_reentry = None
    reentry_config = {"mode": args.recovery_reentry}
    if args.recovery_reentry in ("graph", "support"):
        lo, hi = right_limits()
        margin = cfg["joint_margin_rad"]
        if args.recovery_reentry == "support":
            args.graph_reentry = SupportReentry(args.graph_pack, default_support(args.graph_pack), kin,
                                               args.pad_offset, lo + margin, hi - margin)
            reentry_config["support_sha256"] = args.graph_reentry.support_sha256
        else:
            args.graph_reentry = GraphReentry(args.graph_pack, default_stability(args.graph_pack), kin,
                                             args.pad_offset, lo + margin, hi - margin)
            reentry_config["stability_sha256"] = args.graph_reentry.stability_sha256
        args.graph_reentry.graph.verify_readout(args.readout_dir)
        reentry_config["graph_pack_manifest_sha256"] = args.graph_reentry.graph.manifest_sha256
    workspace = make_workspace(kin, cfg, args.publish)
    log_dir = args.log_dir or DATA_ROOT / "gc_v2_real" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_dir.mkdir(parents=True, exist_ok=False)
    with URDF.open("rb") as stream:
        inference.hashes[str(URDF)] = hashlib.file_digest(stream, "sha256").hexdigest()
    (log_dir / "run.json").write_text(json.dumps({
        "policy": args.policy, "dataset": args.dataset, "motion_profile": args.motion_profile,
        "arm_smoothing_tau": args.arm_smoothing_tau,
        "approach_arm_smoothing_tau": args.approach_arm_smoothing_tau,
        "empty_grasp_recovery": args.empty_grasp_recovery,
        "recovery_reentry": reentry_config,
        "state_log": {
            "pooled_file": POOLED_FILE,
            "p_transform_sha256": args.ptransform.sha256 if args.ptransform is not None else None,
            "graph_pack_manifest_sha256": args.ptransform.manifest_sha256 if args.ptransform is not None else None,
        },
        "grasp_support": ({"runtime_config": asdict(args.recovery_config), "hold_band": asdict(args.hold_band),
                           "config": args.grasp_support.config,
                           "manifest": args.grasp_support.manifest} if args.grasp_support is not None else None),
        "grip_close_threshold_rad": args.grip_threshold,
        "executor": args.executor, "reach_mm": args.reach_mm,
        "flow_hz": policy_flow_hz(args.policy, args.executor, args.motion_profile, args.flow_hz),
        "waypoint_poll_hz": 1e9 / poll_ns,
        "chunk_select": ({"mode": args.chunk_select, "n": args.chunk_select_n, "noise": args.chunk_select_noise,
                          "seed": args.chunk_select_seed} if args.chunk_select == "continuity" else {"mode": "off"}),
        "track_tuning": asdict(TrackTuning(args.grip_threshold)) if poll_ns == FAST_TRACK_TICK_NS else None,
        "checkpoint": str(inference.checkpoint), "hashes": inference.hashes, "config": cfg,
        "head_rotation": args.head_rotation, "publish": args.publish, "calib_mode": "raw",
        "episode_logging": "path_keyboard_v1" if args.publish else None,
        "decision_readout": {
            "enabled": args.decision_readout is not None,
            "directory": str(args.readout_dir) if args.decision_readout is not None else None,
            "every": args.readout_every, "noise": args.readout_noise,
        },
    }, indent=2) + "\n")
    print(f"[GC] log={log_dir}", flush=True)
    if args.verify_recorded:
        if inference.is_v3:
            verify_recorded_v3(args, inference, log_dir)
        else:
            verify_recorded(args, inference, log_dir)
        return
    if args.check_artifacts:
        if inference.is_v3:
            features = inference.encode_v3(np.zeros((192, 256, 3), np.uint8), np.zeros((224, 224, 3), np.uint8))
            state = inference.state(features, np.zeros(28))
            result = inference.predict(state, np.zeros(7), False)
        else:
            features = inference.encode([np.zeros((224, 224, 3), np.uint8)] * 2)
            result = inference.predict(inference.state(features, np.zeros(28)), np.zeros(7), False)
        print(f"[{args.policy.upper()}] features={features.shape}, output={result.shape}, finite={np.isfinite(result).all()}")
        if args.chunk_select == "continuity":
            check_chunk_selection(args, inference, state)
        return
    with (log_dir / "decisions.jsonl").open("w", buffering=1) as out:
        log_lock = threading.Lock()
        def log(record):
            line = json.dumps(record, allow_nan=False) + "\n"
            with log_lock:
                out.write(line)
        try:
            run_live(args, cfg, inference, kin, workspace, log, log_dir)
        except KeyboardInterrupt:
            print("[GC] stopped")


if __name__ == "__main__":
    main()
