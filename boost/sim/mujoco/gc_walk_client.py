"""External, lockstep BC/GC v2 inference client for the v4 walkable simulator."""

from __future__ import annotations

import os

for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import csv
import json
import math
import shlex
import select
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch
import zmq
from scipy.spatial.transform import Rotation

from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField, flow_sample
from boost.perception.policy_learning.v2_common import V2_ROOT
from boost.perception.image_graph_theia_t.embedding import load_theia_model
from boost.perception.policy_learning.ik import G1Dex1Model
from boost.perception.policy_learning.v2_dataset import NORM_PATH
from boost.perception.policy_learning.v2_runtime import _load_norm, _state_from_pooled
from boost.sim.mujoco.gc_walk_protocol import decode_message, encode_message
from boost.sim.mujoco.hand_backends import Dex1Stroke
from boost.sim.mujoco.sim_eval_v2_common import (
    PREP_ROOT,
    compile_walk_model,
    model_signature,
    load_initial_states,
    load_yaml,
    HAND_CONFIG_PATH,
    SIM_CONFIG_PATH,
)
from boost.sim.mujoco.sim_eval_v3_gc_soft import (
    CAMERA_NAMES,
    GC_CHECKPOINT,
    GC_INTERVAL_CYCLES,
    _command_is_closed,
    _encode_theia_pair,
    _finger_center_and_parcel_center,
    _gc_prediction,
    _input_equality_check,
    _make_proprio_control_config,
    _proprio_from_sim,
    _q29_from_sim,
    _render_rgb,
    _rotation_r6,
    _closed_relative_position,
    _surface_distance,
    _surface_geom_ids,
)
from boost.sim.mujoco.gc_mujoco_interactive import _checkpoint_step, _load_gc_checkpoint
from boost.sim.mujoco.sim_eval_v3_runtime import (
    GpuHealthMonitor,
    preflight_gpu_and_kernel,
    write_json_atomic,
)
from boost.sim.mujoco.sim_eval_v2_s1 import _box_classification as _box_classification_v2


DEFAULT_OUTPUT_ROOT = PREP_ROOT / "gc_walk"
DEFAULT_ENDPOINT = "tcp://127.0.0.1:5591"
DEFAULT_BC_CHECKPOINT = V2_ROOT / "bc" / "ema_25000.pt"
SUCCESS_OPEN_SECONDS = 1.0
LIFT_THRESHOLD_M = 0.03


def clip_grip_command(z6: float, q_closed: float, q_open: float) -> float:
    """Preserve the learned continuous motor command, clipped to Dex1 range."""
    value = float(z6)
    lower, upper = sorted((float(q_closed), float(q_open)))
    if not np.isfinite(value) or not np.isfinite(lower + upper):
        raise ValueError("gripper command and limits must be finite")
    return float(np.clip(value, lower, upper))


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite output: {path}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _percentiles(values, points=(50, 90)) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    return {f"p{point}": float(np.percentile(values, point)) if len(values) else None
            for point in points} | {"count": int(len(values))}


def _contact_names(payload: dict, arrays: dict) -> list[dict[str, Any]]:
    raw = np.asarray(arrays.get("contacts", np.empty((0, 4))), dtype=np.float64).reshape(-1, 4)
    names = payload.get("contact_names", [])
    rows = []
    for index, contact in enumerate(raw):
        pair = names[index] if index < len(names) else ["?", "?"]
        rows.append({"geom1": pair[0], "geom2": pair[1], "dist_mm": float(contact[2] * 1000.0),
                     "normal_force_n": float(contact[3])})
    return rows


def _load_bc_checkpoint(path: Path, device: torch.device) -> ConditionalFlowVectorField:
    if not path.is_file():
        raise FileNotFoundError(f"BC checkpoint does not exist: {path}")
    model = ConditionalFlowVectorField(156, 8).to(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise RuntimeError(f"BC checkpoint must contain a state dict: {path}")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


class Client:
    def __init__(self, endpoint: str, output_root: Path, *, policy: str,
                 checkpoint_path: Path):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if not torch.cuda.is_available():
            raise RuntimeError("walk policy inference requires CUDA")
        if policy not in ("bc", "gc"):
            raise ValueError("policy must be bc or gc")
        self.policy_name = policy
        self.decision_interval_cycles = GC_INTERVAL_CYCLES if policy == "gc" else 1
        checkpoint_path = checkpoint_path.expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"{policy.upper()} checkpoint does not exist: {checkpoint_path}")
        self.checkpoint_path = checkpoint_path
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(0.5, device=self.device)
        self.gpu = preflight_gpu_and_kernel()
        memory_max = int(os.environ.get("BOOST_SIM_EVAL_MEMORY_MAX_BYTES", "0"))
        if memory_max <= 0:
            raise RuntimeError("BOOST_SIM_EVAL_MEMORY_MAX_BYTES must be supplied by the runner")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        override = os.environ.get("BOOST_GC_WALK_OUTPUT_DIR")
        self.run_dir = Path(override).expanduser().resolve() if override else output_root / timestamp
        reuse_preflight_dir = False
        if self.run_dir.exists():
            has_episode = any(self.run_dir.glob("episode_*_r*.json"))
            reuse_preflight_dir = bool(override and (self.run_dir / "run.json").is_file() and not has_episode)
            if not reuse_preflight_dir:
                raise FileExistsError(f"refusing to reuse policy walk output directory: {self.run_dir}")
        else:
            self.run_dir.mkdir(parents=True, exist_ok=False)
        self.monitor = GpuHealthMonitor(
            self.run_dir / "health.csv", memory_max,
            self.gpu["baseline_kernel_lines"], interval_s=30.0,
        )
        self.monitor.start()
        self.endpoint = endpoint
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, 5000)
        self.socket.setsockopt(zmq.SNDTIMEO, 5000)
        self.socket.connect(endpoint)
        self.states = load_initial_states()
        self.model, self.contact = compile_walk_model()
        self.model.opt.timestep = 0.002
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, width=640, height=480)
        self.surface_geoms = _surface_geom_ids(self.model)
        self.norm = _load_norm()
        self.kinematics = G1Dex1Model()
        self.control = _make_proprio_control_config()
        self.hand_config = load_yaml(HAND_CONFIG_PATH)
        self.sim_config = load_yaml(SIM_CONFIG_PATH)
        self.theia_model = load_theia_model()
        hello, _ = self.request("hello")
        self.episode_index = int(hello.get("episode", -1))
        if self.episode_index not in range(16):
            raise RuntimeError(f"server returned invalid episode index: {self.episode_index}")
        self.signature = model_signature(self.model)
        if hello.get("model_signature") != self.signature:
            raise RuntimeError(
                "sim/client model_signature mismatch: "
                f"server={hello.get('model_signature')} client={self.signature}"
            )
        self.grip_mapping_check = run_c4_check()
        if policy == "gc":
            gc_reference_model = _load_gc_checkpoint(self.checkpoint_path, self.device)
            self.policy_model = gc_reference_model
            c2_checkpoint = self.checkpoint_path
        else:
            gc_reference_model = _load_gc_checkpoint(GC_CHECKPOINT, self.device)
            c2_checkpoint = GC_CHECKPOINT
        self.input_equality = _input_equality_check(
            self.theia_model, gc_reference_model, self.device, self.norm, self.kinematics,
        )
        if self.input_equality.get("pass") is not True:
            raise RuntimeError(f"C2 input equality check failed: {self.input_equality}")
        if policy == "bc":
            del gc_reference_model
            torch.cuda.empty_cache()
            self.policy_model = _load_bc_checkpoint(self.checkpoint_path, self.device)
        self.run_record = {
            "stage": "policy_walk_v4", "policy": policy,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "checkpoint": str(self.checkpoint_path),
            "checkpoint_step": _checkpoint_step(self.checkpoint_path, None),
            "input_equality_gc_reference_checkpoint": str(c2_checkpoint),
            "calib_mode": "mean_shift", "epsilon": 0, "contact_profile": "soft",
            "endpoint": endpoint, "model_signature": self.signature,
            "gpu_preflight": {key: value for key, value in self.gpu.items()
                              if key != "baseline_kernel_lines"},
            "input_equality": self.input_equality,
            "gripper_mapping_check": self.grip_mapping_check,
            "contact_configuration": self.contact,
            "memory_max_bytes": memory_max,
        }
        run_path = self.run_dir / "run.json"
        if reuse_preflight_dir:
            saved = json.loads(run_path.read_text(encoding="utf-8"))
            if (saved.get("model_signature") != self.signature
                    or saved.get("policy") != self.policy_name
                    or saved.get("checkpoint") != str(self.checkpoint_path)
                    or saved.get("input_equality", {}).get("pass") is not True):
                raise RuntimeError(f"existing preflight record does not match checkpoint/model: {run_path}")
        else:
            write_json_atomic(run_path, self.run_record)
        print(f"[{policy.upper()} walk client] run_dir={self.run_dir} "
              f"checkpoint={self.checkpoint_path} C2=pass", flush=True)
        self.last_snapshot: tuple[dict, dict] | None = None
        self.active = False
        self.closed = False

    def request(self, command: str, *, arrays=None, **fields):
        self.socket.send_multipart(encode_message({"command": command, **fields}, arrays))
        payload, received = decode_message(self.socket.recv_multipart())
        if payload.get("ok") is not True:
            return payload, received
        if "qpos" in received:
            self.data.qpos[:] = received["qpos"]
            self.data.qvel[:] = received["qvel"]
            self.data.time = float(payload["sim_time"])
            mj.mj_forward(self.model, self.data)
            self.last_snapshot = payload, received
        return payload, received

    def _snapshot(self):
        if self.last_snapshot is None:
            return self.request("snapshot")
        return self.request("snapshot")

    def check(self):
        payload, arrays = self._snapshot()
        if not payload.get("ok"):
            print(payload.get("reason", "snapshot failed"))
            return
        states = self.states
        index = self.episode_index
        state = states[index]
        pelvis_id = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
        R = self.data.xmat[pelvis_id].reshape(3, 3)
        euler = Rotation.from_matrix(R).as_euler("xyz", degrees=True)
        ref = state.T_world_base
        ref_yaw = math.degrees(math.atan2(ref[1, 0], ref[0, 0]))
        yaw_delta = (float(euler[2] - ref_yaw + 180) % 360) - 180
        base_dist = _surface_distance(self.model, self.data, *self.surface_geoms) * 1000.0
        finger_center, parcel_center = _finger_center_and_parcel_center(self.model, self.data)
        contacts = _contact_names(payload, arrays)
        print(
            f"pelvis xyz={self.data.xpos[pelvis_id].round(4).tolist()} m "
            f"rpy={euler.round(2).tolist()} deg; data ref xy/yaw=({ref[0,3]:.4f},"
            f"{ref[1,3]:.4f},{ref_yaw:.2f}) delta_xy=({self.data.xpos[pelvis_id,0]-ref[0,3]:+.4f},"
            f"{self.data.xpos[pelvis_id,1]-ref[1,3]:+.4f}) yaw_delta={yaw_delta:+.2f} deg"
        )
        print(f"Dex1 base–parcel surface={base_dist:.1f} mm; finger center–parcel center="
              f"{np.linalg.norm(finger_center-parcel_center)*1000:.1f} mm")
        print("robot-object contacts:")
        if not contacts:
            print("  none")
        for contact in contacts:
            names = f"{contact['geom1']} / {contact['geom2']}"
            tags = [key for key in ("left", "box", "flap", "sponge") if key in names.lower()]
            marker = f" [{','.join(tags)}]" if tags else ""
            print(f"  {names}: dist={contact['dist_mm']:+.2f} mm force={contact['normal_force_n']:.3f} N{marker}")

    def _pelvis_pose(self):
        pelvis_id = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
        position = self.data.xpos[pelvis_id].copy()
        rotation = self.data.xmat[pelvis_id].reshape(3, 3).copy()
        return position, rotation

    def _hand_pose_pelvis(self):
        pelvis_id = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
        hand_id = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
        Rp = self.data.xmat[pelvis_id].reshape(3, 3)
        Rh = self.data.xmat[hand_id].reshape(3, 3)
        p = Rp.T @ (self.data.xpos[hand_id] - self.data.xpos[pelvis_id])
        return p.copy(), (Rp.T @ Rh).copy()

    def _bc_prediction(self, state_normalized: np.ndarray) -> np.ndarray:
        condition = torch.as_tensor(
            np.asarray(state_normalized, dtype=np.float32)[None, :],
            dtype=torch.float32, device=self.device,
        )
        with torch.inference_mode():
            normalized_action = flow_sample(self.policy_model, condition, steps=10)[0].cpu().numpy()
        action_mean = np.asarray(self.norm["action_mean"], dtype=np.float32)
        action_std = np.asarray(self.norm["action_std"], dtype=np.float32)
        if action_mean.shape != (8,) or action_std.shape != (8,) or np.any(action_std <= 0.0):
            raise RuntimeError("BC action normalization must contain 8 finite dimensions")
        action = normalized_action * action_std + action_mean
        if action.shape != (8,) or not np.all(np.isfinite(action)):
            raise RuntimeError(f"BC predicted an invalid action: shape={action.shape}")
        action[:7] = np.clip(action[:7], self.kinematics.arm_lower, self.kinematics.arm_upper)
        return action.astype(np.float32)

    def _run_episode(self, yes: bool):
        before, arrays = self._snapshot()
        if not before.get("ok"):
            print(before.get("reason", "snapshot failed")); return
        start_contacts = _contact_names(before, arrays)
        penetrating = [item for item in start_contacts if item["dist_mm"] < 0.0]
        if penetrating and not yes:
            print("penetrating robot-object contacts:")
            for item in penetrating:
                print(f"  {item['geom1']} / {item['geom2']} dist={item['dist_mm']:.2f} mm "
                      f"force={item['normal_force_n']:.3f} N")
            if input("Start despite penetration? [y/N] ").strip().lower() != "y":
                print("run rejected by user"); return
        begun, begin_arrays = self.request("begin")
        if not begun.get("ok"):
            print(f"begin rejected: {begun.get('reason')}"); return
        if "qpos" in begin_arrays:
            self.data.qpos[:] = begin_arrays["qpos"]
            self.data.qvel[:] = begin_arrays["qvel"]
            self.data.time = float(begun["sim_time"])
            mj.mj_forward(self.model, self.data)
        self.active = True
        start_time = float(begun["sim_time"])
        state_index = self.episode_index
        state = self.states[state_index]
        episode_started = time.perf_counter()
        parcel_id = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "parcel_orange"))
        hand_id = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
        finger_ids = {
            int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "right_dex1_finger_link_1")),
            int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "right_dex1_finger_link_2")),
        }
        parcel_initial = self.data.xpos[parcel_id].copy()
        q_closed = float(self.hand_config["mapping"]["q_closed"])
        q_open = float(self.hand_config["mapping"]["q_open"])
        initial_grip = q_open
        last_closed = _command_is_closed(initial_grip, self.hand_config)
        prior_hand_pose = None
        grip_cmd_now = initial_grip
        arm_command_target = None
        close_record = None
        slip_reference = None
        slip_max_m = 0.0
        close_time = None
        min_surface = _surface_distance(self.model, self.data, *self.surface_geoms)
        event_times = {"grasp": None, "transport": None, "success": None}
        closed_contact_count = 0
        closed_force_max = 0.0
        nonfinger_force_max = 0.0
        nonfinger_pair = None
        toggles = 0
        closed_cycles = 0
        success_open_cycles = 0
        ik_failures = 0
        decisions = []
        cycles = {key: [] for key in (
            "sim_time", "root_qpos7", "q29", "right_arm_command7", "grip_command",
            "right_jaw_q", "parcel_qpos7", "flap_hinge2", "step_stats",
        )}
        z6_values, ik_position_errors_mm, target_moves_mm = [], [], []
        start_pelvis, start_rotation = self._pelvis_pose()
        start_rpy = Rotation.from_matrix(start_rotation).as_euler("xyz")
        max_pelvis_dz = max_tilt_change = 0.0
        flap_ids = [int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, name)) for name in (
            "box_flap_left_hinge", "box_flap_right_hinge")]
        flap_qpos = [int(self.model.jnt_qposadr[value]) for value in flap_ids]
        flap_start = self.data.qpos[flap_qpos].copy()
        first_grip_q = None
        episode_status = "complete"
        failure = None
        stopped_by_user = False

        cycle = 0
        try:
            while True:
                if self.monitor.stop_episode.is_set():
                    episode_status = "discarded"
                    failure = self.monitor.stop_reason
                    break
                if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                    line = sys.stdin.readline().strip()
                    if line == "stop":
                        stopped_by_user = True
                        episode_status = "operator_stopped"
                        break
                elapsed = float(self.data.time - start_time)
                if cycle % self.decision_interval_cycles == 0:
                    head = _render_rgb(self.renderer, self.data, CAMERA_NAMES[0])
                    wrist = _render_rgb(self.renderer, self.data, CAMERA_NAMES[1])
                    pooled = _encode_theia_pair(self.theia_model, head, wrist)
                    proprio = _proprio_from_sim(
                        self.model, self.data, self.control["hand_config"], self.control["sim_config"],
                    )
                    state_normalized = _state_from_pooled({**pooled, "proprio": proprio}, self.norm, "mean_shift")
                    if self.policy_name == "gc":
                        q_now29 = _q29_from_sim(self.model, self.data)
                        if prior_hand_pose is None:
                            zhat = np.zeros(7, dtype=np.float32)
                            mprev = 0
                        else:
                            p_prev, R_prev = prior_hand_pose
                            p_now, R_now = self._hand_pose_pelvis()
                            zhat = np.r_[
                                R_prev.T @ (p_now - p_prev),
                                Rotation.from_matrix(R_prev.T @ R_now).as_rotvec(),
                                grip_cmd_now,
                            ].astype(np.float32)
                            mprev = 1
                        prediction = _gc_prediction(
                            state_normalized, zhat, mprev, self.policy_model, self.device,
                            self.norm, self.kinematics, q_now29,
                        )
                        solution = prediction["solution"]
                        target = prediction["target_transform"]
                        current = prediction["current_transform"]
                        arm_command_target = solution.q_arm7.copy()
                        raw_grip_output = float(prediction["z"][6])
                        grip_cmd_now = clip_grip_command(raw_grip_output, q_closed, q_open)
                        z6_values.append(raw_grip_output)
                        ik_position_errors_mm.append(float(solution.position_error_m * 1000.0))
                        target_moves_mm.append(float(np.linalg.norm(target[:3, 3] - current[:3, 3]) * 1000.0))
                        ik_failures += int(bool(solution.failed))
                        decisions.append({
                            "time_s": elapsed, "z": prediction["z"].astype(float).tolist(),
                            "grip_command_clipped": grip_cmd_now,
                            "closed_decision": _command_is_closed(grip_cmd_now, self.hand_config),
                            "ik_failed": bool(solution.failed), "ik_iterations": int(solution.iterations),
                            "ik_position_error_mm": float(solution.position_error_m * 1000.0),
                            "ik_rotation_error_deg": float(np.degrees(solution.rotation_error_rad)),
                            "target_movement_mm": target_moves_mm[-1], "zhat": zhat.astype(float).tolist(),
                            "mprev": mprev,
                        })
                        prior_hand_pose = self._hand_pose_pelvis()
                    else:
                        action = self._bc_prediction(state_normalized)
                        raw_grip_output = float(action[7])
                        grip_cmd_now = clip_grip_command(raw_grip_output, q_closed, q_open)
                        arm_command_target = action[:7].copy()
                        z6_values.append(raw_grip_output)
                        decisions.append({
                            "time_s": elapsed, "action": action.astype(float).tolist(),
                            "grip_command_clipped": grip_cmd_now,
                            "closed_decision": _command_is_closed(grip_cmd_now, self.hand_config),
                        })
                        print(
                            f"[BC] t={elapsed:.2f}s action={len(decisions)} "
                            f"grip={grip_cmd_now:.3f} rad",
                            flush=True,
                        )
                if arm_command_target is None:
                    raise RuntimeError(f"{self.policy_name.upper()} did not produce the initial arm command")
                arm_command = np.asarray(arm_command_target, dtype=np.float64)
                closed = _command_is_closed(grip_cmd_now, self.hand_config)
                if closed != last_closed:
                    toggles += 1
                last_closed = closed
                closed_cycles += int(closed)
                if closed and close_record is None:
                    finger_center, parcel_center = _finger_center_and_parcel_center(self.model, self.data)
                    surface = _surface_distance(self.model, self.data, *self.surface_geoms)
                    close_record = {
                        "time_s": elapsed,
                        "dex1_base_to_parcel_surface_mm": float(surface * 1000.0),
                        "finger_center_to_parcel_center_mm": float(np.linalg.norm(finger_center-parcel_center) * 1000.0),
                    }
                    first_grip_q = grip_cmd_now
                    slip_reference = _closed_relative_position(self.model, self.data, hand_id, parcel_id)
                    close_time = float(self.data.time)
                reply, result_arrays = self.request(
                    "step", arrays={"right_arm_q7": arm_command},
                    right_grip_q=grip_cmd_now, physics_steps=20,
                )
                if not reply.get("ok"):
                    if reply.get("reason") == "nan":
                        episode_status, failure = "discarded", "nan"
                        break
                    raise RuntimeError(f"step rejected: {reply.get('reason')}")
                stats = reply.get("step_stats", {})
                if closed:
                    closed_contact_count = max(closed_contact_count, int(stats.get("right_finger_parcel_contact_count_max", 0)))
                    closed_force_max = max(closed_force_max, float(stats.get("right_finger_parcel_normal_force_max_n", 0.0)))
                    if close_time is not None and float(reply["sim_time"]) - close_time <= 1.0:
                        rel = _closed_relative_position(self.model, self.data, hand_id, parcel_id)
                        slip_max_m = max(slip_max_m, float(np.linalg.norm(rel - slip_reference)))
                other_force = float(stats.get("nonfinger_robot_object_normal_force_max_n", 0.0))
                if other_force > nonfinger_force_max:
                    nonfinger_force_max = other_force
                    nonfinger_pair = stats.get("nonfinger_robot_object_geom_pair")
                surface = _surface_distance(self.model, self.data, *self.surface_geoms)
                min_surface = min(min_surface, surface)
                parcel_position = self.data.xpos[parcel_id].copy()
                lift = closed and float(parcel_position[2] - parcel_initial[2]) >= LIFT_THRESHOLD_M
                if lift and event_times["grasp"] is None:
                    event_times["grasp"] = float(reply["sim_time"] - start_time)
                above, inside, _ = _box_classification_v2(self.model, self.data, parcel_position)
                if above and event_times["transport"] is None:
                    event_times["transport"] = float(reply["sim_time"] - start_time)
                if inside and not closed:
                    success_open_cycles += 1
                    if (event_times["success"] is None
                            and success_open_cycles >= round(SUCCESS_OPEN_SECONDS / 0.04)):
                        event_times["success"] = float(reply["sim_time"] - start_time)
                else:
                    success_open_cycles = 0
                pelvis_pos, pelvis_rot = self._pelvis_pose()
                rpy = Rotation.from_matrix(pelvis_rot).as_euler("xyz")
                max_pelvis_dz = max(max_pelvis_dz, abs(float(pelvis_pos[2] - start_pelvis[2])))
                tilt_change = Rotation.from_matrix(start_rotation.T @ pelvis_rot).magnitude()
                max_tilt_change = max(max_tilt_change, float(np.degrees(tilt_change)))
                right_jaw_joint = int(mj.mj_name2id(
                    self.model, mj.mjtObj.mjOBJ_JOINT, "right_dex1_finger_joint_1",
                ))
                right_jaw = float(self.data.qpos[int(self.model.jnt_qposadr[right_jaw_joint])])
                cycles["sim_time"].append(float(reply["sim_time"]))
                cycles["root_qpos7"].append(self.data.qpos[:7].copy())
                cycles["q29"].append(_q29_from_sim(self.model, self.data))
                cycles["right_arm_command7"].append(arm_command.copy())
                cycles["grip_command"].append(grip_cmd_now)
                cycles["right_jaw_q"].append(right_jaw)
                cycles["parcel_qpos7"].append(self.data.qpos[parcel_qpos_from_model(self.model):parcel_qpos_from_model(self.model)+7].copy())
                cycles["flap_hinge2"].append(self.data.qpos[flap_qpos].copy())
                cycles["step_stats"].append([
                    float(stats.get("right_finger_parcel_contact_count_max", 0)),
                    float(stats.get("right_finger_parcel_normal_force_max_n", 0)),
                    other_force, float(stats.get("pelvis_z_min_m", self.data.qpos[2])),
                    float(stats.get("pelvis_z_max_m", self.data.qpos[2])),
                ])
                cycle += 1
        except KeyboardInterrupt:
            stopped_by_user = True
            episode_status = "operator_stopped"
        finally:
            if self.active:
                try:
                    self.request("end")
                except (zmq.ZMQError, OSError):
                    pass
                self.active = False

        if stopped_by_user:
            failure = "operator_stopped"
        success = event_times["success"] is not None
        if failure is None and not success:
            if event_times["grasp"] is None:
                failure = "no_grasp"
            elif event_times["transport"] is None:
                failure = "no_transport"
            elif float(self.data.xpos[parcel_id, 2]) < 0.0:
                failure = "fell_below_floor"
            elif success_open_cycles:
                failure = "release_not_stable_for_1s"
        root_quat = self.data.qpos[3:7]
        final_rotation = Rotation.from_quat([root_quat[1], root_quat[2], root_quat[3], root_quat[0]])
        initial_rotation = Rotation.from_matrix(start_rotation)
        flap_delta = np.abs(np.degrees(self.data.qpos[flap_qpos] - flap_start))
        result = {
            "stage": "policy_walk_v4", "status": episode_status,
            "episode_index": state_index, "trial": state.trial, "split": state.split,
            "pair_id": state.pair_id,
            "policy": {"name": self.policy_name.upper(), "checkpoint": str(self.checkpoint_path),
                       "checkpoint_step": _checkpoint_step(self.checkpoint_path, None),
                       "calib_mode": "mean_shift", "epsilon": 0,
                       "decision_interval_cycles": self.decision_interval_cycles},
            "contact_profile": "soft", "cycles": len(cycles["sim_time"]),
            "physics_steps": len(cycles["sim_time"]) * 20,
            "simulated_seconds": float(self.data.time - start_time),
            "event_times_s": event_times, "grasp_reached": event_times["grasp"] is not None,
            "transport_reached": event_times["transport"] is not None,
            "success": bool(success), "failure_cause": failure,
            "first_close": close_record,
            "closed_contact_count_max": int(closed_contact_count),
            "closed_max_normal_force_n": float(closed_force_max),
            "closed_1s_slip_mm": float(slip_max_m * 1000.0),
            "episode_min_hand_parcel_surface_distance_mm": float(min_surface * 1000.0),
            "gc_ik_failure_count": ik_failures if self.policy_name == "gc" else None,
            "gc_decision_count": len(decisions),
            "gc_ik_failure_rate": (float(ik_failures / len(decisions))
                                    if decisions and self.policy_name == "gc" else None),
            "gc_target_movement_mm_p50": (_percentiles(target_moves_mm, (50,))["p50"]
                                           if self.policy_name == "gc" else None),
            "gripper_open_close_transition_count": toggles,
            "begin_pelvis_pose": {"xyz_m": start_pelvis.tolist(), "rpy_deg": np.degrees(start_rpy).tolist()},
            "data_reference_pelvis_xy_yaw": {
                "x_m": float(state.T_world_base[0, 3]), "y_m": float(state.T_world_base[1, 3]),
                "yaw_deg": float(np.degrees(math.atan2(state.T_world_base[1, 0], state.T_world_base[0, 0]))),
            },
            "begin_contacts": start_contacts,
            "pelvis_z_change_max_mm": max_pelvis_dz * 1000.0,
            "pelvis_roll_pitch_change_max_deg": max_tilt_change,
            "box_flap_angle_change_max_deg": flap_delta.astype(float).tolist(),
            "non_finger_robot_object_force_max_n": nonfinger_force_max,
            "non_finger_robot_object_force_geom_pair": nonfinger_pair,
            "policy_grip_output_p50": _percentiles(z6_values, (50,))["p50"],
            "policy_grip_output_min": float(np.min(z6_values)) if z6_values else None,
            "gc_z6_p50": (_percentiles(z6_values, (50,))["p50"]
                          if self.policy_name == "gc" else None),
            "gc_z6_min": (float(np.min(z6_values))
                          if z6_values and self.policy_name == "gc" else None),
            "closed_decision_fraction": float(closed_cycles / max(1, len(cycles["sim_time"]))),
            "gc_closed_decision_fraction": float(closed_cycles / max(1, len(cycles["sim_time"]))),
            "gc_ik_position_error_mm_p50": (_percentiles(ik_position_errors_mm, (50,))["p50"]
                                             if self.policy_name == "gc" else None),
            "gc_ik_position_error_mm_p90": (_percentiles(ik_position_errors_mm, (90,))["p90"]
                                             if self.policy_name == "gc" else None),
            "wall_time_s": None,
            "discard_reason": failure if episode_status == "discarded" else None,
        }
        repeat = len(list(self.run_dir.glob(f"episode_{state_index}_r*_decisions.json"))) + 1
        stem = f"episode_{state_index}_r{repeat:02d}"
        rep = self.run_dir / f"{stem}.json"
        write_json_atomic(self.run_dir / f"{stem}_decisions.json", {"decisions": decisions})
        arrays_out = {key: np.asarray(value) for key, value in cycles.items()}
        arrays_out.update({"box_flap_angle_change_max_deg": flap_delta})
        _atomic_npz(self.run_dir / f"{stem}_cycles.npz", **arrays_out)
        elapsed_wall = time.perf_counter() - episode_started
        result["wall_time_s"] = float(elapsed_wall)
        write_json_atomic(rep, result)
        print(
            f"episode={state_index} status={episode_status} cycles={result['cycles']} "
            f"grasp={result['grasp_reached']} transport={result['transport_reached']} "
            f"success={result['success']} failure={failure}", flush=True,
        )
        torch.cuda.empty_cache()

    def release(self):
        payload, _ = self.request("release", duration_s=3.0)
        print("release started" if payload.get("ok") else f"release rejected: {payload.get('reason')}")

    def close(self):
        if self.closed:
            return
        if self.active:
            try:
                self.request("end")
            except (zmq.ZMQError, OSError):
                pass
        self.monitor.close()
        try:
            self.renderer.close()
            self.socket.close(0)
            torch.cuda.empty_cache()
        finally:
            self.closed = True


def parcel_qpos_from_model(model: mj.MjModel) -> int:
    joint = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "parcel_orange_free"))
    if joint < 0:
        raise RuntimeError("model has no parcel_orange_free joint")
    return int(model.jnt_qposadr[joint])


def run_c4_check() -> dict[str, Any]:
    hand = load_yaml(HAND_CONFIG_PATH)
    sim = load_yaml(SIM_CONFIG_PATH)
    mapping = hand["mapping"]
    stroke_config = sim["dex1_stroke"]
    stroke = Dex1Stroke(
        float(mapping["q_closed"]), float(mapping["q_open"]),
        float(stroke_config["closed_m"]), float(stroke_config["open_m"]),
    )
    inputs = np.asarray([-0.5, 0.0, 2.7, 4.0, 5.4, 6.0], dtype=np.float64)
    expected_grip = np.asarray([0.0, 0.0, 2.7, 4.0, 5.4, 5.4], dtype=np.float64)
    expected_jaw = np.asarray([-0.020, -0.020, 0.00225, 0.012963, 0.0245, 0.0245])
    sent = np.asarray([clip_grip_command(value, stroke.closed_rad, stroke.open_rad) for value in inputs])
    jaw = np.asarray(stroke.joint_target(sent), dtype=np.float64)
    closed = np.asarray([_command_is_closed(value, hand) for value in sent], dtype=bool)
    result = {
        "z6": inputs.tolist(), "step_grip_command": sent.tolist(),
        "jaw_target_m": jaw.tolist(), "closed_diagnostic": closed.tolist(),
        "max_grip_error_rad": float(np.max(np.abs(sent - expected_grip))),
        "max_jaw_error_m": float(np.max(np.abs(jaw - expected_jaw))),
        "continuous_clip_only": True,
    }
    if (not np.array_equal(sent, expected_grip) or np.max(np.abs(jaw - expected_jaw)) > 1e-5
            or not np.array_equal(closed, [True, True, True, False, False, False])):
        raise RuntimeError(f"C4 continuous Dex1 mapping check failed: {result}")
    print(json.dumps({"C4": "pass", **result}, indent=2))
    return result


def _report(root: Path, out: Path) -> None:
    episodes = []
    run_records = []
    health_rows = []
    for path in sorted(root.rglob("run.json")):
        run_records.append(json.loads(path.read_text(encoding="utf-8")))
    for path in sorted(root.rglob("health.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            health_rows.extend(csv.DictReader(stream))
    for path in sorted(root.rglob("episode_*_r*.json")):
        if path.name.endswith("_decisions.json"):
            continue
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("status") in ("complete", "operator_stopped", "discarded"):
            episodes.append(value)
    episodes.sort(key=lambda item: (int(item.get("episode_index", -1)), str(item.get("created_at", ""))))
    lines = ["# BOOST sim 평가 v4 — BC/GC walk 보고", "", f"입력 root: `{root}`", "",
             "| # | policy | checkpoint | trial | split | status | grasp s | transport s | success s | failure | close s | base surface mm | finger center mm | contacts max | force max N | slip mm | min surface mm | IK fail rate | target move p50 mm | grip toggles | grip output p50/min | closed fraction | pelvis dz mm | tilt deg | flap ΔL/R deg | nonfinger force N | wall s |",
             "|---:|---|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|"]
    for item in episodes:
        close = item.get("first_close") or {}
        event = item.get("event_times_s", {})
        policy = item.get("policy", {})
        flap = item.get("box_flap_angle_change_max_deg", [None, None])
        flap_text = ",".join("—" if value is None else f"{float(value):.4g}" for value in flap)
        grip_p50 = item.get("policy_grip_output_p50", item.get("gc_z6_p50"))
        grip_min = item.get("policy_grip_output_min", item.get("gc_z6_min"))
        grip_text = f"{grip_p50} / {grip_min}"
        values = [
            item.get("episode_index"), policy.get("name", "—"), policy.get("checkpoint", "—"),
            item.get("trial"), item.get("split"), item.get("status"),
            event.get("grasp"), event.get("transport"), event.get("success"), item.get("failure_cause"),
            close.get("time_s"), close.get("dex1_base_to_parcel_surface_mm"),
            close.get("finger_center_to_parcel_center_mm"), item.get("closed_contact_count_max"),
            item.get("closed_max_normal_force_n"), item.get("closed_1s_slip_mm"),
            item.get("episode_min_hand_parcel_surface_distance_mm"), item.get("gc_ik_failure_rate"),
            item.get("gc_target_movement_mm_p50"), item.get("gripper_open_close_transition_count"),
            grip_text, item.get("closed_decision_fraction", item.get("gc_closed_decision_fraction")),
            item.get("pelvis_z_change_max_mm"),
            item.get("pelvis_roll_pitch_change_max_deg"), flap_text,
            item.get("non_finger_robot_object_force_max_n"), item.get("wall_time_s"),
        ]
        lines.append("| " + " | ".join("—" if value is None else str(value) for value in values) + " |")
    lines += [
        "", "## 시작 pose 및 task-object 접촉", "",
        "| # | pelvis xyz m | pelvis rpy deg | data pelvis x/y/yaw | task-object contact count | contact names | nonfinger max force N | geom pair |",
        "|---:|---|---|---|---:|---|---:|---|",
    ]
    for item in episodes:
        pose = item.get("begin_pelvis_pose", {})
        ref = item.get("data_reference_pelvis_xy_yaw", {})
        contacts = item.get("begin_contacts", [])
        contact_names = ", ".join(f"{c.get('geom1')}/{c.get('geom2')}" for c in contacts) or "—"
        ref_text = f"{ref.get('x_m')}, {ref.get('y_m')}, {ref.get('yaw_deg')}"
        pair = item.get("non_finger_robot_object_force_geom_pair") or "—"
        lines.append(
            f"| {item.get('episode_index')} | {pose.get('xyz_m')} | {pose.get('rpy_deg')} | {ref_text} "
            f"| {len(contacts)} | {contact_names} | {item.get('non_finger_robot_object_force_max_n')} | {pair} |"
        )
    split_stats = {}
    for split in ("train", "held_out"):
        selected = [item for item in episodes if item.get("split") == split]
        causes: dict[str, int] = {}
        for item in selected:
            cause = item.get("failure_cause")
            if cause:
                causes[str(cause)] = causes.get(str(cause), 0) + 1
        split_stats[split] = {
            "count": len(selected), "success": sum(bool(item.get("success")) for item in selected),
            "grasp": sum(bool(item.get("grasp_reached")) for item in selected),
            "transport": sum(bool(item.get("transport_reached")) for item in selected),
            "failure_causes": causes,
        }
    lines += ["", "## Split 결과", "", "| split | episodes | success | grasp | transport | failure cause counts |", "|---|---:|---:|---:|---:|---|"]
    for split, value in split_stats.items():
        lines.append(f"| {split} | {value['count']} | {value['success']} | {value['grasp']} | {value['transport']} | `{json.dumps(value['failure_causes'], sort_keys=True)}` |")
    lines += ["", "## 요약 p50 / p90", "", "| metric | p50 | p90 | n |", "|---|---:|---:|---:|"]
    summary_fields = (
        ("first_close_finger_center_mm", lambda x: (x.get("first_close") or {}).get("finger_center_to_parcel_center_mm")),
        ("first_close_base_surface_mm", lambda x: (x.get("first_close") or {}).get("dex1_base_to_parcel_surface_mm")),
        ("closed_contact_count_max", lambda x: x.get("closed_contact_count_max")),
        ("closed_max_normal_force_n", lambda x: x.get("closed_max_normal_force_n")),
        ("closed_1s_slip_mm", lambda x: x.get("closed_1s_slip_mm")),
        ("episode_min_hand_parcel_surface_distance_mm", lambda x: x.get("episode_min_hand_parcel_surface_distance_mm")),
        ("gc_ik_failure_rate", lambda x: x.get("gc_ik_failure_rate")),
        ("gc_target_movement_mm_p50", lambda x: x.get("gc_target_movement_mm_p50")),
        ("policy_grip_output_p50", lambda x: x.get("policy_grip_output_p50", x.get("gc_z6_p50"))),
        ("gc_ik_position_error_mm_p50", lambda x: x.get("gc_ik_position_error_mm_p50")),
        ("gc_ik_position_error_mm_p90", lambda x: x.get("gc_ik_position_error_mm_p90")),
        ("pelvis_z_change_max_mm", lambda x: x.get("pelvis_z_change_max_mm")),
        ("pelvis_roll_pitch_change_max_deg", lambda x: x.get("pelvis_roll_pitch_change_max_deg")),
        ("non_finger_robot_object_force_max_n", lambda x: x.get("non_finger_robot_object_force_max_n")),
        ("wall_time_s", lambda x: x.get("wall_time_s")),
    )
    for key, getter in summary_fields:
        values = [float(value) for item in episodes if (value := getter(item)) is not None]
        summary = _percentiles(values)
        p50 = "—" if summary["p50"] is None else summary["p50"]
        p90 = "—" if summary["p90"] is None else summary["p90"]
        lines.append(f"| {key} | {p50} | {p90} | {summary['count']} |")
    all_close = [(item, item.get("first_close") or {}) for item in episodes]
    lines += ["", "## 거리 기준 수", "",
              f"- 닫힘 시 finger center–parcel center ≤20 mm인데 grasp 실패: {sum(bool(close) and close.get('finger_center_to_parcel_center_mm', math.inf) <= 20 and not item.get('grasp_reached') for item, close in all_close)}",
              f"- 닫힘 시 finger center–parcel center >50 mm: {sum(bool(close) and close.get('finger_center_to_parcel_center_mm', -math.inf) > 50 for _, close in all_close)}",
              f"- 닫힘 명령 미발생: {sum(not bool(close) for _, close in all_close)}", ""]
    record = run_records[-1] if run_records else {}
    equality = record.get("input_equality", {})
    grip_check = record.get("gripper_mapping_check", {})
    lockstep_check = record.get("lockstep_check", {})
    gpu = record.get("gpu_preflight", {})
    stop_rows = [row for row in health_rows if row.get("auto_stop") == "1"]
    numeric = lambda key: [int(row[key]) for row in health_rows if row.get(key, "").strip().isdigit()]
    lines += [
        "## 사전 검사 및 실행 자원", "",
        "| 항목 | 결과 | 값 | 기준 |", "|---|---|---:|---:|",
        f"| C2 입력 동일성 | {'pass' if equality.get('pass') is True else '—'} | max Δs̄′={equality.get('max_abs_state_difference', '—')}; T_goal Δ={equality.get('max_gc_T_goal_position_difference_mm', '—')} mm | ≤0.01; ≤1 mm |",
        f"| C4 continuous grip clip | {'pass' if grip_check.get('continuous_clip_only') is True else '—'} | jaw max error={grip_check.get('max_jaw_error_m', '—')} m | ≤1e-5 m |",
        f"| C5 lockstep | {'pass' if lockstep_check.get('pass') is True else '—'} | step Δ={lockstep_check.get('step_delta_s', '—')} s; no-step Δ={lockstep_check.get('no_step_delta_s', '—')} s | 0.04 s; 0 s |",
        f"| nvidia-smi preflight | {gpu.get('nvidia_smi', '—')} | {gpu.get('gpu_temperature_c', '—')} °C; {gpu.get('gpu_memory_used_mib', '—')} MiB | — |",
        f"| 최근 kernel GPU 오류 | {gpu.get('recent_kernel_error_count', '—')} | source={gpu.get('kernel_log_source', '—')} | 0 |",
        f"| health samples | {len(health_rows)} | GPU max={max(numeric('gpu_temperature_c'), default='—')} °C; GPU memory max={max(numeric('gpu_memory_used_mib'), default='—')} MiB; RSS max={max(numeric('rss_bytes'), default='—')} bytes | — |",
        f"| 자동 중단 | {'yes' if stop_rows else 'no'} | `{json.dumps(sorted({row.get('stop_reason', '') for row in stop_rows}), ensure_ascii=False)}` | no stop |",
        f"| MemoryMax | — | {record.get('memory_max_bytes', '—')} bytes | client 55% MemAvailable |",
        f"| 모델 signature | — | `{record.get('model_signature', '—')}` | client/server equal |",
        f"| selected policy/checkpoint | — | `{record.get('policy', 'gc')} / {record.get('checkpoint', '—')}` | — |",
        f"| C2 GC reference checkpoint | — | `{record.get('input_equality_gc_reference_checkpoint', record.get('checkpoint', '—'))}` | C2 goal check |",
    ]
    smoke_episode = next((item for item in episodes
                          if int(item.get("cycles", -1)) == 50
                          and item.get("policy", {}).get("name") in ("GC", "GC v2")), None)
    if smoke_episode is not None:
        episode_prefix = f"episode_{smoke_episode['episode_index']}_r"
        cycle_paths = sorted(root.rglob(f"{episode_prefix}*_cycles.npz"))
        finite = True
        for cycle_path in cycle_paths:
            with np.load(cycle_path, allow_pickle=False) as arrays:
                finite &= all(
                    bool(np.all(np.isfinite(arrays[name])))
                    for name in arrays.files if arrays[name].dtype.kind in "fiu"
                )
        required_files = {
            "run": any(path.is_file() for path in root.rglob("run.json")),
            "episode": any(path.is_file() for path in root.rglob(f"{episode_prefix}*.json")
                           if not path.name.endswith("_decisions.json")),
            "decisions": any(path.is_file() for path in root.rglob(f"{episode_prefix}*_decisions.json")),
            "cycles": bool(cycle_paths),
            "health": any(path.is_file() for path in root.rglob("health.csv")),
        }
        no_stop = not stop_rows
        c6_pass = (smoke_episode.get("status") == "complete" and finite and no_stop
                   and all(required_files.values()))
        lines += [
            f"| C6 50-cycle smoke | {'pass' if c6_pass else 'fail'} | cycles={smoke_episode.get('cycles')}; finite={finite}; monitor stop={not no_stop}; files={json.dumps(required_files, sort_keys=True)} | finite; run/episode/decisions/cycles/health; no stop |",
        ]
    lines += ["", "## 접촉 설정", ""]
    contact = record.get("contact_configuration", {})
    lines.append(f"- profile={contact.get('profile', 'soft')}; cone={contact.get('cone', '—')}; noslip_iterations={contact.get('noslip_iterations', '—')}; changed geoms={len(contact.get('changed_geoms', []))}")
    lines += ["", "| geom | before | after |", "|---|---|---|"]
    for item in contact.get("target_geom_values", []):
        before = item.get("before", {})
        values = item.get("after", {})
        lines.append(f"| {item.get('name')} | `{json.dumps(before, separators=(',', ':'))}` | `{json.dumps(values, separators=(',', ':'))}` |")
    lines.append("")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "report-gap":
        parser = argparse.ArgumentParser()
        parser.add_argument("report-gap")
        parser.parse_args()
        from boost.perception.policy_learning.v3_gap_diag import report_gap

        report_gap()
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "report-gray":
        from boost.perception.dataset_config import ANALYSIS_ROOT
        from boost.sim.mujoco.gc_walk_gray_client import OUTPUT_ROOT, _report

        parser = argparse.ArgumentParser()
        parser.add_argument("report-gray")
        parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
        parser.add_argument("--out", type=Path, default=ANALYSIS_ROOT / "gc_walk_gray/report.md")
        args = parser.parse_args()
        _report(args.root.expanduser().resolve(), args.out.expanduser().resolve())
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        parser = argparse.ArgumentParser()
        parser.add_argument("report")
        parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT_ROOT)
        parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[3] / "docs/reports/boost_sim_eval_v4_gc_walk.md")
        args = parser.parse_args()
        _report(args.root.expanduser().resolve(), args.out.expanduser().resolve())
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--scene", choices=("orange", "gray"), default="orange")
    parser.add_argument("--policy", choices=("gc", "bc", "gc_abs", "bc_v3", "gc_v3"), default=None,
                        help="policy family (default: gc)")
    parser.add_argument("--calib", choices=("mean_shift", "raw", "hybrid"), default="mean_shift")
    parser.add_argument(
        "--checkpoint", type=Path, default=None,
        help="checkpoint path; defaults to GC EMA 100k or BC EMA 25k by policy",
    )
    parser.add_argument("--v3-bundle", type=Path, default=None,
                        help="gray v3 input bundle (defaults to the attached SSD bundle)")
    parser.add_argument("--executor", choices=("wp0", "lead", "track"), default="wp0")
    parser.add_argument("--reach-mm", type=float, default=15.)
    parser.add_argument("--auto-run", action="store_true")
    parser.add_argument("--max-cycles", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--head-cam-calib", default="auto",
                        help="gray head-camera calibration: auto, none, or a calibration JSON path")
    parser.add_argument("--record-shadow", action="store_true",
                        help="record BC v3 samples for offline GC shadow inference (gray only)")
    parser.add_argument("--readout-every", type=int, default=1,
                        help="emit decision readout every N 0.2 s intervals; 0 disables it")
    parser.add_argument("--readout-noise", choices=("on", "off"), default="on",
                        help="include eight Gaussian-initialized flow samples in decision readout")
    parser.add_argument("--flow-noise", choices=("zero", "gauss"), default="zero",
                        help="flow initial state for executed v3 actions")
    parser.add_argument("--flow-seed", type=int, default=0,
                        help="base seed for --flow-noise gauss")
    parser.add_argument("--diag-only", action="store_true",
                        help="read one gray sim snapshot for v3 sim/real gap diagnostics")
    parser.add_argument("--diag-kind", choices=("phase", "region"), default=None,
                        help="select the gray phase or head-region diagnostic; default diag-only behavior is unchanged")
    parser.add_argument("--label", default=None, help="diagnostic sample label")
    parser.add_argument("--k", type=int, default=20, help="diagnostic real support trial count")
    args = parser.parse_args()
    if (args.executor != "wp0" or args.reach_mm != 15.) and (args.scene != "gray" or args.policy not in ("bc_v3", "gc_v3")):
        parser.error("chunk execution options require a gray v3 policy")
    if not np.isfinite(args.reach_mm) or args.reach_mm <= 0:
        parser.error("--reach-mm must be finite and positive")
    if args.auto_run and (args.scene != "gray" or not args.max_cycles or args.max_cycles <= 0 or args.diag_only):
        parser.error("--auto-run needs a gray policy run and positive --max-cycles")
    if args.record_shadow and (args.scene != "gray" or args.policy != "bc_v3"):
        parser.error("--record-shadow requires --scene gray --policy bc_v3")
    if args.readout_every < 0:
        parser.error("--readout-every must be non-negative")
    if args.scene != "gray" and (args.readout_every != 1 or args.readout_noise != "on"
                                  or args.flow_noise != "zero"):
        parser.error("decision readout and flow noise require --scene gray")
    if args.diag_kind is not None and not args.diag_only:
        parser.error("--diag-kind requires --diag-only")
    if not NORM_PATH.is_file():
        raise FileNotFoundError(f"policy v2 norm is missing: {NORM_PATH}")
    if args.scene == "gray":
        if args.policy not in ("bc", "gc_abs", "bc_v3", "gc_v3"):
            parser.error("--scene gray requires --policy bc, gc_abs, bc_v3, or gc_v3")
        from boost.sim.mujoco.gc_walk_gray_client import main as gray_main

        return gray_main(args)
    if args.diag_only:
        parser.error("--diag-only requires --scene gray and a v3 policy")
    if args.policy == "gc_abs":
        parser.error("--policy gc_abs is only available with --scene gray")
    if args.policy in ("bc_v3", "gc_v3"):
        parser.error("v3 policies are only available with --scene gray")
    if args.calib != "mean_shift":
        parser.error("--calib is only configurable with --scene gray")
    policy = args.policy or "gc"
    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = GC_CHECKPOINT if policy == "gc" else DEFAULT_BC_CHECKPOINT
    client = Client(
        args.endpoint, DEFAULT_OUTPUT_ROOT, policy=policy, checkpoint_path=checkpoint,
    )
    try:
        print("Commands: check | run [--yes] | release | quit", flush=True)
        print("During inference type 'stop' and press Enter to end; run can restart from HOLD.", flush=True)
        while True:
            try:
                line = input("gc-walk> ")
            except EOFError:
                break
            args = shlex.split(line)
            if not args:
                continue
            if args[0] == "check":
                client.check()
            elif args[0] == "release":
                client.release()
            elif args[0] == "quit":
                if client.active:
                    client.request("end")
                    client.active = False
                break
            elif args[0] == "run":
                sub = argparse.ArgumentParser(prog="run", add_help=False)
                sub.add_argument("--yes", action="store_true")
                options = sub.parse_args(args[1:])
                client._run_episode(options.yes)
                if client.monitor.stop_episode.is_set():
                    print(f"monitor requested stop: {client.monitor.stop_reason}")
                    break
            else:
                print("Commands: check | run [--yes] | release | quit")
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
