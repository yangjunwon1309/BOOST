"""Interactive DreamWaQ simulator endpoint for GC walk lockstep inference."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import mujoco
import mujoco.viewer
import glfw
import numpy as np
import yaml
import zmq
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

from boost.sim.mujoco.arm_gravity_ff import ArmGravityFF
from boost.sim.mujoco.episode_objects import EpisodeObjects
from boost.sim.mujoco.gray_alignment import (
    GrayAlignmentOverlay,
    load_walk_align_ref,
    select_reference,
)
from boost.sim.mujoco.hand_backends import Dex1Stroke
from boost.sim.mujoco.grasp_assist import GrayGraspAssist, GrayParcelPlacementRequests
from boost.sim.mujoco.path_dds_bridge import ARM_KD, ARM_KP
from boost.sim.mujoco.sim_eval_v2_common import (
    BODY_Q_COLUMNS,
    PREP_ROOT,
    RIGHT_ARM_JOINT_NAMES,
    compile_walk_model,
    load_initial_states,
    model_signature,
)
from boost.sim.mujoco.gc_walk_protocol import decode_message, encode_message
from boost.sim.mujoco.run_dds_sim import (
    BODY_JOINTS,
    KeyboardLocomotion,
    _actuator_by_joint,
    _dreamwaq_command,
    _id,
    _joint_addresses,
    _load_dreamwaq_components,
    _make_bridge_config,
    _sensor_address,
    _state_observation,
    _torque_limit,
)
from boost.sim.mujoco.teleop_viewer import TeleopViewer
from boost.sim.mujoco.unitree_sdk2py_bridge import UnitreeSdk2Bridge


PHYSICS_DT = 0.002
STEPS_PER_CYCLE = 20
DEFAULT_ENDPOINT = "tcp://127.0.0.1:5591"
GRAY_PARCEL_Y_STEP_M = 0.01
GRAY_REAL_CONFIG_PATH = Path("/media/yjw/Extreme SSD/boost_eval_in_gray_v3/real_config.json")
DEFAULT_GRAY_GRIP_CLOSE_THRESHOLD_RAD = 4.60249


def _gray_grip_close_threshold() -> tuple[float, str]:
    if not GRAY_REAL_CONFIG_PATH.is_file():
        return DEFAULT_GRAY_GRIP_CLOSE_THRESHOLD_RAD, "fallback"
    value = json.loads(GRAY_REAL_CONFIG_PATH.read_text(encoding="utf-8"))
    theta = float(value["grip_close_threshold_rad"])
    if not math.isfinite(theta):
        raise ValueError("real_config grip_close_threshold_rad must be finite")
    return theta, str(GRAY_REAL_CONFIG_PATH)


def _joint_name(model: mujoco.MjModel, geom_id: int) -> str:
    if geom_id < 0:
        return "flex:box_sponge"
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
    if name:
        return name
    body_id = int(model.geom_bodyid[geom_id])
    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or "body"
    return f"{body_name}:geom_{geom_id}"


def _is_task_object(model: mujoco.MjModel, geom_id: int) -> bool:
    if geom_id < 0:
        return True
    body_id = int(model.geom_bodyid[geom_id])
    body_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or "").lower()
    return "parcel" in body_name or "box" in body_name or "sponge" in body_name


def _contact_rows(model: mujoco.MjModel, data: mujoco.MjData, pelvis_id: int,
                  gray_flex_id: int = -1):
    root_id = int(model.body_rootid[pelvis_id])
    rows, names = [], []
    force = np.zeros(6, dtype=np.float64)
    for index in range(data.ncon):
        contact = data.contact[index]
        geom1, geom2 = int(contact.geom1), int(contact.geom2)
        body1 = int(model.geom_bodyid[geom1]) if geom1 >= 0 else -1
        body2 = int(model.geom_bodyid[geom2]) if geom2 >= 0 else -1
        robot1 = body1 >= 0 and int(model.body_rootid[body1]) == root_id
        robot2 = body2 >= 0 and int(model.body_rootid[body2]) == root_id
        if robot1 == robot2:
            continue
        object_geom = geom2 if robot1 else geom1
        if not _is_task_object(model, object_geom):
            continue
        mujoco.mj_contactForce(model, data, index, force)
        rows.append([geom1, geom2, float(contact.dist), abs(float(force[0]))])
        flex_ids = set(int(value) for value in getattr(contact, "flex", ()) if int(value) >= 0)
        if gray_flex_id >= 0 and gray_flex_id in flex_ids:
            names.append([
                "flex:parcel_gray" if geom1 < 0 else _joint_name(model, geom1),
                "flex:parcel_gray" if geom2 < 0 else _joint_name(model, geom2),
            ])
        else:
            names.append([_joint_name(model, geom1), _joint_name(model, geom2)])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4), names


def _contact_metrics(model: mujoco.MjModel, data: mujoco.MjData,
                     pelvis_id: int, finger_ids: set[int], parcel_id: int):
    root_id = int(model.body_rootid[pelvis_id])
    count, finger_force = 0, 0.0
    other_force, other_names = 0.0, None
    force = np.zeros(6, dtype=np.float64)
    for index in range(data.ncon):
        contact = data.contact[index]
        geom1, geom2 = int(contact.geom1), int(contact.geom2)
        if geom1 < 0 or geom2 < 0:
            continue
        body1 = int(model.geom_bodyid[geom1])
        body2 = int(model.geom_bodyid[geom2])
        robot1 = int(model.body_rootid[body1]) == root_id
        robot2 = int(model.body_rootid[body2]) == root_id
        if robot1 == robot2:
            continue
        robot_body, object_body = (body1, body2) if robot1 else (body2, body1)
        if not (object_body == parcel_id or "box" in (mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, object_body) or "").lower()):
            continue
        mujoco.mj_contactForce(model, data, index, force)
        normal = abs(float(force[0]))
        if robot_body in finger_ids and object_body == parcel_id:
            count += 1
            finger_force = max(finger_force, normal)
        elif normal > other_force:
            other_force = normal
            other_names = [_joint_name(model, geom1), _joint_name(model, geom2)]
    return count, finger_force, other_force, other_names


def _gray_contact_metrics(model: mujoco.MjModel, data: mujoco.MjData,
                          pelvis_id: int, finger_ids: set[int], flex_id: int):
    root_id = int(model.body_rootid[pelvis_id])
    count, finger_force = 0, 0.0
    other_force, other_names = 0.0, None
    force = np.zeros(6, dtype=np.float64)
    for index in range(data.ncon):
        contact = data.contact[index]
        flex_ids = {int(value) for value in getattr(contact, "flex", ()) if int(value) >= 0}
        if flex_id not in flex_ids:
            continue
        bodies = [int(model.geom_bodyid[int(geom)]) if int(geom) >= 0 else -1
                  for geom in (contact.geom1, contact.geom2)]
        robot_bodies = [body for body in bodies if body >= 0
                        and int(model.body_rootid[body]) == root_id]
        if not robot_bodies:
            continue
        robot_body = robot_bodies[0]
        mujoco.mj_contactForce(model, data, index, force)
        normal = abs(float(force[0]))
        names = [
            "flex:parcel_gray" if int(geom) < 0 else _joint_name(model, int(geom))
            for geom in (contact.geom1, contact.geom2)
        ]
        if robot_body in finger_ids:
            count += 1
            finger_force = max(finger_force, normal)
        elif normal > other_force:
            other_force = normal
            other_names = names
    return count, finger_force, other_force, other_names


def _snapshot(model, data, mode, dreamwaq_mode_name, keyboard_cmd, pelvis_id, *,
              scene="orange", gray_flex_id=-1):
    contacts, contact_names = _contact_rows(model, data, pelvis_id, gray_flex_id)
    return encode_message(
        {
            "ok": True,
            "sim_time": float(data.time),
            "mode": mode,
            "scene": scene,
            "dreamwaq_mode": dreamwaq_mode_name,
            "keyboard_cmd": np.asarray(keyboard_cmd, dtype=float).tolist(),
            "contact_names": contact_names,
        },
        {"qpos": data.qpos, "qvel": data.qvel, "contacts": contacts},
    )


def run(args, repo_root: Path) -> int:
    if args.controller != "dreamwaq":
        raise ValueError("--gc-eval-episode requires --controller dreamwaq")
    scene = str(getattr(args, "gc_eval_scene", "orange"))
    if scene not in ("orange", "gray"):
        raise ValueError("--gc-eval-scene must be orange or gray")
    seed = int(getattr(args, "gc_eval_seed", 0))
    table_dz = float(getattr(args, "table_dz", 0.0))
    if not math.isfinite(table_dz):
        raise ValueError("--table-dz must be finite")
    grasp_radius = float(getattr(args, "grasp_assist_radius", 0.02))
    grasp_window = float(getattr(args, "grasp_assist_window", 0.5))
    if not math.isfinite(grasp_radius) or grasp_radius < 0.0:
        raise ValueError("--grasp-assist-radius must be finite and non-negative")
    if not math.isfinite(grasp_window) or grasp_window < 0.0:
        raise ValueError("--grasp-assist-window must be finite and non-negative")
    if scene == "orange" and (args.gc_eval_episode is None or not 0 <= int(args.gc_eval_episode) < 16):
        raise ValueError("orange --gc-eval-episode must be in [0, 15]")
    if scene == "gray" and args.gc_eval_episode is not None:
        raise ValueError("--gc-eval-episode is not used with --gc-eval-scene gray")
    align_ref = load_walk_align_ref() if scene == "gray" else None
    parcel_ref_name = str(getattr(args, "parcel_ref", "median"))
    parcel_reference = (
        select_reference(align_ref, parcel_ref_name) if align_ref is not None else None
    )
    with args.config.open("r", encoding="utf-8") as stream:
        sim_config = yaml.safe_load(stream)
    hand_config_path = repo_root / sim_config["hand_config"]
    with hand_config_path.open("r", encoding="utf-8") as stream:
        hand_config = yaml.safe_load(stream)
    body_config_path = args.body_config or repo_root / sim_config["body_config"]
    if not body_config_path.is_absolute():
        body_config_path = repo_root / body_config_path
    with body_config_path.open("r", encoding="utf-8") as stream:
        body_config = yaml.safe_load(stream)
    default_q = np.asarray(body_config["default_angles"], dtype=np.float64).reshape(29)
    # Start both arms at the requested all-zero joint pose and hold it until inference starts.
    default_q[15:29] = 0.0
    startup_kp = np.asarray(body_config["kps"], dtype=np.float64).reshape(29)
    startup_kd = np.asarray(body_config["kds"], dtype=np.float64).reshape(29)
    dt = float(args.sim_dt if args.sim_dt is not None else sim_config.get("sim_dt", PHYSICS_DT))
    if not math.isclose(dt, PHYSICS_DT, abs_tol=1e-12):
        raise ValueError(f"GC walk simulator requires sim_dt={PHYSICS_DT}, got {dt}")
    args.interface = args.interface or sim_config.get("interface", "lo")
    args.domain_id = args.domain_id if args.domain_id is not None else int(sim_config.get("domain_id", 0))
    args.dreamwaq_export = args.dreamwaq_export or None
    export_value = args.dreamwaq_export or sim_config.get("dreamwaq_export")
    if export_value is None:
        raise ValueError("sim config must define DreamWaQ export")
    export_path = Path(export_value)
    if not export_path.is_absolute():
        export_path = repo_root / export_path
    receipt = json.loads((export_path / "backpack_payload.json").read_text(encoding="utf-8"))
    if receipt.get("backpack_enabled") is not True:
        raise ValueError("DreamWaQ export is not marked as backpack-trained")

    state = None
    if scene == "orange":
        states = load_initial_states()
        state = states[int(args.gc_eval_episode)]
    model, contact_record = compile_walk_model(scene=scene, table_dz=table_dz)
    model.opt.timestep = PHYSICS_DT
    data = mujoco.MjData(model)
    data.qpos[:7] = [0.0, 0.0, float(args.initial_height or sim_config.get("initial_height", .793)), 1, 0, 0, 0]
    root_argument = getattr(args, "start_root_qpos7", None)
    auto_place_after = getattr(args, "auto_place_after", None)
    if root_argument is not None:
        root = np.asarray([float(value) for value in root_argument.split(",")], dtype=np.float64)
        if root.shape != (7,) or not np.isfinite(root).all() or not np.isclose(np.linalg.norm(root[3:]), 1., atol=1e-6):
            raise ValueError("--start-root-qpos7 requires seven finite values and a unit quaternion")
        data.qpos[:7] = root
        if auto_place_after is None:
            auto_place_after = 2.
    initial_root = data.qpos[:7].tolist()
    _, body_qpos, body_dof = _joint_addresses(model, BODY_JOINTS)
    data.qpos[body_qpos] = default_q
    hand_backend_config = sim_config["dex1_stroke"]
    stroke = Dex1Stroke(
        float(hand_config["mapping"]["q_closed"]), float(hand_config["mapping"]["q_open"]),
        float(hand_backend_config["closed_m"]), float(hand_backend_config["open_m"]),
    )
    if not np.isclose(stroke.open_rad, 5.4) or not np.isclose(stroke.closed_rad, 0.0):
        raise RuntimeError("GC walk expects the v4 Dex1 continuous range [0, 5.4] rad")
    _, left_qpos, left_dof = _joint_addresses(model, ("left_dex1_finger_joint_1", "left_dex1_finger_joint_2"))
    _, right_qpos, right_dof = _joint_addresses(model, ("right_dex1_finger_joint_1", "right_dex1_finger_joint_2"))
    data.qpos[np.r_[left_qpos, right_qpos]] = stroke.open_m
    gray_flex_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "parcel_gray"))
    if scene == "gray":
        if gray_flex_id < 0:
            raise RuntimeError("gray walk model has no parcel_gray flex")
        EpisodeObjects(model, data, None, gray_flex_id=gray_flex_id,
                       gray_rng=np.random.default_rng(seed))
        mujoco.mj_forward(model, data)
        scene_objects = EpisodeObjects.from_current(model, data)
        theta, theta_source = _gray_grip_close_threshold()
        grasp_assist = GrayGraspAssist(
            model, gray_flex_id, theta_rad=theta,
            radius_m=grasp_radius, window_s=grasp_window,
            enabled=getattr(args, "grasp_assist", "on") == "on",
        )
        parcel_placement = GrayParcelPlacementRequests()
        parcel_joint = -1
        parcel_qpos = -1
    else:
        parcel_joint = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "parcel_orange_free"))
        if parcel_joint < 0:
            raise RuntimeError("walk model has no parcel_orange_free joint")
        parcel_qpos = int(model.jnt_qposadr[parcel_joint])
        parcel_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(parcel_quat, state.T_world_parcel[:3, :3].flatten())
        data.qpos[parcel_qpos:parcel_qpos + 7] = np.r_[state.T_world_parcel[:3, 3], parcel_quat]
        mujoco.mj_forward(model, data)
        scene_objects = EpisodeObjects.from_current(model, data)
        grasp_assist = None
        parcel_placement = None
        theta_source = None
    actuator_map = _actuator_by_joint(model)
    body_ids, _, _ = _joint_addresses(model, BODY_JOINTS)
    body_actuators = np.asarray([actuator_map[int(joint)] for joint in body_ids], dtype=int)
    left_ids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)) for name in (
        "left_dex1_finger_joint_1", "left_dex1_finger_joint_2")]
    right_ids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)) for name in (
        "right_dex1_finger_joint_1", "right_dex1_finger_joint_2")]
    left_actuator = actuator_map[left_ids[0]]
    right_actuator = actuator_map[right_ids[0]]
    torso_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    pelvis_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    parcel_id = _id(model, mujoco.mjtObj.mjOBJ_BODY,
                    "parcel_gray_origin" if scene == "gray" else "parcel_orange")
    finger_ids = {
        _id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in ("right_dex1_finger_link_1", "right_dex1_finger_link_2")
    }
    imu_quat_adr = _sensor_address(model, "imu_quat")
    imu_gyro_adr = _sensor_address(model, "imu_gyro")

    (DreamWaQPolicy, DreamWaQConfig, make_arm_source, joint_lower, joint_upper) = _load_dreamwaq_components()
    config_path = body_config_path
    dreamwaq_config = DreamWaQConfig(config_path)
    dreamwaq_config.default_angles = default_q.astype(np.float32).copy()
    policy = DreamWaQPolicy(export_path, device=args.dreamwaq_device)
    if policy.contract.action_dim != 12:
        policy.close()
        raise RuntimeError(f"expected backpack 12-action DreamWaQ export, got {policy.contract.action_dim}")
    torque_limit = np.asarray(policy.contract.torque_limit_sdk, dtype=np.float64).reshape(29)
    policy.reset(default_q.astype(np.float32))
    arm_source = make_arm_source(dreamwaq_config, net=args.interface)
    gravity = ArmGravityFF(
        tau_scale=float(dreamwaq_config.arm_tau_scale), tau_clamp=dreamwaq_config.arm_tau_clamp,
    )
    keyboard = KeyboardLocomotion(np.asarray(body_config["max_cmd"], dtype=np.float32))
    ChannelFactoryInitialize(args.domain_id, args.interface)
    bridge = UnitreeSdk2Bridge(_make_bridge_config(sim_config, hand_config, accept_low_cmd=False))
    nav_publisher = ChannelPublisher("rt/nav_cmd", String_)
    nav_publisher.Init()

    context = zmq.Context.instance()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    endpoint = args.gc_endpoint or DEFAULT_ENDPOINT
    socket.bind(endpoint)

    mode = "NORMAL" if auto_place_after is not None else "HOLD"
    automatic_placement_requested = False
    automatic_placement_error = None
    nonnormal_warning = False
    release_f5_warned = False
    reset_objects = False
    arm_target14 = data.qpos[body_qpos][15:29].copy()
    arm_lpf14 = arm_target14.copy()
    arm_tau14 = np.zeros(14, dtype=np.float64)
    right_grip_q = stroke.open_rad
    jaw_targets = np.asarray([stroke.open_m, stroke.open_m], dtype=np.float64)
    jaw_step = dt * float(hand_backend_config["max_speed_m_s"])
    control_dt = float(dreamwaq_config.control_dt)
    dreamwaq_next_time = 0.0
    dreamwaq_target_q15 = default_q[:15].astype(np.float32).copy()
    dreamwaq_mode_name = "stand"
    dreamwaq_mode = 0
    dreamwaq_policy_ms = 0.0
    physics_steps = 0
    release_start = None
    release_start_time = None
    release_duration = 3.0
    start_wall = time.monotonic()
    if scene == "orange":
        reference = state.T_world_base
        reference_yaw = math.atan2(reference[1, 0], reference[0, 0])
        print(
            f"[GC walk sim] K={args.gc_eval_episode} trial={state.trial} split={state.split} "
            f"data_pelvis_xy_yaw=({reference[0,3]:.4f},{reference[1,3]:.4f},{reference_yaw:.4f}) "
            f"model_signature={model_signature(model)} endpoint={endpoint}", flush=True,
        )
    else:
        print(
            f"[GC walk sim] scene=gray seed={seed} start=origin "
            f"model_signature={model_signature(model)} endpoint={endpoint}", flush=True,
        )
    print("[GC walk sim] starting in HOLD with all 14 arm joints at 0 rad; run from the client to infer, or release to enable keyboard teleop.", flush=True)
    if scene == "gray":
        print(
            "[GC walk sim] native gray contact settings unchanged; "
            f"recorded finger pads={len(contact_record['right_finger_pad_values'])} "
            "and parcel flex properties.",
            flush=True,
        )
    else:
        print(
            f"[GC walk sim] soft_contact={contact_record['profile']} "
            f"changed_geoms={len(contact_record['changed_geoms'])}", flush=True,
        )

    viewer = None
    gray_overlay = None
    if not args.headless:
        gray_parcel_y_moves: list[float] = []

        def on_key(key: int):
            nonlocal reset_objects, nonnormal_warning, release_f5_warned
            if scene == "gray" and key == glfw.KEY_F5:
                if mode in ("NORMAL", "HOLD", "EPISODE"):
                    parcel_placement.request(mode)
                elif mode == "RELEASE" and not release_f5_warned:
                    print("[GC walk sim] F5 ignored while mode=RELEASE", flush=True)
                    release_f5_warned = True
                return
            if scene == "gray" and mode in ("NORMAL", "HOLD"):
                if key == glfw.KEY_J:
                    gray_parcel_y_moves.append(-GRAY_PARCEL_Y_STEP_M)
                    return
                if key == glfw.KEY_L:
                    gray_parcel_y_moves.append(GRAY_PARCEL_Y_STEP_M)
                    return
            if mode == "NORMAL":
                if key == glfw.KEY_F5:
                    reset_objects = True
                else:
                    keyboard.on_key(key)
            elif not nonnormal_warning:
                print(f"[GC walk sim] keyboard/F5 ignored while mode={mode}", flush=True)
                nonnormal_warning = True
        if scene == "gray":
            gray_overlay = GrayAlignmentOverlay(
                model, data, gray_flex_id, align_ref, parcel_ref_name,
                table_dz=table_dz,
            )
            print(
                f"[GC walk sim] gray parcel reference={parcel_reference['name']}; "
                "F5 places parcel at the real grasp reference; "
                "J moves -Y 1 cm; L moves +Y 1 cm per press.",
                flush=True,
            )
        viewer = TeleopViewer(
            model, data, key_callback=on_key, camera_preview=bool(args.camera_preview),
            overlay_provider=gray_overlay,
        )

    def set_control():
        nonlocal dreamwaq_target_q15, dreamwaq_mode_name, dreamwaq_mode, dreamwaq_next_time
        nonlocal arm_lpf14, arm_tau14, dreamwaq_policy_ms, physics_steps, jaw_targets
        current_mode = mode
        if current_mode == "NORMAL":
            command, _, locomotion_mode = keyboard.command()
            policy.set_command(command)
            policy.set_locomotion_mode(locomotion_mode)
        else:
            command = np.zeros(3, dtype=np.float32)
            locomotion_mode = 0
            policy.set_command(command)
            policy.set_locomotion_mode(0)
        if data.time + 1e-9 >= dreamwaq_next_time:
            q29 = data.qpos[body_qpos].astype(np.float32, copy=True)
            dq29 = data.qvel[body_dof].astype(np.float32, copy=True)
            quat = data.sensordata[imu_quat_adr:imu_quat_adr + 4].astype(np.float32, copy=True)
            gyro = data.sensordata[imu_gyro_adr:imu_gyro_adr + 3].astype(np.float32, copy=True)
            dreamwaq_target_q15, dreamwaq_mode_name, inference_ns = policy.update(q29, dq29, quat, gyro)
            dreamwaq_policy_ms = float(inference_ns) / 1e6
            dreamwaq_mode = locomotion_mode
            dreamwaq_next_time += control_dt
            if dreamwaq_next_time <= data.time:
                dreamwaq_next_time = data.time + control_dt

        measured_q29 = data.qpos[body_qpos].astype(np.float64, copy=True)
        measured_dq29 = data.qvel[body_dof].astype(np.float64, copy=True)
        if current_mode == "NORMAL":
            arm_q, arm_kp, arm_kd, arm_tau = arm_source.get_arm_command()
            target_arm = np.asarray(arm_q, dtype=np.float64).reshape(14)
            kp = startup_kp[15:29].copy()
            kd = startup_kd[15:29].copy()
            kp[0:14] = np.asarray(arm_kp, dtype=np.float64).reshape(14)
            kd[0:14] = np.asarray(arm_kd, dtype=np.float64).reshape(14)
            tau = np.asarray(arm_tau, dtype=np.float64).reshape(14)
        else:
            alpha = 1.0 - math.exp(-dt / max(float(dreamwaq_config.arm_smoothing_tau), 1e-9))
            arm_lpf14 += alpha * (arm_target14 - arm_lpf14)
            kp = ARM_KP.astype(np.float64, copy=True)
            kd = ARM_KD.astype(np.float64, copy=True)
            tau = arm_tau14.copy()
            target_arm = arm_lpf14.copy()
            if physics_steps % STEPS_PER_CYCLE == 0:
                arm_tau14 = gravity.torque(measured_q29, arm_lpf14, data.qpos[3:7])
                tau = arm_tau14.copy()
        target_body = np.r_[dreamwaq_target_q15, target_arm].astype(np.float64)
        kp_body = startup_kp.copy()
        kd_body = startup_kd.copy()
        tau_body = np.zeros(29, dtype=np.float64)
        kp_body[15:29] = kp
        kd_body[15:29] = kd
        tau_body[15:29] = tau
        bounded_q, bounded_tau = _dreamwaq_command(
            target_body, kp_body, kd_body, tau_body, measured_q29, measured_dq29,
            torque_limit, joint_lower, joint_upper,
        )
        for qpos_adr, dof_adr, actuator_id, i in zip(body_qpos, body_dof, body_actuators, range(29)):
            effort = (bounded_tau[i] + kp_body[i] * (bounded_q[i] - data.qpos[qpos_adr])
                      - kd_body[i] * data.qvel[dof_adr])
            data.ctrl[actuator_id] = _torque_limit(model, int(actuator_id), effort)

        if current_mode == "NORMAL":
            left_q = float(bridge.get_hand_command_q(True)[0])
            right_q = float(bridge.get_hand_command_q(False)[0])
        else:
            left_q, right_q = stroke.open_rad, right_grip_q
        desired = stroke.joint_target(np.asarray([left_q, right_q], dtype=np.float64))
        jaw_targets += np.clip(desired - jaw_targets, -jaw_step, jaw_step)
        for q_des, qpos_adr, dof_adr, actuator_id in (
            (jaw_targets[0], left_qpos[0], left_dof[0], actuator_map[left_ids[0]]),
            (jaw_targets[1], right_qpos[0], right_dof[0], actuator_map[right_ids[0]]),
        ):
            hand_kp = float(args.hand_kp if args.hand_kp is not None else sim_config["hand_pd"]["kp"])
            hand_kd = float(args.hand_kd if args.hand_kd is not None else sim_config["hand_pd"]["kd"])
            effort = hand_kp * (q_des - data.qpos[qpos_adr]) - hand_kd * data.qvel[dof_adr]
            data.ctrl[actuator_id] = _torque_limit(model, actuator_id, effort)

    def advance_one():
        nonlocal physics_steps
        set_control()
        if grasp_assist is not None:
            grasp_assist.before_substep(data, mode=mode, grip_q=right_grip_q)
        mujoco.mj_step(model, data)
        if grasp_assist is not None:
            grasp_assist.after_substep(data)
        physics_steps += 1

    def snapshot():
        cmd, _, _ = keyboard.command() if mode == "NORMAL" else (np.zeros(3), 0.5, 0)
        payload, arrays = decode_message(_snapshot(
            model, data, mode, dreamwaq_mode_name, cmd, pelvis_id,
            scene=scene, gray_flex_id=gray_flex_id,
        ))
        if scene == "gray":
            payload.update({
                "episode": seed, "scene": "gray",
                "parcel_place_seq": parcel_placement.sequence,
                "parcel_place_time": parcel_placement.time_s,
                "table_dz_m": table_dz,
                "right_grip_q": float(right_grip_q),
                "grasp_assist": {**grasp_assist.config(), "theta_source": theta_source},
                **grasp_assist.snapshot(),
            })
        else:
            payload.update({"episode": int(args.gc_eval_episode), "trial": state.trial,
                            "split": state.split, "scene": "orange"})
        return encode_message(payload, arrays)

    def handle_request(frames: list[bytes]) -> list[bytes]:
        nonlocal mode, arm_target14, arm_lpf14, right_grip_q, release_start, release_start_time
        nonlocal release_duration
        request, arrays = decode_message(frames)
        op = request.get("command")
        if op == "hello":
            reply = {"ok": True, "episode": seed if scene == "gray" else args.gc_eval_episode,
                     "scene": scene, "model_signature": model_signature(model),
                     "timestep": float(model.opt.timestep), "mode": mode,
                     "table_dz_m": table_dz if scene == "gray" else 0.0,
                     "contact_configuration": contact_record}
            if scene == "orange":
                reply.update({"trial": state.trial, "split": state.split})
            else:
                reply["grasp_assist"] = {**grasp_assist.config(), "theta_source": theta_source}
                reply.update({
                    "parcel_place_seq": parcel_placement.sequence,
                    "parcel_place_time": parcel_placement.time_s,
                    "placed": parcel_placement.sequence > 0,
                    "placement_error": automatic_placement_error,
                    "start_root_qpos7": initial_root,
                    **grasp_assist.snapshot(),
                })
            return encode_message(reply)
        if op == "snapshot":
            return snapshot()
        if op == "begin":
            resume_from_hold = mode == "HOLD"
            if mode not in ("NORMAL", "HOLD"):
                return encode_message({"ok": False, "reason": f"mode is {mode}"})
            cmd, _, locomotion_mode = keyboard.command()
            speed = float(np.linalg.norm(data.qvel[3:5]))
            if not resume_from_hold and (locomotion_mode != 0 or np.linalg.norm(cmd) > 1e-8):
                return encode_message({"ok": False, "reason": "keyboard locomotion is active; press Space"})
            if speed > 0.05:
                return encode_message({"ok": False, "reason": f"pelvis horizontal speed {speed:.4f} m/s exceeds 0.05"})
            arm_target14 = data.qpos[body_qpos][15:29].astype(np.float64, copy=True)
            arm_lpf14 = arm_target14.copy()
            if not resume_from_hold:
                right_grip_q = stroke.open_rad
            mode = "EPISODE"
            return snapshot()
        if op == "step":
            if mode != "EPISODE":
                return encode_message({"ok": False, "reason": f"step is invalid in mode {mode}"})
            if "right_arm_q7" in arrays:
                right_arm = arrays["right_arm_q7"].reshape(-1)
            else:
                right_arm = np.asarray(request.get("right_arm_q7", []), dtype=np.float64)
            steps = int(request.get("physics_steps", STEPS_PER_CYCLE))
            grip = float(request.get("right_grip_q", right_grip_q))
            if right_arm.shape != (7,) or not np.all(np.isfinite(right_arm)) or not np.isfinite(grip):
                return encode_message({"ok": False, "reason": "invalid arm/grip command shape or value"})
            if steps != STEPS_PER_CYCLE:
                return encode_message({"ok": False, "reason": f"physics_steps must be {STEPS_PER_CYCLE}"})
            arm_target14[7:14] = right_arm
            right_grip_q = float(np.clip(grip, stroke.closed_rad, stroke.open_rad))
            z_min, z_max = float(data.qpos[2]), float(data.qpos[2])
            finger_n, finger_force, other_force, other_names = 0, 0.0, 0.0, None
            for _ in range(STEPS_PER_CYCLE):
                advance_one()
                z_min = min(z_min, float(data.qpos[2]))
                z_max = max(z_max, float(data.qpos[2]))
                if scene == "gray":
                    n, nf, no, names = _gray_contact_metrics(
                        model, data, pelvis_id, finger_ids, gray_flex_id,
                    )
                else:
                    n, nf, no, names = _contact_metrics(model, data, pelvis_id, finger_ids, parcel_id)
                finger_n = max(finger_n, n)
                finger_force = max(finger_force, nf)
                if no > other_force:
                    other_force, other_names = no, names
                if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
                    return encode_message({"ok": False, "reason": "nan"})
            result = snapshot()
            body, out_arrays = decode_message(result)
            body["step_stats"] = {
                "right_finger_parcel_contact_count_max": finger_n,
                "right_finger_parcel_normal_force_max_n": finger_force,
                "nonfinger_robot_object_normal_force_max_n": other_force,
                "nonfinger_robot_object_geom_pair": other_names,
                "pelvis_z_min_m": z_min, "pelvis_z_max_m": z_max,
            }
            if grasp_assist is not None:
                body["step_stats"].update({
                    "grasp_assist_nonpad_contact_normal_force_max_n":
                        grasp_assist.max_nonpad_contact_force_n,
                })
            return encode_message(body, out_arrays)
        if op == "end":
            if mode != "EPISODE":
                return encode_message({"ok": False, "reason": f"end is invalid in mode {mode}"})
            mode = "HOLD"
            return snapshot()
        if op == "release":
            if mode not in ("HOLD", "EPISODE"):
                return encode_message({"ok": False, "reason": f"release is invalid in mode {mode}"})
            if mode == "EPISODE":
                mode = "HOLD"
            release_start = arm_target14.copy()
            release_start_time = float(data.time)
            release_duration = float(request.get("duration_s", 3.0))
            if not np.isfinite(release_duration) or release_duration <= 0:
                return encode_message({"ok": False, "reason": "duration_s must be finite and positive"})
            right_grip_q = stroke.open_rad
            mode = "RELEASE"
            if grasp_assist is not None:
                grasp_assist.detach()
            return snapshot()
        return encode_message({"ok": False, "reason": f"unknown command {op!r}"})

    context = zmq.Context.instance()
    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)
    try:
        if viewer is not None:
            f5_message = (
                "F5 places the gray parcel at the real grasp reference."
                if scene == "gray" else "F5 restores objects."
            )
            print(f"[GC walk sim] W/S/A/D/Q/R move; Space stops; {f5_message}", flush=True)
        def process_gray_parcel_placement() -> None:
            nonlocal mode, automatic_placement_error
            pelvis_position = np.asarray(data.xpos[pelvis_id], dtype=np.float64).copy()
            pelvis_rotation = np.asarray(data.xmat[pelvis_id], dtype=np.float64).reshape(3, 3).copy()
            target_world = pelvis_position + pelvis_rotation @ np.asarray(
                parcel_reference["g"], dtype=np.float64,
            )
            pelvis_yaw = float(np.arctan2(pelvis_rotation[1, 0], pelvis_rotation[0, 0]))
            rollback_qpos = data.qpos[scene_objects._positions].copy()
            rollback_qvel = data.qvel[scene_objects._velocities].copy()
            rollback_warmstart = data.qacc_warmstart[scene_objects._velocities].copy()

            def rollback_parcel() -> None:
                data.qpos[scene_objects._positions] = rollback_qpos
                data.qvel[scene_objects._velocities] = rollback_qvel
                data.qacc_warmstart[scene_objects._velocities] = rollback_warmstart
                mujoco.mj_forward(model, data)

            placement = parcel_placement.process(
                mode, data,
                lambda: scene_objects.place_gray_aligned(
                    model, data, gray_flex_id, target_world[:2], pelvis_yaw,
                ),
                assist=grasp_assist, rollback=rollback_parcel,
            )
            if placement is None:
                return
            if automatic_placement_requested and auto_place_after is not None:
                if placement.get("placed"):
                    mode = "HOLD"
                else:
                    automatic_placement_error = placement.get("reason", "parcel placement failed")
            vertex_start = int(model.flex_vertadr[gray_flex_id])
            vertex_stop = vertex_start + int(model.flex_vertnum[gray_flex_id])
            parcel_center_world = np.asarray(
                data.flexvert_xpos[vertex_start:vertex_stop], dtype=np.float64,
            ).mean(axis=0)
            parcel_center_pelvis = pelvis_rotation.T @ (parcel_center_world - pelvis_position)
            target_error_mm = float(np.linalg.norm(
                parcel_center_pelvis[:2] - np.asarray(parcel_reference["g"], dtype=np.float64)[:2]
            ) * 1000.0)
            collision_geoms = sorted({
                name for contact in placement.get("collisions", []) for name in contact["geoms"]
            })
            print(
                f"[GC walk sim] F5 (mode={mode}) parcel 재배치 "
                f"seq={parcel_placement.sequence} t={parcel_placement.time_s:.3f}; "
                f"ref={parcel_reference['name']} target_pelvis_xy_m="
                f"{np.asarray(parcel_reference['g'], dtype=np.float64)[:2].round(5).tolist()} "
                f"target_world_xyz_m={target_world.round(5).tolist()} "
                f"parcel_target_center_world_xyz_m="
                f"{np.asarray(placement.get('target_center_world_m', [np.nan] * 3)).round(5).tolist()} "
                f"parcel_center_pelvis_xy_m={parcel_center_pelvis[:2].round(5).tolist()} "
                f"target_delta_mm={target_error_mm:.3f} "
                f"contact_check={placement.get('contact_check', 'failed')} "
                f"placed={placement.get('placed', False)} reason={placement.get('reason')} "
                f"collision_count={len(placement.get('collisions', []))} "
                f"collision_geoms={collision_geoms}",
                flush=True,
            )

        sim_period = float(model.opt.timestep)
        next_tick = time.monotonic()
        next_nav = next_tick
        next_view_sync = next_tick
        nav_seq = 0
        running = True
        table_recommendation_printed = False
        while running and (viewer is None or viewer.is_running()):
            now = time.monotonic()
            if reset_objects and mode == "NORMAL":
                reset_objects = False
                scene_objects.reset(model, data)
                print("[GC walk sim] F5 restored the parcel and object state.", flush=True)
            if auto_place_after is not None and not automatic_placement_requested and mode == "NORMAL":
                if float(data.time) + 1.e-9 >= auto_place_after:
                    automatic_placement_requested = parcel_placement.request(mode)
            if scene == "gray" and parcel_placement.pending and mode in ("NORMAL", "HOLD", "EPISODE"):
                process_gray_parcel_placement()
            if scene == "gray" and viewer is not None and gray_parcel_y_moves:
                delta_y = float(sum(gray_parcel_y_moves))
                gray_parcel_y_moves.clear()
                if delta_y:
                    parcel_y = EpisodeObjects.translate_gray_y(
                        model, data, gray_flex_id, delta_y,
                    )
                    print(
                        f"[GC walk sim] gray parcel Y {delta_y:+.3f} m; "
                        f"center Y={parcel_y:+.4f} m.",
                        flush=True,
                    )
            events = dict(poller.poll(0))
            if socket in events and events[socket] & zmq.POLLIN:
                frames = socket.recv_multipart()
                try:
                    response = handle_request(frames)
                except Exception as exc:
                    response = encode_message({"ok": False, "reason": f"{type(exc).__name__}: {exc}"})
                socket.send_multipart(response)
                if len(response) and b'"reason":"nan"' in response[0]:
                    running = False
            command, _, _ = keyboard.command()
            if mode != "NORMAL":
                command = np.zeros(3, dtype=np.float32)
            if now >= next_nav:
                nav_publisher.Write(String_(json.dumps({
                    "vx": float(command[0]), "vy": float(command[1]), "wz": float(command[2]),
                    "seq": nav_seq, "state": "keyboard" if viewer is not None and mode == "NORMAL" else "idle",
                }, separators=(",", ":"))))
                nav_seq += 1
                next_nav = now + .02
            obs = _state_observation(
                model, data, body_qpos, body_dof, body_actuators,
                left_qpos[:1], left_dof[:1], np.asarray([actuator_map[left_ids[0]]]),
                right_qpos[:1], right_dof[:1], np.asarray([actuator_map[right_ids[0]]]), torso_id,
            )
            bridge.PublishLowState(obs)
            if mode == "RELEASE":
                elapsed = max(0.0, float(data.time) - float(release_start_time))
                fraction = min(1.0, elapsed / release_duration)
                arm_target14 = release_start + fraction * (default_q[15:29] - release_start)
                if fraction >= 1.0:
                    mode = "NORMAL"
                    keyboard.on_key(ord(" "))
            frozen_after_placement = (auto_place_after is not None and mode == "HOLD"
                                      and parcel_placement.sequence > 0)
            if mode != "EPISODE" and not frozen_after_placement:
                advance_one()
                if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
                    raise RuntimeError("NaN in simulator state")
            if scene == "gray" and not table_recommendation_printed and data.time >= 3.0:
                table_recommendation_printed = True
                if align_ref is not None and "h_table_real_m" in align_ref:
                    tabletop_id = int(mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop",
                    ))
                    tabletop_rotation = data.geom_xmat[tabletop_id].reshape(3, 3)
                    tabletop_top_z = float(
                        data.geom_xpos[tabletop_id, 2]
                        + tabletop_rotation[2, 2] * model.geom_size[tabletop_id, 2]
                    )
                    sim_table_pelvis_z = tabletop_top_z - float(data.xpos[pelvis_id, 2])
                    real_table_z = float(align_ref["h_table_real_m"])
                    recommended_dz = table_dz + real_table_z - sim_table_pelvis_z
                    print(
                        "[GC walk sim] after 3 s stand: "
                        f"sim_table_top_pelvis_z={sim_table_pelvis_z * 100:.1f} cm, "
                        f"real_table_estimate={real_table_z * 100:.1f} cm, "
                        f"recommended --table-dz={recommended_dz * 100:.1f} cm "
                        f"({recommended_dz:.5f} m)",
                        flush=True,
                    )
                else:
                    print(
                        "[GC walk sim] table-dz recommendation unavailable: "
                        "align_ref_v2.json with h_table_real_m is missing.",
                        flush=True,
                    )
            if viewer is not None and now >= next_view_sync:
                viewer.sync()
                next_view_sync = now + 1.0 / 30.0
            next_tick += sim_period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -5 * sim_period:
                next_tick = time.monotonic()
        return 0
    finally:
        if viewer is not None:
            viewer.close()
        socket.close(0)
        try:
            close = getattr(arm_source, "close", None)
            if callable(close):
                close()
        finally:
            policy.close()
