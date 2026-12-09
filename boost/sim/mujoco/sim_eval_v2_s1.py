"""Run the S1 open-loop physical-possibility gate for sim evaluation v2."""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import resource
import tempfile
import time
import uuid
import gc
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .sim_eval_v2_common import (
    ARM_COMMAND_COLUMNS,
    CAMERA_NAMES,
    JOINT_NAMES_29,
    PREP_ROOT,
    RIGHT_ARM_JOINT_NAMES,
    SIM_EVAL_ROOT,
    _PinModel,
    _actuator_id,
    _joint_dof_address,
    _joint_qpos_address,
    arm_pd_control,
    command_at_time,
    compile_model,
    contact_profile_record,
    dex1_control,
    initialize_data,
    load_initial_states,
    load_yaml,
    model_configuration_record,
    mujoco_body_pose,
    pin_fk_world,
    read_rows,
    transform_error,
)


S1_ROOT = SIM_EVAL_ROOT / "s1"
PROFILES = ("v0", "soft")
CONTROL_DT = 1.0 / 25.0
PHYSICS_DT = 0.002
PHYSICS_STEPS_PER_CYCLE = round(CONTROL_DT / PHYSICS_DT)
MAX_CYCLES = 750
REST_SECONDS = 2.0
SUCCESS_OPEN_SECONDS = 1.0
LIFT_THRESHOLD_M = 0.03
EPISODE_WORKERS = 2
_WORKER_MODEL = None
_WORKER_CONTACT = None
_WORKER_LOCKED_JOINTS = None


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json_once(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, default=_json_default)
        stream.write("\n")


def _pss_kib() -> int | None:
    try:
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def _percentile(values: list[float], point: float) -> float | None:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    return float(np.percentile(finite, point)) if len(finite) else None


def _input_row_payload(state) -> dict:
    return {
        "trial": state.trial,
        "trial_number": state.trial_number,
        "split": state.split,
        "pair_id": state.pair_id,
        "head_sequence": state.head_sequence,
        "start_elapsed_s": state.start_elapsed_s,
        "q29": state.q29.tolist(),
        "T_world_base": state.T_world_base.tolist(),
        "T_world_parcel": state.T_world_parcel.tolist(),
        "pair_base_position_reconstruction_error_m": state.pair_base_position_error_m,
        "pair_parcel_position_reconstruction_error_m": state.pair_parcel_position_error_m,
        "base_tag_reprojection_px": state.base_tag_reprojection_px,
        "parcel_tag_reprojection_px": state.parcel_tag_reprojection_px,
    }


def _fixed_world_pose(model: mj.MjModel, data: mj.MjData, body_name: str) -> np.ndarray:
    return mujoco_body_pose(model, data, body_name)


def _relative_position(T_world_box: np.ndarray, point_world: np.ndarray) -> np.ndarray:
    return T_world_box[:3, :3].T @ (np.asarray(point_world) - T_world_box[:3, 3])


def _box_classification(model: mj.MjModel, data: mj.MjData,
                        parcel_position: np.ndarray) -> tuple[bool, bool, np.ndarray]:
    box = _fixed_world_pose(model, data, "fixed_open_cardboard_box")
    local = _relative_position(box, parcel_position)
    transport = abs(local[0]) <= 0.1 and abs(local[1]) <= 0.1185 and local[2] >= 0.099
    inside = (
        abs(local[0]) <= 0.096 and abs(local[1]) <= 0.1145
        and 0.0135 <= local[2] <= 0.099
    )
    return bool(transport), bool(inside), local


def _right_hand_world(model: mj.MjModel, data: mj.MjData) -> tuple[np.ndarray, np.ndarray]:
    body_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
    return data.xpos[body_id].copy(), data.xmat[body_id].reshape(3, 3).copy()


def _contact_forces(model: mj.MjModel, data: mj.MjData,
                    finger_bodies: set[int], parcel_body: int) -> list[float]:
    forces = []
    local = np.zeros(6, dtype=np.float64)
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        geom1, geom2 = int(contact.geom1), int(contact.geom2)
        body1, body2 = int(model.geom_bodyid[geom1]), int(model.geom_bodyid[geom2])
        if ((body1 in finger_bodies and body2 == parcel_body)
                or (body2 in finger_bodies and body1 == parcel_body)):
            mj.mj_contactForce(model, data, contact_index, local)
            forces.append(float(np.linalg.norm(local[:3])))
    return forces


def _render_frame(renderer: mj.Renderer, model: mj.MjModel,
                  data: mj.MjData, camera: str) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    return cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)


def _open_video(path: Path, fps: float = 25.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.mp4")
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480),
    )
    if not writer.isOpened():
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"OpenCV could not create the requested S1 video: {path}")
    return writer, temporary


def _finish_video(writer, temporary: Path, path: Path) -> None:
    writer.release()
    if path.exists():
        temporary.unlink(missing_ok=True)
        raise FileExistsError(f"refusing to overwrite S1 video: {path}")
    os.link(temporary, path)
    temporary.unlink(missing_ok=True)


def _result_path(profile: str, trial: str) -> Path:
    return S1_ROOT / profile / "episodes" / f"{trial}.json"


def _video_path(profile: str, trial: str) -> Path:
    return S1_ROOT / profile / "videos" / f"{trial}.mp4"


def _resume_result(profile: str, state, video_required: bool) -> dict | None:
    path = _result_path(profile, state.trial)
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    expected = _input_row_payload(state)
    if result.get("status") != "complete" or result.get("initial_state") != expected:
        raise RuntimeError(f"existing S1 episode result is incomplete or has different inputs: {path}")
    if video_required and not _video_path(profile, state.trial).is_file():
        raise RuntimeError(f"completed S1 episode is missing its required video: {_video_path(profile, state.trial)}")
    return result


def _run_rest_check(model: mj.MjModel, profile: str, contact: dict,
                    locked_joints: list[str], state) -> dict:
    data = mj.MjData(model)
    initialize_data(model, data, state, locked_joints)
    initial_parcel = data.xpos[int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "parcel_orange"))].copy()
    initial_time = float(data.time)
    parcel_positions = []
    finite = True
    pss_max = _pss_kib()
    hold_arm = np.asarray([float(state.row[column]) for column in ARM_COMMAND_COLUMNS], dtype=np.float64)
    hold_hand = float(state.row["dex1_right_cmd_q"])
    steps = round(REST_SECONDS / float(model.opt.timestep))
    started = time.perf_counter()
    for _ in range(steps):
        arm_pd_control(model, data, hold_arm)
        dex1_control(model, data, hold_hand)
        mj.mj_step(model, data)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            finite = False
            break
        parcel_positions.append(data.xpos[int(mj.mj_name2id(
            model, mj.mjtObj.mjOBJ_BODY, "parcel_orange",
        ))].copy())
        value = _pss_kib()
        if value is not None:
            pss_max = value if pss_max is None else max(pss_max, value)
    positions = np.asarray(parcel_positions, dtype=np.float64)
    displacement = np.linalg.norm(positions - initial_parcel[None, :], axis=1) if len(positions) else np.asarray([])
    return {
        "profile": profile,
        "simulated_seconds": float(data.time - initial_time),
        "steps": int(steps),
        "no_nan": bool(finite),
        "hard_pass": bool(finite),
        "parcel_sinking_depth_mm": float(max(0.0, initial_parcel[2] - np.min(positions[:, 2])) * 1000.0)
        if len(positions) else None,
        "parcel_wobble_displacement_mm_p90": _percentile((displacement * 1000.0).tolist(), 90),
        "wall_time_s": float(time.perf_counter() - started),
        "max_pss_kib": pss_max,
        "contact_profile": contact,
    }


def run_hard_checks() -> dict:
    check_path = S1_ROOT / "hard_checks.json"
    if check_path.is_file():
        saved = json.loads(check_path.read_text(encoding="utf-8"))
        if (saved.get("qpos_mapping", {}).get("hard_pass") is not True
                or len(saved.get("qpos_mapping", {}).get("per_trial", [])) != 16
                or len(saved.get("rest_checks", [])) != len(PROFILES)
                or not all(item.get("no_nan") is True for item in saved["rest_checks"])):
            raise RuntimeError(f"saved S1 hard-check output is incomplete or failed: {check_path}")
        return saved
    states = load_initial_states()
    pin_model = _PinModel()
    mapping_model, _, mapping_locks = compile_model("v0")
    mapping = []
    qpos_states = []
    max_position_error = 0.0
    max_rotation_error = 0.0
    for state in states:
        data = mj.MjData(mapping_model)
        initialize_data(mapping_model, data, state, mapping_locks)
        sim = mujoco_body_pose(mapping_model, data, "right_dex1_base_link")
        pin_pose = pin_fk_world(pin_model, state)
        position, rotation = transform_error(pin_pose, sim)
        max_position_error = max(max_position_error, position)
        max_rotation_error = max(max_rotation_error, rotation)
        mapping.append({
            "trial": state.trial, "pair_id": state.pair_id,
            "position_error_mm": position * 1000.0,
            "rotation_error_deg": math.degrees(rotation),
            "pair_base_position_reconstruction_error_mm": state.pair_base_position_error_m * 1000.0,
            "pair_parcel_position_reconstruction_error_mm": state.pair_parcel_position_error_m * 1000.0,
            "base_tag_reprojection_px": state.base_tag_reprojection_px,
            "parcel_tag_reprojection_px": state.parcel_tag_reprojection_px,
        })
        qpos_states.append(state)
    mapping_pass = max_position_error <= 0.001 and max_rotation_error <= math.radians(0.5)
    if not mapping_pass:
        raise RuntimeError(
            "qpos mapping hard check failed: "
            f"position={max_position_error * 1000:.4f} mm, rotation={math.degrees(max_rotation_error):.4f} deg"
        )

    rest_checks = []
    for profile in PROFILES:
        model, contact, locked = compile_model(profile)
        record = _run_rest_check(model, profile, contact_profile_record(model, contact),
                                 locked, qpos_states[0])
        if not record["hard_pass"]:
            raise RuntimeError(f"2 s rest check hard failure for {profile}: NaN detected")
        rest_checks.append(record)

    result = {
        "stage": "S1 hard checks",
        "initial_state_count": len(states),
        "qpos_mapping": {
            "hard_pass": bool(mapping_pass),
            "position_error_mm_max": max_position_error * 1000.0,
            "rotation_error_deg_max": math.degrees(max_rotation_error),
            "limits_mm_deg": [1.0, 0.5],
            "per_trial": mapping,
        },
        "rest_checks": rest_checks,
        "worker_count": 1,
        "max_pss_kib": max((item["max_pss_kib"] or 0 for item in rest_checks), default=0),
    }
    S1_ROOT.mkdir(parents=True, exist_ok=True)
    _write_json_once(check_path, result)
    return result


def _episode(model: mj.MjModel, profile: str, contact: dict,
             locked_joints: list[str], state, video_required: bool) -> dict:
    data = mj.MjData(model)
    initialize_data(model, data, state, locked_joints)
    parcel_body = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "parcel_orange"))
    finger_bodies = {
        int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_finger_link_1")),
        int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_finger_link_2")),
    }
    parcel_initial = data.xpos[parcel_body].copy()
    hand_config = load_yaml(Path(__file__).resolve().parents[3] / "configs/hands/dex1_1.yaml")
    sim_config = load_yaml(Path(__file__).resolve().parents[3] / "configs/sim/mujoco_dex1.yaml")
    closed_q = float(hand_config["mapping"]["q_closed"])
    open_q = float(hand_config["mapping"]["q_open"])
    output = {
        "stage": "S1", "status": "running", "profile": profile,
        "initial_state": _input_row_payload(state),
        "contact_profile": contact_profile_record(model, contact),
        "configuration": model_configuration_record(model, contact),
        "max_cycles": MAX_CYCLES, "control_hz": 25,
        "event_times_s": {"grasp": None, "transport": None, "success": None},
        "contact_while_closing": {"contact_count": 0, "maximum_force_n": 0.0},
        "closed_hand_slip_mm": 0.0,
        "failure_cause": None,
        "video": None,
    }

    times = np.asarray([float(row["elapsed_s"]) for row in state.rows], dtype=np.float64)
    valid_times = times[np.isfinite(times)]
    end_elapsed = min(state.start_elapsed_s + 30.0, float(valid_times[-1]))
    max_cycles_by_data = max(0, int(math.floor((end_elapsed - state.start_elapsed_s) / CONTROL_DT)) + 1)
    cycle_count = min(MAX_CYCLES, max_cycles_by_data)
    if cycle_count <= 0:
        raise RuntimeError(f"trial ends before the initial pair frame: {state.trial}")

    renderer = None
    writer = None
    temp_video = None
    final_video = _video_path(profile, state.trial)
    if video_required:
        renderer = mj.Renderer(model, width=640, height=480)
        writer, temp_video = _open_video(final_video)

    arm_target = np.asarray([float(state.row[column]) for column in ARM_COMMAND_COLUMNS], dtype=np.float64)
    grip_target = float(state.row["dex1_right_cmd_q"])
    previous_grip = grip_target
    closing_interval = False
    relative_start = None
    max_slip_m = 0.0
    open_stable_cycles = 0
    parcel_lift = False
    transport_reached = False
    success = False
    failure = None
    contact_count = 0
    maximum_contact_force = 0.0
    pss_max = _pss_kib()
    started = time.perf_counter()
    steps_done = 0
    try:
        for cycle in range(cycle_count):
            elapsed = cycle * CONTROL_DT
            absolute_time = state.start_elapsed_s + elapsed
            arm_target, grip_target = command_at_time(state.rows, state.start_row_index, absolute_time)
            if grip_target < previous_grip - 1.0e-8:
                closing_interval = True
            elif grip_target > previous_grip + 1.0e-8:
                closing_interval = False
            previous_grip = grip_target
            hand_closed = grip_target <= closed_q + 1.0e-8
            hand_open = grip_target >= open_q - 1.0e-8

            for _ in range(PHYSICS_STEPS_PER_CYCLE):
                arm_pd_control(model, data, arm_target)
                dex1_control(model, data, grip_target)
                mj.mj_step(model, data)
                steps_done += 1
                if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                    failure = "nan"
                    break
                if closing_interval:
                    forces = _contact_forces(model, data, finger_bodies, parcel_body)
                    contact_count += len(forces)
                    if forces:
                        maximum_contact_force = max(maximum_contact_force, max(forces))
                if hand_closed:
                    hand_pos, hand_rotation = _right_hand_world(model, data)
                    parcel_pos = data.xpos[parcel_body].copy()
                    relative = hand_rotation.T @ (parcel_pos - hand_pos)
                    if relative_start is None:
                        relative_start = relative.copy()
                    max_slip_m = max(max_slip_m, float(np.linalg.norm(relative - relative_start)))
            if failure:
                break

            current_elapsed = min((cycle + 1) * CONTROL_DT, float(data.time))
            parcel_pos = data.xpos[parcel_body].copy()
            lifted = hand_closed and float(parcel_pos[2] - parcel_initial[2]) >= LIFT_THRESHOLD_M
            if lifted and output["event_times_s"]["grasp"] is None:
                output["event_times_s"]["grasp"] = float(current_elapsed)
                parcel_lift = True
            above_box, inside_box, _ = _box_classification(model, data, parcel_pos)
            if above_box and output["event_times_s"]["transport"] is None:
                output["event_times_s"]["transport"] = float(current_elapsed)
                transport_reached = True
            if inside_box and hand_open:
                open_stable_cycles += 1
                if open_stable_cycles >= round(SUCCESS_OPEN_SECONDS / CONTROL_DT):
                    success = True
                    output["event_times_s"]["success"] = float(current_elapsed)
                    break
            else:
                open_stable_cycles = 0

            if writer is not None:
                writer.write(_render_frame(renderer, model, data, "table_overview"))
            value = _pss_kib()
            if value is not None:
                pss_max = value if pss_max is None else max(pss_max, value)
    finally:
        if renderer is not None:
            renderer.close()
        if writer is not None and temp_video is not None:
            _finish_video(writer, temp_video, final_video)

    if failure is None and not success:
        if output["event_times_s"]["grasp"] is None:
            failure = "no_grasp"
        elif output["event_times_s"]["transport"] is None:
            failure = "no_transport"
        elif float(data.xpos[parcel_body, 2]) < 0.0:
            failure = "fell_below_floor"
        elif open_stable_cycles > 0:
            failure = "release_not_stable_for_1s"
        else:
            failure = "timeout"
    output.update({
        "status": "complete", "grasp_reached": output["event_times_s"]["grasp"] is not None,
        "transport_reached": output["event_times_s"]["transport"] is not None,
        "success": bool(success), "failure_cause": None if success else failure,
        "contact_while_closing": {
            "contact_count": int(contact_count),
            "maximum_force_n": float(maximum_contact_force),
        },
        "closed_hand_slip_mm": float(max_slip_m * 1000.0),
        "simulated_seconds": float(data.time), "cycles": int(min(cycle_count, cycle + 1)),
        "physics_steps": int(steps_done), "wall_time_s": float(time.perf_counter() - started),
        "max_pss_kib": pss_max, "episode_workers_max": EPISODE_WORKERS,
        "parcel_final_position_world_m": data.xpos[parcel_body].astype(float).tolist(),
        "video": str(final_video.relative_to(SIM_EVAL_ROOT)) if video_required else None,
    })
    return output


def _summary(profile: str, results: list[dict], contact_record: dict,
             config: dict) -> dict:
    failure_distribution: dict[str, int] = {}
    for item in results:
        cause = str(item["failure_cause"] or "success")
        failure_distribution[cause] = failure_distribution.get(cause, 0) + 1
    return {
        "stage": "S1", "profile": profile, "episode_count": len(results),
        "grasp_count": int(sum(item["grasp_reached"] for item in results)),
        "transport_count": int(sum(item["transport_reached"] for item in results)),
        "success_count": int(sum(item["success"] for item in results)),
        "failure_cause_distribution": failure_distribution,
        "contact_count_p50_p90": [
            _percentile([float(item["contact_while_closing"]["contact_count"]) for item in results], 50),
            _percentile([float(item["contact_while_closing"]["contact_count"]) for item in results], 90),
        ],
        "maximum_contact_force_n_p50_p90": [
            _percentile([float(item["contact_while_closing"]["maximum_force_n"]) for item in results], 50),
            _percentile([float(item["contact_while_closing"]["maximum_force_n"]) for item in results], 90),
        ],
        "closed_hand_slip_mm_p50_p90": [
            _percentile([float(item["closed_hand_slip_mm"]) for item in results], 50),
            _percentile([float(item["closed_hand_slip_mm"]) for item in results], 90),
        ],
        "episode_wall_time_s_p50": _percentile([float(item["wall_time_s"]) for item in results], 50),
        "max_pss_kib": max((int(item["max_pss_kib"] or 0) for item in results), default=0),
        "contact_profile": contact_record,
        "configuration": config,
        "worker_count": EPISODE_WORKERS,
        "episodes": [{
            "trial": item["initial_state"]["trial"], "split": item["initial_state"]["split"],
            "grasp_reached": item["grasp_reached"], "transport_reached": item["transport_reached"],
            "success": item["success"], "failure_cause": item["failure_cause"],
            "event_times_s": item["event_times_s"],
            "contacts": item["contact_while_closing"], "closed_hand_slip_mm": item["closed_hand_slip_mm"],
            "wall_time_s": item["wall_time_s"], "video": item["video"],
        } for item in results],
    }


def _worker_init(profile: str) -> None:
    global _WORKER_MODEL, _WORKER_CONTACT, _WORKER_LOCKED_JOINTS
    _WORKER_MODEL, _WORKER_CONTACT, _WORKER_LOCKED_JOINTS = compile_model(profile)


def _worker_run_episode(state) -> dict:
    if _WORKER_MODEL is None:
        raise RuntimeError("S1 worker has no compiled MuJoCo model")
    result = _episode(
        _WORKER_MODEL, str(_WORKER_CONTACT["profile"]), _WORKER_CONTACT,
        _WORKER_LOCKED_JOINTS, state, False,
    )
    _write_json_once(_result_path(str(_WORKER_CONTACT["profile"]), state.trial), result)
    print(
        f"[S1] done profile={_WORKER_CONTACT['profile']} trial={state.trial} "
        f"grasp={result['grasp_reached']} transport={result['transport_reached']} "
        f"success={result['success']} wall={result['wall_time_s']:.2f}s",
        flush=True,
    )
    return result


def _remove_incomplete_video(profile: str, trial: str) -> None:
    video_path = _video_path(profile, trial)
    result_path = _result_path(profile, trial)
    if not result_path.exists() and video_path.exists():
        video_path.unlink()
    for temporary in video_path.parent.glob(f".{video_path.stem}.*.tmp.mp4"):
        temporary.unlink()


def run_s1() -> dict:
    if abs(PHYSICS_DT - 0.002) > 1e-12 or PHYSICS_STEPS_PER_CYCLE != 20:
        raise RuntimeError("S1 requires the configured 25 Hz and 2 ms MuJoCo timestep")
    states = load_initial_states()
    # The first two trajectories in stable trial-number order receive one video each/profile.
    video_trials = {state.trial for state in states[:2]}
    profile_results = {}
    all_contacts = {}
    for profile in PROFILES:
        model, contact, locked_joints = compile_model(profile)
        profile_contact = contact_profile_record(model, contact)
        profile_config = model_configuration_record(model, profile_contact)
        completed = []
        # Keep EGL work in the parent process: episode workers run MuJoCo physics
        # only, so at most one process owns/renderers on the GPU.
        video_states = [state for state in states if state.trial in video_trials]
        for state in video_states:
            video_required = state.trial in video_trials
            saved = _resume_result(profile, state, video_required)
            if saved is not None:
                completed.append(saved)
                continue
            _remove_incomplete_video(profile, state.trial)
            print(f"[S1] start profile={profile} trial={state.trial} video={video_required}", flush=True)
            result = _episode(model, profile, contact, locked_joints, state, video_required)
            path = _result_path(profile, state.trial)
            _write_json_once(path, result)
            completed.append(result)
            print(
                f"[S1] done profile={profile} trial={state.trial} "
                f"grasp={result['grasp_reached']} transport={result['transport_reached']} "
                f"success={result['success']} wall={result['wall_time_s']:.2f}s",
                flush=True,
            )
        del model
        gc.collect()

        remaining = [state for state in states if state.trial not in video_trials]
        pending = []
        for state in remaining:
            saved = _resume_result(profile, state, False)
            if saved is not None:
                completed.append(saved)
            else:
                pending.append(state)
        if pending:
            with ProcessPoolExecutor(
                max_workers=EPISODE_WORKERS,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
                initargs=(profile,),
            ) as executor:
                futures = {executor.submit(_worker_run_episode, state): state for state in pending}
                for future in as_completed(futures):
                    completed.append(future.result())
                    print(
                        f"[S1] profile={profile} completed={len(completed)}/16 "
                        f"workers={EPISODE_WORKERS}", flush=True,
                    )
        if len(completed) != 16:
            raise RuntimeError(f"S1 profile {profile} did not complete all 16 trajectories")
        completed.sort(key=lambda item: int(item["initial_state"]["trial_number"]))
        summary = _summary(profile, completed, profile_contact, profile_config)
        summary_path = S1_ROOT / profile / "summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = summary_path.with_name(f".{summary_path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default) + "\n")
        os.replace(temporary, summary_path)
        profile_results[profile] = summary
        all_contacts[profile] = profile_contact

    grasp_counts = {profile: int(profile_results[profile]["grasp_count"]) for profile in PROFILES}
    if grasp_counts["v0"] > grasp_counts["soft"]:
        selected = "v0"
    elif grasp_counts["soft"] > grasp_counts["v0"]:
        selected = "soft"
    else:
        selected = "soft"
    gate_pass = max(grasp_counts.values()) >= 4
    result = {
        "stage": "S1", "profile_summaries": profile_results,
        "gate": {
            "grasp_count_by_profile": grasp_counts,
            "selected_profile": selected,
            "selection_rule": "more S1 grasps; tie selects soft",
            "pass": bool(gate_pass),
            "S2_permitted": bool(gate_pass),
            "rule": "if both profiles have fewer than 4/16 grasps, stop before S2",
        },
        "trajectory_count": 16, "episode_count": 32,
        "video_count_by_profile": {profile: 2 for profile in PROFILES},
        "worker_count": EPISODE_WORKERS,
    }
    summary_path = S1_ROOT / "summary.json"
    if summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing != result:
            temporary = summary_path.with_name(f".{summary_path.name}.{uuid.uuid4().hex}.tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default) + "\n")
            os.replace(temporary, summary_path)
    else:
        _write_json_once(summary_path, result)
    print(json.dumps(result["gate"], indent=2), flush=True)
    return result


def main() -> None:
    hard = run_hard_checks()
    print(json.dumps({
        "qpos_mapping": {
            "hard_pass": hard["qpos_mapping"]["hard_pass"],
            "position_error_mm_max": hard["qpos_mapping"]["position_error_mm_max"],
            "rotation_error_deg_max": hard["qpos_mapping"]["rotation_error_deg_max"],
            "initial_state_count": len(hard["qpos_mapping"]["per_trial"]),
        },
        "rest_checks": [{key: item.get(key) for key in (
            "profile", "simulated_seconds", "no_nan", "parcel_sinking_depth_mm",
            "parcel_wobble_displacement_mm_p90", "wall_time_s", "max_pss_kib",
        )} for item in hard["rest_checks"]],
    }, indent=2), flush=True)
    run_s1()


if __name__ == "__main__":
    main()
