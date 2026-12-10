"""Run selected GC v2 policy episodes in the MuJoCo desktop viewer."""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch

from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField
from boost.perception.policy_learning.ik import G1Dex1Model
from boost.perception.policy_learning.v2_dataset import NORM_PATH
from boost.perception.policy_learning.v2_runtime import _load_norm
from boost.sim.mujoco.sim_eval_v2_common import (
    _PinModel,
    compile_model,
    initialize_data,
    load_initial_states,
    mujoco_body_pose,
    pin_fk_world,
    transform_error,
)
from boost.sim.mujoco.sim_eval_v3_gc_soft import (
    GC_CHECKPOINT,
    GC_CONDITION_DIM,
    GC_INTERVAL_CYCLES,
    GC_Z_DIM,
    _load_policy_rows,
    _make_proprio_control_config,
    _run_episode,
    _surface_geom_ids,
)
from boost.sim.mujoco.sim_eval_v3_runtime import (
    preflight_gpu_and_kernel,
    write_json_atomic,
)


DEFAULT_OUTPUT_DIR = Path("/home/yjw/data/boost/derived/prep_v1/gc_interactive")


def _checkpoint_step(path: Path, requested: int | None) -> int:
    if requested is not None:
        return int(requested)
    match = re.search(r"ema_(\d+)(?:\.pt)?$", path.name)
    return int(match.group(1)) if match else 0


def _load_gc_checkpoint(path: Path, device: torch.device) -> ConditionalFlowVectorField:
    if not path.is_file():
        raise FileNotFoundError(f"GC checkpoint not found: {path}")
    model = ConditionalFlowVectorField(GC_CONDITION_DIM, GC_Z_DIM).to(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise RuntimeError(f"GC checkpoint must contain a state dict: {path}")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _check_qpos_mapping(model: mj.MjModel, states: list, locked_joints: list[str]) -> dict:
    pin_model = _PinModel()
    max_position_mm = 0.0
    max_rotation_deg = 0.0
    for state in states:
        data = mj.MjData(model)
        initialize_data(model, data, state, locked_joints)
        sim_pose = mujoco_body_pose(model, data, "right_dex1_base_link")
        pin_pose = pin_fk_world(pin_model, state)
        position_error_m, rotation_error_rad = transform_error(pin_pose, sim_pose)
        max_position_mm = max(max_position_mm, position_error_m * 1000.0)
        max_rotation_deg = max(max_rotation_deg, float(np.degrees(rotation_error_rad)))
    result = {
        "position_error_mm_max": max_position_mm,
        "rotation_error_deg_max": max_rotation_deg,
        "pass": max_position_mm <= 1.0 and max_rotation_deg <= 0.5,
    }
    if not result["pass"]:
        raise RuntimeError(f"qpos mapping check failed: {result}")
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactively run GC v2 inference in the MuJoCo desktop viewer.",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=GC_CHECKPOINT,
        help=f"GC flow checkpoint (default: {GC_CHECKPOINT})",
    )
    parser.add_argument(
        "--checkpoint-step", type=int, default=None,
        help="metadata step label; inferred from an ema_<step>.pt filename when omitted",
    )
    parser.add_argument(
        "--episodes", type=int, nargs="+", default=[0], choices=range(16),
        help="first-open pairs.json trajectory indices in order (0–15; default: 0)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if len(set(args.episodes)) != len(args.episodes):
        raise ValueError("--episodes must not contain duplicate indices")
    checkpoint = args.checkpoint.expanduser().resolve()
    checkpoint_step = _checkpoint_step(checkpoint, args.checkpoint_step)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"GC checkpoint not found: {checkpoint}")
    if checkpoint_step < 0:
        raise ValueError("--checkpoint-step must be non-negative")
    if not NORM_PATH.is_file():
        raise FileNotFoundError(f"policy normalization is missing: {NORM_PATH}")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("GC v2 inference requires CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(0.5, device=device)
    gpu = preflight_gpu_and_kernel()

    states = load_initial_states()
    if len(states) != 16:
        raise RuntimeError(f"expected 16 first-open initial states, got {len(states)}")
    selected = [states[index] for index in args.episodes]
    model, contact, locked_joints = compile_model("soft")
    qpos_check = _check_qpos_mapping(model, selected, locked_joints)
    norm = _load_norm()
    policy_rows = _load_policy_rows()
    kinematics = G1Dex1Model()
    control = _make_proprio_control_config()
    base_geoms, parcel_geoms = _surface_geom_ids(model)
    theia_model = None
    renderer = None
    viewer = None
    gc_model = None
    run_dir = args.output_dir.expanduser().resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)

    try:
        from boost.perception.image_graph_theia_t.embedding import load_theia_model

        theia_model = load_theia_model()
        gc_model = _load_gc_checkpoint(checkpoint, device)
        renderer = mj.Renderer(model, width=640, height=480)
        config_record = {
            "checkpoint": str(checkpoint),
            "checkpoint_step": checkpoint_step,
            "episodes": [
                {"index": index, "trial": states[index].trial,
                 "split": states[index].split, "pair_id": states[index].pair_id}
                for index in args.episodes
            ],
            "calib_mode": "mean_shift",
            "epsilon": 0,
            "contact_profile": "soft",
            "gc_decision_interval_cycles": GC_INTERVAL_CYCLES,
            "control_hz": 25,
            "max_cycles": 750,
            "qpos_mapping": qpos_check,
            "gpu_preflight": {key: value for key, value in gpu.items()
                              if key != "baseline_kernel_lines"},
            "contact": contact,
        }
        write_json_atomic(run_dir / "run.json", config_record)
        print(
            f"[GC MuJoCo] checkpoint={checkpoint} step={checkpoint_step} "
            f"device={device} contact=soft; qpos FK error="
            f"{qpos_check['position_error_mm_max']:.3f} mm / "
            f"{qpos_check['rotation_error_deg_max']:.4f} deg",
            flush=True,
        )

        for index in args.episodes:
            state = states[index]
            answer = input(
                f"Episode {index}: {state.trial} ({state.split}), "
                "first-open pose ready. Enter to run GC inference, q to quit: "
            ).strip().lower()
            if answer == "q":
                break

            data = mj.MjData(model)
            initialize_data(model, data, state, locked_joints)
            viewer = mj.viewer.launch_passive(model, data)
            viewer.sync()
            result_path = run_dir / f"episode_{index:02d}.json"
            print(
                "MuJoCo viewer is live; close its window to stop this episode. "
                "GC decisions and open/closed grip commands print below.",
                flush=True,
            )
            try:
                result = _run_episode(
                    index, state, model=model, locked_joints=locked_joints,
                    renderer=renderer, theia_model=theia_model, gc_model=gc_model,
                    device=device, norm=norm, kinematics=kinematics,
                    policy_rows=policy_rows, control=control, monitor=None,
                    base_geoms=base_geoms, parcel_geoms=parcel_geoms,
                    data=data, viewer=viewer, result_path=result_path,
                    checkpoint_path=checkpoint, checkpoint_step=checkpoint_step,
                    capture_video=False, realtime=True, log_decisions=True,
                )
            finally:
                viewer.close()
                viewer = None

            if result.get("status") != "complete":
                partial_path = run_dir / f"episode_{index:02d}.partial.json"
                write_json_atomic(partial_path, result)
                print(f"Episode stopped before completion; partial result: {partial_path}", flush=True)
                break
            print(
                f"[GC result] grasp={result['grasp_reached']} "
                f"@{result['event_times_s']['grasp']}s, "
                f"transport={result['transport_reached']} "
                f"@{result['event_times_s']['transport']}s, "
                f"success={result['success']} failure={result['failure_cause']} "
                f"contacts_max={result['closed_contact_count_max']} "
                f"normal_force_max={result['closed_max_normal_force_n']:.2f}N",
                flush=True,
            )
            print(f"Saved: {result_path}", flush=True)
            torch.cuda.empty_cache()

        print(f"Run outputs: {run_dir}", flush=True)
        return 0
    finally:
        if viewer is not None:
            viewer.close()
        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    raise SystemExit(main())
