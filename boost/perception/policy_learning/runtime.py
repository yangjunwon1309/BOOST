from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .common import OUTPUT_ROOT
from .flow_model import ConditionalFlowVectorField, flow_sample
from .ik import G1Dex1Model


def load_flow_checkpoint(policy: str, checkpoint: int,
                         device: str | torch.device = "cuda") -> ConditionalFlowVectorField:
    if policy == "bc":
        condition_dim, action_dim = 220, 8
    elif policy == "gc":
        condition_dim, action_dim = 228, 7
    else:
        raise ValueError(f"unknown policy: {policy}")
    model = ConditionalFlowVectorField(condition_dim, action_dim).to(device)
    path = OUTPUT_ROOT / policy / f"ema_{int(checkpoint)}.pt"
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _normalize(value: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    if value.shape != mean.shape or value.shape != std.shape:
        raise ValueError(f"normalization shape mismatch: {value.shape}, {mean.shape}, {std.shape}")
    return (value - mean) / std


def bc_act(obs_row: np.ndarray, model: ConditionalFlowVectorField,
           norm: Mapping[str, np.ndarray], kinematics: G1Dex1Model | None = None,
           *, device: str | torch.device = "cuda") -> np.ndarray:
    """Deterministic BC-flow action from a raw 220-value state observation."""
    raw = np.asarray(obs_row, dtype=np.float32)
    if raw.shape != (220,) or not np.all(np.isfinite(raw)):
        raise ValueError("BC observation must be a finite raw 220-vector")
    state = _normalize(raw, norm["state_mean"], norm["state_std"])
    condition = torch.as_tensor(state[None], dtype=torch.float32, device=device)
    with torch.no_grad():
        normalized_action = flow_sample(model, condition, steps=10)[0].cpu().numpy()
    action = normalized_action * np.asarray(norm["action_std"]) + np.asarray(norm["action_mean"])
    if kinematics is None:
        kinematics = G1Dex1Model()
    action[:7] = np.clip(action[:7], kinematics.arm_lower, kinematics.arm_upper)
    return action.astype(np.float32)


def gc_act(obs_row: np.ndarray, state: Mapping[str, object],
           model: ConditionalFlowVectorField, norm: Mapping[str, np.ndarray],
           kinematics: G1Dex1Model | None = None,
           *, device: str | torch.device = "cuda") -> dict:
    """Predict one GC target and return five interpolated commands; no I/O is performed."""
    raw = np.asarray(obs_row, dtype=np.float32)
    if raw.shape != (220,) or not np.all(np.isfinite(raw)):
        raise ValueError("GC observation must be a finite raw 220-vector")
    q_now29 = np.asarray(state["q_now29"], dtype=np.float64)
    current_command = np.asarray(state["current_command"], dtype=np.float64)
    zhat_raw = np.asarray(state["zhat_raw"], dtype=np.float32)
    mprev = int(bool(state["mprev"]))
    if q_now29.shape != (29,) or current_command.shape != (8,) or zhat_raw.shape != (7,):
        raise ValueError("GC state requires q_now29(29), current_command(8), zhat_raw(7), and mprev")
    if kinematics is None:
        kinematics = G1Dex1Model()
    state_normalized = _normalize(raw, norm["state_mean"], norm["state_std"])
    zhat_normalized = _normalize(zhat_raw, norm["z_mean"], norm["z_std"]) if mprev else np.zeros(7, dtype=np.float32)
    condition_array = np.r_[state_normalized, mprev * zhat_normalized, float(mprev)].astype(np.float32)
    condition = torch.as_tensor(condition_array[None], dtype=torch.float32, device=device)
    with torch.no_grad():
        z_normalized = flow_sample(model, condition, steps=10)[0].cpu().numpy()
    z = z_normalized * np.asarray(norm["z_std"]) + np.asarray(norm["z_mean"])
    current_transform = kinematics.forward(q_now29)
    delta = np.eye(4, dtype=np.float64)
    delta[:3, :3] = Rotation.from_rotvec(z[3:6]).as_matrix()
    delta[:3, 3] = z[:3]
    target_transform = current_transform @ delta
    solution = kinematics.ik_right_arm(q_now29, target_transform)
    fractions = np.arange(1, 6, dtype=np.float64) / 5.0
    arm_commands = current_command[None, :7] + fractions[:, None] * (solution.q_arm7[None, :] - current_command[None, :7])
    commands = np.column_stack((arm_commands, np.full(5, float(z[6]), dtype=np.float64))).astype(np.float32)
    return {
        "commands": commands,
        "ik_failed": bool(solution.failed),
        "ik_iterations": int(solution.iterations),
        "target_transform": target_transform,
    }

