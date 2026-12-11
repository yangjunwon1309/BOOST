from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from boost.perception.image_graph_theia_t.common import DATA_ROOT as TRIAL_ROOT, OUTPUT_ROOT as IMAGE_ROOT
from boost.perception.image_graph_theia_t.embedding import _read_image_index
from boost.perception.image_graph_theia_t.graph_right import _link_rows, _project_pca

from .common import GRAPH_ROOT, ROOT, PolicyLearningError
from .flow_model import ConditionalFlowVectorField, flow_sample
from .ik import G1Dex1Model
from .v2_common import V2_ROOT
from .v2_dataset import NORM_PATH, ROWS_PATH


CAMERAS = ("head", "right_wrist")
PCA_ROOT = IMAGE_ROOT / "graph"
EMBED_ROOT = IMAGE_ROOT / "emb"
POLICY_ROOT = V2_ROOT
DEFAULT_CHECKPOINT = 100_000
OBS_IMAGE_KEYS = {"head": "head_pooled", "right_wrist": "right_wrist_pooled"}
OBS_PROPRIO_KEY = "proprio"


def _mode(value: str) -> str:
    if value not in ("raw", "mean_shift", "hybrid"):
        raise ValueError("calib_mode must be raw, mean_shift, or hybrid")
    return value


@lru_cache(maxsize=1)
def _pca_stats() -> dict[str, dict[str, np.ndarray]]:
    stats = {}
    for camera in CAMERAS:
        path = PCA_ROOT / f"pca_{camera}.npz"
        with np.load(path, allow_pickle=False) as saved:
            item = {name: saved[name].copy() for name in ("mean", "std", "components")}
        if item["mean"].shape != (768,) or item["std"].shape != (768,) or item["components"].shape != (64, 768):
            raise PolicyLearningError(f"saved PCA shapes are invalid for {camera}")
        stats[camera] = item
    return stats


@lru_cache(maxsize=1)
def _projection_centers() -> dict[str, np.ndarray]:
    nodes_path = GRAPH_ROOT / "graph" / "nodes.npz"
    with np.load(nodes_path, allow_pickle=False) as saved:
        nodes = {name: saved[name].copy() for name in saved.files}
    names = nodes["trial_names"].astype(str)
    centers: dict[str, list[np.ndarray]] = {camera: [] for camera in CAMERAS}
    pca = _pca_stats()
    for tid, trial in enumerate(names):
        node_ids = np.flatnonzero(nodes["trial"] == tid)
        if not len(node_ids):
            continue
        with np.load(EMBED_ROOT / f"{trial}.npz", allow_pickle=False) as saved:
            for camera in CAMERAS:
                seq = saved[f"{camera}_frame_sequence"].astype(np.int64, copy=False)
                lookup = {int(value): index for index, value in enumerate(seq)}
                requested = nodes[f"{camera}_sequence"][node_ids]
                try:
                    indices = np.asarray([lookup[int(value)] for value in requested], dtype=np.int64)
                except KeyError as exc:
                    raise PolicyLearningError(f"node sequence is missing from {trial}/{camera} embeddings: {exc}") from exc
                pooled = saved[f"{camera}_pooled"][indices].astype(np.float32)
                centers[camera].append(_project_pca(pooled, pca[camera]))
    result = {camera: np.mean(np.concatenate(parts, axis=0), axis=0, dtype=np.float64).astype(np.float32)
              for camera, parts in centers.items()}
    if any(value.shape != (64,) or not np.all(np.isfinite(value)) for value in result.values()):
        raise PolicyLearningError("camera PCA projection center is invalid")
    return result


def _calibration_params() -> dict[str, dict[str, np.ndarray]]:
    path = POLICY_ROOT / "sim_calib" / "params.npz"
    if not path.is_file():
        raise PolicyLearningError(f"sim calibration parameters are missing: {path}")
    with np.load(path, allow_pickle=False) as saved:
        result = {
            camera: {name: saved[f"{camera}_{name}"].astype(np.float32, copy=True)
                     for name in ("mu_real", "mu_sim", "sigma_real", "sigma_sim", "e")}
            for camera in CAMERAS
        }
    for camera, values in result.items():
        for name in ("mu_real", "mu_sim", "sigma_real", "sigma_sim"):
            if values[name].shape != (768,) or not np.all(np.isfinite(values[name])):
                raise PolicyLearningError(f"invalid calibration parameter {camera}/{name}")
        if values["e"].size != 1 or not np.isfinite(values["e"]).all():
            raise PolicyLearningError(f"invalid calibration parameter {camera}/e")
    return result


def transform_pooled(pooled: np.ndarray, camera: str, calib_mode: str = "mean_shift") -> np.ndarray:
    """Apply the specified calibration before the reused camera PCA."""
    mode = _mode(calib_mode)
    if camera not in CAMERAS:
        raise ValueError(f"unsupported v2 policy camera: {camera}")
    value = np.asarray(pooled, dtype=np.float32)
    if value.shape[-1:] != (768,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{camera} pooled feature must end in a finite 768-vector")
    if mode == "raw":
        return value.copy()
    params = _calibration_params()[camera]
    mu_real = params["mu_real"]
    mu_sim = params["mu_sim"]
    if mode == "mean_shift" or camera == "head":
        return (value + (mu_real - mu_sim)).astype(np.float32)
    e = float(params["e"].reshape(-1)[0])
    ratio = np.clip(np.maximum(params["sigma_real"], e) /
                    np.maximum(params["sigma_sim"], e), 0.5, 2.0)
    matched = mu_real + ratio * (value - mu_sim)
    return (value + 0.5 * (matched - value)).astype(np.float32)


def _state_from_pooled(obs: Mapping[str, object], norm: Mapping[str, np.ndarray],
                       calib_mode: str = "mean_shift") -> np.ndarray:
    mode = _mode(calib_mode)
    projected = []
    pca = _pca_stats()
    centers = _projection_centers()
    for camera in CAMERAS:
        if OBS_IMAGE_KEYS[camera] not in obs:
            raise ValueError(f"obs is missing {OBS_IMAGE_KEYS[camera]}")
        pooled = transform_pooled(np.asarray(obs[OBS_IMAGE_KEYS[camera]], dtype=np.float32), camera, mode)
        camera_pca = _project_pca(pooled[None, :], pca[camera])[0] - centers[camera]
        projected.append(camera_pca.astype(np.float32))
    if OBS_PROPRIO_KEY not in obs:
        raise ValueError(f"obs is missing {OBS_PROPRIO_KEY}")
    proprio = np.asarray(obs[OBS_PROPRIO_KEY], dtype=np.float32)
    if proprio.shape != (28,) or not np.all(np.isfinite(proprio)):
        raise ValueError("obs proprio must be a finite raw 28-vector")
    raw = np.concatenate((*projected, proprio)).astype(np.float32)
    mean = np.asarray(norm["state_mean"], dtype=np.float32)
    std = np.asarray(norm["state_std"], dtype=np.float32)
    if mean.shape != (156,) or std.shape != (156,) or np.any(std <= 0.0):
        raise PolicyLearningError("v2 state normalization must have 156 values")
    return ((raw - mean) / std).astype(np.float32)


def _load_norm() -> dict[str, np.ndarray]:
    with np.load(NORM_PATH, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


@lru_cache(maxsize=3)
def _load_policy(policy: str) -> tuple[ConditionalFlowVectorField, torch.device]:
    if policy == "bc":
        condition_dim, action_dim = 156, 8
    elif policy == "gc":
        condition_dim, action_dim = 164, 7
    elif policy == "gc_abs":
        condition_dim, action_dim = 164, 10
    else:
        raise ValueError(f"unknown v2 policy: {policy}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConditionalFlowVectorField(condition_dim, action_dim).to(device)
    checkpoint = POLICY_ROOT / policy / f"ema_{DEFAULT_CHECKPOINT}.pt"
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    model.eval()
    return model, device


@lru_cache(maxsize=2)
def _load_policy_checkpoint(checkpoint_path: str) -> tuple[ConditionalFlowVectorField, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConditionalFlowVectorField(164, 10).to(device)
    checkpoint = torch.load(Path(checkpoint_path), map_location=device, weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    return model, device


@lru_cache(maxsize=1)
def _checkpoint_kinematics() -> G1Dex1Model:
    return G1Dex1Model()


def _sample(model: ConditionalFlowVectorField, condition: np.ndarray, device: torch.device) -> np.ndarray:
    tensor = torch.as_tensor(condition[None], dtype=torch.float32, device=device)
    with torch.no_grad():
        return flow_sample(model, tensor, steps=10)[0].cpu().numpy()


def bc_act(obs: Mapping[str, object], calib_mode: str = "mean_shift") -> np.ndarray:
    """Return the v2 8-value action for pooled images and raw 28-value proprioception.

    obs has ``head_pooled`` and ``right_wrist_pooled`` (each float32, 768 values),
    plus ``proprio`` (the v2 raw 28-value proprioceptive block).
    """
    norm = _load_norm()
    condition = _state_from_pooled(obs, norm, calib_mode)
    model, device = _load_policy("bc")
    normalized_action = _sample(model, condition, device)
    action = normalized_action * norm["action_std"] + norm["action_mean"]
    kinematics = G1Dex1Model()
    action[:7] = np.clip(action[:7], kinematics.arm_lower, kinematics.arm_upper)
    return action.astype(np.float32)


def gc_act(obs: Mapping[str, object], state: Mapping[str, object],
           calib_mode: str = "mean_shift") -> dict:
    """Return one direct GC joint target without sending I/O."""
    norm = _load_norm()
    state_normalized = _state_from_pooled(obs, norm, calib_mode)
    q_now29 = np.asarray(state["q_now29"], dtype=np.float64)
    zhat_raw = np.asarray(state["zhat_raw"], dtype=np.float32)
    mprev = int(bool(state["mprev"]))
    if q_now29.shape != (29,) or zhat_raw.shape != (7,):
        raise ValueError("GC state requires q_now29(29), zhat_raw(7), and mprev")
    zhat_normalized = ((zhat_raw - norm["z_mean"]) / norm["z_std"] if mprev
                       else np.zeros(7, dtype=np.float32))
    condition = np.concatenate((state_normalized, mprev * zhat_normalized,
                                np.asarray([mprev], dtype=np.float32))).astype(np.float32)
    model, device = _load_policy("gc")
    z_normalized = _sample(model, condition, device)
    z = z_normalized * norm["z_std"] + norm["z_mean"]
    kinematics = G1Dex1Model()
    current_transform = kinematics.forward(q_now29)
    delta = np.eye(4, dtype=np.float64)
    delta[:3, :3] = Rotation.from_rotvec(z[3:6]).as_matrix()
    delta[:3, 3] = z[:3]
    target_transform = current_transform @ delta
    solution = kinematics.ik_right_arm(q_now29, target_transform)
    command = np.r_[solution.q_arm7, float(z[6])].astype(np.float32)
    return {"commands": command[None, :], "ik_failed": bool(solution.failed),
            "ik_iterations": int(solution.iterations), "target_transform": target_transform}


def gc_abs_act(obs: Mapping[str, object], state: Mapping[str, object],
               calibration: str | Mapping[str, object] | None = None, *,
               policy_model: ConditionalFlowVectorField | None = None,
               device: torch.device | None = None,
               checkpoint_path: str | Path | None = None) -> dict:
    """Return five interpolated arm commands for an absolute pose+grip target."""
    if calibration is None:
        calib_mode = "mean_shift"
    elif isinstance(calibration, str):
        calib_mode = calibration
    elif isinstance(calibration, Mapping):
        calib_mode = str(calibration.get("mode", "mean_shift"))
    else:
        raise ValueError("calibration must be a mode string, mapping with mode, or None")
    norm = _load_norm()
    if norm.get("abs_mean", np.empty(0)).shape != (10,) or norm.get("abs_std", np.empty(0)).shape != (10,):
        raise PolicyLearningError("v2 norm.npz is missing absolute goal statistics")
    state_normalized = _state_from_pooled(obs, norm, calib_mode)
    q_now29 = np.asarray(state["q_now29"], dtype=np.float64)
    zhat_raw = np.asarray(state["zhat_raw"], dtype=np.float32)
    current_command_arm = np.asarray(state["current_command_arm"], dtype=np.float64)
    mprev = int(bool(state["mprev"]))
    if q_now29.shape != (29,) or zhat_raw.shape != (7,) or current_command_arm.shape != (7,):
        raise ValueError("GC abs state requires q_now29(29), zhat_raw(7), current_command_arm(7), and mprev")
    if not (np.all(np.isfinite(q_now29)) and np.all(np.isfinite(zhat_raw))
            and np.all(np.isfinite(current_command_arm))):
        raise ValueError("GC abs state values must be finite")
    zhat_normalized = ((zhat_raw - norm["z_mean"]) / norm["z_std"] if mprev
                       else np.zeros(7, dtype=np.float32))
    condition = np.concatenate((state_normalized, mprev * zhat_normalized,
                                np.asarray([mprev], dtype=np.float32))).astype(np.float32)
    if policy_model is None:
        if checkpoint_path is None:
            model, selected_device = _load_policy("gc_abs")
        else:
            model, selected_device = _load_policy_checkpoint(str(Path(checkpoint_path).resolve()))
    else:
        model = policy_model
        selected_device = device or next(model.parameters()).device
    normalized_goal = _sample(model, condition, selected_device)
    goal = normalized_goal * norm["abs_std"] + norm["abs_mean"]
    from .v2_absolute import transform_from_absolute

    target_transform = transform_from_absolute(goal)
    kinematics = _checkpoint_kinematics() if checkpoint_path is not None else G1Dex1Model()
    solution = kinematics.ik_right_arm(q_now29, target_transform)
    with (ROOT / "configs/hands/dex1_1.yaml").open(encoding="utf-8") as stream:
        import yaml

        hand = yaml.safe_load(stream)
    q_closed = float(hand["mapping"]["q_closed"])
    q_open = float(hand["mapping"]["q_open"])
    grip = float(np.clip(goal[9], min(q_closed, q_open), max(q_closed, q_open)))
    fractions = np.arange(1, 6, dtype=np.float64)[:, None] / 5.0
    arm_commands = current_command_arm[None, :] + fractions * (solution.q_arm7 - current_command_arm)[None, :]
    commands = np.column_stack((arm_commands, np.full(5, grip, dtype=np.float64))).astype(np.float32)
    return {
        "commands": commands, "absolute_goal": goal.astype(np.float32),
        "target_transform": target_transform, "T_goal": target_transform,
        "ik_failed": bool(solution.failed), "ik_iterations": int(solution.iterations),
        "ik_position_error_m": float(solution.position_error_m),
        "ik_rotation_error_rad": float(solution.rotation_error_rad),
    }


def _raw_mode_equivalence_check() -> dict:
    """Check actual stored training rows against their cached Theia pooled inputs."""
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        rows = {key: saved[key].copy() for key in
                ("states", "state_raw", "row_trial", "row_ids", "row_times_ns", "trial_names")}
    with np.load(GRAPH_ROOT / "graph" / "nodes.npz", allow_pickle=False) as saved:
        nodes = {key: saved[key].copy() for key in saved.files}
    from .common import read_json

    time_align = read_json(GRAPH_ROOT / "graph" / "time_align.json")
    sample_ids = np.unique(np.asarray([0, len(rows["states"]) // 2, len(rows["states"]) - 1], dtype=np.int64))
    norm = _load_norm()
    errors = []
    for global_row in sample_ids:
        trial_id = int(rows["row_trial"][global_row])
        trial = str(rows["trial_names"][trial_id])
        row = int(rows["row_ids"][global_row])
        timestamp = int(rows["row_times_ns"][global_row])
        source = TRIAL_ROOT / trial
        pooled_values = {}
        with np.load(EMBED_ROOT / f"{trial}.npz", allow_pickle=False) as saved:
            for camera in CAMERAS:
                offset = int(time_align["per_trial"][trial][camera]["offset_ns"])
                sequence, valid = _link_rows(
                    source, np.asarray([timestamp], dtype=np.int64), camera, offset,
                    {"sequence": saved[f"{camera}_frame_sequence"], "features": saved[f"{camera}_pooled"]},
                )
                if not bool(valid[0]):
                    raise PolicyLearningError(f"cached feature link is invalid for raw check {trial}/{row}/{camera}")
                lookup = {int(value): index for index, value in
                          enumerate(saved[f"{camera}_frame_sequence"].astype(np.int64, copy=False))}
                pooled_values[OBS_IMAGE_KEYS[camera]] = saved[f"{camera}_pooled"][lookup[int(sequence[0])]].astype(np.float32)
        obs = {**pooled_values, OBS_PROPRIO_KEY: rows["state_raw"][global_row, 128:]}
        reproduced = _state_from_pooled(obs, norm, "raw")
        errors.append(float(np.max(np.abs(reproduced - rows["states"][global_row]))))
    maximum = max(errors, default=0.0)
    if maximum > 1e-5:
        raise PolicyLearningError(f"raw-mode v2 training path equivalence max abs diff {maximum} exceeds 1e-5")
    return {"rows_checked": sample_ids.astype(int).tolist(), "max_abs_diff": maximum,
            "tolerance": 1e-5}

