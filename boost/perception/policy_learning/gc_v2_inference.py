"""Frozen GC and BC v2 feature and flow inference, independent of robot I/O."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

from boost.perception.image_graph_theia_t.embedding import _forward_batch
from boost.perception.image_graph_theia_t.graph_right import _project_pca
from .flow_model import ConditionalFlowVectorField, flow_sample

CAMERAS = ("head", "right_wrist")


def load_arrays(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def project_camera(pooled, pca, center):
    return _project_pca(pooled, pca) - center


def gc_condition(states, previous, valid, norm):
    valid = np.asarray(valid, dtype=np.float32).reshape(-1, 1)
    history = np.where(valid > 0, (previous - norm["z_mean"]) / norm["z_std"], 0)
    return np.column_stack((states, history, valid)).astype(np.float32)


def sample_flow(model, condition, norm, device, prefix="z"):
    if not np.isfinite(condition).all():
        raise ValueError("Non-finite policy condition")
    tensor = torch.as_tensor(condition, dtype=torch.float32, device=device)
    values = flow_sample(model, tensor, steps=10).cpu().numpy()
    values = values * norm[f"{prefix}_std"] + norm[f"{prefix}_mean"]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite policy output")
    return values


class PolicyInference:
    def __init__(self, input_dir, encoder_dir, checkpoint, policy="gc"):
        if policy not in ("gc", "bc"):
            raise ValueError(f"Unknown v2 policy: {policy}")
        self.policy = policy
        self.prefix = "z" if policy == "gc" else "action"
        condition_width, action_width = (164, 7) if policy == "gc" else (156, 8)
        input_dir = Path(input_dir)
        encoder_dir = Path(encoder_dir).resolve()
        if not encoder_dir.is_dir():
            raise FileNotFoundError(encoder_dir)
        policy_dir = input_dir / "policy_v2"
        checkpoint = Path(checkpoint)
        if str(checkpoint).isdigit():
            checkpoint = policy_dir / policy / f"ema_{checkpoint}.pt"
        self.checkpoint = checkpoint.resolve()
        pca_dir = input_dir / "pca"
        norm_path = policy_dir / "norm.npz"
        centers_path = pca_dir / "features_mu_sigma.npz"
        pca_paths = [pca_dir / f"pca_{camera}.npz" for camera in CAMERAS]
        self.norm = load_arrays(norm_path)
        self.pca = [load_arrays(path) for path in pca_paths]
        graph = load_arrays(centers_path)
        blocks = np.split(graph["mu"], np.cumsum(graph["component_dims"])[:-1])
        self.centers = [blocks[i].astype(np.float32) for i in (2, 4)]
        for name, width in (("state", 156), (self.prefix, action_width)):
            for key in ("mean", "std"):
                values = self.norm[f"{name}_{key}"]
                if values.shape != (width,) or not np.isfinite(values).all() or (key == "std" and np.any(values <= 0)):
                    raise ValueError(f"Invalid {name}_{key} in {norm_path}")
        for pca, center in zip(self.pca, self.centers, strict=True):
            for key, shape in (("mean", (768,)), ("std", (768,)), ("components", (64, 768))):
                if pca[key].shape != shape or not np.isfinite(pca[key]).all():
                    raise ValueError(f"Invalid PCA {key}")
            if center.shape != (64,) or not np.isfinite(center).all() or np.any(pca["std"] <= 0):
                raise ValueError("Invalid real feature calibration")

        self.hashes = {}
        encoder_files = sorted(path for path in encoder_dir.rglob("*") if path.is_file())
        if not encoder_files:
            raise FileNotFoundError(f"No Theia artifacts under {encoder_dir}")
        for path in [self.checkpoint, norm_path, centers_path, *pca_paths, *encoder_files]:
            with path.open("rb") as stream:
                self.hashes[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        if not torch.cuda.is_available():
            raise RuntimeError("Thor CUDA is required")
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        self.model = ConditionalFlowVectorField(condition_width, action_width).to(self.device)
        self.model.load_state_dict(torch.load(self.checkpoint, map_location=self.device, weights_only=True), strict=True)
        self.model.eval()
        self.encoder = AutoModel.from_pretrained(
            encoder_dir, local_files_only=True, trust_remote_code=True,
            feature_reduce_method=None, use_safetensors=True,
        ).eval().to(self.device)

    def encode(self, images):
        pooled = _forward_batch(self.encoder, images).astype(np.float32)
        if pooled.shape != (2, 768) or not np.isfinite(pooled).all():
            raise ValueError(f"Invalid Theia pooled pair: {pooled.shape}")
        return np.concatenate([
            project_camera(value[None, :], pca, center)[0]
            for value, pca, center in zip(pooled, self.pca, self.centers, strict=True)
        ])

    def state(self, camera_features, proprio):
        raw = np.concatenate((camera_features, proprio)).astype(np.float32)
        return (raw - self.norm["state_mean"]) / self.norm["state_std"]

    def predict(self, state, previous, valid):
        condition = state[None]
        if self.policy == "gc":
            condition = gc_condition(condition, previous[None], [valid], self.norm)
        return sample_flow(self.model, condition, self.norm, self.device, self.prefix)[0]
