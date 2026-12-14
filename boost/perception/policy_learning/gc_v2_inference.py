"""Frozen GC and BC v2/v3 feature and flow inference, independent of robot I/O."""

import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

from boost.perception.image_graph_theia_t.embedding import _forward_batch
from boost.perception.image_graph_theia_t.graph_right import _project_pca
from .common import sha256_file
from .flow_model import ConditionalFlowVectorField, flow_sample
from .v3_head import HeadTokenPool, tokens_from_views
from .v3_common import MODEL_ROOT as DEFAULT_HEAD_ENCODER, V3_ROOT
from .phase_rules import PHASE_NAMES, PhaseEstimator, pixel_fractions

CAMERAS = ("head", "right_wrist")
POLICY_LAYOUTS = {"bc": (156, 8, "action"), "gc": (164, 7, "z"), "gc_abs": (164, 10, "abs")}
V3_POLICIES = {"bc_v3": (220, "bc"), "gc_v3": (228, "gc")}
V4_POLICIES = {"gc_v4": (104, 50, "gc")}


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
    def __init__(self, input_dir, encoder_dir, checkpoint, policy="gc", *, device=None,
                 head_encoder_dir=None, phase_rules_dir=None, phase_domain="real"):
        if policy not in POLICY_LAYOUTS and policy not in V3_POLICIES and policy not in V4_POLICIES:
            raise ValueError(f"Unknown v2 policy: {policy}")
        self.policy = policy
        self.is_v3 = policy in V3_POLICIES
        self.is_v4 = policy in V4_POLICIES
        if self.is_v4:
            self._init_v4(input_dir, encoder_dir, checkpoint, device=device,
                          phase_rules_dir=phase_rules_dir, phase_domain=phase_domain)
            return
        if self.is_v3:
            self._init_v3(input_dir, encoder_dir, checkpoint, device=device,
                          head_encoder_dir=head_encoder_dir)
            return
        condition_width, action_width, self.prefix = POLICY_LAYOUTS[policy]
        input_dir = Path(input_dir)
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
        stats = [("state", 156), (self.prefix, action_width)]
        if policy == "gc_abs":
            stats.append(("z", 7))
        for name, width in stats:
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
        encoder_files = []
        if encoder_dir is not None:
            encoder_dir = Path(encoder_dir).resolve()
            encoder_files = sorted(path for path in encoder_dir.rglob("*") if path.is_file())
            if not encoder_files:
                raise FileNotFoundError(f"No Theia artifacts under {encoder_dir}")
        for path in [self.checkpoint, norm_path, centers_path, *pca_paths, *encoder_files]:
            self.hashes[str(path)] = sha256_file(path)
        if device is None:
            if not torch.cuda.is_available():
                raise RuntimeError("Thor CUDA is required")
            device = "cuda"
        torch.set_num_threads(1)
        self.device = torch.device(device)
        self.model = ConditionalFlowVectorField(condition_width, action_width).to(self.device)
        self.model.load_state_dict(torch.load(self.checkpoint, map_location=self.device, weights_only=True), strict=True)
        self.model.eval()
        self.encoder = None
        if encoder_dir is not None:
            self.encoder = AutoModel.from_pretrained(
                encoder_dir, local_files_only=True, trust_remote_code=True,
                feature_reduce_method=None, use_safetensors=True,
            ).eval().to(self.device)

    def _init_v4(self, input_dir, encoder_dir, checkpoint, *, device, phase_rules_dir, phase_domain):
        import json

        from boost.perception.image_graph_theia_t.embedding import load_theia_model
        from boost.perception.policy_learning.v2_dataset import NORM_PATH as DEFAULT_NORM
        from boost.perception.policy_learning.v2_runtime import _projection_centers
        from boost.perception.policy_learning.common import GRAPH_ROOT

        input_dir = Path(input_dir).expanduser().resolve()
        if isinstance(checkpoint, (str, Path)) and str(checkpoint).isdigit():
            checkpoint_path = V3_ROOT / "phase_v4/gc" / f"ema_{checkpoint}.pt"
        else:
            checkpoint_path = Path(checkpoint).expanduser()
            if not checkpoint_path.is_absolute():
                checkpoint_path = V3_ROOT / "phase_v4/gc" / checkpoint_path
        self.checkpoint = checkpoint_path.resolve()
        norm_path = input_dir / "policy_v2/norm.npz"
        if not norm_path.is_file():
            norm_path = DEFAULT_NORM
        norm_cmd_path = input_dir / "policy_v3/norm_cmd.npz"
        if not norm_cmd_path.is_file():
            norm_cmd_path = V3_ROOT / "norm_cmd.npz"
        pca_path = input_dir / "pca/pca_right_wrist.npz"
        if not pca_path.is_file():
            pca_path = GRAPH_ROOT / "graph/pca_right_wrist.npz"
        if phase_domain not in ("real", "sim"):
            raise ValueError("gc_v4 phase_domain must be 'real' or 'sim'")
        rules_dir = Path(phase_rules_dir).expanduser().resolve() if phase_rules_dir else V3_ROOT / "phase_v4/rules"
        color_path = rules_dir / f"color_{phase_domain}.json"
        threshold_path = rules_dir / f"thresholds_{phase_domain}.json"
        masks_path = rules_dir / f"masks_{phase_domain}.npz"
        required = (self.checkpoint, norm_path, norm_cmd_path, pca_path,
                    color_path, threshold_path, masks_path)
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"gc_v4 inputs are missing: {missing}")
        self.norm = load_arrays(norm_path)
        self.norm_cmd = load_arrays(norm_cmd_path)
        self.pca_right = load_arrays(pca_path)
        self.center_right = np.asarray(_projection_centers()["right_wrist"], dtype=np.float32)
        for key, shape in (("state_mean", (156,)), ("state_std", (156,)),
                           ("z_mean", (7,)), ("z_std", (7,))):
            value = self.norm.get(key)
            if value is None or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid gc_v4 {key} in {norm_path}")
            if key.endswith("std") and np.any(value <= 0):
                raise ValueError(f"gc_v4 {key} must be positive")
        for key, shape in (("cmd_mean", (10,)), ("cmd_std", (10,))):
            value = self.norm_cmd.get(key)
            if value is None or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid gc_v4 {key} in {norm_cmd_path}")
            if key.endswith("std") and np.any(value <= 0):
                raise ValueError(f"gc_v4 {key} must be positive")
        for key, shape in (("mean", (768,)), ("std", (768,)), ("components", (64, 768))):
            value = self.pca_right.get(key)
            if value is None or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid right-wrist PCA {key} in {pca_path}")
        if self.center_right.shape != (64,) or not np.isfinite(self.center_right).all():
            raise ValueError("Invalid right-wrist PCA center")
        with color_path.open(encoding="utf-8") as stream:
            self.phase_color = json.load(stream)
        with threshold_path.open(encoding="utf-8") as stream:
            self.phase_thresholds = json.load(stream)
        with np.load(masks_path, allow_pickle=False) as saved:
            self.phase_masks = {key: saved[key].astype(bool, copy=True) for key in ("mask_R", "mask_L")}
        if any(mask.shape != (192, 256) for mask in self.phase_masks.values()):
            raise ValueError(f"Invalid gc_v4 head masks in {masks_path}")
        self.phase_domain = phase_domain
        self.phase_rules_dir = rules_dir
        self.phase_estimator = PhaseEstimator()
        self.phase_theta = 4.60249
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if torch.get_num_threads() != 1:
            torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        self.device = torch.device(device)
        self.flow = ConditionalFlowVectorField(104, 50).to(self.device)
        checkpoint_state = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        if checkpoint_state.get("phase_order") != ["A", "C", "P", "E"]:
            raise ValueError("gc_v4 checkpoint phase order differs from A,C,P,E")
        self.flow.load_state_dict(checkpoint_state["flow"], strict=True)
        self.flow.eval()
        self.model = self.flow
        if encoder_dir is None:
            self.encoder = load_theia_model()
            self.encoder.to(self.device).eval()
        else:
            tiny_path = Path(encoder_dir).expanduser().resolve()
            if not tiny_path.is_dir():
                raise FileNotFoundError(f"Theia-tiny encoder is missing: {tiny_path}")
            self.encoder = AutoModel.from_pretrained(
                tiny_path, local_files_only=True, trust_remote_code=True,
                feature_reduce_method=None, use_safetensors=True,
            ).eval().to(self.device)
        self.prefix = "cmd"
        self.hashes = {str(path): sha256_file(path) for path in required}
        self.hashes["phase_domain"] = phase_domain

    def reset_phase(self):
        if not self.is_v4:
            raise RuntimeError("reset_phase is available only for gc_v4")
        self.phase_estimator = PhaseEstimator()

    def observe_phase(self, head_view_rgb, wrist_image_rgb, closed: bool,
                      estimator: PhaseEstimator | None = None) -> dict:
        if not self.is_v4:
            raise RuntimeError("observe_phase is available only for gc_v4")
        raw = pixel_fractions(head_view_rgb, wrist_image_rgb, self.phase_color,
                              self.phase_thresholds, self.phase_masks)
        active = self.phase_estimator if estimator is None else estimator
        raw["P4"] = int(active.update(raw["H"], raw["W"], bool(closed)))
        raw["phase_name"] = PHASE_NAMES[raw["P4"]]
        return raw

    def reset_phase_estimator(self):
        self.reset_phase()

    def encode_wrist_v4(self, wrist_image_rgb):
        if not self.is_v4:
            raise RuntimeError("encode_wrist_v4 is available only for gc_v4")
        wrist = np.asarray(wrist_image_rgb)
        if wrist.shape != (224, 224, 3) or wrist.dtype != np.uint8:
            raise ValueError(f"wrist image must be RGB uint8 224x224, got {wrist.shape}/{wrist.dtype}")
        pooled = _forward_batch(self.encoder, [wrist])[0].astype(np.float32)
        return project_camera(pooled[None], self.pca_right, self.center_right)[0].astype(np.float32)

    def state_rest_v4(self, wrist_pca, proprio):
        if not self.is_v4:
            raise RuntimeError("state_rest_v4 is available only for gc_v4")
        wrist_pca = np.asarray(wrist_pca, dtype=np.float32)
        proprio = np.asarray(proprio, dtype=np.float32)
        if wrist_pca.shape != (64,) or proprio.shape != (28,) or not np.isfinite(wrist_pca).all() or not np.isfinite(proprio).all():
            raise ValueError("gc_v4 requires finite wrist PCA(64) and proprio(28)")
        raw = np.concatenate((wrist_pca, proprio)).astype(np.float32)
        return ((raw - self.norm["state_mean"][64:]) / self.norm["state_std"][64:]).astype(np.float32)

    def base_v4(self, phase, state_rest):
        if not self.is_v4:
            raise RuntimeError("base_v4 is available only for gc_v4")
        phase = int(phase)
        rest = np.asarray(state_rest, dtype=np.float32)
        if phase not in (0, 1, 2, 3) or rest.shape != (92,) or not np.isfinite(rest).all():
            raise ValueError("gc_v4 base requires a known P4 phase and finite 92-vector")
        return np.concatenate((np.eye(4, dtype=np.float32)[phase], rest)).astype(np.float32)

    def predict_v4(self, base, previous, valid):
        if not self.is_v4:
            raise RuntimeError("predict_v4 is available only for gc_v4")
        value = np.asarray(base, dtype=np.float32)
        zhat = np.asarray(previous, dtype=np.float32)
        if value.shape != (96,) or zhat.shape != (7,) or not np.isfinite(value).all() or not np.isfinite(zhat).all():
            raise ValueError("gc_v4 requires base(96) and previous(7)")
        bit = float(bool(valid))
        normalized_z = (zhat - self.norm["z_mean"]) / self.norm["z_std"] if bit else np.zeros(7, np.float32)
        condition = np.concatenate((value, normalized_z * bit, np.asarray([bit], np.float32)))[None]
        if condition.shape != (1, 104) or not np.isfinite(condition).all():
            raise ValueError("gc_v4 condition must be finite 104-vector")
        tensor = torch.as_tensor(condition, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            normalized = flow_sample(self.flow, tensor, steps=10)[0].cpu().numpy()
        chunk = (normalized.reshape(5, 10) * self.norm_cmd["cmd_std"][None, :]
                 + self.norm_cmd["cmd_mean"][None, :]).astype(np.float32)
        if not np.isfinite(chunk).all():
            raise ValueError("gc_v4 returned non-finite command chunk")
        return chunk

    def _init_v3(self, input_dir, encoder_dir, checkpoint, *, device, head_encoder_dir):
        import json
        import os

        from boost.perception.image_graph_theia_t.common import MODEL_ID
        from boost.perception.image_graph_theia_t.embedding import load_theia_model
        from .v3_common import HF_HUB_CACHE, HF_MODULES_CACHE, MODEL_ROOT

        input_dir = Path(input_dir).resolve()
        policy_root = input_dir / "policy_v3" if (input_dir / "policy_v3").is_dir() else input_dir
        if isinstance(checkpoint, (str, Path)) and str(checkpoint).isdigit():
            checkpoint_path = policy_root / V3_POLICIES[self.policy][1] / f"ema_{checkpoint}.pt"
        else:
            checkpoint_path = Path(checkpoint)
            if not checkpoint_path.is_absolute():
                checkpoint_path = policy_root / checkpoint_path
        self.checkpoint = checkpoint_path.resolve()
        norm_cmd_path = policy_root / "norm_cmd.npz"
        if not norm_cmd_path.is_file():
            norm_cmd_path = input_dir / "norm_cmd.npz"
        norm_path = input_dir / "policy_v2/norm.npz"
        if not norm_path.is_file():
            norm_path = input_dir / "norm.npz"
        if not norm_path.is_file():
            from .v2_dataset import NORM_PATH
            norm_path = NORM_PATH
        pca_dir = input_dir / "pca"
        pca_path = pca_dir / "pca_right_wrist.npz"
        if not pca_path.is_file():
            from boost.perception.image_graph_theia_t.common import OUTPUT_ROOT as IMAGE_ROOT
            pca_path = IMAGE_ROOT / "graph/pca_right_wrist.npz"
        center_path = pca_dir / "features_mu_sigma.npz"
        self.norm = load_arrays(norm_path)
        self.norm_cmd = load_arrays(norm_cmd_path)
        self.pca_right = load_arrays(pca_path)
        if center_path.is_file():
            saved_center = load_arrays(center_path)
            blocks = np.split(saved_center["mu"], np.cumsum(saved_center["component_dims"])[:-1])
            self.center_right = np.asarray(blocks[4], dtype=np.float32)
        else:
            from . import v2_runtime
            self.center_right = np.asarray(v2_runtime._projection_centers()["right_wrist"], dtype=np.float32)
        for name, width in (("state", 156), ("z", 7)):
            for key in ("mean", "std"):
                item = self.norm[f"{name}_{key}"]
                if item.shape != (width,) or not np.isfinite(item).all() or (key == "std" and np.any(item <= 0)):
                    raise ValueError(f"Invalid {name}_{key} in {norm_path}")
        if self.norm_cmd.get("cmd_mean", np.empty(0)).shape != (10,) or self.norm_cmd.get("cmd_std", np.empty(0)).shape != (10,):
            raise ValueError(f"Invalid command normalization in {norm_cmd_path}")
        if np.any(self.norm_cmd["cmd_std"] <= 0) or not np.isfinite(self.norm_cmd["cmd_mean"]).all():
            raise ValueError("Command normalization values must be finite with positive std")
        for key, shape in (("mean", (768,)), ("std", (768,)), ("components", (64, 768))):
            if self.pca_right[key].shape != shape or not np.isfinite(self.pca_right[key]).all():
                raise ValueError(f"Invalid right-wrist PCA {key}")
        if self.center_right.shape != (64,) or not np.isfinite(self.center_right).all():
            raise ValueError("Invalid right-wrist PCA center")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if torch.get_num_threads() != 1:
            torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        self.device = torch.device(device)
        cond_width, flow_name = V3_POLICIES[self.policy]
        self.flow = ConditionalFlowVectorField(cond_width, 50).to(self.device)
        self.pool = HeadTokenPool().to(self.device)
        state = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        self.flow.load_state_dict(state["flow"], strict=True)
        self.pool.load_state_dict(state["pool"], strict=True)
        self.flow.eval()
        self.pool.eval()
        self.model = self.flow
        self.prefix = "cmd"
        self.norm["cmd_mean"] = self.norm_cmd["cmd_mean"]
        self.norm["cmd_std"] = self.norm_cmd["cmd_std"]

        # A caller-provided cache takes precedence so inference never writes
        # generated HF metadata or bytecode into a read-only input bundle.
        hub_override = os.environ.get("HF_HUB_CACHE")
        modules_override = os.environ.get("HF_MODULES_CACHE")
        hub_cache = Path(hub_override) if hub_override else input_dir / "hf_cache_extra"
        modules_cache = Path(modules_override) if modules_override else input_dir / "hf_modules_extra"
        thor_hf = Path("/home/url/data/boost/theia_sim_real_check")
        if not hub_cache.is_dir():
            hub_cache = HF_HUB_CACHE if HF_HUB_CACHE.is_dir() else thor_hf / "hf_cache"
        if not modules_cache.is_dir():
            modules_cache = HF_MODULES_CACHE if HF_MODULES_CACHE.is_dir() else thor_hf / "hf_modules"
        if hub_cache.is_dir():
            os.environ["HF_HUB_CACHE"] = str(hub_cache)
        if modules_cache.is_dir():
            os.environ["HF_MODULES_CACHE"] = str(modules_cache)
            try:
                import transformers.dynamic_module_utils as dynamic_module_utils
                dynamic_module_utils.HF_MODULES_CACHE = str(modules_cache)
            except Exception:
                pass

        base_path = Path(head_encoder_dir).resolve() if head_encoder_dir is not None else input_dir / "models/theia-base"
        if not base_path.is_dir():
            base_path = Path(MODEL_ROOT)
        self.head_encoder_dir = base_path
        self.head_encoder = AutoModel.from_pretrained(
            base_path, local_files_only=True, trust_remote_code=True,
            feature_reduce_method=None, use_safetensors=True,
        ).eval().to(self.device)
        for parameter in self.head_encoder.parameters():
            parameter.requires_grad_(False)
        if encoder_dir is not None:
            tiny_path = Path(encoder_dir).resolve()
            if not tiny_path.is_dir():
                raise FileNotFoundError(f"Theia-tiny encoder is missing: {tiny_path}")
            self.encoder = AutoModel.from_pretrained(
                tiny_path, local_files_only=True, trust_remote_code=True,
                feature_reduce_method=None, use_safetensors=True,
            ).eval().to(self.device)
        else:
            self.encoder = load_theia_model()
        files = [self.checkpoint, norm_path, norm_cmd_path, pca_path]
        if center_path.is_file():
            files.append(center_path)
        files.extend(path for path in base_path.rglob("*") if path.is_file())
        self.hashes = {str(path): sha256_file(path) for path in files}
        self.hashes["theia_tiny_model_id"] = MODEL_ID

    def head_feature_v3(self, head_view_rgb):
        if not self.is_v3:
            raise RuntimeError("head_feature_v3 is available only for v3 policies")
        head = np.asarray(head_view_rgb)
        if head.shape != (192, 256, 3) or head.dtype != np.uint8:
            raise ValueError(f"head view must be RGB uint8 192x256, got {head.shape}/{head.dtype}")
        view_tensor = torch.from_numpy(head[None].copy()).to(device=self.device, dtype=torch.uint8)
        tokens = tokens_from_views(self.head_encoder, view_tensor, (0, 0, 256, 192), device=self.device)
        with torch.no_grad():
            return self.pool(tokens)[0].float().cpu().numpy()

    def encode_v3(self, head_view_rgb, wrist_image_rgb):
        if not self.is_v3:
            raise RuntimeError("encode_v3 is available only for v3 policies")
        wrist = np.asarray(wrist_image_rgb)
        if wrist.shape != (224, 224, 3) or wrist.dtype != np.uint8:
            raise ValueError(f"wrist image must be RGB uint8 224x224, got {wrist.shape}/{wrist.dtype}")
        h = self.head_feature_v3(head_view_rgb)
        wrist_pooled = _forward_batch(self.encoder, [wrist])[0].astype(np.float32)
        wrist_pca = project_camera(wrist_pooled[None], self.pca_right, self.center_right)[0]
        return np.concatenate((h, wrist_pca)).astype(np.float32)

    def encode(self, images):
        if self.encoder is None:
            raise RuntimeError("This policy instance uses cached pooled features")
        return self._project_pair(_forward_batch(self.encoder, images))

    def _project_pair(self, pooled):
        pooled = np.asarray(pooled, dtype=np.float32)
        if pooled.shape != (2, 768) or not np.isfinite(pooled).all():
            raise ValueError(f"Invalid Theia pooled pair: {pooled.shape}")
        return np.concatenate([
            project_camera(value[None, :], pca, center)[0]
            for value, pca, center in zip(pooled, self.pca, self.centers, strict=True)
        ])

    def state_from_pooled(self, pooled_head, pooled_wrist, proprio):
        proprio = np.asarray(proprio, dtype=np.float32)
        if proprio.shape != (28,) or not np.isfinite(proprio).all():
            raise ValueError("Expected finite raw proprioception with shape (28,)")
        return self.state(self._project_pair((pooled_head, pooled_wrist)), proprio)

    def state(self, camera_features, proprio):
        if self.is_v3:
            features = np.asarray(camera_features, dtype=np.float32)
            proprio = np.asarray(proprio, dtype=np.float32)
            if features.shape != (192,) or proprio.shape != (28,):
                raise ValueError("v3 state requires h(128)+wrist PCA(64) and raw proprio(28)")
            rest_raw = np.concatenate((features[128:], proprio)).astype(np.float32)
            rest = ((rest_raw - self.norm["state_mean"][64:]) / self.norm["state_std"][64:]).astype(np.float32)
            return np.concatenate((features[:128], rest)).astype(np.float32)
        raw = np.concatenate((camera_features, proprio)).astype(np.float32)
        return (raw - self.norm["state_mean"]) / self.norm["state_std"]

    def predict(self, state, previous, valid):
        if self.is_v3:
            return self.predict_v3(state, previous, valid)
        condition = state[None]
        if self.policy in ("gc", "gc_abs"):
            condition = gc_condition(condition, previous[None], [valid], self.norm)
        return sample_flow(self.model, condition, self.norm, self.device, self.prefix)[0]

    def sample_v3(self, state, previous, valid, initial=None):
        if not self.is_v3:
            raise RuntimeError("sample_v3 is available only for v3 policies")
        base = np.asarray(state, dtype=np.float32)
        single = base.ndim == 1
        if single:
            base = base[None, :]
        if base.ndim != 2 or base.shape[1] != 220 or not np.isfinite(base).all():
            raise ValueError("v3 base condition must be a finite (N,220) array")
        if self.policy == "gc_v3":
            prev = np.asarray(previous, dtype=np.float32)
            if prev.shape == (7,):
                prev = np.broadcast_to(prev[None, :], (len(base), 7))
            if prev.shape != (len(base), 7) or not np.isfinite(prev).all():
                raise ValueError("GC v3 previous state must be a finite (N,7) array")
            valid_values = np.asarray(valid, dtype=np.float32)
            if valid_values.ndim == 0:
                valid_values = np.full(len(base), float(bool(valid_values)), dtype=np.float32)
            valid_values = valid_values.reshape(-1)
            if valid_values.shape != (len(base),) or not np.isfinite(valid_values).all():
                raise ValueError("GC v3 valid flags must be a finite scalar or N-vector")
            bits = (valid_values != 0).astype(np.float32)
            z = (prev - self.norm["z_mean"]) / self.norm["z_std"]
            z = np.where(bits[:, None] > 0, z, 0.0)
            condition = np.concatenate((base, z, bits[:, None]), axis=1).astype(np.float32)
        else:
            condition = base
        tensor = torch.as_tensor(condition, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            normalized = flow_sample(self.flow, tensor, steps=10, initial=initial).cpu().numpy()
        means = np.tile(self.norm_cmd["cmd_mean"], 5)
        stds = np.tile(self.norm_cmd["cmd_std"], 5)
        action = (normalized * stds[None, :] + means[None, :]).reshape(-1, 5, 10).astype(np.float32)
        if not np.isfinite(action).all():
            raise ValueError("v3 policy returned a non-finite action chunk")
        return action[0] if single else action

    def predict_v3(self, state, previous, valid):
        return self.sample_v3(state, previous, valid, initial=None)
