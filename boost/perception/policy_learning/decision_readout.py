"""Numpy/Torch-only diagnostics for v3 policy decisions.

This module deliberately has no simulator, robot, image, SciPy, or repository
runtime imports. The offline readout pack contains everything needed here.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _AlignNoLeftHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1536, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


def _rotation6_to_matrix(value: np.ndarray) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError(f"absolute rotation must be a finite 6-vector, got {values.shape}")
    columns = values.reshape(2, 3).T
    first = columns[:, 0]
    first_norm = np.linalg.norm(first)
    if first_norm < 1e-12:
        raise ValueError("absolute rotation first column is degenerate")
    first = first / first_norm
    second = columns[:, 1] - first * np.dot(first, columns[:, 1])
    second_norm = np.linalg.norm(second)
    if second_norm < 1e-12:
        raise ValueError("absolute rotation columns are linearly dependent")
    second = second / second_norm
    third = np.cross(first, second)
    return np.column_stack((first, second, third))


def _transform_from_absolute(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (10,) or not np.isfinite(value).all():
        raise ValueError(f"absolute waypoint must be a finite 10-vector, got {value.shape}")
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = _rotation6_to_matrix(value[3:9])
    result[:3, 3] = value[:3]
    return result


def _phase_counts(rows: np.ndarray, phase: np.ndarray) -> list[int]:
    return [int(np.count_nonzero(phase[rows] == value)) for value in range(3)]


def _percentile(values: np.ndarray, q: float) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.percentile(values, q)) if len(values) else None


class DecisionReadout:
    """Compute the same per-decision diagnostic for sim and real inference."""

    def __init__(self, readout_dir: str | Path, checkpoint_path: str | Path,
                 policy: str, device: str | torch.device):
        self.root = Path(readout_dir).expanduser().resolve()
        self.checkpoint = Path(checkpoint_path).expanduser().resolve()
        self.policy = str(policy)
        self.device = torch.device(device)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"decision readout manifest is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        hashes = manifest.get("sha256", manifest)
        if not isinstance(hashes, dict):
            raise ValueError("decision readout manifest has no sha256 map")
        for relative, expected in hashes.items():
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root) or not path.is_file():
                raise FileNotFoundError(f"readout pack payload is missing or escapes the pack: {relative}")
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(f"decision readout payload hash mismatch: {relative}")

        with np.load(self.root / "common.npz", allow_pickle=False) as saved:
            self.data = {name: saved[name].copy() for name in saved.files}
        with np.load(self.root / "align_norm.npz", allow_pickle=False) as saved:
            self.align_norm = {name: saved[name].copy() for name in saved.files}
        self._validate_common()
        self._rows_by_trial = [
            np.flatnonzero(self.data["trial"] == trial_id)
            for trial_id in range(len(self.data["trial_names"]))
        ]

        self.align_model = _AlignNoLeftHead().to(self.device).eval()
        checkpoint = torch.load(self.root / "align_head.pt", map_location=self.device, weights_only=True)
        state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        self.align_model.load_state_dict(state, strict=True)
        self.checkpoint_sha256 = sha256_file(self.checkpoint) if self.checkpoint.is_file() else None
        self.h_ref: np.ndarray | None = None
        self.h_ref_metadata: dict | None = None
        if self.checkpoint_sha256 is not None:
            h_path = self.root / "h_ref" / f"{self.checkpoint_sha256[:12]}.npz"
            if h_path.is_file():
                with np.load(h_path, allow_pickle=False) as saved:
                    metadata_policy = str(saved["policy"].item())
                    metadata_hash = str(saved["checkpoint_sha256"].item())
                    self.h_ref = saved["h"].astype(np.float32, copy=True)
                    self.h_ref_metadata = {
                        "policy": metadata_policy,
                        "checkpoint_name": str(saved["checkpoint_name"].item()),
                        "checkpoint_sha256": metadata_hash,
                    }
                policy_matches = (metadata_policy == self.policy
                                  or (metadata_policy == "gc_obj" and self.policy == "gc_v3"))
                if metadata_hash != self.checkpoint_sha256 or not policy_matches:
                    raise ValueError("h reference metadata does not match the selected checkpoint/policy")
                if self.h_ref.shape != (len(self.data["trial"]), 128):
                    raise ValueError(f"h reference shape mismatch: {self.h_ref.shape}")
        self.decision_number = 0

    def _validate_common(self) -> None:
        data = self.data
        n = len(data.get("trial", []))
        required_shapes = {
            "trial": (n,), "trial_names": None, "row_id": (n,), "time_ns": (n,),
            "phase": (n,), "u": (n,), "align": (n, 128), "pad_meas": (n, 3),
            "pad_cmd": (n, 5, 3), "grip_cmd": (n, 5), "g_tip": None,
            "t_grasp": None, "o_f_tip": (3,), "theta": (), "g_median": (3,),
        }
        for name, shape in required_shapes.items():
            if name not in data:
                raise ValueError(f"decision readout common.npz is missing {name}")
            if shape is not None and data[name].shape != shape:
                raise ValueError(f"decision readout {name} shape differs: {data[name].shape}/{shape}")
        if data["trial_names"].ndim != 1 or data["g_tip"].shape != (len(data["trial_names"]), 3):
            raise ValueError("decision readout trial name/g_tip shapes differ")
        if data["t_grasp"].shape != (len(data["trial_names"]),):
            raise ValueError("decision readout t_grasp shape differs")
        if np.any(data["trial"] < 0) or np.any(data["trial"] >= len(data["trial_names"])):
            raise ValueError("decision readout row trial index is outside trial_names")
        if np.any(~np.isin(data["phase"], (0, 1, 2))):
            raise ValueError("decision readout phase has a value outside 0,1,2")
        for name in ("align", "u"):
            if np.isinf(data[name]).any():
                raise ValueError(f"decision readout {name} contains infinity")
        for name in ("pad_meas", "pad_cmd", "g_median", "o_f_tip", "theta"):
            if not np.isfinite(data[name]).all():
                raise ValueError(f"decision readout {name} contains non-finite values")
        g_tip = np.asarray(data["g_tip"], dtype=np.float64)
        if np.isinf(g_tip).any() or np.any(
            ~(np.isfinite(g_tip).all(axis=1) | np.isnan(g_tip).all(axis=1))
        ):
            raise ValueError("decision readout g_tip rows must be finite xyz or all-NaN")
        mean = self.align_norm.get("mean")
        std = self.align_norm.get("std")
        if mean is None or std is None or mean.shape != (2, 768) or std.shape != (2, 768):
            raise ValueError("decision readout align normalization must be (2,768)")
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError("decision readout align normalization is invalid")
        if not np.isfinite(float(data["theta"])):
            raise ValueError("decision readout grip threshold is not finite")

    def _align_feature(self, pooled: np.ndarray) -> np.ndarray:
        value = np.asarray(pooled, dtype=np.float32)
        if value.shape != (2, 768) or not np.isfinite(value).all():
            raise ValueError(f"Theia-tiny pooled pair must be finite (2,768), got {value.shape}")
        normalized = np.concatenate((
            (value[0] - self.align_norm["mean"][0]) / self.align_norm["std"][0],
            (value[1] - self.align_norm["mean"][1]) / self.align_norm["std"][1],
        )).astype(np.float32)
        with torch.inference_mode():
            tensor = torch.as_tensor(normalized[None], dtype=torch.float32, device=self.device)
            feature = self.align_model(tensor)[0].detach().cpu().numpy().astype(np.float32)
        if feature.shape != (128,) or not np.isfinite(feature).all():
            raise ValueError("aligned query feature is invalid")
        return feature

    def _neighbors(self, feature: np.ndarray, features: np.ndarray, *,
                   exclude_trial: str | None = None, eligible: np.ndarray | None = None,
                   limit: int = 20) -> tuple[np.ndarray, np.ndarray]:
        valid = np.isfinite(features).all(axis=1)
        if eligible is not None:
            valid &= np.asarray(eligible, dtype=bool)
        if exclude_trial is not None:
            names = self.data["trial_names"][self.data["trial"]].astype(str)
            valid &= names != str(exclude_trial)
        candidates = np.flatnonzero(valid)
        if not len(candidates):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        distances = np.linalg.norm(features[candidates].astype(np.float32) - feature[None, :], axis=1)
        trial_ids = self.data["trial"][candidates]
        # Sort once by trial, distance, then source row. The first row per
        # trial matches np.argmin's stable tie behavior without scanning the
        # full candidate vector separately for every trial.
        order = np.lexsort((candidates, distances, trial_ids))
        ordered_trials = trial_ids[order]
        first = np.r_[True, ordered_trials[1:] != ordered_trials[:-1]]
        best_positions = order[first]
        best_rows = candidates[best_positions]
        best_distances = distances[best_positions]
        rank = np.lexsort((best_rows, best_distances))[:limit]
        return best_rows[rank].astype(np.int64, copy=False), best_distances[rank].astype(np.float32, copy=False)

    def _neighbor_summary(self, rows: np.ndarray, distances: np.ndarray) -> dict:
        phase = self.data["phase"]
        u = self.data["u"]
        names = self.data["trial_names"][self.data["trial"]].astype(str)
        return {
            "count": int(len(rows)),
            "u_p50": _percentile(u[rows], 50) if len(rows) else None,
            "phase_counts": _phase_counts(rows, phase),
            "distance_p50": _percentile(distances, 50),
            "neighbors": [
                {"row_index": int(row), "trial": str(names[row]),
                 "row_id": int(self.data["row_id"][row]), "distance": float(distance)}
                for row, distance in zip(rows, distances, strict=True)
            ],
        }

    def _target_summary(self, rows: np.ndarray, wp0_delta: np.ndarray) -> dict:
        data = self.data
        matched = []
        for source_row in rows:
            trial_id = int(data["trial"][source_row])
            trial_rows = self._rows_by_trial[trial_id]
            times = data["time_ns"][trial_rows]
            source_time = int(data["time_ns"][source_row])
            future = trial_rows[(times > source_time) & (times <= source_time + 2_000_000_000)]
            if not len(future):
                continue
            displacements = data["pad_cmd"][future, 0] - data["pad_meas"][source_row]
            distances = np.linalg.norm(displacements - wp0_delta[None, :], axis=1)
            selected = int(future[int(np.argmin(distances))])
            matched.append(selected)
        rows_out = np.asarray(matched, dtype=np.int64)
        if not len(rows_out):
            return {"count": 0, "u_p50": None, "phase_counts": [0, 0, 0], "close_wp0_ratio": None,
                    "matched_rows": []}
        grips = data["grip_cmd"][rows_out, 0]
        return {
            "count": int(len(rows_out)), "u_p50": _percentile(data["u"][rows_out], 50),
            "phase_counts": _phase_counts(rows_out, data["phase"]),
            "close_wp0_ratio": float(np.mean(grips < float(data["theta"]))),
            "matched_rows": [int(row) for row in rows_out],
        }

    def step(self, *, t_s: float, action_chunk: np.ndarray, current_hand_pose: np.ndarray,
             h: np.ndarray, pooled_pair: np.ndarray,
             noise_sampler: Callable[[int, int], np.ndarray] | None = None,
             exclude_trial: str | None = None, executor_k: int | None = None,
             align_feature: np.ndarray | None = None) -> tuple[dict, str]:
        started = time.perf_counter()
        chunk = np.asarray(action_chunk, dtype=np.float32)
        if chunk.shape != (5, 10) or not np.isfinite(chunk).all():
            raise ValueError(f"action chunk must be finite (5,10), got {chunk.shape}")
        pose = np.asarray(current_hand_pose, dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"current hand pose must be a finite 4x4 transform, got {pose.shape}")
        if not np.allclose(pose[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6, rtol=0.0):
            raise ValueError("current hand pose has an invalid homogeneous row")
        h = np.asarray(h, dtype=np.float32)
        if h.shape != (128,) or not np.isfinite(h).all():
            raise ValueError(f"policy h must be finite with shape (128,), got {h.shape}")
        pooled = np.asarray(pooled_pair, dtype=np.float32)

        o_f_tip = self.data["o_f_tip"].astype(np.float64)
        current_pad = pose[:3, 3] + pose[:3, :3] @ o_f_tip
        wp_grip = chunk[:, 9].astype(np.float64)
        wp_delta = np.empty((5, 3), dtype=np.float64)
        for index, waypoint in enumerate(chunk):
            transform = _transform_from_absolute(waypoint)
            target_pad = transform[:3, 3] + transform[:3, :3] @ o_f_tip
            wp_delta[index] = (target_pad - current_pad) * 1000.0
        threshold = float(self.data["theta"])
        close_candidates = np.flatnonzero(wp_grip < threshold)
        close_k = int(close_candidates[0]) if len(close_candidates) else -1

        align_feature = self._align_feature(pooled) if align_feature is None else np.asarray(align_feature)
        graph_rows, graph_dist = self._neighbors(
            align_feature, self.data["align"], exclude_trial=exclude_trial,
        )
        now_graph = self._neighbor_summary(graph_rows, graph_dist)
        now_head = None
        head_rows = np.empty(0, dtype=np.int64)
        head_dist = np.empty(0, dtype=np.float32)
        if self.h_ref is not None:
            head_rows, head_dist = self._neighbors(
                h, self.h_ref, exclude_trial=exclude_trial,
            )
            now_head = self._neighbor_summary(head_rows, head_dist)
        if len(graph_rows):
            demo0 = self.data["grip_cmd"][graph_rows, 0] < threshold
            demo1 = self.data["grip_cmd"][graph_rows, 1] < threshold
            demo_close = {
                "now_wp0_ratio": float(np.mean(demo0)),
                "now_wp1_ratio": float(np.mean(demo1)),
            }
        else:
            demo_close = {"now_wp0_ratio": None, "now_wp1_ratio": None}
        target_graph = self._target_summary(graph_rows, wp_delta[0])

        noise_close = None
        if noise_sampler is not None:
            samples = np.asarray(noise_sampler(1000 + self.decision_number, 8), dtype=np.float32)
            if samples.shape != (8, 5, 10) or not np.isfinite(samples).all():
                raise ValueError(f"noise sampler must return finite (8,5,10), got {samples.shape}")
            first_grips = samples[:, 0, 9]
            noise_close = {
                "closed_count": int(np.count_nonzero(first_grips < threshold)),
                "sample_count": 8,
                "grip_min": float(np.min(first_grips)),
                "grip_median": float(np.median(first_grips)),
            }

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.decision_number += 1
        result = {
            "policy": self.policy.upper(), "t_s": float(t_s),
            "wp_delta_mm": wp_delta.astype(np.float32).tolist(),
            "wp_grip": wp_grip.astype(np.float32).tolist(), "close_k": close_k,
            "align_feature": align_feature.round(4).tolist(),
            "now_graph": now_graph, "now_head": now_head, "demo_close": demo_close,
            "target_graph": target_graph, "noise_close": noise_close,
            "readout_ms": float(elapsed_ms),
        }
        if executor_k not in (None, 0):
            result["target_graph_exec"] = self._target_summary(graph_rows, wp_delta[executor_k])
        line = self.format_line(result)
        return result, line

    @staticmethod
    def _ratio(value: float | None) -> str:
        return "—" if value is None else f"{100.0 * value:.0f}%"

    @staticmethod
    def _phase_text(value: dict | None) -> str:
        if value is None:
            return "—"
        return "/".join(str(x) for x in value["phase_counts"])

    def format_line(self, value: dict) -> str:
        graph = value["now_graph"]
        head = value["now_head"]
        target = value["target_graph"]
        u_graph = "—" if graph["u_p50"] is None else f"{graph['u_p50']:.2f}"
        u_head = "—" if head is None or head["u_p50"] is None else f"{head['u_p50']:.2f}"
        u_target = "—" if target["u_p50"] is None else f"{target['u_p50']:.2f}"
        delta = ",".join(f"{component:+.0f}" for component in value["wp_delta_mm"][0])
        grips = " ".join(f"{grip:.2f}" for grip in value["wp_grip"])
        close = "none" if value["close_k"] < 0 else str(value["close_k"])
        noise = value["noise_close"]
        noise_text = "off" if noise is None else f"{noise['closed_count']}/{noise['sample_count']}"
        return (
            f"[{value['policy']} {value['t_s']:.2f}s] 구간 now u={u_graph} "
            f"ph={self._phase_text(graph)} (head u={u_head}) → target u={u_target} "
            f"ph={self._phase_text(target)} | wp0Δ=({delta})mm | grip={grips} "
            f"θ={float(self.data['theta']):.2f} close@{close} | demo_close now "
            f"{self._ratio(value['demo_close']['now_wp0_ratio'])} next "
            f"{self._ratio(value['demo_close']['now_wp1_ratio'])} target "
            f"{self._ratio(target['close_wp0_ratio'])} | noise {noise_text} | "
            f"{value['readout_ms']:.0f}ms"
        )

    def geo_close(self, sim_pad_relative: np.ndarray, *, limit: int = 20) -> dict | None:
        """Compare the sim pad-to-F5-reference vector with real grasp-near rows."""
        query = np.asarray(sim_pad_relative, dtype=np.float64)
        if query.shape != (3,) or not np.isfinite(query).all():
            raise ValueError("sim pad-relative vector must be finite xyz")
        data = self.data
        names = data["trial_names"].astype(str)
        trial = data["trial"].astype(np.int64)
        phase = data["phase"].astype(np.int64)
        grasp_times = data["t_grasp"][trial]
        since_grasp = data["time_ns"] - grasp_times
        eligible = (phase == 0) | (
            (phase == 1) & (grasp_times >= 0) & (since_grasp >= 0) & (since_grasp <= 400_000_000)
        )
        eligible &= np.isfinite(data["g_tip"][trial]).all(axis=1)
        candidate_rows = np.flatnonzero(eligible)
        if not len(candidate_rows):
            return None
        relative = data["pad_meas"][candidate_rows] - data["g_tip"][trial[candidate_rows]]
        distance = np.linalg.norm(relative - query[None, :], axis=1)
        nearest = []
        for trial_id in np.unique(trial[candidate_rows]):
            positions = np.flatnonzero(trial[candidate_rows] == trial_id)
            best = positions[int(np.argmin(distance[positions]))]
            nearest.append((float(distance[best]), int(candidate_rows[best])))
        nearest.sort(key=lambda item: (item[0], item[1]))
        selected = nearest[:limit]
        row_ids = np.asarray([item[1] for item in selected], dtype=np.int64)
        distances = np.asarray([item[0] for item in selected], dtype=np.float64)
        if not len(row_ids):
            return None
        return {
            "count": int(len(row_ids)), "close_wp0_ratio": float(np.mean(data["grip_cmd"][row_ids, 0] < data["theta"])),
            "close_wp1_ratio": float(np.mean(data["grip_cmd"][row_ids, 1] < data["theta"])),
            "distance_p50_mm": _percentile(distances * 1000.0, 50),
            "nearest_distance_mm": float(distances[0] * 1000.0),
            "neighbors": [{"trial": str(names[int(trial[row])]), "row_id": int(data["row_id"][row]),
                           "distance_mm": float(distance_mm * 1000.0)}
                          for row, (distance_mm, _) in zip(row_ids, selected, strict=True)],
        }
