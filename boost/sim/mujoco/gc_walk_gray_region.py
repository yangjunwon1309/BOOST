"""Same-snapshot gray head-camera comparison and GC token-region diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import mujoco as mj
import numpy as np
import torch

from boost.perception.policy_learning.v3_head import tokens_from_views
from boost.sim.mujoco.head_camera_model import HeadCameraRenderer
from boost.sim.mujoco import gc_walk_gray_client as _gray


TOKEN_GRID = 14
TOKEN_COUNT = TOKEN_GRID * TOKEN_GRID
TOKEN_WIDTH = 768


def _load_local_v3_policy(policy_name: str, device: torch.device):
    """Load the saved local checkpoint and cached Theia weights without the SSD bundle."""
    from boost.perception.policy_learning.gc_v2_inference import PolicyInference
    from boost.perception.policy_learning.v3_common import MODEL_ROOT, V3_ROOT

    checkpoint = V3_ROOT / ("bc" if policy_name == "bc_v3" else "gc") / "ema_100000.pt"
    return PolicyInference(
        input_dir=V3_ROOT, encoder_dir=None, checkpoint=checkpoint,
        policy=policy_name, device=device, head_encoder_dir=MODEL_ROOT,
    )


def _local_grip_threshold() -> float:
    from boost.perception.policy_learning.v3_common import V3_ROOT

    path = V3_ROOT / "bundle_v3_summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"local v3 bundle summary is missing: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    value = float(summary["threshold_rad"])
    if not math.isfinite(value) or not 0.0 < value < 5.4:
        raise ValueError(f"invalid local v3 grip threshold in {path}: {value}")
    return value


def _view_tokens(encoder, rgb_view: np.ndarray, device: torch.device) -> torch.Tensor:
    view = np.asarray(rgb_view)
    if view.shape != (192, 256, 3) or view.dtype != np.uint8:
        raise ValueError(f"head encoder view must be uint8 RGB 256x192, got {view.shape}/{view.dtype}")
    tensor = torch.from_numpy(view[None].copy()).to(device=device, dtype=torch.uint8)
    result = tokens_from_views(encoder, tensor, (0, 0, 256, 192), device=device)
    if tuple(result.shape) != (1, TOKEN_COUNT, TOKEN_WIDTH):
        raise ValueError(f"head tokens must be (1,196,768), got {tuple(result.shape)}")
    return result


def _pool(pool, tokens: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        result = pool(tokens)
    if tuple(result.shape) != (len(tokens), 128) or not torch.isfinite(result).all():
        raise ValueError(f"GC head pool output is invalid: {tuple(result.shape)}")
    return result


def _pool_attention(pool, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Mirror HeadTokenPool.forward while returning per-head, per-query weights."""
    if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (TOKEN_COUNT, TOKEN_WIDTH):
        raise ValueError(f"attention tokens must be (B,196,768), got {tuple(tokens.shape)}")
    with torch.inference_mode():
        keys = pool.input_projection(pool.input_norm(tokens)) + pool.position.unsqueeze(0)
        query = pool.query.unsqueeze(0).expand(len(tokens), -1, -1)
        attended, weights = pool.attention(
            query, keys, keys, need_weights=True, average_attn_weights=False,
        )
        value = query + attended
        value = value + pool.mlp(pool.mlp_norm(value))
        output = pool.output(pool.output_norm(value).flatten(1))
        reference = pool(tokens)
    if tuple(weights.shape) != (len(tokens), 4, 8, TOKEN_COUNT):
        raise ValueError(f"attention weights must be (B,4,8,196), got {tuple(weights.shape)}")
    difference = float(torch.max(torch.abs(output - reference)).item())
    return output, weights, difference


def _token_indices(a: int, b: int) -> list[int]:
    if not (0 <= a < 7 and 0 <= b < 7):
        raise ValueError(f"region coordinate is out of range: {(a, b)}")
    return [row * TOKEN_GRID + col
            for row in (2 * a, 2 * a + 1)
            for col in (2 * b, 2 * b + 1)]


def _pixel_bounds(a: int, b: int) -> list[int]:
    return [math.floor(b * 640 / 7), math.floor(a * 480 / 7),
            math.floor((b + 1) * 640 / 7), math.floor((a + 1) * 480 / 7)]


def _region_score(tokens: torch.Tensor, *, gc_pool, data: dict[str, Any],
                  gc_policy=None, wrist: np.ndarray | None = None,
                  proprio: np.ndarray | None = None, previous: np.ndarray | None = None,
                  current_hand: np.ndarray | None = None, pad_now: np.ndarray | None = None,
                  parcel_now: np.ndarray | None = None, o_f_tip: np.ndarray | None = None,
                  close_threshold: float | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
    pooled = _pool(gc_pool, tokens)
    h = pooled[0].float().cpu().numpy()
    phase = _gray._phase_space_metrics(h, data["features"]["h_gc"], data)
    score: dict[str, Any] = {
        "nearest_u_p50": float(phase["nearest_u"]["p50"]),
        "margin": float(phase["margin"]),
        "phase_counts": phase["phase_counts"],
    }
    if gc_policy is not None:
        if any(value is None for value in (wrist, proprio, previous, current_hand,
                                            pad_now, parcel_now, o_f_tip, close_threshold)):
            raise ValueError("GC action metric inputs are incomplete")
        base = np.concatenate((h, np.asarray(wrist, dtype=np.float32),
                               np.asarray(proprio, dtype=np.float32))).astype(np.float32)
        if base.shape != (220,) or not np.isfinite(base).all():
            raise ValueError(f"GC v3 base input must be finite shape (220,), got {base.shape}")
        with torch.inference_mode():
            action = gc_policy.predict_v3(base, previous, 1)
        pose_metrics = _gray._phase_pose_action_metrics(
            action[0], current_hand, pad_now, parcel_now, o_f_tip, float(close_threshold),
        )
        score["action"] = pose_metrics
    return pooled, score


def _attention_summary(weights: torch.Tensor) -> tuple[np.ndarray, list[np.ndarray], list[dict[str, Any]]]:
    mean_map = weights[0].mean(dim=(0, 1)).reshape(14, 14).float().cpu().numpy()
    query_maps = [weights[0, :, query].mean(dim=0).reshape(14, 14).float().cpu().numpy()
                  for query in range(8)]
    groups = mean_map.reshape(7, 2, 7, 2).sum(axis=(1, 3))
    flat_order = np.argsort(-groups.reshape(-1), kind="stable")[:5]
    top_regions = [{
        "a": int(index // 7), "b": int(index % 7), "mass": float(groups.flat[index]),
        "pixel_bounds_xyxy": _pixel_bounds(int(index // 7), int(index % 7)),
    } for index in flat_order]
    return mean_map, query_maps, top_regions


def _head_overlay(rgb: np.ndarray, values: np.ndarray, output_path: Path) -> None:
    source = np.asarray(rgb, dtype=np.uint8)
    values = np.asarray(values, dtype=np.float64).reshape(7, 7)
    if source.shape != (480, 640, 3) or not np.isfinite(values).all():
        raise ValueError(f"region overlay inputs are invalid: {source.shape}, {values.shape}")
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    peak = max(float(np.max(np.abs(values))), 1e-12)
    for a in range(7):
        for b in range(7):
            x0, y0, x1, y1 = _pixel_bounds(a, b)
            value = float(values[a, b])
            strength = 0.25 + 0.75 * min(1.0, abs(value) / peak)
            if value >= 0.0:
                color = np.asarray([0.0, 0.0, 255.0 * strength])
            else:
                color = np.asarray([255.0 * strength, 0.0, 0.0])
            canvas[y0:y1, x0:x1] = np.rint(
                0.52 * canvas[y0:y1, x0:x1].astype(np.float64) + 0.48 * color,
            ).astype(np.uint8)
            cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), 1)
            label = f"{value:+.2f}"
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
            center = ((x0 + x1) // 2, (y0 + y1) // 2)
            origin = (center[0] - text_size[0] // 2, center[1] + text_size[1] // 2)
            cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (15, 15, 15), 1, cv2.LINE_AA)
    if output_path.exists() or not cv2.imwrite(
            str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write region overlay: {output_path}")


def _attention_overlay(rgb: np.ndarray, attention: np.ndarray, label: str) -> np.ndarray:
    image = np.asarray(rgb, dtype=np.uint8)
    values = np.asarray(attention, dtype=np.float32)
    if image.shape != (480, 640, 3) or values.shape != (14, 14):
        raise ValueError(f"attention overlay inputs are invalid: {image.shape}, {values.shape}")
    heat = cv2.resize(values, (640, 480), interpolation=cv2.INTER_CUBIC)
    low, high = float(np.min(heat)), float(np.max(heat))
    if high - low <= 1e-12:
        normalized = np.zeros_like(heat, dtype=np.uint8)
    else:
        normalized = np.rint((heat - low) * (255.0 / (high - low))).astype(np.uint8)
    color_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    canvas = cv2.addWeighted(base, 0.58, color_rgb, 0.42, 0.0)
    cv2.rectangle(canvas, (0, 0), (140, 28), (255, 255, 255), -1)
    cv2.putText(canvas, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54,
                (10, 10, 10), 1, cv2.LINE_AA)
    return canvas


def _write_attention_figure(path: Path, sim_rgb: np.ndarray, r0_rgb: np.ndarray,
                            sim_maps: list[np.ndarray], r0_maps: list[np.ndarray]) -> None:
    header = 30
    cell_h, cell_w = 480, 640
    canvas = np.full((2 * (cell_h + header), 9 * cell_w, 3), 245, dtype=np.uint8)
    for row, (name, image, maps) in enumerate((
        ("sim", sim_rgb, sim_maps), ("r0", r0_rgb, r0_maps),
    )):
        for col, values in enumerate(maps):
            title = "mean" if col == 0 else f"query {col}"
            overlay = _attention_overlay(image, values, f"{name} {title}")
            y0 = row * (cell_h + header) + header
            x0 = col * cell_w
            canvas[y0:y0 + cell_h, x0:x0 + cell_w] = overlay
    if path.exists() or not cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write attention overlay figure: {path}")


def _write_curve_figure(path: Path, sim_value: float, r0_value: float,
                        cumulative: list[dict[str, Any]], field: str,
                        title: str) -> None:
    width, height = 1200, 370
    canvas = np.full((height * 2, width, 3), 255, dtype=np.uint8)
    points = [float(sim_value), *[float(item[field]) for item in cumulative]]
    low = min(points + [float(r0_value)])
    high = max(points + [float(r0_value)])
    margin = max((high - low) * 0.12, 1e-6)
    low -= margin
    high += margin
    for row, (name, values, endpoint) in enumerate((
        (title, points, float(r0_value)),
        ("", points, float(r0_value)),
    )):
        ybase = row * height
        left, right, top, bottom = 85, width - 35, ybase + 52, ybase + height - 45
        cv2.rectangle(canvas, (left, top), (right, bottom), (30, 30, 30), 1)
        cv2.putText(canvas, name if row == 0 else title, (left, ybase + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
        def py(value: float) -> int:
            return int(round(bottom - (value - low) * (bottom - top) / (high - low)))
        sim_y, r0_y = py(float(sim_value)), py(float(endpoint))
        for x in range(left + 1, right, 16):
            cv2.line(canvas, (x, sim_y), (min(x + 8, right), sim_y), (190, 80, 20), 1)
            cv2.line(canvas, (x, r0_y), (min(x + 8, right), r0_y), (20, 80, 190), 1)
        curve_points = []
        for index, value in enumerate(values):
            x = int(round(left + index * (right - left) / max(1, len(values) - 1)))
            curve_points.append((x, py(float(value))))
        for first, second in zip(curve_points, curve_points[1:]):
            cv2.line(canvas, first, second, (40, 150, 40), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"sim={sim_value:.5f}  r0={endpoint:.5f}",
                    (left + 12, bottom - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
                    (20, 20, 20), 1, cv2.LINE_AA)
        if row == 0:
            # The first panel is margin; the second is approach. Recompute its range.
            low = min(float(sim_value), float(endpoint), *[float(item[field]) for item in cumulative])
            high = max(float(sim_value), float(endpoint), *[float(item[field]) for item in cumulative])
            margin = max((high - low) * 0.12, 1e-6)
            low -= margin
            high += margin
    if path.exists() or not cv2.imwrite(str(path), canvas):
        raise OSError(f"could not write cumulative plot: {path}")


def _analyze_tokens(*, data: dict[str, Any], gc_pool, sim_tokens: torch.Tensor,
                    r0_tokens: torch.Tensor, action_context: dict[str, Any] | None,
                    sim_rgb: np.ndarray | None = None, r0_rgb: np.ndarray | None = None,
                    output_dir: Path | None = None) -> dict[str, Any]:
    action_keys = ("gc_policy", "wrist", "proprio", "previous", "current_hand",
                   "pad_now", "parcel_now", "o_f_tip", "close_threshold")
    action_kwargs = ({key: action_context[key] for key in action_keys}
                     if action_context is not None else {})
    sim_h, sim_score = _region_score(
        sim_tokens, gc_pool=gc_pool, data=data,
        **action_kwargs,
    )
    r0_h, r0_score = _region_score(
        r0_tokens, gc_pool=gc_pool, data=data,
        **action_kwargs,
    )
    r0_reference_index = int(action_context["r0_index"]) if action_context else None
    a2 = None
    if r0_reference_index is not None:
        reference = np.asarray(data["features"]["h_gc"][r0_reference_index], dtype=np.float32)
        a2 = float(torch.max(torch.abs(r0_h[0].cpu() - torch.as_tensor(reference))).item())

    recover: dict[tuple[int, int], dict[str, Any]] = {}
    damage: dict[tuple[int, int], dict[str, Any]] = {}
    for a in range(7):
        for b in range(7):
            ids = _token_indices(a, b)
            recovered = sim_tokens.clone()
            recovered[:, ids, :] = r0_tokens[:, ids, :]
            recovered_h, recovered_score = _region_score(
                recovered, gc_pool=gc_pool, data=data,
                **action_kwargs,
            )
            damaged = r0_tokens.clone()
            damaged[:, ids, :] = sim_tokens[:, ids, :]
            _, damaged_score = _region_score(
                damaged, gc_pool=gc_pool, data=data,
                **action_kwargs,
            )
            region = (a, b)
            recover[region] = {
                **recovered_score,
                "delta_margin": float(recovered_score["margin"] - sim_score["margin"]),
                "delta_approach": (float(recovered_score["action"]["approach_mm"]
                                          - sim_score["action"]["approach_mm"])
                                   if action_context else None),
            }
            damage[region] = {
                **damaged_score,
                "delta_margin": float(damaged_score["margin"] - r0_score["margin"]),
            }

    order = sorted(recover, key=lambda point: (-recover[point]["delta_margin"], point[0], point[1]))
    cumulative: list[dict[str, Any]] = []
    current_tokens = sim_tokens.clone()
    cumulative_scores = []
    for index, region in enumerate(order, start=1):
        current_tokens[:, _token_indices(*region), :] = r0_tokens[:, _token_indices(*region), :]
        current_h, current_score = _region_score(
            current_tokens, gc_pool=gc_pool, data=data,
            **action_kwargs,
        )
        cumulative_scores.append(current_h)
        entry = {
            "k": index, "region": [int(region[0]), int(region[1])],
            "margin": float(current_score["margin"]),
            "nearest_u_p50": float(current_score["nearest_u_p50"]),
        }
        if action_context:
            entry["approach_mm"] = float(current_score["action"]["approach_mm"])
            entry["direction_cos"] = current_score["action"]["direction_cos"]
        cumulative.append(entry)

    c49_tokens = current_tokens
    c49_h = cumulative_scores[-1]
    c49_token_equal = bool(torch.equal(c49_tokens, r0_tokens))
    c49_pool_diff = float(torch.max(torch.abs(c49_h - r0_h)).item())
    a3 = {"pass": c49_token_equal and c49_pool_diff == 0.0,
          "tokens_exact_equal": c49_token_equal,
          "pool_max_abs_difference": c49_pool_diff}
    if not a3["pass"]:
        raise ValueError(f"A3 failed: {a3}")

    _, sim_weights, sim_a4_diff = _pool_attention(gc_pool, sim_tokens)
    _, r0_weights, r0_a4_diff = _pool_attention(gc_pool, r0_tokens)
    a4 = {
        "pass": max(sim_a4_diff, r0_a4_diff) <= 1e-5,
        "max_abs_difference": {"sim": sim_a4_diff, "r0": r0_a4_diff},
        "tolerance": 1e-5,
    }
    if not a4["pass"]:
        raise ValueError(f"A4 failed: {a4}")
    sim_mean_map, sim_queries, sim_top5 = _attention_summary(sim_weights)
    r0_mean_map, r0_queries, r0_top5 = _attention_summary(r0_weights)
    cosine_denom = float(np.linalg.norm(sim_mean_map) * np.linalg.norm(r0_mean_map))
    if cosine_denom <= 1e-12:
        raise ValueError("mean attention maps have zero norm")
    attention = {
        "mean_map_cosine_sim_r0": float(np.sum(sim_mean_map * r0_mean_map) / cosine_denom),
        "top5_regions": {"sim": sim_top5, "r0": r0_top5},
        "sim_mean_map": sim_mean_map.tolist(), "r0_mean_map": r0_mean_map.tolist(),
        "sim_query_maps": [item.tolist() for item in sim_queries],
        "r0_query_maps": [item.tolist() for item in r0_queries],
    }

    sim_metrics = {key: sim_score[key] for key in ("nearest_u_p50", "margin", "phase_counts")}
    r0_metrics = {key: r0_score[key] for key in ("nearest_u_p50", "margin", "phase_counts")}
    if action_context:
        sim_metrics["action"] = sim_score["action"]
        r0_metrics["action"] = r0_score["action"]

    region_rows = []
    for a in range(7):
        for b in range(7):
            key = (a, b)
            row = {
                "region": [a, b], "token_indices": _token_indices(a, b),
                "pixel_bounds_xyxy": _pixel_bounds(a, b),
                "recover": recover[key], "damage": damage[key],
            }
            region_rows.append(row)

    k_half = {"margin": None, "approach": None}
    for key, source in (("margin", "margin"), ("approach", "approach_mm")):
        if key == "approach" and not action_context:
            continue
        start_value = (sim_score["margin"] if key == "margin"
                       else sim_score["action"]["approach_mm"])
        end_value = (r0_score["margin"] if key == "margin"
                     else r0_score["action"]["approach_mm"])
        threshold = (float(start_value) + float(end_value)) / 2.0
        target = next((item["k"] for item in cumulative if float(item[source]) >= threshold), None)
        k_half[key] = {"k": int(target) if target is not None else None,
                       "threshold": float(threshold)}

    if output_dir is not None:
        if sim_rgb is None or r0_rgb is None or not action_context:
            raise ValueError("live output requires both source images and GC action context")
        _head_overlay(sim_rgb, np.asarray([[recover[(a, b)]["delta_margin"]
                                            for b in range(7)] for a in range(7)]),
                      output_dir / "recover_margin.png")
        _head_overlay(sim_rgb, np.asarray([[recover[(a, b)]["delta_approach"]
                                            for b in range(7)] for a in range(7)]),
                      output_dir / "recover_approach.png")
        _head_overlay(r0_rgb, np.asarray([[damage[(a, b)]["delta_margin"]
                                           for b in range(7)] for a in range(7)]),
                      output_dir / "damage_margin.png")
        _write_curve_figure(output_dir / "cumulative.png", float(sim_score["margin"]),
                            float(r0_score["margin"]), cumulative, "margin", "margin")
        # Draw the approach curve in the second panel with its own endpoint range.
        _write_curve_figure(output_dir / ".cumulative_approach.tmp.png",
                            float(sim_score["action"]["approach_mm"]),
                            float(r0_score["action"]["approach_mm"]), cumulative,
                            "approach_mm", "approach (mm)")
        approach_plot = cv2.imread(str(output_dir / ".cumulative_approach.tmp.png"), cv2.IMREAD_COLOR)
        if approach_plot is None:
            raise OSError("could not load temporary approach curve")
        margin_plot = cv2.imread(str(output_dir / "cumulative.png"), cv2.IMREAD_COLOR)
        if margin_plot is None:
            raise OSError("could not load margin curve")
        margin_plot[370:] = approach_plot[370:]
        if not cv2.imwrite(str(output_dir / "cumulative.png"), margin_plot):
            raise OSError("could not publish cumulative margin/approach curves")
        (output_dir / ".cumulative_approach.tmp.png").unlink()
        _write_attention_figure(output_dir / "attention_gc.png", sim_rgb, r0_rgb,
                                [sim_mean_map, *sim_queries], [r0_mean_map, *r0_queries])

    return {
        "A2_max_abs_pool_vs_real_ref": a2,
        "A3": a3, "A4": a4,
        "endpoints": {"T_sim": sim_metrics, "T_r0": r0_metrics},
        "regions": region_rows, "cumulative": cumulative, "k_half": k_half,
        "attention": {
            "mean_map_cosine_sim_r0": attention["mean_map_cosine_sim_r0"],
            "top5_regions": attention["top5_regions"],
            "mean_maps_14x14": {"sim": attention["sim_mean_map"], "r0": attention["r0_mean_map"]},
            "query_maps_8x14x14": {"sim": attention["sim_query_maps"], "r0": attention["r0_query_maps"]},
        },
    }


def _a1_compare(native: dict[str, Any], calibrated: dict[str, Any]) -> dict[str, Any]:
    native_r0 = native["real_start_pair_r0"]
    calib_r0 = calibrated["real_start_pair_r0"]
    same_r0 = all(native_r0[key] == calib_r0[key]
                  for key in ("trial", "row", "global_v1_index", "phase"))
    same_r0 = same_r0 and abs(float(native_r0["u"]) - float(calib_r0["u"])) <= 1e-12
    same_r0 = same_r0 and abs(float(native_r0["hand_position_distance_m"])
                              - float(calib_r0["hand_position_distance_m"])) <= 1e-12
    keys = ("wrist_feature", "proprio_normalized", "pad_now_pelvis_m", "parcel_position_pelvis_m")
    max_differences = {}
    for key in keys:
        first = np.asarray(native["sim_inputs"][key], dtype=np.float64)
        second = np.asarray(calibrated["sim_inputs"][key], dtype=np.float64)
        if first.shape != second.shape:
            max_differences[key] = None
        else:
            max_differences[key] = float(np.max(np.abs(first - second))) if first.size else 0.0
    wrist_a = native["space_metrics"]["wrist"]
    wrist_b = calibrated["space_metrics"]["wrist"]
    wrist_max_diff = max(
        abs(float(wrist_a["nearest_u"][key]) - float(wrist_b["nearest_u"][key]))
        for key in ("p10", "p50", "p90")
    )
    wrist_max_diff = max(wrist_max_diff, abs(float(wrist_a["margin"]) - float(wrist_b["margin"])))
    passed = same_r0 and wrist_max_diff <= 1e-6 and all(
        value is not None and value <= 1e-6 for value in max_differences.values()
    )
    result = {
        "pass": bool(passed), "same_r0": bool(same_r0),
        "wrist_metric_max_abs_difference": float(wrist_max_diff),
        "sim_input_max_abs_difference": max_differences, "tolerance": 1e-6,
    }
    if not passed:
        raise ValueError(f"A1 failed: {result}")
    return result


def _calib_metadata(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    doc = json.loads(raw)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
            "theta": doc["theta"], "delta_p_mm": doc["delta_p_mm"],
            "delta_r_deg": doc["delta_r_deg"]}


def _live_tokens_and_action_context(*, gray, data: dict[str, Any], model, sim_data,
                                    snapshot: dict[str, Any], arrays: dict[str, np.ndarray],
                                    renderer, calib_renderer, full_policy, gc_policy,
                                    hand_config: dict[str, Any], sim_config: dict[str, Any],
                                    norm: dict[str, np.ndarray], device: torch.device,
                                    close_threshold: float) -> tuple[torch.Tensor, torch.Tensor,
                                                                   dict[str, Any], np.ndarray,
                                                                   np.ndarray, int]:
    qpos = np.asarray(arrays.get("qpos"), dtype=np.float64)
    qvel = np.asarray(arrays.get("qvel"), dtype=np.float64)
    if qpos.shape != (model.nq,) or qvel.shape != (model.nv,):
        raise ValueError(f"region snapshot qpos/qvel shapes differ: {qpos.shape}/{qvel.shape}")
    sim_data.qpos[:] = qpos
    sim_data.qvel[:] = qvel
    sim_data.time = float(snapshot["sim_time"])
    mj.mj_forward(model, sim_data)

    sim_rgb = calib_renderer.render(sim_data)
    sim_wrist = gray._render_rgb(renderer, sim_data, "right_wrist_camera")
    sim_view = gray.head_view_from_rgb(sim_rgb)
    sim_tokens = _view_tokens(full_policy.head_encoder, sim_view, device)
    pooled = gray._encode_theia_pair(full_policy.encoder, sim_rgb, sim_wrist)
    proprio_raw = gray._proprio_from_sim(model, sim_data, hand_config, sim_config)
    observation = {**pooled, "proprio": proprio_raw}
    mean_state = gray._state_from_pooled(observation, norm, "mean_shift")
    wrist = mean_state[64:128].astype(np.float32)
    proprio = mean_state[128:156].astype(np.float32)
    hand_position = proprio_raw[19:22].astype(np.float64)
    pad_now = gray._pelvis_position_from_world(
        model, sim_data, gray._finger_pad_center_world(model, sim_data),
    )
    flex_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "parcel_gray"))
    if flex_id < 0:
        raise RuntimeError("gray model has no parcel_gray flex")
    parcel_now = gray._pelvis_position_from_world(model, sim_data, gray._gray_center(model, sim_data, flex_id))
    current_grip = snapshot.get("right_grip_q")
    if current_grip is None or not np.isfinite(float(current_grip)):
        current_grip = float(proprio_raw[17])
    previous = np.r_[np.zeros(6, dtype=np.float32), float(current_grip)].astype(np.float32)
    o_f_tip = np.asarray(json.loads((gray.V3_POLICY_ROOT / "align_ref_v2.json").read_text())[
        "o_f_tip"], dtype=np.float64)
    context = {
        "gc_policy": gc_policy, "wrist": wrist, "proprio": proprio,
        "previous": previous, "current_hand": hand_position,
        "pad_now": pad_now, "parcel_now": parcel_now, "o_f_tip": o_f_tip,
        "close_threshold": float(close_threshold),
    }
    phase = np.asarray(data["phase"], dtype=np.int32)
    u = np.asarray(data["u"], dtype=np.float64)
    eligible = np.flatnonzero((u >= 0.0) & (u <= 0.3))
    if not len(eligible):
        raise ValueError("real data has no rows in start phase u∈[0,0.3]")
    distances = np.linalg.norm(np.asarray(data["v1"]["hand_p"], dtype=np.float64)[eligible]
                               - hand_position[None, :], axis=1)
    r0_index = int(eligible[int(np.argmin(distances))])
    r0_head, _ = gray._phase_real_image_pair(data, r0_index)
    r0_tokens = _view_tokens(
        full_policy.head_encoder, gray.head_view_from_rgb(r0_head), device,
    )
    context["r0_index"] = r0_index
    context["r0_head_rgb"] = r0_head
    context["phase"] = int(phase[r0_index])
    return sim_tokens, r0_tokens, context, sim_rgb, r0_head, r0_index


def run_region_offline_check() -> dict[str, Any]:
    """Run the required two-real-frame region check without contacting MuJoCo."""
    from boost.perception.policy_learning import v3_gap_diag

    if not torch.cuda.is_available():
        raise RuntimeError("offline region check requires CUDA for the saved Theia/GPU policy path")
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(0.5, device=device)
    data = _gray._phase_load_real_data()
    policy = _load_local_v3_policy("gc_v3", device)
    rows = data["real_baseline_rows"][:2]
    if len(rows) != 2:
        raise ValueError("offline region check requires two phase real-baseline rows")
    tokens = []
    for item in rows:
        v1_index = int(item["index"])
        real_index = int(data["real_for_v1"][v1_index])
        frame_index = int(data["real"]["frame_index"][real_index])
        view = np.asarray(data["views"][frame_index])
        tokens.append(_view_tokens(policy.head_encoder, view, device))
    result = _analyze_tokens(
        data=data, gc_pool=policy.pool, sim_tokens=tokens[0], r0_tokens=tokens[1],
        action_context=None,
    )
    result["offline_samples"] = [
        {key: item[key] for key in ("trial", "row", "u", "phase")} for item in rows
    ]
    result["mode"] = "offline, no simulator connection"
    result["approach_metrics"] = "omitted: no parcel pose"
    print(json.dumps(v3_gap_diag._json_safe({
        "mode": result["mode"], "offline_samples": result["offline_samples"],
        "A3": result["A3"], "A4": result["A4"],
        "endpoints": result["endpoints"], "k_half": result["k_half"],
        "region_count": len(result["regions"]),
        "attention_mean_map_cosine": result["attention"]["mean_map_cosine_sim_r0"],
        "approach_metrics": result["approach_metrics"],
    }), ensure_ascii=False, indent=2), flush=True)
    del policy
    torch.cuda.empty_cache()
    return result


def run_region_diag_only(*, endpoint: str = _gray.DEFAULT_ENDPOINT, label: str = "current",
                         policy_name: str = "gc_v3", client=None,
                         head_cam_calib: str = "auto") -> dict[str, Any]:
    """Run native/calibrated phase and token-region diagnosis from one read-only snapshot."""
    from boost.perception.policy_learning import v3_gap_diag

    if policy_name not in ("bc_v3", "gc_v3"):
        raise ValueError("region diagnostic requires a v3 policy")
    active = v3_gap_diag._active_gap_clients()
    if active:
        command = (
            f"bash scripts/run_gc_walk_eval.sh client-gray --policy gc_v3 --head-cam-calib auto "
            f"--diag-only --diag-kind region --label {label!r}"
        )
        print("region diagnostic skipped: another gc_walk_client is active; no simulator request sent",
              flush=True)
        print(f"After quitting other clients, run: {command}", flush=True)
        return {"status": "skipped", "active_clients": active, "cli": command}
    if client is not None and (not client.is_v3 or client.v3_policy is None or client.active):
        raise RuntimeError("diag-region requires an idle BC v3 or GC v3 client")
    if client is None and not torch.cuda.is_available():
        raise RuntimeError("region diagnostic requires CUDA")
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = client.device if client is not None else torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(0.5, device=device)
    started = time.perf_counter()
    gc_reference_path = getattr(client, "gc_reference_path", None) if client is not None else None
    data = _gray._phase_load_real_data(gc_reference_path=gc_reference_path)

    owned_socket = None
    owned_renderer = None
    owned_native = None
    owned_calib = None
    owned_policy = None
    other_policy = None
    try:
        if client is None:
            theta = _local_grip_threshold()
            owned_policy = _load_local_v3_policy(policy_name, device)
            full_policy = owned_policy
            other_name = "gc_v3" if policy_name == "bc_v3" else "bc_v3"
            other_policy = v3_gap_diag._load_diagnostic_policy(other_name, device=device)
            hand_config = _gray.load_yaml(_gray.HAND_CONFIG_PATH)
            sim_config = _gray.load_yaml(_gray.SIM_CONFIG_PATH)
            norm = _gray._load_norm()
            context = _gray.zmq.Context.instance()
            owned_socket = context.socket(_gray.zmq.REQ)
            owned_socket.setsockopt(_gray.zmq.LINGER, 0)
            owned_socket.setsockopt(_gray.zmq.RCVTIMEO, 5000)
            owned_socket.setsockopt(_gray.zmq.SNDTIMEO, 5000)
            owned_socket.connect(endpoint)
            hello, _ = v3_gap_diag._send_readonly_request(owned_socket, "hello")
            if hello.get("ok") is not True or hello.get("scene") != "gray":
                raise RuntimeError(f"endpoint is not a running gray simulator: {hello}")
            model, _contact, table_dz_m = _gray._compile_walk_model_from_hello(hello)
            model.opt.timestep = 0.002
            if hello.get("model_signature") != _gray.model_signature(model):
                raise RuntimeError("gray simulator/client model_signature mismatch")
            sim_data = mj.MjData(model)
            owned_renderer = mj.Renderer(model, width=640, height=480)
            snapshot, arrays = v3_gap_diag._send_readonly_request(owned_socket, "snapshot")
            if snapshot.get("ok") is not True or snapshot.get("scene") != "gray":
                raise RuntimeError(f"gray simulator snapshot failed: {snapshot}")
            endpoint_mode = "standalone"
        else:
            full_policy = client.v3_policy
            other_name = "gc_v3" if full_policy.policy == "bc_v3" else "bc_v3"
            other_policy = v3_gap_diag._load_diagnostic_policy(other_name, device=device)
            hand_config, sim_config, norm = client.hand, client.sim, client.norm
            model, sim_data, owned_renderer = client.model, client.data, client.renderer
            theta, table_dz_m = float(client.v3_bundle_grip_threshold), float(client.table_dz_m)
            snapshot, arrays = client.request("snapshot")
            if snapshot.get("ok") is not True or snapshot.get("scene") != "gray":
                raise RuntimeError(f"gray sim snapshot failed: {snapshot}")
            endpoint_mode = "client_console"

        # The two phase runs share this exact snapshot and differ only in the head renderer.
        owned_native = HeadCameraRenderer(
            model, "none", _gray.HEAD_CAM_CALIB_PATH, legacy_renderer=owned_renderer,
        )
        calibration_metadata = _calib_metadata(_gray.HEAD_CAM_CALIB_PATH)
        client_calibration = (client.head_camera_renderer.metadata
                              if client is not None else {})
        if (client_calibration.get("applied")
                and Path(str(client_calibration.get("path"))).resolve()
                == _gray.HEAD_CAM_CALIB_PATH.resolve()
                and client_calibration.get("sha256") == calibration_metadata["sha256"]):
            calib_renderer = client.head_camera_renderer
        else:
            if not _gray.HEAD_CAM_CALIB_PATH.is_file():
                raise FileNotFoundError(f"head calibration is missing: {_gray.HEAD_CAM_CALIB_PATH}")
            if client_calibration.get("applied"):
                native_pos, native_quat = _gray.camera_model.read_native_camera_pose()
                wide_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA,
                                            _gray.camera_model.WIDE_CAMERA))
                if wide_id < 0:
                    raise RuntimeError("client model is missing the wide head camera")
                model.cam_pos[wide_id] = native_pos
                model.cam_quat[wide_id] = native_quat
            owned_calib = HeadCameraRenderer(
                model, str(_gray.HEAD_CAM_CALIB_PATH), _gray.HEAD_CAM_CALIB_PATH,
            )
            calib_renderer = owned_calib

        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_.-") or "sample"
        native_result = _gray._phase_run_with_models(
            data=data, model=model, sim_data=sim_data, renderer=owned_renderer,
            head_camera_renderer=owned_native, snapshot=snapshot, arrays=arrays,
            full_policy=full_policy, other_policy=other_policy,
            hand_config=hand_config, sim_config=sim_config, norm=norm,
            theta=theta, table_dz_m=table_dz_m, device=device,
            label=f"{safe_label}_native",
        )
        calibrated_result = _gray._phase_run_with_models(
            data=data, model=model, sim_data=sim_data, renderer=owned_renderer,
            head_camera_renderer=calib_renderer, snapshot=snapshot, arrays=arrays,
            full_policy=full_policy, other_policy=other_policy,
            hand_config=hand_config, sim_config=sim_config, norm=norm,
            theta=theta, table_dz_m=table_dz_m, device=device,
            label=f"{safe_label}_calib",
        )
        a1 = _a1_compare(native_result, calibrated_result)
        r0_index = int(calibrated_result["real_start_pair_r0"]["global_v1_index"])
        sim_tokens, r0_tokens, action_context, sim_rgb, r0_rgb, picked_r0_index = \
            _live_tokens_and_action_context(
                gray=_gray, data=data, model=model, sim_data=sim_data,
                snapshot=snapshot, arrays=arrays, renderer=owned_renderer,
                calib_renderer=calib_renderer, full_policy=full_policy,
                gc_policy=(full_policy if full_policy.policy == "gc_v3" else other_policy),
                hand_config=hand_config, sim_config=sim_config, norm=norm,
                device=device, close_threshold=theta,
            )
        if r0_index != picked_r0_index:
            raise RuntimeError(f"same-snapshot r0 changed: phase={r0_index}, region={picked_r0_index}")
        output_root = _gray.REGION_DIAG_OUTPUT_ROOT
        output_root.mkdir(parents=True, exist_ok=True)
        output_dir = output_root / f"{stamp}_{safe_label}"
        output_dir.mkdir(parents=False, exist_ok=False)
        region_result = _analyze_tokens(
            data=data,
            gc_pool=(full_policy.pool if full_policy.policy == "gc_v3" else other_policy.pool),
            sim_tokens=sim_tokens, r0_tokens=r0_tokens, action_context=action_context,
            sim_rgb=sim_rgb, r0_rgb=r0_rgb, output_dir=output_dir,
        )
        snapshot_summary = {
            "scene": snapshot.get("scene"), "mode": snapshot.get("mode"),
            "sim_time": float(snapshot["sim_time"]), "table_dz_m": float(table_dz_m),
            "grasp_assist": snapshot.get("grasp_assist"),
            "right_grip_q": snapshot.get("right_grip_q"),
            "parcel_place_seq": snapshot.get("parcel_place_seq"),
            "parcel_place_time": snapshot.get("parcel_place_time"),
            "qpos_sha256": hashlib.sha256(np.asarray(arrays["qpos"], dtype=np.float64).tobytes()).hexdigest(),
            "requests_sent": ["hello", "snapshot"],
        }
        result = {
            "stage": "gray_sim_same_snapshot_head_region_diagnostic",
            "label": safe_label, "snapshot": snapshot_summary,
            "r0": calibrated_result["real_start_pair_r0"],
            "A1": a1,
            "A2": {"max_abs_pool_vs_real_ref": region_result["A2_max_abs_pool_vs_real_ref"],
                   "expected_scale_only": "about 0.02"},
            "A3": region_result["A3"], "A4": region_result["A4"],
            "head_calibration": calibration_metadata,
            "phase_outputs": {
                "native_phase_json_dir": str(Path(native_result["panel_path"]).parent),
                "calibrated_phase_json_dir": str(Path(calibrated_result["panel_path"]).parent),
                "native_head_cam_calib": native_result["head_cam_calib"],
                "calibrated_head_cam_calib": calibrated_result["head_cam_calib"],
            },
            **{key: value for key, value in region_result.items()
               if key not in ("A2_max_abs_pool_vs_real_ref", "A3", "A4")},
            "images": {name: str(output_dir / name) for name in (
                "recover_margin.png", "recover_approach.png", "damage_margin.png",
                "cumulative.png", "attention_gc.png",
            )},
            "inputs": data["paths"], "endpoint_mode": endpoint_mode,
            "gc_reference_h_gc": data["paths"]["gc_reference_h_gc"],
            "wall_time_s": float(time.perf_counter() - started),
        }
        json_path = output_dir / "region.json"
        _gray.write_json_atomic(json_path, v3_gap_diag._json_safe(result))
        _print_region_summary(result, output_dir)
        return result
    finally:
        if owned_socket is not None:
            owned_socket.close(linger=0)
        if owned_native is not None:
            owned_native.close()
        if owned_calib is not None:
            owned_calib.close()
        if client is None and owned_renderer is not None:
            owned_renderer.close()
        if client is None and owned_policy is not None:
            del owned_policy
        if other_policy is not None:
            del other_policy
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _print_region_summary(result: dict[str, Any], output_dir: Path) -> None:
    endpoints = result["endpoints"]
    for name, value in endpoints.items():
        action = value.get("action", {})
        print(f"region {name}: u_p50={value['nearest_u_p50']:.5f} margin={value['margin']:.6f} "
              f"approach={action.get('approach_mm')} cos={action.get('direction_cos')}", flush=True)
    regions = result["regions"]
    recovery = sorted(regions, key=lambda item: (-item["recover"]["delta_margin"],
                                                  item["region"][0], item["region"][1]))[:5]
    damage = sorted(regions, key=lambda item: (item["damage"]["delta_margin"],
                                                item["region"][0], item["region"][1]))[:5]
    for title, values, key in (("recover top5", recovery, "recover"),
                               ("damage top5", damage, "damage")):
        for item in values:
            metrics = item[key]
            print(f"  {title} region={item['region']} pixels={item['pixel_bounds_xyxy']} "
                  f"delta_margin={metrics['delta_margin']:.6f} "
                  f"delta_approach={metrics.get('delta_approach')}", flush=True)
    print(f"  k_half={result['k_half']}", flush=True)
    print(f"  attention mean cosine={result['attention']['mean_map_cosine_sim_r0']:.6f}", flush=True)
    print(f"  region output={output_dir}", flush=True)
