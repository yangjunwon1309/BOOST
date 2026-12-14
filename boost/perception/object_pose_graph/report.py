from __future__ import annotations

import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from boost.perception.dataset_config import report_path as campaign_report_path
from .common import (
    OUTPUT_ROOT, ROOT, check_data_root, code_commit, load_yaml, percentiles, read_json,
    signature_matches_inputs, verify_manifest, write_json_once,
)
from .geometry import quat_wxyz_to_matrix


PUSH_COMMAND = "cd /home/yjw/BOOST && git status -sb && git log --oneline origin/graph-prep..HEAD && git push origin graph-prep"


def _fmt(value, digits: int = 4) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "∞" if value > 0 else "—"
        return f"{float(value):.{digits}f}"
    return str(value)


def _table(headers: list[str], rows: list[list[object]]) -> list[str]:
    if not rows:
        rows = [["—"] * len(headers)]
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out.extend("| " + " | ".join(_fmt(value) for value in row) + " |" for row in rows)
    return out


def _percentile_fields(values, suffix="p50_p90_max") -> str:
    if values is None or len(values) == 0:
        return "—"
    return "/".join(_fmt(value) for value in values)


def _read_stage(stage: str, rel: str) -> dict:
    path = OUTPUT_ROOT / Path(rel) / f"{stage}.done.json"
    return read_json(path)["result"]


def _delta_svg(offsets: list[float], costs: list[float]) -> str:
    width, height, margin = 720, 280, 46
    finite = [(float(x), float(y)) for x, y in zip(offsets, costs) if np.isfinite(y)]
    if not finite:
        return "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"720\" height=\"280\"></svg>"
    xs, ys = np.asarray([p[0] for p in finite]), np.asarray([p[1] for p in finite])
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    if ymax <= ymin:
        ymax = ymin + 1.0
    points = []
    for x, y in finite:
        px = margin + (x - xmin) / max(1e-9, xmax - xmin) * (width - 2 * margin)
        py = height - margin - (y - ymin) / (ymax - ymin) * (height - 2 * margin)
        points.append(f"{px:.2f},{py:.2f}")
    polyline = " ".join(points)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'<path d="M {margin} {margin} V {height-margin} H {width-margin}" stroke="#222" fill="none"/>'
        f'<polyline points="{polyline}" fill="none" stroke="#174ea6" stroke-width="2"/>'
        f'<text x="{width/2}" y="{height-8}" text-anchor="middle" font-size="12">δ (ms): {xmin:g} … {xmax:g}</text>'
        f'<text x="12" y="{height/2}" transform="rotate(-90 12 {height/2})" text-anchor="middle" font-size="12">robust cost</text>'
        '</svg>'
    )


def _stage_records(started: float) -> tuple[list[list[object]], float | None]:
    folder = OUTPUT_ROOT / "report"
    rows = []
    report_wall = None
    for stage in ("P0", "P1", "P2", "P4", "P5", "P6", "P7", "report"):
        matches = list(folder.glob(f"{stage}*.execution.json"))
        path = max(matches, key=lambda item: item.stat().st_mtime_ns) if matches else folder / f"{stage}.execution.json"
        if path.exists():
            doc = read_json(path)
            workers = doc.get("worker_count", 1)
            if doc.get("overlay_worker_count") is not None:
                workers = f"{workers} + overlays {doc['overlay_worker_count']}"
            rows.append([stage, doc.get("wall_time_s"), workers, doc.get("max_pss_bytes"), doc.get("max_individual_process_pss_bytes"), doc.get("exit_code")])
            if stage == "report":
                report_wall = doc.get("wall_time_s")
        else:
            if stage == "report":
                pss_bytes = None
                try:
                    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
                        if line.startswith("Pss:"):
                            pss_bytes = int(line.split()[1]) * 1024
                            break
                except (OSError, ValueError, IndexError):
                    pass
                rows.append([stage, time.monotonic() - started, 1, pss_bytes, pss_bytes, 0])
            else:
                rows.append([stage, None, None, None, None, None])
    return rows, report_wall


def _p2_pose_rows(by_side: dict, key: str) -> list[list[object]]:
    rows = []
    for side in ("left", "right"):
        value = by_side[side][key]
        rows.append([
            side, value["rows"],
            "/".join(_fmt(x) for x in value["position_error_mm_p50_p90_max"]),
            "/".join(_fmt(x) for x in value["rotation_error_deg_p50_p90_max"]),
            ",".join(_fmt(x) for x in value["position_offset_local_mean_mm"]),
            ",".join(_fmt(x) for x in value["position_offset_local_std_mm"]),
            ",".join(_fmt(x) for x in value["rotation_offset_local_mean_deg"]),
            ",".join(_fmt(x) for x in value["rotation_offset_local_std_deg"]),
        ])
    return rows


def _p4_side_summary(result: dict, side: str) -> tuple[int, int, int, list[float | None]]:
    events = [event for event in result.get("grasp_segments", []) if event.get("arm") == side]
    held = sum(event.get("t_e_ns") is not None and bool(event.get("held_object")) for event in events)
    empty = sum(bool(event.get("empty_grasp")) for event in events)
    distances = [
        float(event["nearest_surface_distance_m"]) * 1000.0
        for event in events if event.get("nearest_surface_distance_m") is not None
    ]
    return len(events), int(held), int(empty), percentiles(distances, (50, 90, 100))


def _p4_report_row(rel: str, side: str, current: dict, previous: dict | None) -> list[object]:
    summary = _p4_side_summary(current, side)
    previous_summary = _p4_side_summary(previous, side) if previous is not None else None
    return [
        rel, side, *summary[:3], "/".join(_fmt(x) for x in summary[3]),
        current.get("contact_agreement_fraction", {}).get(side),
        previous_summary[1] if previous_summary else None,
        previous_summary[2] if previous_summary else None,
        "/".join(_fmt(x) for x in previous_summary[3]) if previous_summary else "—",
    ]


def _build_report(started: float) -> str:
    manifest = read_json(OUTPUT_ROOT / "inputs_manifest.json")
    trials = sorted(manifest["trials"])
    p0 = {rel: _read_stage("P0", rel) for rel in trials if (OUTPUT_ROOT / rel / "P0.done.json").exists()}
    p0_code_commits = sorted({
        read_json(OUTPUT_ROOT / rel / "P0.done.json").get("signature", {}).get("code_commit", "")
        for rel in p0
    })
    p2_summary = read_json(OUTPUT_ROOT / "P2_summary.json")["result"]
    p4 = {rel: _read_stage("P4", rel) for rel in trials if (OUTPUT_ROOT / rel / "P4.done.json").exists()}
    p4_r1 = {
        rel: read_json(OUTPUT_ROOT / rel / "P4.r1/P4.done.json")["result"]
        for rel in trials if (OUTPUT_ROOT / rel / "P4.r1/P4.done.json").is_file()
    }
    p6 = {rel: _read_stage("P6", rel) for rel in trials if (OUTPUT_ROOT / rel / "P6.done.json").exists()}
    delta = read_json(OUTPUT_ROOT / "delta.json")["result"]
    p1_r1 = read_json(OUTPUT_ROOT / "P1.r1/delta.json")["result"] if (OUTPUT_ROOT / "P1.r1/delta.json").is_file() else {}
    p6_summary = read_json(OUTPUT_ROOT / "P6_summary.json")["result"]
    graph = read_json(OUTPUT_ROOT / "graph/tau_kappa.json")["result"]
    graph_b = read_json(OUTPUT_ROOT / "graph/graph_B_stats.json")
    camera_extrinsics = load_yaml(ROOT / "configs/perception/camera_extrinsics.yaml")["head_camera"]
    camera = load_yaml(ROOT / "configs/perception/head_camera_upright.yaml")["head_camera_upright"]
    camera_transform = camera_extrinsics["T_parent_cam"]
    camera_rotation = quat_wxyz_to_matrix(np.asarray(camera_transform["quat_wxyz"], dtype=np.float64))
    optical_x = camera_rotation[:, 0].tolist()
    optical_z = camera_rotation[:, 2].tolist()
    totals = {"box": 0, "parcel_orange": 0}
    for value in p0.values():
        for name, item in value.get("offline_tags", {}).get("by_object", {}).items():
            if name in totals:
                totals[name] += int(item.get("detections", 0))
    live_position = [x for value in p0.values() for x in value.get("offline_tags", {}).get("offline_live_position_difference_mm_values", [])]
    live_rotation = [x for value in p0.values() for x in value.get("offline_tags", {}).get("offline_live_rotation_difference_deg_values", [])]
    pass_counts = {name: Counter() for name in totals}
    reproj_values = {name: [] for name in totals}
    live_counts = defaultdict(int)
    for value in p0.values():
        offline = value.get("offline_tags", {})
        for name, item in offline.get("by_object", {}).items():
            pass_counts.setdefault(name, Counter()).update(item.get("detection_pass_counts", {}))
            reproj_values.setdefault(name, []).extend(item.get("reproj_px_values", []))
        for key, count in offline.get("live_detection_counts", {}).items():
            live_counts[key] += int(count)
    pass_fractions = {
        name: {key: count / max(1, sum(counts.values())) for key, count in counts.items()}
        for name, counts in pass_counts.items()
    }
    diagnostic_d_path = OUTPUT_ROOT / "report/diagnostic_D.md"
    diagnostic_d = diagnostic_d_path.read_text(encoding="utf-8").splitlines() if diagnostic_d_path.is_file() else []
    diagnostic_d2d4_path = OUTPUT_ROOT / "report/diagnostic_D2D4_post_P4P1.md"
    diagnostic_d2d4 = diagnostic_d2d4_path.read_text(encoding="utf-8").splitlines() if diagnostic_d2d4_path.is_file() else []
    p4_distances = [
        float(event["nearest_surface_distance_m"]) * 1000.0
        for result in p4.values() for event in result.get("grasp_segments", [])
        if event.get("nearest_surface_distance_m") is not None
    ]
    p4_r1_distances = [
        float(event["nearest_surface_distance_m"]) * 1000.0
        for result in p4_r1.values() for event in result.get("grasp_segments", [])
        if event.get("nearest_surface_distance_m") is not None
    ]
    p4_overview = []
    for label, values, distances in (("current", p4, p4_distances), ("P4.r1", p4_r1, p4_r1_distances)):
        events = [event for result in values.values() for event in result.get("grasp_segments", [])]
        held = sum(event.get("t_e_ns") is not None and bool(event.get("held_object")) for event in events)
        empty = sum(bool(event.get("empty_grasp")) for event in events)
        missing_distance = sum(event.get("nearest_surface_distance_m") is None for event in events)
        p4_overview.append([
            label, len(events), int(held), int(empty), int(missing_distance),
            "/".join(_fmt(x) for x in percentiles(distances, (10, 50, 90, 100))),
        ])
    p1_r1_costs = dict(zip(p1_r1.get("offsets_ms", []), p1_r1.get("costs", [])))
    lines = [
        "# BOOST object pose graph v1 report",
        "",
        *diagnostic_d,
        "",
        *diagnostic_d2d4,
        "",
        "## §2 recorded CAD values and requested changes",
        "",
        "Change 1, CAD stop gate: distance > 30 mm or normal angle > 45°",
        "Change 2, observations: `apriltag_head_offline_upright.csv`; P3 image re-detection: 0 trials",
        f"Offline CSV totals: {manifest['trial_count']} trials; box: {totals['box']} detections; parcel_orange: {totals['parcel_orange']} detections; tag size: 0.050 m",
        f"Resume rule: code commit is provenance only; P0 reused {len(p0)}/{manifest['trial_count']} done records and results because trial input SHA-256 (including offline CSV) and configuration hash match `inputs_manifest.json` ({manifest['configuration_sha256']}); recorded P0 code commit(s): {', '.join(p0_code_commits)}; P0 input parsing, FK, and time-alignment code unchanged in `git diff 42a4b45..HEAD`.",
        "",
        "| object | CAD path | sha256 | bbox (m) | tag center to surface (mm) | normal angle (°) | nearest surface point in object frame (m) | quaternion norm | tag z · object z |",
        "|---|---|---|---|---:|---:|---|---:|---:|",
        "| box | boost/sim/mujoco/assets/box_parcel_room/photo_texture/box_cardboard.obj | 177eec17897af2b2f7b1eddcad1807ea929932c2174c698c89dcff79c973b921 | 0.200 × 0.237 × 0.099 | 10.350 | 0.000 | [-0.006740448, 0.003598938, 0.013500000] | 1.000000 | -1.000000 |",
        "| parcel_orange | /media/yjw/Extreme SSD/parcel_orange/parcel_orange.obj | ae97d611b25c073daa4c3421bfea4430fe53b2d97ff45ccf78d04707f6287b75 | 0.199618 × 0.180704 × 0.058997 | 0.586 | 19.869 | [0.000194376, 0.005568060, 0.054151884] | 1.000030 | -0.999842 |",
        "",
        f"head_camera parent: {camera_extrinsics['parent_link']}; crop: {camera_extrinsics['image_crop']}",
        f"T_parent_cam xyz m: {camera_transform['xyz_m']}; quat wxyz: {camera_transform['quat_wxyz']}",
        f"optical x in torso: {optical_x}; optical z in torso: {optical_z}",
        f"head intrinsics fx/fy/cx/cy: {[camera[key] for key in ('fx', 'fy', 'cx', 'cy')]}; distortion: {camera['dist']}",
        "",
        f"Report build monotonic duration s: {_fmt(time.monotonic() - started, 3)}",
        "",
        f"DATA_ROOT: {manifest['data_root']}",
        f"Schema v4 trials: {manifest['trial_count']} / expected {manifest['expected_trial_count']}",
        f"Top-level SSD entries: {', '.join(manifest['top_level_items'])}",
        f"Incomplete trial count: {len(manifest['incomplete_trials'])}",
        "",
        "## P0 data and offline AprilTag observations",
        "",
        *_table(
            ["trial", "rows", "row Δ ms p50/p90/max", "row_valid fraction", "valid fractions", "head frames", "head Δ ms p50/max", "sequence gaps", "receive-capture ms p50/p90/max", "images count/bytes"],
            [[rel, value.get("rows"), "/".join(map(lambda x: _fmt(x), value.get("row_interval_ms_p50_p90_max", []))),
              value.get("row_valid_fraction"), json.dumps(value.get("valid_fraction", {}), sort_keys=True), value.get("head_frame_count"),
              "/".join(map(lambda x: _fmt(x), value.get("head_capture_interval_ms_p50_max", []))),
              value.get("head_sequence_gap_count"),
              "/".join(map(lambda x: _fmt(x), value.get("head_receive_capture_delay_ms_p50_p90_max", []))),
              f"{value.get('image_count')}/{value.get('image_bytes')}"]
             for rel, value in p0.items()],
        ),
        "",
        "### offline detections by trial and object",
        "",
        f"Offline detection_pass fractions, all trials: {json.dumps(pass_fractions, sort_keys=True)}",
        f"Offline reproj px p50/p90/max, all trials: {json.dumps({name: percentiles(values, (50, 90, 100)) for name, values in reproj_values.items()}, sort_keys=True)}",
        "",
        *_table(
            ["trial", "object", "detections", "detection_pass counts", "detection_pass fractions", "reproj px p50/p90/max"],
            [[rel, name, item.get("detections"), json.dumps(item.get("detection_pass_counts", {}), sort_keys=True),
              json.dumps(item.get("detection_pass_fraction", {}), sort_keys=True),
              "/".join(map(lambda x: _fmt(x), item.get("reproj_px_p50_p90_max", [])))]
             for rel, value in p0.items() for name, item in value.get("offline_tags", {}).get("by_object", {}).items()],
        ),
        "",
        "### offline versus realtime `apriltag.csv`, exact capture time + tag id",
        "",
        f"All-trial exact-match count: {sum(value.get('offline_tags', {}).get('offline_live_same_capture_match_count', 0) for value in p0.values())}; position difference mm p50/p90: {_percentile_fields(__import__('numpy').percentile(live_position, [50, 90]) if live_position else [])}; rotation difference ° p50/p90: {_percentile_fields(__import__('numpy').percentile(live_rotation, [50, 90]) if live_rotation else [])}",
        "",
        *_table(
            ["trial", "matches", "position difference mm p50/p90/max", "rotation difference ° p50/p90/max"],
            [[rel, value.get("offline_tags", {}).get("offline_live_same_capture_match_count"),
              "/".join(map(lambda x: _fmt(x), value.get("offline_tags", {}).get("offline_live_position_difference_mm_p50_p90_max", []))),
              "/".join(map(lambda x: _fmt(x), value.get("offline_tags", {}).get("offline_live_rotation_difference_deg_p50_p90_max", [])))]
             for rel, value in p0.items()],
        ),
        "",
        "### realtime `apriltag.csv` detections by trial/camera/tag",
        "",
        *_table(
            ["trial", "camera:tag_id", "detections"],
            [[rel, key, count] for rel, value in p0.items() for key, count in value.get("offline_tags", {}).get("live_detection_counts", {}).items()],
        ),
        "",
        "## P1 δ search",
        "",
        (f"δ ns: {delta['delta_ns']}; δ ms: {delta['delta_ms']}" if delta.get("delta_ns") is not None
         else f"δ: not estimated; eligible held observations: {delta.get('eligible_observation_count', 0)}; P1.r1 δ ms: {p1_r1.get('delta_ms')}"),
        "",
        *_table(
            ["δ ms", "current Cauchy fit cost", "P1.r1 Cauchy fit cost"],
            [[x, y, p1_r1_costs.get(x)] for x, y in zip(delta["offsets_ms"], delta["costs"])],
        ),
        "",
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"720\" height=\"280\" viewBox=\"0 0 720 280\">",
        "<polyline fill=\"none\" stroke=\"#174ea6\" stroke-width=\"2\" points=\"" + " ".join(
            f"{46 + (x - min(delta['offsets_ms'])) / max(1, max(delta['offsets_ms']) - min(delta['offsets_ms'])) * 628:.2f},{234 - (y - min(delta['costs'])) / max(1e-12, max(delta['costs']) - min(delta['costs'])) * 188:.2f}"
            for x, y in zip(delta["offsets_ms"], delta["costs"])
        ) + "\"/></svg>",
        "",
        "## P2 FK validation",
        "",
        "### (a) Recorded pose vs same-model FK (`q_waist = 0`, wrist_yaw_link)",
        "",
        *_table(
            ["side", "rows", "position error p50/p90/max mm", "rotation error p50/p90/max °", "local position mean mm", "local position std xyz mm", "local rotation mean °", "local rotation std xyz °"],
            _p2_pose_rows(p2_summary["by_side"], "same_model_wrist_yaw"),
        ),
        "",
        "### (b) Waist effect: full FK vs `q_waist = 0` FK (wrist_yaw_link)",
        "",
        *_table(
            ["side", "rows", "position difference p50/p90/max mm", "rotation difference p50/p90/max °"],
            [[side, p2_summary["by_side"][side]["waist_effect_wrist_yaw"]["rows"],
              "/".join(_fmt(x) for x in p2_summary["by_side"][side]["waist_effect_wrist_yaw"]["position_difference_mm_p50_p90_max"]),
              "/".join(_fmt(x) for x in p2_summary["by_side"][side]["waist_effect_wrist_yaw"]["rotation_difference_deg_p50_p90_max"])]
             for side in ("left", "right")],
        ),
        *_table(
            ["waist joint", "|q| p50/p90/max °"],
            [[joint, "/".join(_fmt(x) for x in values["abs_q_deg_p50_p90_max"])]
             for joint, values in p2_summary["waist_q_abs_deg"].items()],
        ),
        "",
        "### (c) Recorded pose × URDF `T_wd` vs `q_waist = 0` FK (`dex1_base_link`)",
        "",
        *_table(
            ["side", "T_wd translation xyz mm", "T_wd rotation °"],
            [[side, ",".join(_fmt(x) for x in values["translation_mm"]), values["rotation_deg"]]
             for side, values in p2_summary["T_wd"].items()],
        ),
        *_table(
            ["side", "rows", "position error p50/p90/max mm", "rotation error p50/p90/max °", "local position mean mm", "local position std xyz mm", "local rotation mean °", "local rotation std xyz °"],
            _p2_pose_rows(p2_summary["by_side"], "dex1_base_adjusted"),
        ),
        "",
        "### Previous P2 checkpoint: whole FK vs recorded wrist pose",
        "",
        *_table(
            ["link", "position error p50/p90/max mm", "rotation error p50/p90/max °"],
            [[name, "/".join(_fmt(x) for x in values["position_error_mm_p50_p90_max"]),
              "/".join(_fmt(x) for x in values["rotation_error_deg_p50_p90_max"])]
             for name, values in p2_summary["whole_fk_vs_recorded_previous_checkpoint"].items()],
        ),
        f"P2 stop required: {p2_summary['stop_required']} (position p50 > 20 mm or rotation p50 > 5° for either same-model wrist).",
        "`data.csv` wrist values are measured-q arm FK with waist/legs fixed at identity; P4–P7 use full measured-q FK for Dex1 base and torso camera from the same placements, applying `T_torso_cam` to the camera.",
        "",
        "## P4 grasp segments",
        "",
        *_table(
            ["result", "segments", "held", "empty", "missing distance", "nearest surface distance p10/p50/p90/max mm"],
            p4_overview,
        ),
        "",
        *_table(
            ["trial", "arm", "segments", "held", "empty", "nearest distance p50/p90/max mm", "hand_json contact agreement", "P4.r1 held", "P4.r1 empty", "P4.r1 nearest p50/p90/max mm"],
            [_p4_report_row(rel, side, result, p4_r1.get(rel))
             for rel, result in p4.items() if not result.get("excluded") for side in ("left", "right")],
        ),
        "",
        "P5–P7 execution status: not recalculated after the P4 zero-held gate; existing stage outputs remain in place.",
        "",
        "## P5 / P6 trajectory and hold-out metrics",
        "",
        *_table(
            ["trial", "duration s", "object", "offline observations", "outlier fraction", "reprojection RMS px", "source frame fractions", "position std p90 mm", "gap max s", "held segments", "empty grasps", "motion segments", "IMU roll/pitch/yaw range °", "hold-out blocks", "hold-out corner px p50/p90", "IPPE position mm p50/p90", "IPPE rotation ° p50/p90"],
            [[rel, value.get("duration_s"), name, obj.get("head_observation_count"), obj.get("outlier_fraction"), json.dumps(obj.get("reprojection_rms_px", [])), json.dumps(obj.get("source_frame_fraction", {}), sort_keys=True), obj.get("position_std_mm_p90"), obj.get("gap_s_max"), obj.get("held_segment_count"), value.get("empty_grasp_count"), obj.get("motion_segment_count"), value.get("imu_rotation_range_deg", {}).get("roll_pitch_yaw_deg_max_minus_min"), obj.get("holdout", {}).get("held_out_block_count"),
              json.dumps({key: item.get("corner_reprojection_px_p50_p90") for key, item in obj.get("holdout", {}).get("by_source", {}).items()}, sort_keys=True),
              json.dumps({key: item.get("ippe_position_difference_mm_p50_p90") for key, item in obj.get("holdout", {}).get("by_source", {}).items()}, sort_keys=True),
              json.dumps({key: item.get("ippe_rotation_difference_deg_p50_p90") for key, item in obj.get("holdout", {}).get("by_source", {}).items()}, sort_keys=True)]
             for rel, value in p6.items() if not value.get("excluded") for name, obj in value.get("objects", {}).items()],
        ),
        "",
        "### CAD diagnostics",
        "",
        "| object | held width difference mm p50/p90 | support z min m p50/p90 |",
        "|---|---|---|",
    ]
    for name in ("box", "parcel_orange"):
        diag = p6_summary["cad_diagnostics"]
        lines.append(f"| {name} | {_percentile_fields(diag['held_width_by_object'][name]['difference_mm_p50_p90'], 'p50/p90')} | {_percentile_fields(diag['support_height_by_object'][name]['z_min_m_p50_p90'], 'p50/p90')} |")
    lines += [
        "",
        "### overlay videos",
        "",
        *_table(
            ["trial", "path", "frames", "image bytes read", "wall time s", "read MB/s"],
            [[item.get("trial"), item.get("path"), item.get("frame_count"), item.get("image_bytes_read"), item.get("wall_time_s"), item.get("read_MB_s")] for item in p6_summary["overlay_paths"]],
        ),
        "",
        "## P7 graph A / graph B",
        "",
        f"Node count: {graph['node_count']}; included trials: {graph['trial_count']}",
        "",
        *_table(["trial", "excluded", "reason", "nodes"], [[row.get("trial"), row.get("excluded"), row.get("reason", ""), row.get("node_count", "")] for row in graph.get("trial_inclusion", [])]),
        "",
        "### Graph A",
        "",
        f"Bridge counts: all {graph['graph_A']['bridge_count']}; same trial {graph['graph_A']['same_trial_bridge_count']}; cross trial {graph['graph_A']['cross_trial_bridge_count']}",
        f"Rejection counts by component order {graph['component_order']}: {graph['graph_A']['first_rejection_component_counts']}",
        f"Limiting counts by component order {graph['component_order']}: {graph['graph_A']['limiting_component_counts']}",
        f"Accepted bridge ρ p50/p90/max: {graph['graph_A']['accepted_rho_p50_p90_max']}",
        f"Sample exactness: {json.dumps(graph['graph_A']['sample_validation'], sort_keys=True)}",
        f"Phase-different bridges: {graph['graph_A']['phase_different_bridge_count']}; held_object-different bridges: {graph['graph_A']['held_object_different_bridge_count']}",
        f"Cross-trial F object position difference mm: {json.dumps(graph['graph_A']['cross_trial_object_position_difference_mm'], sort_keys=True)}",
        f"C < C_own row fraction: {graph['row_cost']['own_cost_lt_fraction']}; shortening rows p50/p90: {graph['row_cost']['shortening_rows_p50_p90']}",
        f"C_start / trial length median: {graph['C_start_over_trial_length_median']}",
        f"Cost hard check: finite {graph['row_cost']['all_costs_finite']}; C ≤ C_own {graph['row_cost']['all_costs_le_own']}; valid rows {graph['row_cost']['valid_row_count']}",
        f"τ: {graph['tau']}; κ: {graph['kappa']}",
        "",
        *_table(
            ["component", "r p10", "r p50", "r p90", "ε", "ε floor fraction"],
            [[name, *values["p10_p50_p90"], values["epsilon"], values["epsilon_floor_fraction"]] for name, values in graph["radii"].items()],
        ),
        "",
        "### Graph B",
        "",
        f"Bridge counts: {graph_b['graph_B']['bridge_count']}; same trial {graph_b['graph_B']['same_trial_bridge_count']}; cross trial {graph_b['graph_B']['cross_trial_bridge_count']}",
        f"C < C_own row fraction: {graph_b['row_cost']['own_cost_lt_fraction']}; shortening rows p50/p90: {graph_b['row_cost']['shortening_rows_p50_p90']}",
        "",
        "## Stage execution resource records",
        "",
    ]
    stage_rows, _ = _stage_records(started)
    lines.extend(_table(["stage", "wall time s", "worker processes", "max process-tree PSS bytes (report row: in-process PSS sample)", "max individual process PSS bytes", "exit code"], stage_rows))
    try:
        commit_rows = subprocess.run(
            ["git", "-C", str(ROOT), "log", "--oneline", "origin/graph-prep..HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.splitlines()
    except subprocess.CalledProcessError:
        commit_rows = []
    lines += ["", "## Commits", "", *[f"- `{line}`" for line in commit_rows], "", "## Push command", "", f"`{PUSH_COMMAND}`", ""]
    return "\n".join(lines)


def run_report() -> dict:
    started = time.monotonic()
    manifest = read_json(OUTPUT_ROOT / "inputs_manifest.json")
    check_data_root()
    verify_manifest(manifest)
    output_path = OUTPUT_ROOT / "report/report.md"
    repo_path = campaign_report_path("boost_object_pose_graph_v1.md")
    done_path = OUTPUT_ROOT / "report/report.done.json"
    signature = {
        "code_commit": code_commit(),
        "configuration_sha256": manifest["configuration_sha256"],
        "trials": {name: item["sha256"] for name, item in manifest["trials"].items()},
    }
    if done_path.exists():
        done = read_json(done_path)
        if not signature_matches_inputs(done.get("signature", {}), signature):
            raise RuntimeError("report input/configuration hashes differ; use prep_v2 per §12")
        if not output_path.is_file() or not repo_path.is_file() or output_path.read_text(encoding="utf-8") != repo_path.read_text(encoding="utf-8"):
            raise RuntimeError("report output files are missing or differ")
        return done["result"]
    if output_path.exists():
        raise RuntimeError(f"refusing to overwrite report output: {output_path}")
    # A P2 checkpoint report may already be tracked in the repository before
    # the final report stage runs. The final report explicitly replaces it.
    text = _build_report(started)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    repo_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    repo_path.write_text(text, encoding="utf-8")
    result = {"report_path": str(output_path), "repo_report_path": str(repo_path), "characters": len(text)}
    write_json_once(done_path, {"signature": signature, "result": result})
    return result
