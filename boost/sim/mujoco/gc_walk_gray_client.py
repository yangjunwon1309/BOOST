"""Gray-parcel BC/GC-absolute inference client for the walkable MuJoCo scene."""

from __future__ import annotations

import csv
import cv2
import json
import math
import os
import re
import select
import shlex
import time
from datetime import datetime
from pathlib import Path
from typing import Any

for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
import torch
import zmq
from scipy.spatial.transform import Rotation

from boost.perception.dataset_config import ANALYSIS_ROOT, DATA_ROOT
from boost.perception.image_graph_theia_t.embedding import (
    _prepare_image, _read_image_index, _safe_image_path,
)
from boost.perception.image_graph_theia_t.common import OUTPUT_ROOT as IMAGE_ROOT
from boost.perception.image_graph_theia_t.embedding import load_theia_model
from boost.perception.image_graph_theia_t.graph_right import _link_rows
from boost.perception.policy_learning.common import GRAPH_ROOT, OUTPUT_ROOT as V1_ROOT
from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField, flow_sample
from boost.perception.policy_learning.ik import G1Dex1Model, RIGHT_ARM_JOINT_NAMES
from boost.perception.policy_learning.v2_absolute import transform_from_absolute
from boost.perception.policy_learning.v2_dataset import NORM_PATH, ROWS_PATH
from boost.perception.policy_learning.gc_v2_inference import PolicyInference, project_camera
from boost.perception.policy_learning.v3_common import BUNDLE_ROOT as V3_BUNDLE_ROOT, V3_ROOT as V3_POLICY_ROOT
from boost.perception.policy_learning.v3_head import head_view, head_view_from_rgb
from boost.perception.policy_learning.gray_real_bundle_v3 import verify_bundle
from boost.perception.policy_learning.v2_absolute import absolute_pose_errors, transform_from_absolute
from boost.perception.policy_learning.v2_runtime import (
    _load_norm, _state_from_pooled, gc_abs_act,
)
from boost.sim.mujoco.gc_walk_protocol import decode_message, encode_message
from boost.sim.mujoco.gray_alignment import _finger_pad_center_world
from boost.sim.mujoco.grasp_assist import GrayEpisodeTelemetry
from boost.sim.mujoco.hand_backends import Dex1Stroke
from boost.sim.mujoco.sim_eval_v2_common import (
    BODY_Q_COLUMNS, HAND_CONFIG_PATH, SIM_CONFIG_PATH, _compile_walk_model_from_hello,
    load_yaml, model_signature,
)
from boost.sim.mujoco.sim_eval_v3_gc_soft import (
    CAMERA_NAMES, _encode_theia_pair, _proprio_from_sim, _q29_from_sim, _render_rgb,
)
from boost.sim.mujoco.sim_eval_v3_runtime import (
    GpuHealthMonitor, preflight_gpu_and_kernel, write_json_atomic,
)
from boost.sim.mujoco.sim_eval_v2_s1 import _box_classification as _box_classification_v2


DEFAULT_ENDPOINT = "tcp://127.0.0.1:5591"
OUTPUT_ROOT = ANALYSIS_ROOT / "gc_walk_gray"
V1_ROWS_PATH = V1_ROOT / "data/rows.npz"
V1_NORM_PATH = V1_ROOT / "norm.npz"
TIME_ALIGN_PATH = GRAPH_ROOT / "graph/time_align.json"
GRASP_RULE_PATH = ANALYSIS_ROOT / "grasp_rule/summary.json"
GRAY_V3_REPORT_PATH = Path(__file__).resolve().parents[3] / "docs/reports/boost_sim_gray_v3_walk.md"
DECISION_CYCLES = 5
PHYSICS_STEPS_PER_CYCLE = 20
LIFT_THRESHOLD_M = 0.03
SUCCESS_OPEN_SECONDS = 1.0


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite output: {path}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _finite_percentiles(values: list[float] | np.ndarray, points=(50, 90)) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    return {f"p{point}": float(np.percentile(array, point)) if len(array) else None
            for point in points} | {"count": int(len(array))}


def _strict_load(path: Path, policy: str, device: torch.device) -> ConditionalFlowVectorField:
    dimensions = {"bc": (156, 8), "gc_abs": (164, 10)}
    if policy not in dimensions:
        raise ValueError("gray policy must be bc or gc_abs")
    if not path.is_file():
        raise FileNotFoundError(f"{policy} checkpoint does not exist: {path}")
    condition_dim, action_dim = dimensions[policy]
    model = ConditionalFlowVectorField(condition_dim, action_dim).to(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise RuntimeError(f"checkpoint is not a state dict: {path}")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _gray_input_equality_check() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    required = (V1_ROWS_PATH, V1_NORM_PATH, ROWS_PATH, NORM_PATH, TIME_ALIGN_PATH)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"gray input-equality files are missing: {missing}")
    with np.load(V1_ROWS_PATH, allow_pickle=False) as saved:
        v1 = {key: saved[key].copy() for key in
              ("states", "image_features", "row_trial", "row_ids", "trial_names", "train_mask")}
    with np.load(V1_NORM_PATH, allow_pickle=False) as saved:
        v1_norm = {key: saved[key].copy() for key in ("state_mean", "state_std")}
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        rows = {key: saved[key].copy() for key in
                ("states", "state_raw", "q29", "zhat_raw", "mprev", "arm_command",
                 "row_trial", "row_ids", "row_times_ns", "trial_names", "train_mask")}
    if not (len(v1["states"]) == len(rows["states"]) == len(rows["row_ids"])):
        raise RuntimeError("gray v1/v2 row counts differ")
    if not np.array_equal(v1["row_trial"], rows["row_trial"]) or not np.array_equal(v1["row_ids"], rows["row_ids"]):
        raise RuntimeError("gray v1/v2 row indexes differ")
    train_ids = np.flatnonzero(np.asarray(rows["train_mask"], dtype=bool))
    if len(train_ids) < 4:
        raise RuntimeError(f"gray train rows fewer than four: {len(train_ids)}")
    sample_positions = np.unique(np.linspace(0, len(train_ids) - 1, 4, dtype=np.int64))
    sample_ids = train_ids[sample_positions]
    time_align = json.loads(TIME_ALIGN_PATH.read_text(encoding="utf-8"))
    norm = _load_norm()
    samples: list[dict[str, Any]] = []
    state_errors, v1_errors = [], []
    for global_row in sample_ids:
        trial_id = int(rows["row_trial"][global_row])
        trial = str(rows["trial_names"][trial_id])
        row_id = int(rows["row_ids"][global_row])
        timestamp = int(rows["row_times_ns"][global_row])
        trial_root = DATA_ROOT / trial
        pooled_obs: dict[str, np.ndarray] = {}
        linked_sequences: dict[str, int] = {}
        for camera, obs_key in (("head", "head_pooled"), ("right_wrist", "right_wrist_pooled")):
            path = IMAGE_ROOT / "emb" / f"{trial}.npz"
            with np.load(path, allow_pickle=False) as saved:
                sequence_values = saved[f"{camera}_frame_sequence"].astype(np.int64, copy=False)
                pooled_values = saved[f"{camera}_pooled"].astype(np.float32, copy=False)
                offset = int(time_align["per_trial"][trial][camera]["offset_ns"])
                sequence, valid = _link_rows(
                    trial_root, np.asarray([timestamp], dtype=np.int64), camera, offset,
                    {"sequence": sequence_values, "features": pooled_values},
                )
                if not bool(valid[0]):
                    raise RuntimeError(f"gray row has no aligned {camera} embedding: {trial}/{row_id}")
                lookup = {int(value): index for index, value in enumerate(sequence_values)}
                linked_sequence = int(sequence[0])
                linked_sequences[camera] = linked_sequence
                pooled_obs[obs_key] = pooled_values[lookup[linked_sequence]].copy()
        image_entries = _read_image_index(trial_root / "images_index.csv")
        image_paths = {}
        for camera, sequence in linked_sequences.items():
            entry = next((item for item in image_entries[camera]
                          if int(item["frame_sequence"]) == sequence), None)
            if entry is None:
                raise RuntimeError(f"gray input check image index lacks {camera}/{sequence} in {trial}")
            image_paths[camera] = str(_safe_image_path(trial_root, entry["image_file"]))
        proprio = rows["state_raw"][global_row, 128:].astype(np.float32, copy=True)
        observation = {**pooled_obs, "proprio": proprio}
        reproduced = _state_from_pooled(observation, norm, "raw")
        v2_reference = rows["states"][global_row].astype(np.float32, copy=False)
        state_errors.append(float(np.max(np.abs(reproduced - v2_reference))))

        # Verify the same retained head/right-wrist/proprio columns against the
        # gray policy_v1 normalized 220-D row, which also contains left wrist.
        v1_columns = np.r_[0:64, 128:220]
        v1_image = v1["image_features"][global_row]
        v1_raw = np.r_[v1_image[:64], v1_image[128:192], proprio].astype(np.float32)
        v1_recomputed = ((v1_raw - v1_norm["state_mean"][v1_columns])
                         / v1_norm["state_std"][v1_columns]).astype(np.float32)
        v1_reference = v1["states"][global_row, v1_columns]
        v1_errors.append(float(np.max(np.abs(v1_recomputed - v1_reference))))
        samples.append({
            "row_index": int(global_row), "trial": trial, "row": row_id,
            "observation": observation,
            "image_paths": image_paths,
            "head_sequence": linked_sequences["head"],
            "wrist_sequence": linked_sequences["right_wrist"],
            "state_reference": rows["states"][global_row].astype(np.float32, copy=True),
            "state_raw": rows["state_raw"][global_row].astype(np.float32, copy=True),
            "q_now29": rows["q29"][global_row].astype(np.float64),
            "zhat_raw": rows["zhat_raw"][global_row].astype(np.float32),
            "mprev": int(rows["mprev"][global_row]),
            "current_command_arm": rows["arm_command"][global_row].astype(np.float64),
        })
    maximum = max(state_errors, default=0.0)
    maximum_v1 = max(v1_errors, default=0.0)
    if maximum > 1e-5 or maximum_v1 > 1e-5:
        raise RuntimeError(
            "gray training-row state equality failed: "
            f"v2 max={maximum:.9g}, v1 retained-column max={maximum_v1:.9g}"
        )
    return ({
        "pass": True, "rows_checked": [int(value) for value in sample_ids],
        "max_abs_state_difference_v2": maximum,
        "max_abs_state_difference_v1_retained_columns": maximum_v1,
        "tolerance": 1e-5,
        "reference": str(V1_ROWS_PATH),
    }, samples)


def _decode_head_views(payload: bytes, trial: str, sequence: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the JPEG path and the upright RGB left-eye path used by the sim."""
    from_jpeg = head_view(payload)
    decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape != (480, 1280, 3):
        raise RuntimeError(f"cannot decode gray head JPEG {trial}/{sequence} as 1280x480 BGR")
    left_eye_rgb = cv2.cvtColor(decoded[:, 640:1280], cv2.COLOR_BGR2RGB)
    from_rgb = head_view_from_rgb(left_eye_rgb)
    return from_jpeg, from_rgb


def _v3_startup_checks(policy: PolicyInference, bundle: Path, norm: dict[str, np.ndarray],
                       samples: list[dict[str, Any]]) -> dict[str, Any]:
    identity_path = bundle / "identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    identity_rows = identity.get("rows")
    if not isinstance(identity_rows, list) or len(identity_rows) != 4:
        raise RuntimeError(f"v3 identity.json must contain exactly four rows: {identity_path}")

    view_equalities = []
    real_path_rows = []
    for item in identity_rows:
        trial = str(item["trial"])
        sequences = item["exact_training_sequences"]
        trial_root = DATA_ROOT / trial
        entries = _read_image_index(trial_root / "images_index.csv")
        selected_paths = {}
        for camera in ("head", "right_wrist"):
            sequence = int(sequences[camera])
            entry = next((row for row in entries[camera]
                          if int(row["frame_sequence"]) == sequence), None)
            if entry is None:
                raise RuntimeError(f"identity image missing from index: {trial}/{camera}/{sequence}")
            selected_paths[camera] = _safe_image_path(trial_root, entry["image_file"])
            expected_hash = item["training_image_sha256"][camera]
            actual_hash = _sha256(selected_paths[camera])
            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"identity source image hash differs: {trial}/{camera}/{sequence}"
                )

        head_payload = selected_paths["head"].read_bytes()
        head_from_jpeg, head_from_rgb = _decode_head_views(
            head_payload, trial, int(sequences["head"]),
        )
        equal = bool(np.array_equal(head_from_jpeg, head_from_rgb))
        view_equalities.append({
            "trial": trial, "sequence": int(sequences["head"]), "byte_equal": equal,
            "max_abs_difference": int(np.max(np.abs(
                head_from_jpeg.astype(np.int16) - head_from_rgb.astype(np.int16)
            ))),
        })

        wrist_payload = selected_paths["right_wrist"].read_bytes()
        wrist_bgr = cv2.imdecode(np.frombuffer(wrist_payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if wrist_bgr is None:
            raise RuntimeError(f"cannot decode identity wrist JPEG: {trial}/{sequences['right_wrist']}")
        wrist_rgb = _prepare_image(wrist_bgr, "right_wrist")
        if wrist_rgb is None:
            raise RuntimeError(f"identity wrist JPEG dimensions differ: {trial}/{sequences['right_wrist']}")
        features = policy.encode_v3(head_from_rgb, wrist_rgb)
        reference_input = item["reference"]
        condition = policy.state(
            features,
            np.asarray(reference_input["proprio"], dtype=np.float32),
        )
        predicted = policy.predict_v3(
            condition,
            np.asarray(reference_input["previous"], dtype=np.float32),
            bool(reference_input["valid"]),
        )
        reference = np.asarray(item["baseline_output"][policy.policy], dtype=np.float32)
        if predicted.shape != (5, 10) or reference.shape != (5, 10):
            raise RuntimeError(f"v3 identity output shape differs for {trial}: {predicted.shape}/{reference.shape}")
        position_mm, rotation_deg = absolute_pose_errors(
            predicted[0], reference[0, :3], reference[0, 3:9],
        )
        grip_error = float(abs(predicted[0, 9] - reference[0, 9]))
        real_path_rows.append({
            "trial": trial, "global_row": int(item["global_row"]),
            "waypoint1_position_mm": float(position_mm),
            "waypoint1_rotation_deg": float(rotation_deg),
            "waypoint1_grip_abs_error_rad": grip_error,
        })

    v1_pass = len(view_equalities) == 4 and all(row["byte_equal"] for row in view_equalities)
    position_max = max(row["waypoint1_position_mm"] for row in real_path_rows)
    rotation_max = max(row["waypoint1_rotation_deg"] for row in real_path_rows)
    grip_max = max(row["waypoint1_grip_abs_error_rad"] for row in real_path_rows)
    v2_pass = position_max <= 1.0 and rotation_max <= 0.5 and grip_max <= 0.01

    rest_errors = []
    condition_errors = []
    for sample in samples:
        row_id = int(sample["row_index"])
        observation = sample["observation"]
        raw_rest = _state_from_pooled(observation, norm, "raw")[64:156]
        row_rest = np.asarray(sample["state_reference"], dtype=np.float32)[64:156]
        rest_errors.append(float(np.max(np.abs(raw_rest - row_rest))))

        image_paths = sample["image_paths"]
        head_payload = Path(image_paths["head"]).read_bytes()
        head_jpeg_view, head_rgb_view = _decode_head_views(
            head_payload, sample["trial"], int(sample["head_sequence"]),
        )
        if not np.array_equal(head_jpeg_view, head_rgb_view):
            raise RuntimeError(f"V4 head view differs for train row {row_id}")
        head_feature = policy.head_feature_v3(head_rgb_view)
        wrist_pca = project_camera(
            np.asarray(observation["right_wrist_pooled"], dtype=np.float32)[None],
            policy.pca_right, policy.center_right,
        )[0]
        features = np.concatenate((head_feature, wrist_pca)).astype(np.float32)
        proprio = np.asarray(sample["state_raw"][128:], dtype=np.float32)
        policy_rest = policy.state(features, proprio)[128:]
        condition_errors.append(float(np.max(np.abs(policy_rest - raw_rest))))

    rest_max = max(rest_errors, default=0.0)
    condition_max = max(condition_errors, default=0.0)
    checks = {
        "V1_head_view": {
            "pass": bool(v1_pass), "rows_checked": len(view_equalities),
            "rows": view_equalities, "criterion": "byte-for-byte equal",
        },
        "V2_real_path": {
            "pass": bool(v2_pass), "policy": policy.policy, "rows_checked": len(real_path_rows),
            "max_position_mm": position_max, "max_rotation_deg": rotation_max,
            "max_grip_error_rad": grip_max,
            "tolerance": {"position_mm": 1.0, "rotation_deg": 0.5, "grip_rad": 0.01},
            "rows": real_path_rows,
        },
        "V3_sim_rest": {
            "pass": rest_max <= 1e-5, "rows_checked": len(rest_errors),
            "row_indices": [int(sample["row_index"]) for sample in samples],
            "max_abs_difference": rest_max, "tolerance": 1e-5,
        },
        "V4_condition": {
            "pass": condition_max <= 1e-5, "rows_checked": len(condition_errors),
            "max_abs_difference": condition_max, "tolerance": 1e-5,
        },
    }
    checks["pass"] = all(check["pass"] for key, check in checks.items() if key != "pass")
    if not checks["pass"]:
        raise RuntimeError(f"gray v3 startup checks failed: {json.dumps(checks, sort_keys=True)}")
    return checks


def _right_threshold() -> dict[str, Any]:
    if not GRASP_RULE_PATH.is_file():
        raise FileNotFoundError(f"gray grasp-rule summary is missing: {GRASP_RULE_PATH}")
    summary = json.loads(GRASP_RULE_PATH.read_text(encoding="utf-8"))
    values = []
    for trial, trial_value in summary["per_trial"].items():
        right = trial_value["arms"]["right"]
        theta = right.get("theta")
        if theta is not None and np.isfinite(float(theta)):
            values.append(float(theta))
    if not values:
        raise RuntimeError("gray grasp-rule summary contains no right-arm theta values")
    return {
        "rule": str(summary["rule"]), "trial_count": len(values),
        "theta_median_rad": float(np.median(values)),
        "theta_values_rad": values,
        "source": str(GRASP_RULE_PATH),
    }


def _apply_gray_episode_reply(reply: dict[str, Any], telemetry: GrayEpisodeTelemetry,
                              *, started: float, center0: np.ndarray,
                              parcel_center: np.ndarray,
                              decisions: list[dict[str, Any]],
                              events: dict[str, Any]) -> tuple[np.ndarray, bool]:
    """Record F5 replies and reset event baselines after successful placement."""
    replaced = telemetry.update(reply, started)
    if replaced:
        print(
            f"[client] parcel 재배치 seq={reply.get('parcel_place_seq')} "
            f"t={float(reply.get('parcel_place_time', reply['sim_time'])):.3f}",
            flush=True,
        )
        center0 = np.asarray(parcel_center, dtype=np.float64).copy()
        events.update({"grasp": None, "transport": None, "success": None})
        if decisions:
            decisions[-1]["parcel_replaced"] = True
    return center0, replaced


def _contact_names(payload: dict, arrays: dict) -> list[dict[str, Any]]:
    contacts = np.asarray(arrays.get("contacts", np.empty((0, 4))), dtype=np.float64).reshape(-1, 4)
    names = payload.get("contact_names", [])
    return [{
        "geom1": names[index][0] if index < len(names) else "?",
        "geom2": names[index][1] if index < len(names) else "?",
        "distance_mm": float(row[2] * 1000.0),
        "normal_force_n": float(row[3]),
    } for index, row in enumerate(contacts)]


def _finger_geom_ids(model: mj.MjModel) -> tuple[set[int], list[int]]:
    body_ids = {int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)) for name in (
        "right_dex1_finger_link_1", "right_dex1_finger_link_2",
    )}
    if min(body_ids) < 0:
        raise RuntimeError("gray scene is missing right Dex1 finger bodies")
    geoms = [index for index in range(model.ngeom)
             if int(model.geom_bodyid[index]) in body_ids
             and (int(model.geom_contype[index]) != 0 or int(model.geom_conaffinity[index]) != 0)]
    if not geoms:
        raise RuntimeError("gray scene has no colliding right Dex1 finger geoms")
    return body_ids, geoms


def _flex_vertices(model: mj.MjModel, data: mj.MjData, flex_id: int) -> np.ndarray:
    start = int(model.flex_vertadr[flex_id])
    stop = start + int(model.flex_vertnum[flex_id])
    vertices = np.asarray(data.flexvert_xpos[start:stop], dtype=np.float64)
    if vertices.shape != (stop - start, 3) or not len(vertices) or not np.all(np.isfinite(vertices)):
        raise RuntimeError("parcel_gray flex vertices are unavailable or non-finite")
    return vertices


def _gray_center(model: mj.MjModel, data: mj.MjData, flex_id: int) -> np.ndarray:
    return _flex_vertices(model, data, flex_id).mean(axis=0)


def _gray_surface_distance(model: mj.MjModel, data: mj.MjData,
                           finger_geoms: list[int], flex_id: int) -> float:
    vertices = _flex_vertices(model, data, flex_id)
    radius = float(model.flex_radius[flex_id])
    if not np.isfinite(radius) or radius < 0:
        raise RuntimeError("parcel_gray flex radius is invalid")
    best = math.inf
    for geom_id in finger_geoms:
        if int(model.geom_type[geom_id]) != int(mj.mjtGeom.mjGEOM_MESH):
            raise RuntimeError(
                f"gray finger contact geom is not a mesh: "
                f"{mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, geom_id)}"
            )
        mesh_id = int(model.geom_dataid[geom_id])
        vert_start = int(model.mesh_vertadr[mesh_id])
        vert_stop = vert_start + int(model.mesh_vertnum[mesh_id])
        face_start = int(model.mesh_faceadr[mesh_id])
        face_stop = face_start + int(model.mesh_facenum[mesh_id])
        mesh_vertices = np.asarray(model.mesh_vert[vert_start:vert_stop], dtype=np.float64)
        mesh_faces = np.asarray(model.mesh_face[face_start:face_stop], dtype=np.int64)
        triangles_local = mesh_vertices[mesh_faces]
        geom_rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
        triangles_world = triangles_local @ geom_rotation.T + data.geom_xpos[geom_id]
        for point in vertices:
            distance = _point_triangle_mesh_distance(point, triangles_world)
            best = min(best, distance - radius)
    if not np.isfinite(best):
        raise RuntimeError("no finite finger-to-gray-flex mesh distance was found")
    return best


def _point_triangle_mesh_distance(point: np.ndarray, triangles: np.ndarray) -> float:
    """Unsigned Euclidean distance from a point to a triangle mesh surface."""
    p = np.asarray(point, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.float64)
    if p.shape != (3,) or tri.ndim != 3 or tri.shape[1:] != (3, 3) or not len(tri):
        raise ValueError("point/triangle mesh shapes are invalid")

    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    closest = np.empty_like(a)
    assigned = np.zeros(len(tri), dtype=bool)

    mask = (d1 <= 0.0) & (d2 <= 0.0)
    closest[mask] = a[mask]
    assigned |= mask

    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    mask = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    closest[mask] = b[mask]
    assigned |= mask

    vc = d1 * d4 - d3 * d2
    mask = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(mask):
        v = d1[mask] / (d1[mask] - d3[mask])
        closest[mask] = a[mask] + v[:, None] * ab[mask]
    assigned |= mask

    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    mask = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    closest[mask] = c[mask]
    assigned |= mask

    vb = d5 * d2 - d1 * d6
    mask = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(mask):
        w = d2[mask] / (d2[mask] - d6[mask])
        closest[mask] = a[mask] + w[:, None] * ac[mask]
    assigned |= mask

    va = d3 * d6 - d5 * d4
    mask = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(mask):
        edge = (d4 - d3)[mask]
        w = edge / (edge + (d5 - d6)[mask])
        closest[mask] = b[mask] + w[:, None] * (c[mask] - b[mask])
    assigned |= mask

    # Remaining triangles contain the projection in their face region.
    mask = ~assigned
    if np.any(mask):
        denominator = va[mask] + vb[mask] + vc[mask]
        valid = np.abs(denominator) > np.finfo(np.float64).eps
        selected = np.flatnonzero(mask)
        if np.any(valid):
            valid_indices = selected[valid]
            inverse = 1.0 / denominator[valid]
            v = vb[valid_indices] * inverse
            w = vc[valid_indices] * inverse
            closest[valid_indices] = (
                a[valid_indices] + v[:, None] * ab[valid_indices]
                + w[:, None] * ac[valid_indices]
            )
        if np.any(~valid):
            invalid_indices = selected[~valid]
            # Degenerate faces are treated as their three boundary segments.
            for index in invalid_indices:
                candidates = np.stack((a[index], b[index], c[index]))
                closest[index] = candidates[np.argmin(np.sum((candidates - p) ** 2, axis=1))]

    squared = np.einsum("ij,ij->i", closest - p, closest - p)
    return float(np.sqrt(np.min(squared)))


def _finger_center_and_gray_center(model: mj.MjModel, data: mj.MjData,
                                   flex_id: int) -> tuple[np.ndarray, np.ndarray]:
    return _finger_pad_center_world(model, data), _gray_center(model, data, flex_id)


def _gray_relative_position(model: mj.MjModel, data: mj.MjData, flex_id: int) -> np.ndarray:
    hand_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
    if hand_id < 0:
        raise RuntimeError("gray scene has no right_dex1_base_link")
    rotation = data.xmat[hand_id].reshape(3, 3)
    return rotation.T @ (_gray_center(model, data, flex_id) - data.xpos[hand_id])


def _hand_pose_pelvis(model: mj.MjModel, data: mj.MjData) -> tuple[np.ndarray, np.ndarray]:
    pelvis_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    hand_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_dex1_base_link"))
    if min(pelvis_id, hand_id) < 0:
        raise RuntimeError("gray scene is missing pelvis or right Dex1 base")
    Rp = data.xmat[pelvis_id].reshape(3, 3)
    Rh = data.xmat[hand_id].reshape(3, 3)
    return (Rp.T @ (data.xpos[hand_id] - data.xpos[pelvis_id])).copy(), (Rp.T @ Rh).copy()


def _gc_abs_prediction(observation: dict[str, np.ndarray], norm: dict[str, np.ndarray],
                       calib: str, model: ConditionalFlowVectorField, device: torch.device,
                       kinematics: G1Dex1Model, q_now29: np.ndarray, zhat_raw: np.ndarray,
                       mprev: int, q_closed: float, q_open: float) -> dict[str, Any]:
    state = _state_from_pooled(observation, norm, calib)
    z_mean = np.asarray(norm["z_mean"], dtype=np.float32)
    z_std = np.asarray(norm["z_std"], dtype=np.float32)
    zhat_normalized = ((np.asarray(zhat_raw, dtype=np.float32) - z_mean) / z_std
                       if mprev else np.zeros(7, dtype=np.float32))
    condition_np = np.r_[state, mprev * zhat_normalized, float(bool(mprev))].astype(np.float32)
    if condition_np.shape != (164,):
        raise RuntimeError(f"gray GC abs condition has shape {condition_np.shape}")
    condition = torch.as_tensor(condition_np[None], dtype=torch.float32, device=device)
    with torch.inference_mode():
        normalized_goal = flow_sample(model, condition, steps=10)[0].cpu().numpy()
    goal = normalized_goal * np.asarray(norm["abs_std"], dtype=np.float32) + np.asarray(
        norm["abs_mean"], dtype=np.float32,
    )
    target = transform_from_absolute(goal)
    solution = kinematics.ik_right_arm(q_now29, target)
    grip = float(np.clip(goal[9], min(q_closed, q_open), max(q_closed, q_open)))
    current = kinematics.forward(q_now29)
    return {
        "state": state, "condition": condition_np, "absolute_goal": goal.astype(np.float32),
        "T_goal": target, "solution": solution,
        "current_transform": current, "grip_raw": float(goal[9]),
        "grip_command": grip,
    }


def _gc_abs_equivalence_check(samples: list[dict[str, Any]], norm: dict[str, np.ndarray],
                              calib: str, model: ConditionalFlowVectorField,
                              device: torch.device, kinematics: G1Dex1Model,
                              hand: dict) -> dict[str, Any]:
    sample = samples[0]
    mapping = hand["mapping"]
    ours = _gc_abs_prediction(
        sample["observation"], norm, calib, model, device, kinematics,
        sample["q_now29"], sample["zhat_raw"], sample["mprev"],
        float(mapping["q_closed"]), float(mapping["q_open"]),
    )
    reference = gc_abs_act(
        sample["observation"], {
            "q_now29": sample["q_now29"], "zhat_raw": sample["zhat_raw"],
            "current_command_arm": sample["current_command_arm"], "mprev": sample["mprev"],
        }, calibration=calib, policy_model=model, device=device,
    )
    difference = float(np.max(np.abs(ours["T_goal"] - reference["T_goal"])))
    if difference > 1e-6:
        raise RuntimeError(f"gray gc_abs T_goal differs from v2_runtime by {difference:.9g}")
    return {
        "pass": True, "row_index": sample["row_index"],
        "max_abs_T_goal_difference": difference, "tolerance": 1e-6,
    }


class GrayClient:
    def __init__(self, endpoint: str, *, policy: str, checkpoint_path: Path,
                 calib: str, v3_bundle_path: Path = V3_BUNDLE_ROOT,
                 output_root: Path = OUTPUT_ROOT):
        if policy not in ("bc", "gc_abs", "bc_v3", "gc_v3"):
            raise ValueError("gray policy must be bc, gc_abs, bc_v3, or gc_v3")
        if calib not in ("mean_shift", "raw", "hybrid"):
            raise ValueError("calib must be mean_shift, raw, or hybrid")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if not torch.cuda.is_available():
            raise RuntimeError("gray policy inference requires CUDA")
        self.policy_name = policy
        self.is_v3 = policy in ("bc_v3", "gc_v3")
        self.calib = calib
        self.decision_interval = DECISION_CYCLES if policy in ("gc_abs", "gc_v3") else 1
        self.checkpoint = checkpoint_path.expanduser().resolve()
        self.v3_bundle = v3_bundle_path.expanduser().resolve()
        self.v3_bundle_grip_threshold = verify_bundle(self.v3_bundle) if self.is_v3 else None
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(0.5, device=self.device)
        self.gpu = preflight_gpu_and_kernel()
        memory_max = int(os.environ.get("BOOST_SIM_EVAL_MEMORY_MAX_BYTES", "0"))
        if memory_max <= 0:
            raise RuntimeError("BOOST_SIM_EVAL_MEMORY_MAX_BYTES must be set by run_gc_walk_eval.sh")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.run_dir = output_root.expanduser().resolve() / timestamp
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.monitor = GpuHealthMonitor(self.run_dir / "health.csv", memory_max,
                                        self.gpu["baseline_kernel_lines"], interval_s=30.0)
        self.monitor.start()
        self.endpoint = endpoint
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, 5000)
        self.socket.setsockopt(zmq.SNDTIMEO, 5000)
        self.socket.connect(endpoint)
        hello, _ = self.request("hello")
        if hello.get("scene") != "gray":
            raise RuntimeError(f"connected simulator is not gray: scene={hello.get('scene')}")
        self.model, self.contact, self.table_dz_m = _compile_walk_model_from_hello(hello)
        self.model.opt.timestep = 0.002
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, width=640, height=480)
        self.gray_flex_id = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_FLEX, "parcel_gray"))
        if self.gray_flex_id < 0:
            raise RuntimeError("client gray model has no parcel_gray flex")
        self.finger_body_ids, self.finger_geoms = _finger_geom_ids(self.model)
        self.norm = _load_norm()
        self.kinematics = G1Dex1Model()
        self.hand = load_yaml(HAND_CONFIG_PATH)
        self.sim = load_yaml(SIM_CONFIG_PATH)
        self.mapping = self.hand["mapping"]
        stroke_config = self.sim["dex1_stroke"]
        self.stroke = Dex1Stroke(
            float(self.mapping["q_closed"]), float(self.mapping["q_open"]),
            float(stroke_config["closed_m"]), float(stroke_config["open_m"]),
        )
        self.grasp_threshold = _right_threshold()
        self.input_equality, self.input_samples = _gray_input_equality_check()
        self.v3_policy = None
        self.v3_startup_checks = None
        if self.is_v3:
            self.v3_policy = PolicyInference(
                input_dir=self.v3_bundle, encoder_dir=None, checkpoint=self.checkpoint,
                policy=policy, device=self.device,
                head_encoder_dir=self.v3_bundle / "models/theia-base",
            )
            self.theia = self.v3_policy.encoder
            self.policy_model = None
            self.v3_startup_checks = _v3_startup_checks(
                self.v3_policy, self.v3_bundle, self.norm, self.input_samples,
            )
            self.gc_abs_check = None
        else:
            self.theia = load_theia_model()
            self.policy_model = _strict_load(self.checkpoint, policy, self.device)
        if policy == "gc_abs":
            self.gc_abs_check = _gc_abs_equivalence_check(
                self.input_samples, self.norm, calib, self.policy_model, self.device,
                self.kinematics, self.hand,
            )
        elif not self.is_v3:
            self.gc_abs_check = None
        self.seed = int(hello.get("episode", -1))
        self.signature = model_signature(self.model)
        if hello.get("model_signature") != self.signature:
            raise RuntimeError(
                "gray sim/client model_signature mismatch: "
                f"server={hello.get('model_signature')} client={self.signature}"
            )
        self.run_record = {
            "stage": "gray_policy_walk", "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "scene": "gray", "policy": policy, "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": _sha256(self.checkpoint), "checkpoint_step": self._checkpoint_step(),
            "calib": calib, "seed": self.seed, "endpoint": endpoint,
            "table_dz_m": self.table_dz_m,
            "grasp_assist": hello.get("grasp_assist", {"enabled": False}),
            "finger_center_def": "pad_geom_mid",
            "model_signature": self.signature, "contact_configuration": hello.get("contact_configuration", self.contact),
            "norm_path": str(NORM_PATH), "norm_sha256": _sha256(NORM_PATH),
            "sim_calib_path": str(self._sim_calib_path()),
            "sim_calib_sha256": _sha256(self._sim_calib_path()),
            "input_equality": self.input_equality,
            "gc_abs_equivalence": self.gc_abs_check,
            "v3_bundle": ({
                "path": str(self.v3_bundle), "verified": True,
                "grip_close_threshold_rad": self.v3_bundle_grip_threshold,
            } if self.is_v3 else None),
            "head_calib": "none" if self.is_v3 else None,
            "v3_startup_checks": self.v3_startup_checks,
            "grasp_rule_closed_threshold": self.grasp_threshold,
            "gpu_preflight": {key: value for key, value in self.gpu.items()
                              if key != "baseline_kernel_lines"},
            "memory_max_bytes": memory_max,
        }
        write_json_atomic(self.run_dir / "run.json", self.run_record)
        self.active = False
        self.closed = False
        self.stdin_closed = False
        self.pending_console_commands: list[str] = []
        print(
            f"[gray walk client] run_dir={self.run_dir} scene=gray seed={self.seed} "
            f"policy={policy} checkpoint={self.checkpoint} calib={calib} "
            f"input-check=pass signature=match",
            flush=True,
        )

    @staticmethod
    def _sim_calib_path() -> Path:
        return NORM_PATH.parent / "sim_calib/params.npz"

    def _checkpoint_step(self) -> int | None:
        match = re.search(r"ema_(\d+)", self.checkpoint.name)
        return int(match.group(1)) if match else None

    def request(self, command: str, *, arrays=None, **fields):
        self.socket.send_multipart(encode_message({"command": command, **fields}, arrays))
        payload, received = decode_message(self.socket.recv_multipart())
        if payload.get("ok") and "qpos" in received:
            self.data.qpos[:] = received["qpos"]
            self.data.qvel[:] = received["qvel"]
            self.data.time = float(payload["sim_time"])
            mj.mj_forward(self.model, self.data)
        return payload, received

    def _observation(self) -> dict[str, np.ndarray]:
        head = _render_rgb(self.renderer, self.data, CAMERA_NAMES[0])
        wrist = _render_rgb(self.renderer, self.data, CAMERA_NAMES[1])
        pooled = _encode_theia_pair(self.theia, head, wrist)
        proprio = _proprio_from_sim(self.model, self.data, self.hand, self.sim)
        return {**pooled, "proprio": proprio}

    def _v3_condition(self) -> np.ndarray:
        if self.v3_policy is None:
            raise RuntimeError("v3 observation requested for a non-v3 policy")
        head = _render_rgb(self.renderer, self.data, "head_camera_left")
        wrist = _render_rgb(self.renderer, self.data, "right_wrist_camera")
        head_feature = self.v3_policy.head_feature_v3(head_view_from_rgb(head))
        pooled = _encode_theia_pair(self.theia, head, wrist)
        proprio = _proprio_from_sim(self.model, self.data, self.hand, self.sim)
        observation = {**pooled, "proprio": proprio}
        normalized_rest = _state_from_pooled(observation, self.norm, self.calib)[64:156]
        base = np.concatenate((head_feature, normalized_rest)).astype(np.float32)
        if base.shape != (220,) or not np.all(np.isfinite(base)):
            raise RuntimeError(f"gray v3 condition is invalid: shape={base.shape}")
        return base

    def _bc_action(self, observation: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        state = _state_from_pooled(observation, self.norm, self.calib)
        condition = torch.as_tensor(state[None], dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            normalized = flow_sample(self.policy_model, condition, steps=10)[0].cpu().numpy()
        mean = np.asarray(self.norm["action_mean"], dtype=np.float32)
        std = np.asarray(self.norm["action_std"], dtype=np.float32)
        if mean.shape != (8,) or std.shape != (8,) or np.any(std <= 0):
            raise RuntimeError("gray BC action normalization must contain 8 positive-scale values")
        action = normalized * std + mean
        if action.shape != (8,) or not np.all(np.isfinite(action)):
            raise RuntimeError("gray BC predicted a non-finite or malformed action")
        action[:7] = np.clip(action[:7], self.kinematics.arm_lower, self.kinematics.arm_upper)
        action[7] = np.clip(action[7], min(self.stroke.closed_rad, self.stroke.open_rad),
                            max(self.stroke.closed_rad, self.stroke.open_rad))
        return action.astype(np.float32), state

    def _hand_pose_pelvis(self):
        return _hand_pose_pelvis(self.model, self.data)

    def check(self) -> None:
        payload, arrays = self.request("snapshot")
        if not payload.get("ok"):
            print(payload.get("reason", "snapshot failed"), flush=True)
            return
        finger_center, center = _finger_center_and_gray_center(self.model, self.data, self.gray_flex_id)
        distance = _gray_surface_distance(self.model, self.data, self.finger_geoms, self.gray_flex_id)
        print(
            f"scene=gray seed={self.seed} pelvis={self.data.qpos[:3].round(4).tolist()} "
            f"parcel_center={center.round(4).tolist()} finger_center={finger_center.round(4).tolist()} "
            f"finger_surface_distance={distance * 1000:.2f} mm",
            flush=True,
        )
        contacts = _contact_names(payload, arrays)
        print("robot-object contacts:")
        for contact in contacts:
            print(f"  {contact['geom1']} / {contact['geom2']}: "
                  f"dist={contact['distance_mm']:+.2f} mm force={contact['normal_force_n']:.3f} N")
        if not contacts:
            print("  none")

    def diagnose_snapshot(self, label: str = "sample", k: int = 20) -> None:
        if not self.is_v3 or self.v3_policy is None:
            raise RuntimeError("diag is available only for BC v3 or GC v3 clients")
        if self.active:
            raise RuntimeError("diag is unavailable while a policy run is active")
        from boost.perception.policy_learning import v3_gap_diag

        payload, _arrays = self.request("snapshot")
        if not payload.get("ok") or payload.get("scene") != "gray":
            raise RuntimeError(f"gray diagnostic snapshot failed: {payload}")
        other_name = "gc_v3" if self.policy_name == "bc_v3" else "bc_v3"
        other_policy = v3_gap_diag._load_diagnostic_policy(other_name, device=self.device)
        sample = v3_gap_diag._render_sample_features(
            self.model, self.data, self.renderer, self.v3_policy, other_policy,
            self.hand, self.sim, self.norm, calib=self.calib, snapshot=payload,
        )
        sample["theta_rad"] = float(self.v3_bundle_grip_threshold)
        diagnostic = v3_gap_diag._finish_diagnostic(
            sample, label=label, k=k, device=self.device,
            inferences={self.policy_name: self.v3_policy, other_name: other_policy},
            kinematics=self.kinematics,
        )
        output_dir = v3_gap_diag._write_diagnostic_artifact(sample, diagnostic)
        v3_gap_diag._print_diagnostic_summary(diagnostic)
        print(f"diag output: {output_dir}", flush=True)
        del other_policy
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _run_episode(self, yes: bool, max_cycles: int | None) -> None:
        before, arrays = self.request("snapshot")
        if not before.get("ok"):
            print(before.get("reason", "snapshot failed"), flush=True)
            return
        penetrating = [item for item in _contact_names(before, arrays) if item["distance_mm"] < 0.0]
        if penetrating and not yes:
            print("penetrating gray-scene contacts:")
            for item in penetrating:
                print(f"  {item['geom1']} / {item['geom2']} {item['distance_mm']:.2f} mm")
            if input("Start despite penetration? [y/N] ").strip().lower() != "y":
                print("run rejected by user", flush=True)
                return
        begun, _ = self.request("begin")
        if not begun.get("ok"):
            print(f"begin rejected: {begun.get('reason')}", flush=True)
            return
        self.active = True
        started = float(begun["sim_time"])
        telemetry = GrayEpisodeTelemetry.from_reply(begun)
        begin_pelvis_xyz = self.data.qpos[:3].astype(float).copy()
        wall_started = time.perf_counter()
        center0 = _gray_center(self.model, self.data, self.gray_flex_id)
        initial_grip = float(self.stroke.open_rad)
        grip_command = initial_grip
        last_closed = grip_command <= float(self.grasp_threshold["theta_median_rad"])
        close_record = None
        close_relative = None
        close_time = None
        slip_max_m = 0.0
        finger_contacts_max = 0
        finger_force_max = 0.0
        other_force_max = 0.0
        other_force_pair = None
        assist_force_max = 0.0
        min_surface = _gray_surface_distance(self.model, self.data, self.finger_geoms, self.gray_flex_id)
        events = {"grasp": None, "transport": None, "success": None}
        success_open_cycles = 0
        transitions = 0
        closed_cycles = 0
        decisions: list[dict[str, Any]] = []
        cycle_values: dict[str, list[Any]] = {key: [] for key in (
            "sim_time", "root_qpos7", "q29", "right_arm_command7", "grip_command",
            "right_jaw_q", "gray_center_xyz", "step_stats", "parcel_place_seq",
            "assist_attached", "assist_attach_seq",
        )}
        grip_values: list[float] = []
        ik_failed_count = 0
        ik_errors_mm: list[float] = []
        ik_errors_deg: list[float] = []
        target_movement_mm: list[float] = []
        target_movement_deg: list[float] = []
        decision_latency_ms: list[float] = []
        grip_raw_values: list[float] = []
        grip_sent_values: list[float] = []
        prior_hand_pose = None
        active_arm_command = None
        cycle = 0
        stop_status = "complete"
        failure = None
        try:
            while True:
                if self.monitor.stop_episode.is_set():
                    stop_status = "discarded"
                    failure = self.monitor.stop_reason
                    break
                if not self.stdin_closed and sys_stdin_ready():
                    try:
                        console_command = input().strip()
                    except EOFError:
                        self.stdin_closed = True
                        console_command = ""
                    if console_command == "stop":
                        stop_status = "operator_stopped"
                        failure = "operator_stopped"
                        break
                    if console_command:
                        if shlex.split(console_command)[:1] == ["diag"]:
                            print("diag is unavailable while a policy run is active", flush=True)
                        else:
                            self.pending_console_commands.append(console_command)
                if max_cycles is not None and cycle >= max_cycles:
                    stop_status = "cycle_limit"
                    break
                if cycle % self.decision_interval == 0:
                    if self.is_v3:
                        decision_started = time.perf_counter()
                        base = self._v3_condition()
                        q29 = _q29_from_sim(self.model, self.data).astype(np.float64)
                        if self.policy_name == "gc_v3" and prior_hand_pose is not None:
                            p_prev, R_prev = prior_hand_pose
                            p_now, R_now = self._hand_pose_pelvis()
                            zhat = np.r_[
                                R_prev.T @ (p_now - p_prev),
                                Rotation.from_matrix(R_prev.T @ R_now).as_rotvec(),
                                grip_command,
                            ].astype(np.float32)
                            mprev = 1
                        else:
                            zhat = np.zeros(7, dtype=np.float32)
                            mprev = 0
                        chunk = self.v3_policy.predict_v3(base, zhat, mprev)
                        if chunk.shape != (5, 10) or not np.all(np.isfinite(chunk)):
                            raise RuntimeError(f"gray v3 action chunk is invalid: {chunk.shape}")
                        wp1 = chunk[0]
                        target = transform_from_absolute(wp1)
                        solution = self.kinematics.ik_right_arm(q29, target)
                        latency = float((time.perf_counter() - decision_started) * 1000.0)
                        decision_latency_ms.append(latency)
                        active_arm_command = np.clip(
                            solution.q_arm7, self.kinematics.arm_lower, self.kinematics.arm_upper,
                        ).astype(np.float64)
                        grip_raw = float(wp1[9])
                        grip_command = float(np.clip(
                            grip_raw, min(self.stroke.closed_rad, self.stroke.open_rad),
                            max(self.stroke.closed_rad, self.stroke.open_rad),
                        ))
                        grip_raw_values.append(grip_raw)
                        grip_sent_values.append(grip_command)
                        grip_values.append(grip_raw)
                        current_transform = self.kinematics.forward(q29)
                        movement_mm = float(np.linalg.norm(
                            target[:3, 3] - current_transform[:3, 3],
                        ) * 1000.0)
                        movement_deg = float(np.degrees(Rotation.from_matrix(
                            current_transform[:3, :3].T @ target[:3, :3],
                        ).magnitude()))
                        target_movement_mm.append(movement_mm)
                        target_movement_deg.append(movement_deg)
                        ik_errors_mm.append(float(solution.position_error_m * 1000.0))
                        ik_errors_deg.append(float(np.degrees(solution.rotation_error_rad)))
                        ik_failed_count += int(bool(solution.failed))
                        decisions.append({
                            "time_s": float(self.data.time - started),
                            "chunk_50": chunk.astype(float).tolist(),
                            "waypoint1": wp1.astype(float).tolist(),
                            "T_goal": target.astype(float).tolist(),
                            "ik_failed": bool(solution.failed),
                            "ik_iterations": int(solution.iterations),
                            "ik_position_error_mm": float(solution.position_error_m * 1000.0),
                            "ik_rotation_error_deg": float(np.degrees(solution.rotation_error_rad)),
                            "target_movement_mm": movement_mm,
                            "target_movement_deg": movement_deg,
                            "grip_raw_rad": grip_raw,
                            "grip_command_sent_rad": grip_command,
                            "diagnostic_closed": grip_raw < float(self.v3_bundle_grip_threshold),
                            "zhat": zhat.astype(float).tolist(), "mprev": mprev,
                            "decision_latency_ms": latency,
                        })
                        if self.policy_name == "gc_v3":
                            prior_hand_pose = self._hand_pose_pelvis()
                    else:
                        observation = self._observation()
                        q29 = _q29_from_sim(self.model, self.data).astype(np.float64)
                    if not self.is_v3 and self.policy_name == "bc":
                        action, _state = self._bc_action(observation)
                        active_arm_command = action[:7].copy()
                        grip_command = float(action[7])
                        grip_values.append(grip_command)
                        decisions.append({
                            "time_s": float(self.data.time - started),
                            "action_abs_joint7_grip": action.astype(float).tolist(),
                            "grip_command_sent_rad": grip_command,
                            "diagnostic_closed": grip_command <= self.grasp_threshold["theta_median_rad"],
                        })
                    elif not self.is_v3:
                        if prior_hand_pose is None:
                            zhat = np.zeros(7, dtype=np.float32)
                            mprev = 0
                        else:
                            p_prev, R_prev = prior_hand_pose
                            p_now, R_now = self._hand_pose_pelvis()
                            zhat = np.r_[
                                R_prev.T @ (p_now - p_prev),
                                Rotation.from_matrix(R_prev.T @ R_now).as_rotvec(),
                                grip_command,
                            ].astype(np.float32)
                            mprev = 1
                        prediction = _gc_abs_prediction(
                            observation, self.norm, self.calib, self.policy_model, self.device,
                            self.kinematics, q29, zhat, mprev,
                            self.stroke.closed_rad, self.stroke.open_rad,
                        )
                        solution = prediction["solution"]
                        active_arm_command = solution.q_arm7.astype(np.float64).copy()
                        grip_command = float(prediction["grip_command"])
                        current_transform = prediction["current_transform"]
                        target_movement = float(np.linalg.norm(
                            prediction["T_goal"][:3, 3] - current_transform[:3, 3]
                        ) * 1000.0)
                        target_movement_mm.append(target_movement)
                        ik_errors_mm.append(float(solution.position_error_m * 1000.0))
                        ik_errors_deg.append(float(np.degrees(solution.rotation_error_rad)))
                        ik_failed_count += int(bool(solution.failed))
                        grip_values.append(float(prediction["grip_raw"]))
                        decisions.append({
                            "time_s": float(self.data.time - started),
                            "absolute_goal_10": prediction["absolute_goal"].astype(float).tolist(),
                            "T_goal": prediction["T_goal"].astype(float).tolist(),
                            "ik_failed": bool(solution.failed), "ik_iterations": int(solution.iterations),
                            "ik_position_error_mm": float(solution.position_error_m * 1000.0),
                            "ik_rotation_error_deg": float(np.degrees(solution.rotation_error_rad)),
                            "target_movement_mm": target_movement,
                            "zhat": zhat.astype(float).tolist(), "mprev": mprev,
                            "grip_command_sent_rad": grip_command,
                        })
                        prior_hand_pose = self._hand_pose_pelvis()
                    if active_arm_command is None:
                        raise RuntimeError("gray policy did not produce the initial arm command")

                if cycle % self.decision_interval == 0 and decisions:
                    decisions[-1].setdefault("parcel_replaced", False)
                closed = grip_command <= float(self.grasp_threshold["theta_median_rad"])
                transitions += int(closed != last_closed)
                last_closed = closed
                closed_cycles += int(closed)
                elapsed = float(self.data.time - started)
                if closed and close_record is None:
                    finger_center, parcel_center = _finger_center_and_gray_center(
                        self.model, self.data, self.gray_flex_id,
                    )
                    distance = _gray_surface_distance(
                        self.model, self.data, self.finger_geoms, self.gray_flex_id,
                    )
                    close_record = {
                        "time_s": elapsed,
                        "hand_to_parcel_surface_mm": float(distance * 1000.0),
                        "finger_center_to_parcel_center_mm": float(np.linalg.norm(
                            finger_center - parcel_center,
                        ) * 1000.0),
                        "grip_command_rad": grip_command,
                        "diagnostic_threshold_rad": self.grasp_threshold["theta_median_rad"],
                    }
                    close_relative = _gray_relative_position(self.model, self.data, self.gray_flex_id)
                    close_time = float(self.data.time)
                reply, arrays = self.request(
                    "step", arrays={"right_arm_q7": active_arm_command},
                    right_grip_q=grip_command, physics_steps=PHYSICS_STEPS_PER_CYCLE,
                )
                if not reply.get("ok"):
                    if reply.get("reason") == "nan":
                        stop_status, failure = "discarded", "nan"
                        break
                    raise RuntimeError(f"gray step rejected: {reply.get('reason')}")
                parcel_center = _gray_center(self.model, self.data, self.gray_flex_id)
                center0, parcel_replaced = _apply_gray_episode_reply(
                    reply, telemetry, started=started, center0=center0,
                    parcel_center=parcel_center, decisions=decisions, events=events,
                )
                if parcel_replaced:
                    success_open_cycles = 0
                stats = reply.get("step_stats", {})
                if closed:
                    finger_contacts_max = max(finger_contacts_max, int(
                        stats.get("right_finger_parcel_contact_count_max", 0),
                    ))
                    finger_force_max = max(finger_force_max, float(
                        stats.get("right_finger_parcel_normal_force_max_n", 0.0),
                    ))
                    if close_time is not None and float(reply["sim_time"]) - close_time <= 1.0:
                        relative = _gray_relative_position(self.model, self.data, self.gray_flex_id)
                        slip_max_m = max(slip_max_m, float(np.linalg.norm(relative - close_relative)))
                other_force = float(stats.get("nonfinger_robot_object_normal_force_max_n", 0.0))
                assist_force_max = max(
                    assist_force_max,
                    float(stats.get("grasp_assist_nonpad_contact_normal_force_max_n", 0.0)),
                )
                if other_force > other_force_max:
                    other_force_max = other_force
                    other_force_pair = stats.get("nonfinger_robot_object_geom_pair")
                min_surface = min(min_surface, _gray_surface_distance(
                    self.model, self.data, self.finger_geoms, self.gray_flex_id,
                ))
                if closed and float(parcel_center[2] - center0[2]) >= LIFT_THRESHOLD_M:
                    if events["grasp"] is None:
                        events["grasp"] = float(reply["sim_time"] - started)
                above, inside, _ = _box_classification_v2(self.model, self.data, parcel_center)
                if above and events["transport"] is None:
                    events["transport"] = float(reply["sim_time"] - started)
                if inside and not closed:
                    success_open_cycles += 1
                    if events["success"] is None and success_open_cycles >= round(
                        SUCCESS_OPEN_SECONDS / 0.04,
                    ):
                        events["success"] = float(reply["sim_time"] - started)
                else:
                    success_open_cycles = 0
                q29_after = _q29_from_sim(self.model, self.data)
                jaw_id = int(mj.mj_name2id(
                    self.model, mj.mjtObj.mjOBJ_JOINT, "right_dex1_finger_joint_1",
                ))
                jaw_q = float(self.data.qpos[int(self.model.jnt_qposadr[jaw_id])])
                cycle_values["sim_time"].append(float(reply["sim_time"]))
                cycle_values["root_qpos7"].append(self.data.qpos[:7].copy())
                cycle_values["q29"].append(q29_after.copy())
                cycle_values["right_arm_command7"].append(np.asarray(active_arm_command).copy())
                cycle_values["grip_command"].append(grip_command)
                cycle_values["right_jaw_q"].append(jaw_q)
                cycle_values["gray_center_xyz"].append(parcel_center.copy())
                cycle_values["parcel_place_seq"].append(int(reply.get("parcel_place_seq", 0)))
                cycle_values["assist_attached"].append(bool(reply.get("assist_attached", False)))
                cycle_values["assist_attach_seq"].append(int(reply.get("assist_attach_seq", 0)))
                cycle_values["step_stats"].append([
                    float(stats.get("right_finger_parcel_contact_count_max", 0)),
                    float(stats.get("right_finger_parcel_normal_force_max_n", 0.0)),
                    other_force, float(stats.get("pelvis_z_min_m", self.data.qpos[2])),
                    float(stats.get("pelvis_z_max_m", self.data.qpos[2])),
                    float(stats.get("grasp_assist_nonpad_contact_normal_force_max_n", 0.0)),
                    float(stats.get("grasp_assist_tracking_error_max_mm", 0.0)),
                ])
                cycle += 1
                if events["success"] is not None:
                    break
        except KeyboardInterrupt:
            stop_status, failure = "operator_stopped", "operator_stopped"
        finally:
            if self.active:
                try:
                    self.request("end")
                except (zmq.ZMQError, OSError):
                    pass
                self.active = False
        if failure is None and events["success"] is None and stop_status == "complete":
            if events["grasp"] is None:
                failure = "no_grasp"
            elif events["transport"] is None:
                failure = "no_transport"
        result = {
            "stage": "gray_policy_walk", "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "scene": "gray", "policy": self.policy_name,
            "checkpoint": str(self.checkpoint), "calib": self.calib, "seed": self.seed,
            "grasp_assist": self.run_record.get("grasp_assist", {"enabled": False}),
            "status": stop_status, "episode_index": self.seed,
            "cycles": len(cycle_values["sim_time"]), "physics_steps": len(cycle_values["sim_time"]) * PHYSICS_STEPS_PER_CYCLE,
            "simulated_seconds": float(self.data.time - started), "event_times_s": events,
            "grasp_reached": events["grasp"] is not None,
            "transport_reached": events["transport"] is not None,
            "success": events["success"] is not None, "failure_cause": failure,
            "closed_threshold_rad": self.grasp_threshold["theta_median_rad"],
            "first_close": close_record, "right_finger_parcel_contact_count_max": finger_contacts_max,
            "right_finger_parcel_normal_force_max_n": finger_force_max,
            "closed_relative_slip_1s_mm": float(slip_max_m * 1000.0),
            "episode_min_hand_parcel_surface_distance_mm": float(min_surface * 1000.0),
            "nonfinger_robot_object_normal_force_max_n": other_force_max,
            "nonfinger_robot_object_geom_pair": other_force_pair,
            "parcel_replacement_count": telemetry.place_count,
            "grasp_assist_attach_count": telemetry.attach_count,
            "grasp_assist_attached_duration_s": telemetry.attached_duration_s,
            "grasp_assist_first_attach_time_s": telemetry.first_attach_time_s,
            "grasp_assist_nonpad_contact_normal_force_max_n": assist_force_max,
            "policy_grip_output_p50_rad": _finite_percentiles(grip_values, (50,))["p50"],
            "policy_grip_output_min_rad": min(grip_values) if grip_values else None,
            "closed_decision_fraction": closed_cycles / max(1, len(cycle_values["sim_time"])),
            "gripper_open_close_transition_count": transitions,
            "ik_failure_count": ik_failed_count if self.is_v3 or self.policy_name == "gc_abs" else None,
            "ik_failure_rate": (ik_failed_count / len(decisions)
                                if (self.is_v3 or self.policy_name == "gc_abs") and decisions else None),
            "ik_position_error_mm_p50": _finite_percentiles(ik_errors_mm)["p50"] if self.is_v3 else None,
            "ik_position_error_mm_p90": _finite_percentiles(ik_errors_mm)["p90"] if self.is_v3 else None,
            "ik_rotation_error_deg_p50": _finite_percentiles(ik_errors_deg)["p50"] if self.is_v3 else None,
            "ik_rotation_error_deg_p90": _finite_percentiles(ik_errors_deg)["p90"] if self.is_v3 else None,
            "target_movement_mm_p50": _finite_percentiles(target_movement_mm)["p50"] if self.is_v3 else None,
            "target_movement_mm_p90": _finite_percentiles(target_movement_mm)["p90"] if self.is_v3 else None,
            "target_movement_deg_p50": _finite_percentiles(target_movement_deg)["p50"] if self.is_v3 else None,
            "target_movement_deg_p90": _finite_percentiles(target_movement_deg)["p90"] if self.is_v3 else None,
            "decision_latency_ms_p50": _finite_percentiles(decision_latency_ms)["p50"] if self.is_v3 else None,
            "decision_latency_ms_p90": _finite_percentiles(decision_latency_ms)["p90"] if self.is_v3 else None,
            "grip_raw_min_rad": min(grip_raw_values) if grip_raw_values else None,
            "grip_raw_max_rad": max(grip_raw_values) if grip_raw_values else None,
            "grip_sent_min_rad": min(grip_sent_values) if grip_sent_values else None,
            "grip_sent_max_rad": max(grip_sent_values) if grip_sent_values else None,
            "gc_ik_failure_count": ik_failed_count if self.policy_name in ("gc_abs", "gc_v3") else None,
            "gc_ik_failure_rate": (ik_failed_count / len(decisions)
                                   if self.policy_name in ("gc_abs", "gc_v3") and decisions else None),
            "gc_ik_position_error_mm_p50": _finite_percentiles(ik_errors_mm)["p50"]
            if self.policy_name in ("gc_abs", "gc_v3") else None,
            "gc_ik_position_error_mm_p90": _finite_percentiles(ik_errors_mm)["p90"]
            if self.policy_name in ("gc_abs", "gc_v3") else None,
            "gc_ik_rotation_error_deg_p50": _finite_percentiles(ik_errors_deg)["p50"]
            if self.policy_name in ("gc_abs", "gc_v3") else None,
            "gc_ik_rotation_error_deg_p90": _finite_percentiles(ik_errors_deg)["p90"]
            if self.policy_name in ("gc_abs", "gc_v3") else None,
            "gc_target_movement_mm_p50": _finite_percentiles(target_movement_mm)["p50"]
            if self.policy_name in ("gc_abs", "gc_v3") else None,
            "gc_decision_count": len(decisions),
            "decision_count": len(decisions),
            "begin_pelvis_xyz_m": begin_pelvis_xyz.tolist(),
            "begin_contacts": _contact_names(before, arrays),
            "wall_time_s": float(time.perf_counter() - wall_started),
        }
        stem = f"episode_{self.seed}_r01"
        write_json_atomic(self.run_dir / f"{stem}_decisions.json", {
            "scene": "gray", "policy": self.policy_name, "checkpoint": str(self.checkpoint),
            "calib": self.calib, "seed": self.seed,
            "head_calib": "none" if self.is_v3 else None,
            "v3_bundle": str(self.v3_bundle) if self.is_v3 else None,
            "decisions": decisions,
        })
        _atomic_npz(self.run_dir / f"{stem}_cycles.npz", **{
            key: np.asarray(value) for key, value in cycle_values.items()
        })
        write_json_atomic(self.run_dir / f"{stem}.json", result)
        print(
            f"gray seed={self.seed} policy={self.policy_name} status={stop_status} "
            f"cycles={result['cycles']} grasp={result['grasp_reached']} "
            f"transport={result['transport_reached']} success={result['success']} "
            f"failure={failure}", flush=True,
        )
        torch.cuda.empty_cache()

    def release(self) -> None:
        payload, _ = self.request("release", duration_s=3.0)
        print("release started" if payload.get("ok") else f"release rejected: {payload.get('reason')}", flush=True)

    def close(self) -> None:
        if self.closed:
            return
        if self.active:
            try:
                self.request("end")
            except (zmq.ZMQError, OSError):
                pass
        self.monitor.close()
        try:
            self.renderer.close()
            self.socket.close(0)
            torch.cuda.empty_cache()
        finally:
            self.closed = True


def sys_stdin_ready() -> bool:
    import sys

    try:
        return bool(select.select([sys.stdin], [], [], 0)[0])
    except (OSError, ValueError):
        return False


def _report(root: Path, out: Path) -> None:
    episodes = []
    runs = []
    for path in sorted(root.rglob("run.json")):
        runs.append(json.loads(path.read_text(encoding="utf-8")))
    for path in sorted(root.rglob("episode_*_r*.json")):
        if path.name.endswith("_decisions.json"):
            continue
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("scene") == "gray":
            episodes.append(value)
    episodes.sort(key=lambda item: (str(item.get("created_at", "")), int(item.get("seed", -1))))
    headers = (
        "seed", "policy", "checkpoint", "calib", "status", "cycles", "grasp", "transport",
        "success", "failure", "close surface mm", "close center mm", "finger contacts max",
        "finger force max N", "closed slip 1s mm", "min hand surface mm", "IK fail rate",
        "target movement p50 mm", "decision latency p50 ms", "decision latency p90 ms",
        "gripper transitions", "F5 re-places", "assist attachments", "assist attached s",
        "first assist s", "assist nonpad force N", "wall s",
    )
    lines = ["# BOOST sim 평가 — gray parcel walk 추론", "", f"결과 root: `{root}`", "",
             "| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for item in episodes:
        close = item.get("first_close") or {}
        values = (
            item.get("seed"), item.get("policy"), item.get("checkpoint"), item.get("calib"),
            item.get("status"), item.get("cycles"), item.get("grasp_reached"),
            item.get("transport_reached"), item.get("success"), item.get("failure_cause"),
            close.get("hand_to_parcel_surface_mm"), close.get("finger_center_to_parcel_center_mm"),
            item.get("right_finger_parcel_contact_count_max"),
            item.get("right_finger_parcel_normal_force_max_n"),
            item.get("closed_relative_slip_1s_mm"),
            item.get("episode_min_hand_parcel_surface_distance_mm"),
            item.get("ik_failure_rate", item.get("gc_ik_failure_rate")),
            item.get("target_movement_mm_p50", item.get("gc_target_movement_mm_p50")),
            item.get("decision_latency_ms_p50"), item.get("decision_latency_ms_p90"),
            item.get("gripper_open_close_transition_count"), item.get("parcel_replacement_count"),
            item.get("grasp_assist_attach_count"), item.get("grasp_assist_attached_duration_s"),
            item.get("grasp_assist_first_attach_time_s"),
            item.get("grasp_assist_nonpad_contact_normal_force_max_n"), item.get("wall_time_s"),
        )
        lines.append("| " + " | ".join("—" if value is None else str(value) for value in values) + " |")
    lines += ["", "## 정책별 결과", "", "| policy | runs | grasp | transport | success | failure causes |", "|---|---:|---:|---:|---:|---|"]
    for policy in ("bc", "gc_abs", "bc_v3", "gc_v3"):
        selected = [item for item in episodes if item.get("policy") == policy]
        causes: dict[str, int] = {}
        for item in selected:
            cause = item.get("failure_cause")
            if cause:
                causes[str(cause)] = causes.get(str(cause), 0) + 1
        lines.append(
            f"| {policy} | {len(selected)} | {sum(bool(x.get('grasp_reached')) for x in selected)} "
            f"| {sum(bool(x.get('transport_reached')) for x in selected)} "
            f"| {sum(bool(x.get('success')) for x in selected)} "
            f"| `{json.dumps(causes, sort_keys=True)}` |"
        )
    metrics = (
        ("first close surface distance mm", lambda x: (x.get("first_close") or {}).get("hand_to_parcel_surface_mm")),
        ("first close center distance mm", lambda x: (x.get("first_close") or {}).get("finger_center_to_parcel_center_mm")),
        ("finger contact max", lambda x: x.get("right_finger_parcel_contact_count_max")),
        ("finger normal force max N", lambda x: x.get("right_finger_parcel_normal_force_max_n")),
        ("closed relative slip 1s mm", lambda x: x.get("closed_relative_slip_1s_mm")),
        ("episode minimum surface distance mm", lambda x: x.get("episode_min_hand_parcel_surface_distance_mm")),
        ("GC IK failure rate", lambda x: x.get("gc_ik_failure_rate")),
        ("GC target movement p50 mm", lambda x: x.get("gc_target_movement_mm_p50")),
        ("v3 target movement p50 mm", lambda x: x.get("target_movement_mm_p50")),
        ("v3 decision latency ms", lambda x: x.get("decision_latency_ms_p50")),
        ("wall time s", lambda x: x.get("wall_time_s")),
    )
    lines += ["", "## 요약 p50 / p90", "", "| metric | p50 | p90 | n |", "|---|---:|---:|---:|"]
    for name, getter in metrics:
        values = [float(value) for item in episodes if (value := getter(item)) is not None]
        result = _finite_percentiles(values)
        lines.append(f"| {name} | {result['p50']} | {result['p90']} | {result['count']} |")
    lines += ["", "## 접촉·입력 설정", ""]
    for record in runs:
        config = record.get("contact_configuration", {})
        lines.append(
            f"- seed={record.get('seed')}; policy={record.get('policy')}; checkpoint=`{record.get('checkpoint')}`; "
            f"calib={record.get('calib')}; model_signature=`{record.get('model_signature')}`; "
            f"input equality={record.get('input_equality', {}).get('pass')}; "
            f"GC abs equality={(record.get('gc_abs_equivalence') or {}).get('pass')}; "
            f"v3 checks={(record.get('v3_startup_checks') or {}).get('pass')}; "
            f"head calib={record.get('head_calib')}; "
            f"grasp_assist=`{json.dumps(record.get('grasp_assist', {}), sort_keys=True)}`; "
            f"contact profile={config.get('profile')}; mutated={config.get('mutated')}; "
            f"contact config=`{json.dumps(config, sort_keys=True)}`"
        )
    lines += [
        "", "## v3 시작 점검", "",
        "| policy | V1 byte-equal rows | V1 max diff | V2 position max mm | V2 rotation max deg | V2 grip max rad | V3 max diff | V4 max diff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    v3_runs = [record for record in runs if record.get("policy") in ("bc_v3", "gc_v3")]
    for record in v3_runs:
        checks = record.get("v3_startup_checks") or {}
        v1_rows = (checks.get("V1_head_view") or {}).get("rows", [])
        v1_equal = sum(bool(row.get("byte_equal")) for row in v1_rows)
        v1_diff = max((int(row.get("max_abs_difference", 0)) for row in v1_rows), default=None)
        v2 = checks.get("V2_real_path") or {}
        v3 = checks.get("V3_sim_rest") or {}
        v4 = checks.get("V4_condition") or {}
        lines.append(
            f"| {record.get('policy')} | {v1_equal}/{len(v1_rows)} | {v1_diff} "
            f"| {v2.get('max_position_mm')} | {v2.get('max_rotation_deg')} "
            f"| {v2.get('max_grip_error_rad')} | {v3.get('max_abs_difference')} "
            f"| {v4.get('max_abs_difference')} |"
        )
    lines += ["", "## v3 smoke 진단", "", "| policy | decisions | IK failures | target movement p50 mm | latency p50 ms | latency p90 ms | grip raw min rad | grip raw max rad |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    v3_episodes = [item for item in episodes if item.get("policy") in ("bc_v3", "gc_v3")]
    for item in v3_episodes:
        lines.append(
            f"| {item.get('policy')} | {item.get('decision_count')} | {item.get('ik_failure_count')} "
            f"| {item.get('target_movement_mm_p50')} | {item.get('decision_latency_ms_p50')} "
            f"| {item.get('decision_latency_ms_p90')} | {item.get('grip_raw_min_rad')} "
            f"| {item.get('grip_raw_max_rad')} |"
        )
    if not v3_episodes:
        lines.append("| smoke 미실행 | — | — | — | — | — | — | — |")
    lines += [
        "", "## 부록: 수정한 오류", "",
        "- V4 첫 검사에서 임베딩 cache 대신 원본 wrist JPEG를 다시 인코딩해 비교하여 max 차이 0.00561773777이 발생했다. 같은 train 행의 저장된 emb pooled 값을 사용하도록 고친 뒤 BC v3와 GC v3 모두 max 차이 9.53674316e-7로 통과했다.",
        "- 첫 standalone 검사 실행이 v3 번들의 HF dynamic-module 경로에 Python bytecode를 생성해 bundle manifest를 불일치시켰다. 이번 실행에서 생성된 두 `.pyc`만 제거했고 `client-gray`에 `PYTHONDONTWRITEBYTECODE=1`을 설정했다. 이후 `verify_bundle` 통과를 확인했다.",
    ]
    lines += ["", "## Health samples", "", "| run | samples | GPU max °C | GPU memory max MiB | RSS max bytes | auto-stop |", "|---|---:|---:|---:|---:|---|"]
    for record in runs:
        run_path = next((path for path in root.rglob("run.json")
                         if json.loads(path.read_text(encoding="utf-8")).get("created_at") == record.get("created_at")), None)
        health_path = run_path.parent / "health.csv" if run_path else None
        rows = []
        if health_path is not None and health_path.is_file():
            with health_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        def maximum(field: str):
            values = [int(row[field]) for row in rows if row.get(field, "").isdigit()]
            return max(values) if values else None
        stops = any(row.get("auto_stop") == "1" for row in rows)
        lines.append(
            f"| {record.get('created_at')} | {len(rows)} | {maximum('gpu_temperature_c')} "
            f"| {maximum('gpu_memory_used_mib')} | {maximum('rss_bytes')} | {stops} |"
        )
    lines.append("")
    report_text = "\n".join(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_text, encoding="utf-8")
    GRAY_V3_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    GRAY_V3_REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(out)


def main(args) -> int:
    if getattr(args, "diag_only", False):
        if args.policy not in ("bc_v3", "gc_v3"):
            raise ValueError("--diag-only requires --policy bc_v3 or gc_v3")
        from boost.perception.policy_learning.v3_gap_diag import run_diag_only

        run_diag_only(
            endpoint=args.endpoint, policy_name=args.policy, calib=args.calib,
            label=getattr(args, "label", None) or "current_pose",
            k=int(getattr(args, "k", 20)),
        )
        return 0
    checkpoint = args.checkpoint
    if checkpoint is None:
        if args.policy == "bc_v3":
            checkpoint = V3_POLICY_ROOT / "bc/ema_100000.pt"
        elif args.policy == "gc_v3":
            checkpoint = V3_POLICY_ROOT / "gc/ema_100000.pt"
        elif args.policy == "bc":
            checkpoint = NORM_PATH.parent / "bc/ema_100000.pt"
        else:
            gc_dir = NORM_PATH.parent / "gc_abs"
            candidates = sorted(gc_dir.glob("ema_100000.pt"))
            if not candidates:
                candidates = sorted(gc_dir.glob("*100000*.pt"))
            if not candidates:
                raise FileNotFoundError(f"no 100k EMA checkpoint in {gc_dir}")
            checkpoint = candidates[0]
    client = GrayClient(
        args.endpoint, policy=args.policy, checkpoint_path=checkpoint,
        calib=args.calib, v3_bundle_path=getattr(args, "v3_bundle", None) or V3_BUNDLE_ROOT,
    )
    try:
        commands = "check | run [--yes] [--max-cycles N] | release | quit"
        if client.is_v3:
            commands = "check | diag [--label NAME] [--k 20] | run [--yes] [--max-cycles N] | release | quit"
        print(f"Commands: {commands}", flush=True)
        print("The run command has no default duration limit; type stop to end it.", flush=True)
        while True:
            if client.pending_console_commands:
                line = client.pending_console_commands.pop(0)
            else:
                try:
                    line = input("gray-walk> ")
                except EOFError:
                    break
            command = shlex.split(line)
            if not command:
                continue
            if command[0] == "check":
                client.check()
            elif command[0] == "diag":
                if not client.is_v3:
                    print("diag is available only for BC v3 or GC v3 clients", flush=True)
                    continue
                import argparse

                parser = argparse.ArgumentParser(prog="diag", add_help=False)
                parser.add_argument("--label", default="sample")
                parser.add_argument("--k", type=int, default=20)
                options = parser.parse_args(command[1:])
                if options.k <= 0:
                    raise ValueError("--k must be positive")
                client.diagnose_snapshot(options.label, options.k)
            elif command[0] == "release":
                client.release()
            elif command[0] == "quit":
                if client.active:
                    client.request("end")
                    client.active = False
                break
            elif command[0] == "run":
                import argparse

                parser = argparse.ArgumentParser(prog="run", add_help=False)
                parser.add_argument("--yes", action="store_true")
                parser.add_argument("--max-cycles", type=int, default=None)
                options = parser.parse_args(command[1:])
                if options.max_cycles is not None and options.max_cycles <= 0:
                    raise ValueError("--max-cycles must be positive")
                client._run_episode(options.yes, options.max_cycles)
                if client.monitor.stop_episode.is_set():
                    print(f"GPU health monitor requested stop: {client.monitor.stop_reason}", flush=True)
                    break
            else:
                print(f"Commands: {commands}", flush=True)
    finally:
        client.close()
    return 0
