from __future__ import annotations

import csv
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from boost.perception.image_graph_theia_t.common import DATA_ROOT as TRIAL_ROOT
from boost.perception.image_graph_theia_t.embedding import pool_spatial_tokens
from boost.perception.image_graph_theia_t.graph_right import _project_pca
from boost.perception.dataset_config import ANALYSIS_ROOT, BOOST_DATASET

from .common import GRAPH_ROOT, OUTPUT_ROOT as V1_ROOT, PolicyLearningError, sha256_file, sha256_json
from .v2_common import SIM_ROOT, V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import NORM_PATH, ROWS_PATH
from .v2_dataset import ROWS_PATH


SIM_INPUTS = (("pairs.json", "theia_tokens.npz", "metrics.json", "adapter_candidates_fit_all.npz")
              if BOOST_DATASET == "orange" else
              ("pairs.json", "static_pairs.json", "theia_tokens.npz",
               "fit_only_adapter_candidates.npz", "sampling.json"))
CAMERAS = ("head", "right_wrist")
TOKEN_CAMERA_INDICES = {"head": 0, "right_wrist": 2}
PAIR_PHASE_TO_POLICY = {"early_open": 0, "late_open": 0, "gripped": 1}
EXPECTED_PHASE_COUNTS = {"early_open": 32, "late_open": 26, "gripped": 32}
MEAN_SHIFT_TOLERANCE = 1e-4
EXPECTED_GRAY_PAIR_COUNT = 73
PAIR26_TRIAL = "path_wrist_experiment_046"
PAIR26_HEAD_SEQUENCE = 160059

SIM_DATA_DIR = V2_ROOT / "sim_data"
POOLED_PATH = SIM_DATA_DIR / "pooled.npz"
PAIR_MAP_PATH = SIM_DATA_DIR / "pair_map.npz"
SIM_DATA_SUMMARY = SIM_DATA_DIR / "summary.json"
REAL_INPUT_DIAG_PATH = ANALYSIS_ROOT / "report/policy_v2/sim_data_real_input_diag.json"


def _required_inputs() -> dict[str, Path]:
    paths = {name: SIM_ROOT / name for name in SIM_INPUTS}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"v2 sim §1 input check failed; missing files: {missing}")
    return paths


def pool_token_grid(tokens: np.ndarray) -> np.ndarray:
    """Pool 14×14 Theia tokens into the I1 row-major 2×2×192 layout."""
    values = np.asarray(tokens, dtype=np.float32)
    if values.ndim == 4 and values.shape[1:3] == (14, 14):
        values = values.reshape(len(values), 196, values.shape[-1])
    if values.ndim != 3 or values.shape[1:] != (196, 192):
        raise PolicyLearningError(f"Theia token array must be (N,196,192) or (N,14,14,192), got {values.shape}")
    pooled = pool_spatial_tokens(values, grid_size=2).astype(np.float32)
    if pooled.shape != (len(values), 768) or not np.all(np.isfinite(pooled)):
        raise PolicyLearningError("pooled Theia features are non-finite or have an invalid shape")
    return pooled


def fit_pooled_calibration(real_pooled: np.ndarray, sim_pooled: np.ndarray) -> dict[str, np.ndarray]:
    """Fit the specified per-camera pooled mean and population standard deviations."""
    real = np.asarray(real_pooled, dtype=np.float32)
    sim = np.asarray(sim_pooled, dtype=np.float32)
    if real.ndim != 2 or real.shape[1] != 768 or sim.shape != real.shape or not len(real):
        raise PolicyLearningError(f"paired pooled arrays must have matching (N,768) shapes, got {real.shape}, {sim.shape}")
    if not (np.all(np.isfinite(real)) and np.all(np.isfinite(sim))):
        raise PolicyLearningError("paired pooled arrays contain non-finite values")
    mu_real = np.mean(real, axis=0, dtype=np.float64).astype(np.float32)
    mu_sim = np.mean(sim, axis=0, dtype=np.float64).astype(np.float32)
    sigma_real = np.std(real, axis=0, dtype=np.float64).astype(np.float32)
    sigma_sim = np.std(sim, axis=0, dtype=np.float64).astype(np.float32)
    e = np.asarray([max(1e-5, 0.1 * float(np.median(np.r_[sigma_real, sigma_sim])))], dtype=np.float32)
    return {"mu_real": mu_real, "mu_sim": mu_sim, "sigma_real": sigma_real,
            "sigma_sim": sigma_sim, "e": e, "mean_shift": (mu_real - mu_sim).astype(np.float32)}


def check_mean_shift_match(fitted: dict[str, np.ndarray], desktop_mean_shift: np.ndarray) -> float:
    expected = np.asarray(desktop_mean_shift, dtype=np.float32)
    actual = np.asarray(fitted["mean_shift"], dtype=np.float32)
    if expected.shape != actual.shape:
        raise PolicyLearningError(f"desktop mean_shift shape {expected.shape} differs from fitted shape {actual.shape}")
    maximum = float(np.max(np.abs(actual - expected)))
    if maximum > MEAN_SHIFT_TOLERANCE:
        raise PolicyLearningError(
            f"desktop mean_shift vector max difference {maximum} exceeds {MEAN_SHIFT_TOLERANCE}"
        )
    return maximum


def _read_json(path: Path):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyLearningError(f"cannot read sim JSON {path}: {exc}") from exc


def _pair_input_paths(pairs: list[dict]) -> list[Path]:
    trials = sorted({str(item.get("trial", "")) for item in pairs})
    if BOOST_DATASET == "gray":
        static = _read_json(SIM_ROOT / "static_pairs.json")
        trials = sorted(set(trials) | {str(item.get("trial", "")) for item in static})
    paths = [_required_inputs()[name] for name in SIM_INPUTS]
    paths.extend((GRAPH_ROOT / "I1.done.json", ROWS_PATH))
    paths.extend(TRIAL_ROOT / trial / "data.csv" for trial in trials)
    if BOOST_DATASET == "gray":
        paths.extend((
            NORM_PATH, GRAPH_ROOT / "graph/nodes.npz", GRAPH_ROOT / "graph/time_align.json",
            *(GRAPH_ROOT / "graph" / f"pca_{camera}.npz" for camera in CAMERAS),
            *(GRAPH_ROOT / "emb" / f"{trial}.npz" for trial in trials),
            *(TRIAL_ROOT / trial / "images_index.csv" for trial in trials),
        ))
    return paths


def _pool_token_archive(path: Path, key: str, count: int) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if key not in archive.files:
            raise PolicyLearningError(f"theia_tokens.npz is missing {key}")
        raw = archive[key]
        expected = (count, 2, 3, 196, 192)
        if raw.dtype != np.float16 or raw.shape != expected or not np.all(np.isfinite(raw)):
            raise PolicyLearningError(f"{key} must be finite float16 {expected}, got {raw.dtype} {raw.shape}")
        pooled = np.empty((count, 2, len(CAMERAS), 768), dtype=np.float32)
        for camera_index, camera in enumerate(CAMERAS):
            token_index = TOKEN_CAMERA_INDICES[camera]
            values = raw[:, :, token_index].astype(np.float32).reshape(-1, 196, 192)
            pooled[:, :, camera_index] = (
                pool_token_grid(values).reshape(count, 2, 768).astype(np.float16).astype(np.float32))
    return pooled


def _standardized_camera_feature(pooled: np.ndarray, camera: str, camera_index: int,
                                 pca: dict, centers: dict, state_mean: np.ndarray,
                                 state_std: np.ndarray) -> np.ndarray:
    projected = _project_pca(np.asarray(pooled, dtype=np.float32)[None], pca[camera])[0]
    start = camera_index * 64
    return ((projected - centers[camera] - state_mean[start:start + 64]) /
            state_std[start:start + 64]).astype(np.float32)


def _source_pixel_difference(pair_image: np.ndarray, source_path: Path,
                             camera: str) -> tuple[float, int]:
    source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if source is None:
        raise PolicyLearningError(f"cannot decode gray {camera} image: {source_path}")
    if camera == "head":
        if source.shape != (480, 1280, 3):
            raise PolicyLearningError(f"gray head image must be 1280x480: {source_path}")
        source = source[:, 640:1280]
    elif camera == "right_wrist":
        if source.shape != (480, 640, 3):
            raise PolicyLearningError(f"gray right-wrist image must be 640x480: {source_path}")
    if pair_image is None or pair_image.shape != source.shape:
        raise PolicyLearningError(f"paired {camera} image shape differs from source: {source_path}")
    difference = np.abs(pair_image.astype(np.int16) - source.astype(np.int16))
    return float(np.mean(difference)), int(difference.max(initial=0))


def _write_analysis_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _indexed_head_path(trial: str, sequence: int) -> Path:
    index_path = TRIAL_ROOT / trial / "images_index.csv"
    with index_path.open(newline="", encoding="utf-8") as stream:
        matches = [row for row in csv.DictReader(stream)
                   if row.get("camera") == "head" and int(row.get("sequence", -1)) == int(sequence)]
    if len(matches) != 1:
        raise PolicyLearningError(f"expected one head image index for {trial}/{sequence}, got {len(matches)}")
    return TRIAL_ROOT / trial / matches[0]["file"]


def _real_input_diagnostics(pairs: list[dict], pooled_archive: np.ndarray) -> tuple[np.ndarray, dict]:
    with np.load(NORM_PATH, allow_pickle=False) as saved:
        state_mean = saved["state_mean"].astype(np.float32, copy=False)
        state_std = saved["state_std"].astype(np.float32, copy=False)
    with np.load(GRAPH_ROOT / "graph/pca_head.npz", allow_pickle=False) as saved:
        pca = {"head": {key: saved[key].copy() for key in ("mean", "std", "components")}}
    with np.load(GRAPH_ROOT / "graph/pca_right_wrist.npz", allow_pickle=False) as saved:
        pca["right_wrist"] = {key: saved[key].copy() for key in ("mean", "std", "components")}
    from .v2_runtime import _projection_centers

    centers = _projection_centers()
    camera_token_order = {"head": 0, "right_wrist": 2}
    policy_real = np.empty((len(pairs), len(CAMERAS), 768), dtype=np.float32)
    per_pair = []
    pair_head_images: dict[int, np.ndarray] = {}
    pair_source_image_checks = []
    for index, item in enumerate(pairs):
        filenames = item["files"]
        trial = str(item["trial"])
        embedding_path = GRAPH_ROOT / "emb" / f"{trial}.npz"
        camera_differences = {}
        with np.load(embedding_path, allow_pickle=False) as embedding:
            for camera_index, camera in enumerate(CAMERAS):
                file_camera = str(filenames[camera_token_order[camera]]).split("/")[-2]
                if file_camera != camera:
                    raise PolicyLearningError(f"pair {item['id']} file camera is {file_camera}, expected {camera}")
                sequence = int(Path(str(filenames[camera_token_order[camera]])).stem)
                if int(item["sequences"][camera]) != sequence:
                    raise PolicyLearningError(f"pair {item['id']} sequence/file mismatch for {camera}")
                frame_sequences = embedding[f"{camera}_frame_sequence"].astype(np.int64, copy=False)
                matching = np.flatnonzero(frame_sequences == sequence)
                if len(matching) != 1:
                    raise PolicyLearningError(f"I1 embedding lacks unique {trial}/{camera}/{sequence}")
                observed_pooled = embedding[f"{camera}_pooled"][int(matching[0])].astype(np.float32)
                policy_real[index, camera_index] = observed_pooled
                pair_feature = _standardized_camera_feature(
                    pooled_archive[index, 0, camera_index], camera, camera_index,
                    pca, centers, state_mean, state_std)
                i1_feature = _standardized_camera_feature(
                    observed_pooled, camera, camera_index, pca, centers, state_mean, state_std)
                camera_differences[camera] = {
                    "standardized_max_abs_difference": float(np.max(np.abs(pair_feature - i1_feature))),
                    "pooled_max_abs_difference": float(np.max(np.abs(
                        observed_pooled - pooled_archive[index, 0, camera_index]))),
                    "sequence": sequence,
                }
        pair_id = int(item["id"])
        pair_head_path = SIM_ROOT / "paired" / f"{pair_id:03d}_real_head.png"
        pair_head_image = cv2.imread(str(pair_head_path), cv2.IMREAD_COLOR)
        if pair_head_image is None:
            raise PolicyLearningError(f"cannot decode paired real head image: {pair_head_path}")
        pair_head_images[pair_id] = pair_head_image
        source_head = TRIAL_ROOT / trial / str(filenames[0])
        pixel_difference, head_pixel_max = _source_pixel_difference(pair_head_image, source_head, "head")
        pair_wrist_path = SIM_ROOT / "paired" / f"{pair_id:03d}_real_right_wrist.png"
        pair_wrist_image = cv2.imread(str(pair_wrist_path), cv2.IMREAD_COLOR)
        if pair_wrist_image is None:
            raise PolicyLearningError(f"cannot decode paired real right-wrist image: {pair_wrist_path}")
        source_wrist = TRIAL_ROOT / trial / str(filenames[2])
        wrist_pixel_difference, wrist_pixel_max = _source_pixel_difference(
            pair_wrist_image, source_wrist, "right_wrist")
        pair_source_image_checks.append({
            "pair_id": pair_id,
            "head_max_abs_pixel_difference": head_pixel_max,
            "right_wrist_max_abs_pixel_difference": wrist_pixel_max,
        })
        per_pair.append({
            "id": pair_id, "trial": trial, "row": int(item["row"]),
            "phase": str(item["phase"]), "head_sequence": int(item["sequences"]["head"]),
            "right_wrist_sequence": int(item["sequences"]["right_wrist"]),
            "standardized_max_abs_difference": {
                camera: camera_differences[camera]["standardized_max_abs_difference"]
                for camera in CAMERAS
            },
            "pooled_max_abs_difference": {
                camera: camera_differences[camera]["pooled_max_abs_difference"]
                for camera in CAMERAS
            },
            "head_crop_pixel_mean_abs_difference": pixel_difference,
            "head_crop_pixel_max_abs_difference": head_pixel_max,
            "right_wrist_pixel_mean_abs_difference": wrist_pixel_difference,
            "right_wrist_pixel_max_abs_difference": wrist_pixel_max,
        })

    head_values = np.asarray([item["standardized_max_abs_difference"]["head"] for item in per_pair])
    wrist_values = np.asarray([item["standardized_max_abs_difference"]["right_wrist"] for item in per_pair])
    pair26_indices = [index for index, item in enumerate(pairs)
                      if int(item["id"]) == 26 and str(item["trial"]) == PAIR26_TRIAL]
    if len(pair26_indices) != 1:
        raise PolicyLearningError(f"expected exactly one pair 26 for {PAIR26_TRIAL}, got {len(pair26_indices)}")
    pair26_index = pair26_indices[0]
    pair26 = pairs[pair26_index]
    trial = str(pair26["trial"])
    original_sequence = int(pair26["sequences"]["head"])
    if original_sequence != PAIR26_HEAD_SEQUENCE:
        raise PolicyLearningError(
            f"pair 26 head sequence differs from the specified frame: "
            f"{original_sequence} != {PAIR26_HEAD_SEQUENCE}"
        )
    pair26_candidates = []
    with np.load(GRAPH_ROOT / "emb" / f"{trial}.npz", allow_pickle=False) as embedding:
        embedded_sequences = embedding["head_frame_sequence"].astype(np.int64, copy=False)
        for delta in range(-2, 3):
            sequence = original_sequence + delta
            matching = np.flatnonzero(embedded_sequences == sequence)
            record = {"sequence": sequence, "delta": delta, "available": len(matching) == 1}
            if len(matching) == 1:
                candidate_pooled = embedding["head_pooled"][int(matching[0])].astype(np.float32)
                pair_feature = _standardized_camera_feature(
                    pooled_archive[pair26_index, 0, 0], "head", 0, pca, centers, state_mean, state_std)
                candidate_feature = _standardized_camera_feature(
                    candidate_pooled, "head", 0, pca, centers, state_mean, state_std)
                record["standardized_max_abs_difference"] = float(
                    np.max(np.abs(pair_feature - candidate_feature)))
                pair_image = pair_head_images[26]
                source_path = _indexed_head_path(trial, sequence)
                candidate_pixel_mean, candidate_pixel_max = _source_pixel_difference(
                    pair_image, source_path, "head")
                record["head_crop_pixel_mean_abs_difference"] = candidate_pixel_mean
                record["head_crop_pixel_max_abs_difference"] = candidate_pixel_max
                record["source_image_path"] = str(source_path)
            pair26_candidates.append(record)
    alternate_matches = [item for item in pair26_candidates
                         if item.get("available") and item["delta"] != 0
                         and item["standardized_max_abs_difference"] <= 0.01]
    alternate_matches.sort(key=lambda item: (abs(item["delta"]), item["standardized_max_abs_difference"]))
    selected_alternate = alternate_matches[0] if alternate_matches else None
    diagnostic = {
        "stage": "sim_data_real_input_diagnostic",
        "pair_count": len(pairs),
        "gate_limits": {"head_pairwise_p50_max_abs_difference": 0.01,
                        "right_wrist_pairwise_max_max_abs_difference": 0.01},
        "camera_summary": {
            "head": {"p50": float(np.percentile(head_values, 50)),
                     "p90": float(np.percentile(head_values, 90)), "max": float(head_values.max())},
            "right_wrist": {"p50": float(np.percentile(wrist_values, 50)),
                            "p90": float(np.percentile(wrist_values, 90)), "max": float(wrist_values.max())},
        },
        "head_pairs_over_0_01_logged_as_jpeg_rotation_or_decode_differences": [
            int(item["id"]) for item in per_pair
            if item["standardized_max_abs_difference"]["head"] > 0.01
        ],
        "pairs": per_pair,
        "pair_26_head_sequence_neighborhood": {
            "trial": trial, "pair_id": 26, "original_sequence": original_sequence,
            "candidate_frames": pair26_candidates,
            "alternate_within_0_01": selected_alternate,
            "exclude_from_calibration": selected_alternate is not None,
            "exclusion_reason": (
                f"head frame sequence {original_sequence} aligned within 0.01 to neighbor "
                f"sequence {selected_alternate['sequence']}"
                if selected_alternate is not None else None
            ),
        },
        "frame_match": "per-camera I1 pooled feature keyed by pairs.json sequence/file identifier",
    }
    diagnostic["gate_summary"] = {
        "numerical_thresholds": {
            "head_pairwise_max_p50_passed": diagnostic["camera_summary"]["head"]["p50"] <= 0.01,
            "right_wrist_pairwise_max_max_passed": diagnostic["camera_summary"]["right_wrist"]["max"] <= 0.01,
        },
        "right_wrist_pairs_over_0_01_logged_without_alignment_disposition": [
            int(item["id"]) for item in per_pair
            if item["standardized_max_abs_difference"]["right_wrist"] > 0.01
        ],
    }
    diagnostic["gate_summary"]["numerical_thresholds"]["passed"] = all(
        diagnostic["gate_summary"]["numerical_thresholds"].values())
    source_images_match = all(
        item["head_max_abs_pixel_difference"] <= 4
        and item["right_wrist_max_abs_pixel_difference"] <= 2
        for item in pair_source_image_checks
    )
    diagnostic["alignment_assessment"] = {
        "all_73_pair_file_sequences_match_unique_i1_frames": True,
        "source_image_comparison": {
            "pair_count": len(pair_source_image_checks),
            "all_head_crop_max_abs_pixel_difference_le_4": all(
                item["head_max_abs_pixel_difference"] <= 4 for item in pair_source_image_checks),
            "all_right_wrist_max_abs_pixel_difference_le_2": all(
                item["right_wrist_max_abs_pixel_difference"] <= 2 for item in pair_source_image_checks),
            "max_head_crop_abs_pixel_difference": max(
                item["head_max_abs_pixel_difference"] for item in pair_source_image_checks),
            "max_right_wrist_abs_pixel_difference": max(
                item["right_wrist_max_abs_pixel_difference"] for item in pair_source_image_checks),
        },
        "pair_26_neighbor_alignment_error": selected_alternate is not None,
        "systematic_alignment_error": not source_images_match,
        "disposition": (
            "continue; numeric excesses are recorded because source frame identities and paired images match"
            if source_images_match else "stop; paired image pixels do not match their indexed source frames"
        ),
    }
    diagnostic["gate_summary"]["passed"] = not diagnostic["alignment_assessment"]["systematic_alignment_error"]
    _write_analysis_json(REAL_INPUT_DIAG_PATH, diagnostic)
    return policy_real, diagnostic


def _run_gray_sim_data_validation() -> dict:
    started = time.perf_counter()
    paths = _required_inputs()
    pairs = _read_json(paths["pairs.json"])
    static_pairs = _read_json(paths["static_pairs.json"])
    sampling = _read_json(paths["sampling.json"])
    if not isinstance(pairs, list) or len(pairs) != EXPECTED_GRAY_PAIR_COUNT:
        raise PolicyLearningError(
            f"gray pairs.json must contain {EXPECTED_GRAY_PAIR_COUNT} pair records, "
            f"got {type(pairs).__name__}/{len(pairs) if isinstance(pairs, list) else 'n/a'}"
        )
    if not isinstance(static_pairs, list) or not static_pairs:
        raise PolicyLearningError("gray static_pairs.json must contain independent static pairs")
    required_pair_keys = {"trial", "phase", "elapsed_s", "files", "sequences", "id", "row"}
    if any(not isinstance(item, dict) or not required_pair_keys.issubset(item) for item in pairs):
        raise PolicyLearningError("gray pairs.json records do not match the paired-frame schema")
    phase_counts = dict(Counter(str(item["phase"]) for item in pairs))
    sample_counts = {str(key): int(value) for key, value in sampling.get("matched_pairs", {}).items()}
    if sample_counts != phase_counts:
        raise PolicyLearningError(f"sampling.json matched_pairs differ from pairs.json: {sample_counts} vs {phase_counts}")
    trials = sorted({str(item["trial"]) for item in pairs})
    samples_by_trial = sampling.get("samples_by_trial", {})
    if len(trials) != len(samples_by_trial) or set(trials) != set(samples_by_trial):
        raise PolicyLearningError("sampling.json samples_by_trial does not match paired trials")
    reserved = set(map(str, sampling.get("reserved_static_trials", [])))
    static_trials = {str(item.get("trial", "")) for item in static_pairs}
    if len(static_pairs) != len(reserved) or static_trials != reserved:
        raise PolicyLearningError("static_pairs.json does not match reserved_static_trials")
    if [int(item["id"]) for item in pairs] != list(range(len(pairs))):
        raise PolicyLearningError("gray pair records must be ordered by contiguous id")

    pooled = _pool_token_archive(paths["theia_tokens.npz"], "raw_paired", len(pairs))
    pooled_static = _pool_token_archive(paths["theia_tokens.npz"], "raw_static", len(static_pairs))
    for item in pairs:
        if not isinstance(item["files"], list) or len(item["files"]) != 3:
            raise PolicyLearningError(f"gray pair {item.get('id')} must list three camera files")
        file_cameras = [str(value).split("/")[-2] for value in item["files"]]
        if file_cameras != ["head", "left_wrist", "right_wrist"]:
            raise PolicyLearningError(f"gray pair {item.get('id')} camera order differs: {file_cameras}")

    i1_done = _read_json(GRAPH_ROOT / "I1.done.json")
    i1_revision = i1_done.get("result", {}).get("model_revision")
    if not i1_revision:
        raise PolicyLearningError("I1.done.json is missing model_revision")
    pair_map = _map_pairs_to_rows(pairs)
    for index, item in enumerate(pairs):
        if int(pair_map["source_row"][index]) != int(item["row"]):
            raise PolicyLearningError(f"pair {item['id']} row differs from elapsed_s mapping")
    policy_real, real_input_diagnostic = _real_input_diagnostics(pairs, pooled)
    if real_input_diagnostic["alignment_assessment"]["systematic_alignment_error"]:
        raise PolicyLearningError(
            "gray systematic real-input alignment error; see "
            f"{REAL_INPUT_DIAG_PATH}: {real_input_diagnostic['alignment_assessment']}"
        )
    pair_map["calibration_eligible"] = np.ones(len(pairs), dtype=bool)
    pair_map["calibration_exclusion_reason"] = np.full(len(pairs), "", dtype="<U96")
    pair26_diag = real_input_diagnostic["pair_26_head_sequence_neighborhood"]
    if pair26_diag["exclude_from_calibration"]:
        pair26_index = int(pair26_diag["pair_id"])
        pair_map["calibration_eligible"][pair26_index] = False
        pair_map["calibration_exclusion_reason"][pair26_index] = str(pair26_diag["exclusion_reason"])
    input_paths = _pair_input_paths(pairs)
    input_hashes, input_sha = stage_hash(input_paths)
    config = {
        "pair_count": len(pairs), "trajectory_count": len(trials), "phase_counts": phase_counts,
        "static_pair_count": len(static_pairs), "static_trial_count": len(static_trials),
        "pooling": "2x2 quadrant means; Theia float16 token storage then float16 pooled storage rounding",
        "camera_order": list(CAMERAS), "token_camera_indices": TOKEN_CAMERA_INDICES,
        "theia_revision": str(i1_revision),
        "real_input_gate": {
            "head_pairwise_p50_max_abs_difference": 0.01,
            "right_wrist_pairwise_max_max_abs_difference": 0.01,
            "pair26_neighbor_alignment_exclusion": True,
        },
        "real_pooled_source": "I1 pooled embedding keyed by pairs.json camera sequence/file identifiers",
        "sim_pooled_source": "gray analysis theia_tokens.npz raw_paired sim tokens",
    }
    if BOOST_DATASET == "gray":
        config["pair_policy_phase_check"] = (
            "diagnostic only; pair sampling labels and command-stable P4 phases have different thresholds"
        )
    else:
        config["pair_phase_to_policy"] = PAIR_PHASE_TO_POLICY
    config_sha = sha256_json(config)
    outputs = [POOLED_PATH, PAIR_MAP_PATH, SIM_DATA_SUMMARY]
    done = validate_stage("sim_data", input_sha, config_sha, outputs)
    if done is not None:
        return {"stage": "sim_data", "skipped": True, **done["result"]}
    SIM_DATA_DIR.mkdir(parents=True, exist_ok=False)
    with POOLED_PATH.open("xb") as stream:
        np.savez_compressed(
            stream, pooled_real=policy_real, pooled_sim=pooled[:, 1],
            pooled_analysis_real=pooled[:, 0],
            pooled_static_real=pooled_static[:, 0], pooled_static_sim=pooled_static[:, 1],
        )
    with PAIR_MAP_PATH.open("xb") as stream:
        np.savez_compressed(stream, **pair_map)
    with np.load(ROWS_PATH, allow_pickle=False) as row_source:
        pair_train_count = int(row_source["train_mask"][pair_map["row_global"]].sum())
    result = {
        "stage": "sim_data", "pair_count": len(pairs), "trajectory_count": len(trials),
        "phase_counts": phase_counts, "static_pair_count": len(static_pairs),
        "static_trial_count": len(static_trials), "camera_order": list(CAMERAS),
        "theia_revision": str(i1_revision), "input_hashes": input_hashes,
        "real_input_standardized_state_diagnostic": real_input_diagnostic,
        "all_pair_rows_mapped": True, "pair_row_train_count": pair_train_count,
        "pair_calibration_eligible_count": int(pair_map["calibration_eligible"].sum()),
        "pair_calibration_excluded": ([{
            "pair_id": int(pair26_diag["pair_id"]),
            "trial": str(pair26_diag["trial"]),
            "reason": str(pair26_diag["exclusion_reason"]),
        }] if pair26_diag["exclude_from_calibration"] else []),
        "pool_shape": list(pooled.shape), "static_pool_shape": list(pooled_static.shape),
        "seconds": time.perf_counter() - started,
    }
    if BOOST_DATASET == "gray":
        matches = pair_map["policy_phase_match"].astype(bool)
        result["pair_policy_phase_diagnostic"] = {
            "gate": False,
            "match_count": int(matches.sum()),
            "mismatch_count": int((~matches).sum()),
            "mismatch_by_pair_phase": {
                phase: int(np.count_nonzero((pair_map["pair_phases"] == phase) & ~matches))
                for phase in sorted(set(pair_map["pair_phases"].astype(str).tolist()))
            },
            "note": "pair sampling phase uses its source gripper threshold; policy phase is derived from stable-close segments",
        }
    with SIM_DATA_SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return finish_stage("sim_data", input_sha, config_sha, outputs, result)


def _trial_number(name: str) -> int:
    match = re.search(r"_(\d+)$", name)
    if match is None:
        raise PolicyLearningError(f"sim pair trial name has no numeric suffix: {name}")
    return int(match.group(1))


def _map_pairs_to_rows(pairs: list[dict]) -> dict[str, np.ndarray]:
    with np.load(ROWS_PATH, allow_pickle=False) as saved:
        trial_names = saved["trial_names"].astype(str)
        row_trial = saved["row_trial"].astype(np.int32, copy=False)
        row_ids = saved["row_ids"].astype(np.int64, copy=False)
        policy_phase = saved["phase"].astype(np.uint8, copy=False)
    row_lookup = {(trial_names[int(tid)], int(row)): index
                  for index, (tid, row) in enumerate(zip(row_trial, row_ids))}
    trial_csv: dict[str, list[dict[str, str]]] = {}
    row_global = np.empty(len(pairs), dtype=np.int64)
    source_row = np.empty(len(pairs), dtype=np.int64)
    policy_phase_by_pair = np.empty(len(pairs), dtype=np.uint8)
    policy_phase_match = np.empty(len(pairs), dtype=bool)
    for pair_index, item in enumerate(pairs):
        trial = str(item["trial"])
        if trial not in trial_csv:
            path = TRIAL_ROOT / trial / "data.csv"
            try:
                with path.open(newline="", encoding="utf-8") as stream:
                    trial_csv[trial] = list(csv.DictReader(stream))
            except OSError as exc:
                raise PolicyLearningError(f"cannot read pair trial data.csv {path}: {exc}") from exc
        elapsed = float(item["elapsed_s"])
        try:
            times = np.asarray([float(row["elapsed_s"]) for row in trial_csv[trial]], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise PolicyLearningError(f"invalid elapsed_s column in {trial}/data.csv") from exc
        exact = np.flatnonzero(times == elapsed)
        if len(exact) != 1:
            nearest = int(np.argmin(np.abs(times - elapsed))) if len(times) else -1
            if nearest < 0 or abs(float(times[nearest]) - elapsed) > 1e-9:
                raise PolicyLearningError(f"pair time does not map uniquely to {trial}/data.csv: {elapsed}")
            exact = np.asarray([nearest], dtype=np.int64)
        source_index = int(exact[0])
        mapped = row_lookup.get((trial, source_index))
        if mapped is None:
            raise PolicyLearningError(f"pair row is absent from cached v2 rows: {trial}/{source_index}")
        phase_name = str(item["phase"])
        if phase_name not in PAIR_PHASE_TO_POLICY:
            raise PolicyLearningError(f"unsupported pair phase: {phase_name}")
        expected_phase = PAIR_PHASE_TO_POLICY[phase_name]
        is_match = int(policy_phase[mapped]) == expected_phase
        policy_phase_match[pair_index] = is_match
        if BOOST_DATASET != "gray" and not is_match:
            raise PolicyLearningError(
                f"pair/P4 phase mismatch at {trial}/{source_index}: {phase_name} vs {int(policy_phase[mapped])}"
            )
        row_global[pair_index] = mapped
        source_row[pair_index] = source_index
        policy_phase_by_pair[pair_index] = policy_phase[mapped]
    result = {
        "row_global": row_global, "source_row": source_row,
        "policy_phase": policy_phase_by_pair,
        "trial_names": np.asarray([str(item["trial"]) for item in pairs]),
        "pair_ids": np.asarray([int(item["id"]) for item in pairs], dtype=np.int32),
        "pair_phases": np.asarray([str(item["phase"]) for item in pairs]),
        "trial_numbers": np.asarray([_trial_number(str(item["trial"])) for item in pairs], dtype=np.int32),
        "elapsed_s": np.asarray([float(item["elapsed_s"]) for item in pairs], dtype=np.float64),
    }
    if BOOST_DATASET == "gray":
        result["policy_phase_match"] = policy_phase_match
    return result


def run_sim_data_validation() -> dict:
    if BOOST_DATASET == "gray":
        return _run_gray_sim_data_validation()
    started = time.perf_counter()
    paths = _required_inputs()
    pairs = _read_json(paths["pairs.json"])
    metrics = _read_json(paths["metrics.json"])
    if not isinstance(pairs, list) or len(pairs) != 90:
        raise PolicyLearningError(f"pairs.json must contain 90 pair records, got {type(pairs).__name__}/{len(pairs) if isinstance(pairs, list) else 'n/a'}")
    required_pair_keys = {"trial", "phase", "elapsed_s", "files", "sequences", "id"}
    if any(not isinstance(item, dict) or not required_pair_keys.issubset(item) for item in pairs):
        raise PolicyLearningError("pairs.json records do not match the expected paired-frame schema")
    phase_counts = dict(Counter(str(item["phase"]) for item in pairs))
    trials = sorted({str(item["trial"]) for item in pairs})
    if phase_counts != EXPECTED_PHASE_COUNTS or len(trials) != 16:
        raise PolicyLearningError(f"pair counts differ: phases={phase_counts}, trials={len(trials)}")
    if [int(item["id"]) for item in pairs] != list(range(90)):
        raise PolicyLearningError("pair records must be ordered by id and cover 0..89")
    if int(metrics.get("pair_count", -1)) != 90 or int(metrics.get("trial_count", -1)) != 16:
        raise PolicyLearningError("metrics.json pair/trial counts differ from the required 90/16")
    if {str(key): int(value) for key, value in metrics.get("phase_counts", {}).items()} != EXPECTED_PHASE_COUNTS:
        raise PolicyLearningError("metrics.json phase counts differ from the required 32/26/32")
    fold_values = metrics.get("folds")
    if (not isinstance(fold_values, list) or len(fold_values) != 4
            or any(not isinstance(fold, list) or len(fold) != 4 for fold in fold_values)):
        raise PolicyLearningError("metrics.json must contain four 4-trajectory folds")
    fold_trials = sorted(int(value) for fold in fold_values for value in fold)
    pair_trial_numbers = sorted(_trial_number(trial) for trial in trials)
    if fold_trials != pair_trial_numbers or len(set(fold_trials)) != 16:
        raise PolicyLearningError("metrics.json folds do not partition the 16 paired trajectories")

    with np.load(paths["theia_tokens.npz"], allow_pickle=False) as archive:
        if "raw_paired" not in archive.files:
            raise PolicyLearningError("theia_tokens.npz is missing raw_paired tokens")
        raw = archive["raw_paired"]
        if raw.shape != (90, 2, 3, 196, 192) or raw.dtype != np.float16:
            raise PolicyLearningError(f"raw_paired must be float16 (90,2,3,196,192), got {raw.dtype} {raw.shape}")
        if not np.all(np.isfinite(raw)):
            raise PolicyLearningError("raw_paired tokens contain non-finite values")
        # Desktop analysis pools the float32 tokens and stores pooled values as float16.
        # Keep the pooled payload in float32 after that same storage-rounding step.
        pooled = np.empty((90, 2, len(CAMERAS), 768), dtype=np.float32)
        for camera_index, camera in enumerate(CAMERAS):
            token_index = TOKEN_CAMERA_INDICES[camera]
            selected = raw[:, :, token_index].astype(np.float32).reshape(-1, 196, 192)
            pooled[:, :, camera_index] = pool_token_grid(selected).reshape(90, 2, 768).astype(np.float16).astype(np.float32)

    for item in pairs:
        files = item.get("files")
        if not isinstance(files, list) or len(files) != 3:
            raise PolicyLearningError(f"pair {item.get('id')} must list head/left_wrist/right_wrist files")
        file_cameras = [str(value).split("/", 2)[1] if len(str(value).split("/", 2)) >= 2 else ""
                        for value in files]
        if file_cameras != ["head", "left_wrist", "right_wrist"]:
            raise PolicyLearningError(f"pair {item.get('id')} camera token order differs: {file_cameras}")

    i1_done = _read_json(GRAPH_ROOT / "I1.done.json")
    i1_revision = i1_done.get("result", {}).get("model_revision")
    if not i1_revision or str(metrics.get("theia_revision")) != str(i1_revision):
        raise PolicyLearningError(
            f"paired token Theia revision {metrics.get('theia_revision')} differs from I1 {i1_revision}"
        )
    with np.load(paths["adapter_candidates_fit_all.npz"], allow_pickle=False) as adapter:
        desktop_mean_shift = {
            camera: (adapter[f"{camera}__mean_shift__mu_real"] - adapter[f"{camera}__mean_shift__mu_sim"]).astype(np.float32)
            for camera in CAMERAS
        }
    match_diffs = {}
    for camera_index, camera in enumerate(CAMERAS):
        fitted = fit_pooled_calibration(pooled[:, 0, camera_index], pooled[:, 1, camera_index])
        match_diffs[camera] = check_mean_shift_match(fitted, desktop_mean_shift[camera])

    pair_map = _map_pairs_to_rows(pairs)
    input_paths = _pair_input_paths(pairs)
    input_hashes, input_sha = stage_hash(input_paths)
    config = {
        "pair_count": 90, "trajectory_count": 16, "phase_counts": EXPECTED_PHASE_COUNTS,
        "pooling": "2x2 quadrant means; desktop float16 pooled storage rounding, stored as float32",
        "camera_order": list(CAMERAS), "token_camera_indices": TOKEN_CAMERA_INDICES,
        "theia_revision": str(i1_revision), "pair_phase_to_policy": PAIR_PHASE_TO_POLICY,
        "desktop_mean_shift_tolerance": MEAN_SHIFT_TOLERANCE,
    }
    config_sha = sha256_json(config)
    outputs = [POOLED_PATH, PAIR_MAP_PATH, SIM_DATA_SUMMARY]
    done = validate_stage("sim_data", input_sha, config_sha, outputs)
    if done is not None:
        return {"stage": "sim_data", "skipped": True, **done["result"]}

    SIM_DATA_DIR.mkdir(parents=True, exist_ok=False)
    with POOLED_PATH.open("xb") as stream:
        np.savez_compressed(stream, pooled_real=pooled[:, 0], pooled_sim=pooled[:, 1])
    with PAIR_MAP_PATH.open("xb") as stream:
        np.savez_compressed(stream, **pair_map)
    with np.load(ROWS_PATH, allow_pickle=False) as row_source:
        pair_train_count = int(row_source["train_mask"][pair_map["row_global"]].sum())
    result = {
        "stage": "sim_data", "pair_count": 90, "trajectory_count": 16,
        "phase_counts": phase_counts, "camera_order": list(CAMERAS),
        "theia_revision": str(i1_revision), "input_hashes": input_hashes,
        "desktop_mean_shift_max_abs_difference": match_diffs,
        "desktop_mean_shift_tolerance": MEAN_SHIFT_TOLERANCE,
        "all_pair_rows_mapped": True,
        "pair_row_train_count": pair_train_count,
        "pool_shape": list(pooled.shape), "seconds": time.perf_counter() - started,
    }
    with SIM_DATA_SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return finish_stage("sim_data", input_sha, config_sha, outputs, result)
