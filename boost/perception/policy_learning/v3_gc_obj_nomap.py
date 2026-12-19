from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np

from boost.perception.dataset_config import ANALYSIS_ROOT, BOOST_DATASET, DERIVED_ROOT, GC_OBJ_ONLY

from .common import PolicyLearningError, sha256_file
from . import v3_stages as stages
from .v3_common import V1_ROOT, V2_ROOT, V3_ROOT, finish_stage, json_once, stage_hash, stage_start


SOURCE_ROOT = ANALYSIS_ROOT / "policy_v3_gc_obj"
SOURCE_LABEL_DIR = SOURCE_ROOT / "labels_cmd_obj"
SOURCE_LABEL_DONE = SOURCE_ROOT / "labels_cmd_obj.done.json"
SOURCE_ARRAYS = (
    "row_index.npy", "zhat.npy", "mprev.npy", "goals.npy", "weights.npy",
    "energy.npy", "candidate_ids.npy", "map_slot.npy",
)
COPY_ARRAYS = (
    "row_index.npy", "zhat.npy", "mprev.npy", "goals.npy", "energy.npy", "candidate_ids.npy",
)
LABELS_DIR = V3_ROOT / "labels_cmd_obj_nomap"
TRAIN_DIR = V3_ROOT / "gc_obj_nomap"
LABEL_STAGE = "labels_cmd_obj_nomap"
TRAIN_STAGE = "gc_obj_nomap"
SSD_ROOT = Path("/media/yjw/Extreme SSD")


def nomap_weights(energy: np.ndarray) -> np.ndarray:
    """Recompute row softmax weights from the finite neighbor slots only."""
    energy64 = np.asarray(energy, dtype=np.float64)
    if energy64.ndim != 2 or energy64.shape[1] != 65:
        raise PolicyLearningError(f"energy must have shape (N,65), got {energy64.shape}")
    if energy64.shape[0] == 0:
        raise PolicyLearningError("energy has no rows")

    candidate_energy = energy64[:, :64]
    finite = np.isfinite(candidate_energy)
    empty_rows = np.flatnonzero(~finite.any(axis=1))
    if len(empty_rows):
        raise PolicyLearningError(
            f"N2 failed: {len(empty_rows)} rows have no finite candidate energy; "
            f"first rows={empty_rows[:16].tolist()}")

    row_min = np.min(np.where(finite, candidate_energy, np.inf), axis=1)
    shifted = np.full(candidate_energy.shape, -np.inf, dtype=np.float64)
    np.subtract(row_min[:, None], candidate_energy, out=shifted, where=finite)
    exponentials = np.exp(shifted)
    denominator = exponentials.sum(axis=1, dtype=np.float64)
    if not np.isfinite(denominator).all() or np.any(denominator <= 0.0):
        raise PolicyLearningError("nomap softmax has a non-finite or zero denominator")

    result = np.zeros((len(energy64), 65), dtype=np.float32)
    result[:, :64] = (exponentials / denominator[:, None]).astype(np.float32)
    result[:, 64] = 0.0
    return result


def _percentiles(values: np.ndarray, quantiles: tuple[int, ...] = (50, 90)) -> dict:
    values64 = np.asarray(values, dtype=np.float64)
    if not len(values64):
        return {f"p{q}": None for q in quantiles} | {"count": 0}
    return {**{f"p{q}": float(np.percentile(values64, q)) for q in quantiles},
            "count": int(len(values64))}


def _verify_no_map_sampling(training_summary: dict) -> None:
    sampled_fraction = training_summary.get("sampled_map_slot_fraction")
    if sampled_fraction != 0.0:
        raise PolicyLearningError(
            "gc_obj_nomap sampled MAP slots: "
            f"sampled_map_slot_fraction={sampled_fraction!r}; expected exactly 0")


def _training_metadata() -> tuple[list[Path], dict, list[Path]]:
    inputs = [
        *[SOURCE_LABEL_DIR / name for name in SOURCE_ARRAYS],
        SOURCE_LABEL_DIR / "summary.json", SOURCE_LABEL_DONE,
        V1_ROOT / "graph_train/nodes.npz", stages.ROWS, stages.CMD_MEAN_STD,
    ]
    config = {
        "stage": LABEL_STAGE,
        "source": "labels_cmd_obj (GC-obj) unchanged except weights",
        "weights": "softmax(-energy[:, :64]) over finite slots, temperature 1 row; MAP slot weight 0",
        "goals": "byte copy (MAP slot kept but never sampled)",
    }
    outputs = [LABELS_DIR / name for name in (*COPY_ARRAYS, "weights.npy", "summary.json")]
    return inputs, config, outputs


def _load_npz_fields(path: Path, fields: tuple[str, ...]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        missing = [field for field in fields if field not in saved]
        if missing:
            raise PolicyLearningError(f"{path} is missing fields: {missing}")
        return {field: saved[field].copy() for field in fields}


def _check_label_shapes(labels: dict[str, np.ndarray]) -> int:
    row_index = labels["row_index"]
    if row_index.ndim != 1 or not len(row_index):
        raise PolicyLearningError(f"row_index must be nonempty and one-dimensional, got {row_index.shape}")
    count = len(row_index)
    expected = {
        "zhat": (count, 7), "mprev": (count,), "goals": (count, 65, 50),
        "weights": (count, 65), "energy": (count, 65),
        "candidate_ids": (count, 64), "map_slot": (count,),
    }
    for name, shape in expected.items():
        if labels[name].shape != shape:
            raise PolicyLearningError(f"{name} shape {labels[name].shape} != expected {shape}")
    return count


def _summary_metrics(labels: dict[str, np.ndarray], new_weights: np.ndarray,
                     rows: dict[str, np.ndarray], nodes: dict[str, np.ndarray],
                     cmd_norm: dict[str, np.ndarray]) -> dict:
    count = _check_label_shapes(labels)
    row_index = np.asarray(labels["row_index"], dtype=np.int64)
    original = np.asarray(labels["weights"], dtype=np.float64)
    energy = np.asarray(labels["energy"], dtype=np.float64)
    candidates = np.asarray(labels["candidate_ids"], dtype=np.int64)
    map_slot = np.asarray(labels["map_slot"], dtype=bool)
    if new_weights.shape != (count, 65):
        raise PolicyLearningError("new weights do not match the source label row count")
    if row_index.min() < 0 or row_index.max() >= len(rows["row_trial"]):
        raise PolicyLearningError("source row_index contains a row outside policy_v2/data/rows.npz")
    if len(rows["phase"]) != len(rows["row_trial"]):
        raise PolicyLearningError("rows.phase and rows.row_trial lengths differ")
    if len(nodes["trial"]) == 0 or np.any(nodes["trial"] < 0) or np.any(nodes["trial"] >= len(nodes["trial_names"])):
        raise PolicyLearningError("graph nodes contain invalid trial indices")
    if not np.isfinite(original).all() or np.any(original < 0.0):
        raise PolicyLearningError("source weights contain non-finite or negative values")

    original_sums = original.sum(axis=1, dtype=np.float64)
    n1_finite_nonnegative = bool(np.isfinite(new_weights).all() and np.all(new_weights >= 0.0))
    n1_sum_error = float(np.max(np.abs(new_weights.sum(axis=1, dtype=np.float64) - 1.0)))
    n1_map_max = float(np.max(np.abs(new_weights[:, 64])))
    n1_pass = n1_finite_nonnegative and n1_sum_error <= 1e-6 and n1_map_max == 0.0
    if not n1_pass:
        raise PolicyLearningError(
            f"N1 failed: finite_nonnegative={n1_finite_nonnegative}, "
            f"max_row_sum_error={n1_sum_error}, max_map_weight={n1_map_max}")

    finite_candidates = np.isfinite(energy[:, :64])
    empty_candidate_rows = int(np.count_nonzero(~finite_candidates.any(axis=1)))
    if empty_candidate_rows:
        raise PolicyLearningError(f"N2 failed: {empty_candidate_rows} rows have no finite candidate energy")

    old_candidate_mass = original[:, :64].sum(axis=1, dtype=np.float64)
    n3_rows = old_candidate_mass >= 1e-6
    old_candidate_normalized = np.zeros_like(original[:, :64], dtype=np.float64)
    old_candidate_normalized[n3_rows] = original[n3_rows, :64] / old_candidate_mass[n3_rows, None]
    n3_max_abs_diff = (float(np.max(np.abs(old_candidate_normalized[n3_rows] -
                                            new_weights[n3_rows, :64])))
                       if np.any(n3_rows) else 0.0)
    n3_pass = n3_max_abs_diff <= 1e-4
    if not n3_pass:
        raise PolicyLearningError(f"N3 failed: max_abs_diff={n3_max_abs_diff}")

    n4_rows = ~map_slot
    n4_max_abs_diff = (float(np.max(np.abs(new_weights[n4_rows] - original[n4_rows])))
                       if np.any(n4_rows) else 0.0)
    n4_pass = n4_max_abs_diff <= 1e-5
    if not n4_pass:
        raise PolicyLearningError(f"N4 failed: max_abs_diff={n4_max_abs_diff}")

    if not np.isfinite(original_sums).all() or np.max(np.abs(original_sums - 1.0)) > 1e-6:
        raise PolicyLearningError("source label weights do not sum to one within 1e-6")
    if not np.isfinite(candidates).all():
        raise PolicyLearningError("candidate_ids contains non-finite values")

    row_trial = np.asarray(rows["row_trial"], dtype=np.int64)[row_index]
    row_trial_ids = np.asarray(rows["trial_names"]).astype(str)
    node_trial_ids = np.asarray(nodes["trial"], dtype=np.int64)
    node_trial_names = np.asarray(nodes["trial_names"]).astype(str)[node_trial_ids]
    name_to_row_trial = {str(name): index for index, name in enumerate(row_trial_ids)}
    try:
        node_row_trial = np.asarray([name_to_row_trial[name] for name in node_trial_names], dtype=np.int64)
    except KeyError as exc:
        raise PolicyLearningError(f"graph trial name is missing from policy rows: {exc}") from exc
    if np.any(row_trial < 0) or np.any(row_trial >= len(row_trial_ids)):
        raise PolicyLearningError("row_trial contains an invalid trial index")

    valid_candidate_ids = (candidates >= 0) & (candidates < len(node_row_trial))
    invalid_active = ~valid_candidate_ids & ((original[:, :64] > 0.0) | (new_weights[:, :64] > 0.0))
    if np.any(invalid_active):
        raise PolicyLearningError("candidate_ids contains an invalid node for a positive-weight slot")
    candidate_trial = np.full(candidates.shape, -1, dtype=np.int64)
    candidate_trial[valid_candidate_ids] = node_row_trial[candidates[valid_candidate_ids]]
    other_trial = valid_candidate_ids & (candidate_trial != row_trial[:, None])
    old_other_mass = np.sum(original[:, :64] * other_trial, axis=1, dtype=np.float64)
    new_other_mass = np.sum(np.asarray(new_weights[:, :64], dtype=np.float64) * other_trial,
                            axis=1, dtype=np.float64)

    mean = np.asarray(cmd_norm["cmd_mean"], dtype=np.float64)
    std = np.asarray(cmd_norm["cmd_std"], dtype=np.float64)
    if mean.shape != (10,) or std.shape != (10,) or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise PolicyLearningError("norm_cmd cmd_mean/cmd_std must be finite 10D arrays")
    if np.any(std[:3] <= 0.0):
        raise PolicyLearningError("norm_cmd positional standard deviations must be positive")

    first_waypoint_delta_mm = np.empty(count, dtype=np.float64)
    for lo in range(0, count, 512):
        hi = min(count, lo + 512)
        position = np.asarray(labels["goals"][lo:hi, :, :3], dtype=np.float64)
        position = position * std[None, None, :3] + mean[None, None, :3]
        original_position = np.einsum("ns,nsd->nd", original[lo:hi], position, optimize=True)
        new_position = np.einsum("ns,nsd->nd", new_weights[lo:hi].astype(np.float64),
                                 position, optimize=True)
        first_waypoint_delta_mm[lo:hi] = np.linalg.norm(original_position - new_position, axis=1) * 1000.0
    phases = np.asarray(rows["phase"], dtype=np.int64)[row_index]

    old_effective = 1.0 / np.sum(np.square(original), axis=1, dtype=np.float64)
    new64 = np.asarray(new_weights, dtype=np.float64)
    new_effective = 1.0 / np.sum(np.square(new64), axis=1, dtype=np.float64)
    old_max_weight = np.max(original, axis=1)
    new_max_weight = np.max(new64, axis=1)
    map_values = original[map_slot, 64]

    return {
        "row_count": int(count),
        "map_slot_fraction": float(map_slot.mean()),
        "original_map_weight_on_map_rows": {
            "p50": float(np.percentile(map_values, 50)) if len(map_values) else None,
            "p90": float(np.percentile(map_values, 90)) if len(map_values) else None,
            "max": float(np.max(map_values)) if len(map_values) else None,
            "count": int(len(map_values)),
        },
        "effective_candidate_count_p50_p90": {
            "original": _percentiles(old_effective), "nomap": _percentiles(new_effective),
        },
        "maximum_weight_p50": {
            "original": float(np.percentile(old_max_weight, 50)),
            "nomap": float(np.percentile(new_max_weight, 50)),
        },
        "other_trial_candidate_weighted_mass_mean": {
            "original": float(old_other_mass.mean()), "nomap": float(new_other_mass.mean()),
        },
        "weighted_first_waypoint_position_delta_mm_by_phase": {
            str(phase): {
                **_percentiles(first_waypoint_delta_mm[phases == phase]),
                "row_count": int(np.count_nonzero(phases == phase)),
            }
            for phase in (0, 1, 2)
        },
        "checks": {
            "N1": {"pass": n1_pass, "max_row_sum_error": n1_sum_error,
                   "max_map_slot_weight": n1_map_max, "finite_nonnegative": n1_finite_nonnegative},
            "N2": {"pass": empty_candidate_rows == 0, "rows_without_finite_candidate": empty_candidate_rows},
            "N3": {"pass": n3_pass, "compared_rows": int(np.count_nonzero(n3_rows)),
                   "skipped_low_candidate_mass_rows": int(count - np.count_nonzero(n3_rows)),
                   "max_abs_diff": n3_max_abs_diff, "threshold": 1e-4},
            "N4": {"pass": n4_pass, "compared_rows": int(np.count_nonzero(n4_rows)),
                   "max_abs_diff": n4_max_abs_diff, "threshold": 1e-5},
        },
    }


def run_labels_cmd_obj_nomap() -> dict:
    if BOOST_DATASET != "gray" or not GC_OBJ_ONLY:
        raise PolicyLearningError("labels_cmd_obj_nomap is only available for combined gray data")
    if not SSD_ROOT.is_mount():
        raise PolicyLearningError(f"SSD is not mounted; refusing to read source labels: {SSD_ROOT}")

    inputs, config, outputs = _training_metadata()
    try:
        LABELS_DIR.resolve().relative_to(DERIVED_ROOT.resolve())
        TRAIN_DIR.resolve().relative_to(DERIVED_ROOT.resolve())
    except ValueError as exc:
        raise PolicyLearningError("nomap outputs must resolve under DERIVED_ROOT") from exc

    started, input_sha, config_sha, done = stage_start(
        LABEL_STAGE, inputs, config, outputs, marker_root=V3_ROOT)
    if done is not None:
        return {"stage": LABEL_STAGE, "skipped": True, **done["result"]}
    marker_path = V3_ROOT / f"{LABEL_STAGE}.done.json"
    if marker_path.exists() or LABELS_DIR.exists():
        raise PolicyLearningError(
            f"{LABEL_STAGE} output exists without a valid completion marker; refusing overwrite: "
            f"{LABELS_DIR}, {marker_path}")

    source_labels = {
        name.removesuffix(".npy"): np.load(SOURCE_LABEL_DIR / name, mmap_mode="r", allow_pickle=False)
        for name in SOURCE_ARRAYS if name != "map_weights.npy"
    }
    count = _check_label_shapes(source_labels)
    new_weights = nomap_weights(source_labels["energy"])
    rows = _load_npz_fields(stages.ROWS, ("row_trial", "trial_names", "phase"))
    nodes = _load_npz_fields(V1_ROOT / "graph_train/nodes.npz", ("trial", "trial_names"))
    with np.load(stages.CMD_MEAN_STD, allow_pickle=False) as norm:
        cmd_norm = {name: norm[name].copy() for name in ("cmd_mean", "cmd_std") if name in norm}
    if len(cmd_norm) != 2:
        raise PolicyLearningError("norm_cmd.npz must contain cmd_mean and cmd_std")

    metrics = _summary_metrics(source_labels, new_weights, rows, nodes, cmd_norm)
    if metrics["row_count"] != count:
        raise PolicyLearningError("label metric row count changed unexpectedly")
    input_hashes, checked_input_sha = stage_hash(inputs)
    if checked_input_sha != input_sha:
        raise PolicyLearningError("source inputs changed while labels_cmd_obj_nomap was being prepared")
    summary = {
        "stage": LABEL_STAGE,
        "source_label_dir": str(SOURCE_LABEL_DIR),
        "settings": config,
        "input_sha256": input_hashes,
        "metrics": metrics,
        "seconds": float(time.perf_counter() - started),
    }

    build_dir = V3_ROOT / f"{LABEL_STAGE}.building.{os.getpid()}"
    if build_dir.exists():
        raise PolicyLearningError(f"staging directory already exists; refusing overwrite: {build_dir}")
    build_dir.mkdir(parents=False, exist_ok=False)
    try:
        for name in COPY_ARRAYS:
            source = SOURCE_LABEL_DIR / name
            shutil.copyfile(source, build_dir / name)
            if sha256_file(source) != sha256_file(build_dir / name):
                raise PolicyLearningError(f"byte-copy SHA-256 mismatch for {name}")
        with (build_dir / "weights.npy").open("xb") as stream:
            np.save(stream, new_weights, allow_pickle=False)
        json_once(build_dir / "summary.json", summary)
        if LABELS_DIR.exists():
            raise PolicyLearningError(f"output appeared during label generation; refusing overwrite: {LABELS_DIR}")
        os.rename(build_dir, LABELS_DIR)
    except Exception:
        # Keep any incomplete staging directory as evidence; the final output remains untouched.
        raise

    final_outputs = [LABELS_DIR / path.name for path in outputs]
    result = finish_stage(LABEL_STAGE, input_sha, config_sha, final_outputs, summary,
                          marker_root=V3_ROOT)
    return {"stage": LABEL_STAGE, **result}


def run_gc_obj_nomap() -> dict:
    if BOOST_DATASET != "gray" or not GC_OBJ_ONLY:
        raise PolicyLearningError("gc_obj_nomap is only available for combined gray data")
    result = stages._train_v3(
        "gc", label_dir=LABELS_DIR, output_dir=TRAIN_DIR,
        stage_name=TRAIN_STAGE,
        label_done_marker=V3_ROOT / f"{LABEL_STAGE}.done.json",
        marker_root=V3_ROOT,
    )
    _verify_no_map_sampling(result)
    return result
