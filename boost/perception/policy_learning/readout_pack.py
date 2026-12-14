from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from boost.perception.dataset_config import ANALYSIS_ROOT, GC_OBJ_ONLY
from boost.perception.policy_learning.common import PolicyLearningError, sha256_file
from boost.perception.policy_learning.dual_nolw import ALIGN_ROOT
from boost.perception.policy_learning.tcn_variant_report import _progress_rows
from boost.perception.policy_learning.v2_absolute import rotation6_to_matrix
from boost.perception.policy_learning.v3_common import V1_ROOT, V2_ROOT, V3_ROOT, finish_stage, stage_start


READOUT_DIR = V3_ROOT / "readout"
V1_ROWS = V1_ROOT / "data/rows.npz"
V2_ROWS = V2_ROOT / "data/rows.npz"
V1_ALIGN = ALIGN_ROOT / "features_rows.npy"
ALIGN_NORM = ALIGN_ROOT / "normalization.npz"
ALIGN_CHECKPOINT = ALIGN_ROOT / "checkpoints/step_20000.pt"
CMD_TARGETS = V3_ROOT / "cmd_targets.npz"
ALIGN_REF = V3_ROOT / "align_ref_v2.json"
CHECK_V3 = V3_ROOT / "check_v3/summary.json"
CHECK_GC_OBJ = ANALYSIS_ROOT / "policy_v3_gc_obj/check_gc_obj/summary.json"
V3_REAL_REF = V3_ROOT / "diag/real_ref.npz"
GC_OBJ_ROOT = (V3_ROOT / "gc_obj" if GC_OBJ_ONLY
               else ANALYSIS_ROOT / "policy_v3_gc_obj/gc_obj")
GC_OBJ_H = GC_OBJ_ROOT / "real_ref_h_gc_100000.npz"
CHECKPOINTS = ({"gc_obj": GC_OBJ_ROOT / "ema_100000.pt"} if GC_OBJ_ONLY else {
    "bc_v3": V3_ROOT / "bc/ema_100000.pt",
    "gc_v3": V3_ROOT / "gc/ema_100000.pt",
    "gc_obj": GC_OBJ_ROOT / "ema_100000.pt",
})


def _npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name].copy() for name in saved.files}


def _keys(trial_names: np.ndarray, row_trial: np.ndarray, row_ids: np.ndarray) -> list[tuple[str, int]]:
    names = np.asarray(trial_names).astype(str)
    ids = np.asarray(row_trial, dtype=np.int64)
    rows = np.asarray(row_ids, dtype=np.int64)
    if ids.shape != rows.shape or np.any(ids < 0) or np.any(ids >= len(names)):
        raise PolicyLearningError("readout pack row-to-trial mapping is invalid")
    result = [(str(names[trial]), int(row)) for trial, row in zip(ids, rows, strict=True)]
    if len(result) != len(set(result)):
        raise PolicyLearningError("readout pack contains duplicate (trial,row_id) keys")
    return result


def _align_to_v2(source: np.ndarray, source_keys: list[tuple[str, int]],
                 target_keys: list[tuple[str, int]], *, width: int,
                 name: str) -> tuple[np.ndarray, int]:
    value = np.asarray(source, dtype=np.float32)
    if value.shape != (len(source_keys), width):
        raise PolicyLearningError(f"{name} source feature shape differs: {value.shape}")
    if not np.isfinite(value).all():
        raise PolicyLearningError(f"{name} source contains non-finite values")
    lookup = {key: index for index, key in enumerate(source_keys)}
    result = np.full((len(target_keys), width), np.nan, dtype=np.float32)
    missing = 0
    for target_index, key in enumerate(target_keys):
        source_index = lookup.get(key)
        if source_index is None:
            missing += 1
        else:
            result[target_index] = value[source_index]
    if not np.isfinite(result[np.isfinite(result).all(axis=1)]).all():
        raise PolicyLearningError(f"{name} contains non-finite aligned rows")
    return result, missing


def _h_reference(source_path: Path, source_h: str, target_keys: list[tuple[str, int]],
                 *, policy: str, checkpoint: Path) -> tuple[Path, np.ndarray, int]:
    with np.load(source_path, allow_pickle=False) as saved:
        source_keys = [(str(trial), int(row)) for trial, row in
                       zip(saved["trial"], saved["row"], strict=True)]
        h, missing = _align_to_v2(saved[source_h], source_keys, target_keys,
                                  width=128, name=f"{policy} h reference")
    digest = sha256_file(checkpoint)
    relative = Path("h_ref") / f"{digest[:12]}.npz"
    return relative, h, missing


def _build_common(*, gc_obj_only: bool = False) -> tuple[dict[str, np.ndarray], dict]:
    v1 = _npz(V1_ROWS)
    v2 = _npz(V2_ROWS)
    cmd = _npz(CMD_TARGETS)
    align_doc = json.loads(ALIGN_REF.read_text(encoding="utf-8"))
    check_path = CHECK_GC_OBJ if gc_obj_only else CHECK_V3
    check = json.loads(check_path.read_text(encoding="utf-8"))
    target_keys = _keys(v2["trial_names"], v2["row_trial"], v2["row_ids"])
    v1_keys = _keys(v1["trial_names"], v1["row_trial"], v1["row_ids"])
    v1_u, _, _ = _progress_rows(v1)
    u, missing_u = _align_to_v2(v1_u[:, None], v1_keys, target_keys,
                                width=1, name="progress u")
    align, missing_align = _align_to_v2(np.load(V1_ALIGN, mmap_mode="r", allow_pickle=False),
                                        v1_keys, target_keys, width=128, name="align features")
    u = u[:, 0].astype(np.float64)
    row_count = len(target_keys)
    if (cmd["chunks"].shape != (row_count, 5, 10)
            or len(v2["hand_p"]) != row_count or len(v2["hand_r6"]) != row_count):
        raise PolicyLearningError("readout pack V2 rows and command chunk counts differ")
    if cmd.get("future_indices", np.empty(0)).shape != (row_count,):
        raise PolicyLearningError("readout pack command future-index shape differs from V2 rows")
    row_lookup = {(int(trial), int(row)): index for index, (trial, row) in enumerate(
        zip(v2["row_trial"], v2["row_ids"], strict=True)
    )}
    expected_future = np.asarray([
        row_lookup.get((int(trial), int(row) + 5), -1)
        for trial, row in zip(v2["row_trial"], v2["row_ids"], strict=True)
    ], dtype=np.int64)
    if not np.array_equal(np.asarray(cmd["future_indices"], dtype=np.int64), expected_future):
        raise PolicyLearningError("command targets are not aligned to the V2 (trial,row_id) order")
    offset = np.asarray(align_doc["o_f_tip"], dtype=np.float64)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise PolicyLearningError("align_ref_v2 o_f_tip is invalid")
    hand_rotation = rotation6_to_matrix(np.asarray(v2["hand_r6"], dtype=np.float64))
    pad_meas = np.asarray(v2["hand_p"], dtype=np.float64) + np.einsum(
        "nij,j->ni", hand_rotation, offset,
    )
    command_rotation = rotation6_to_matrix(np.asarray(cmd["chunks"][..., 3:9], dtype=np.float64))
    pad_cmd = np.asarray(cmd["chunks"][..., :3], dtype=np.float64) + np.einsum(
        "ntij,j->nti", command_rotation, offset,
    )
    names = np.asarray(v2["trial_names"]).astype(str)
    g_tip = np.full((len(names), 3), np.nan, dtype=np.float32)
    align_trials = {str(item["trial"]): item for item in align_doc.get("trials", [])}
    for trial_id, name in enumerate(names):
        item = align_trials.get(str(name))
        point = None if item is None else item.get("g_tip")
        if point is not None:
            value = np.asarray(point, dtype=np.float64)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise PolicyLearningError(f"invalid align_ref_v2 g_tip for {name}")
            g_tip[trial_id] = value.astype(np.float32)
    t_grasp = np.full(len(names), -1, dtype=np.int64)
    for trial_id in range(len(names)):
        first = np.flatnonzero((v2["row_trial"] == trial_id) & (v2["phase"] == 1))
        if len(first):
            t_grasp[trial_id] = int(v2["row_times_ns"][first[0]])
    g_key = "g_tip" if "g_tip" in align_doc.get("statistics", {}) else "g"
    g_median = np.asarray([
        align_doc["statistics"][g_key][axis]["median"] for axis in ("x", "y", "z")
    ], dtype=np.float32)
    theta = float(check["theta_rad"])
    common = {
        "trial": np.asarray(v2["row_trial"], dtype=np.int32),
        "trial_names": names,
        "row_id": np.asarray(v2["row_ids"], dtype=np.int64),
        "time_ns": np.asarray(v2["row_times_ns"], dtype=np.int64),
        "phase": np.asarray(v2["phase"], dtype=np.uint8),
        "u": u,
        "align": align.astype(np.float32),
        "pad_meas": pad_meas.astype(np.float32),
        "pad_cmd": pad_cmd.astype(np.float32),
        "grip_cmd": np.asarray(cmd["chunks"][..., 9], dtype=np.float32),
        "g_tip": g_tip,
        "t_grasp": t_grasp,
        "o_f_tip": offset.astype(np.float32),
        "theta": np.asarray(theta, dtype=np.float32),
        "g_median": g_median,
    }
    report = {
        "v2_row_count": int(row_count), "trial_count": int(len(names)),
        "missing_v1_u_rows": int(missing_u), "missing_v1_align_rows": int(missing_align),
        "missing_g_tip_trials": int(np.count_nonzero(~np.isfinite(g_tip).all(axis=1))),
        "theta_rad": theta, "g_median": g_median.astype(float).tolist(),
        "o_f_tip": offset.astype(float).tolist(),
    }
    return common, report


def _write_npz(path: Path, **arrays) -> None:
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _readout_stage_spec() -> tuple[list[Path], dict, dict[str, Path], list[Path]]:
    if GC_OBJ_ONLY:
        input_paths = [V1_ROWS, V2_ROWS, V1_ALIGN, ALIGN_NORM, ALIGN_CHECKPOINT,
                       CMD_TARGETS, ALIGN_REF, CHECK_GC_OBJ, GC_OBJ_H, *CHECKPOINTS.values()]
    else:
        input_paths = [V1_ROWS, V2_ROWS, V1_ALIGN, ALIGN_NORM, ALIGN_CHECKPOINT,
                       CMD_TARGETS, ALIGN_REF, CHECK_V3, V3_REAL_REF, GC_OBJ_H,
                       *CHECKPOINTS.values()]
    h_relative = {
        name: Path("h_ref") / f"{sha256_file(checkpoint)[:12]}.npz"
        for name, checkpoint in CHECKPOINTS.items()
    }
    output_paths = [READOUT_DIR / "common.npz", READOUT_DIR / "align_head.pt",
                    READOUT_DIR / "align_norm.npz", READOUT_DIR / "manifest.json",
                    *(READOUT_DIR / relative for relative in h_relative.values())]
    config = {
        "stage": "readout_pack", "row_order": "policy_v2/data/rows.npz",
        "join_key": "(trial_name,row_id)", "neighbors": "20; one row per trial",
        "policies": {name: str(path) for name, path in CHECKPOINTS.items()},
        "align_model": str(ALIGN_CHECKPOINT), "output_dir": str(READOUT_DIR),
    }
    if GC_OBJ_ONLY:
        config["mode"] = "gc_obj_only"
    return input_paths, config, h_relative, output_paths


def run_readout_pack() -> dict:
    if not Path("/media/yjw/Extreme SSD").is_mount():
        raise PolicyLearningError("gray analysis SSD is not mounted; readout pack requires its GC-obj inputs")
    input_paths, config, h_relative, output_paths = _readout_stage_spec()
    started, input_sha, config_sha, done = stage_start("readout_pack", input_paths, config, output_paths)
    if done is not None:
        return {"stage": "readout_pack", "skipped": True, **done["result"]}

    common, summary = _build_common(gc_obj_only=GC_OBJ_ONLY)
    target_keys = _keys(common["trial_names"], common["trial"], common["row_id"])
    references = {}
    missing_h = {}
    if GC_OBJ_ONLY:
        relative, value, missing = _h_reference(
            GC_OBJ_H, "h_gc", target_keys, policy="gc_v3", checkpoint=CHECKPOINTS["gc_obj"],
        )
        references["gc_obj"] = (relative, value, CHECKPOINTS["gc_obj"], "gc_v3")
        missing_h["gc_obj"] = missing
    else:
        for name in ("bc_v3", "gc_v3"):
            relative, value, missing = _h_reference(
                V3_REAL_REF, "h_bc" if name == "bc_v3" else "h_gc", target_keys,
                policy=name, checkpoint=CHECKPOINTS[name],
            )
            references[name] = (relative, value, CHECKPOINTS[name], name)
            missing_h[name] = missing
        relative, value, missing = _h_reference(
            GC_OBJ_H, "h_gc", target_keys, policy="gc_v3", checkpoint=CHECKPOINTS["gc_obj"],
        )
        references["gc_obj"] = (relative, value, CHECKPOINTS["gc_obj"], "gc_obj")
        missing_h["gc_obj"] = missing
    if len({str(item[0]) for item in references.values()}) != len(references):
        raise PolicyLearningError("checkpoint SHA256 prefixes collide in readout h_ref names")
    summary["missing_h_rows"] = missing_h

    building = READOUT_DIR.with_name(f"readout.building.{os.getpid()}")
    building.mkdir(parents=True, exist_ok=False)
    try:
        _write_npz(building / "common.npz", **common)
        # The alignment checkpoint is trusted local training output; only the
        # AlignNoLeftHead state_dict is copied into the runtime pack.
        align_checkpoint = torch.load(ALIGN_CHECKPOINT, map_location="cpu", weights_only=False)
        with (building / "align_head.pt").open("xb") as stream:
            torch.save(align_checkpoint["model"], stream)
        _write_npz(building / "align_norm.npz", **_npz(ALIGN_NORM))
        for name, (relative, value, checkpoint, policy_name) in references.items():
            path = building / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                np.savez(stream, h=value.astype(np.float32), policy=np.asarray(policy_name),
                         checkpoint_name=np.asarray(checkpoint.name),
                         checkpoint_sha256=np.asarray(sha256_file(checkpoint)))
        manifest = {
            path.relative_to(building).as_posix(): sha256_file(path)
            for path in sorted(building.rglob("*")) if path.is_file()
        }
        _write_json(building / "manifest.json", manifest)
        if READOUT_DIR.exists():
            raise PolicyLearningError(f"refusing to replace existing readout pack: {READOUT_DIR}")
        os.replace(building, READOUT_DIR)
    except Exception:
        for path in sorted(building.rglob("*"), reverse=True):
            if path.is_file() or path.is_symlink():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        if building.exists():
            building.rmdir()
        raise
    result = {
        "stage": "readout_pack", **summary,
        "files": {path.relative_to(READOUT_DIR).as_posix(): sha256_file(path)
                  for path in sorted(READOUT_DIR.rglob("*")) if path.is_file()},
        "seconds": __import__("time").perf_counter() - started,
    }
    return finish_stage("readout_pack", input_sha, config_sha, output_paths, result)
