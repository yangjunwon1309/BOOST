"""Package trained gray artifacts and check real/runtime equivalence on cached rows."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from boost.perception.dataset_config import ANALYSIS_ROOT, BOOST_DATASET, DATA_ROOT, DERIVED_ROOT
from . import v2_runtime as runtime
from .common import sha256_file
from .gc_v2_inference import CAMERAS, PolicyInference
from .gray_real_bundle import CHECKPOINT_STEPS, bundle_hashes, verify_bundle
from .v2_absolute import transform_from_absolute


THOR_JPEGTRAN = Path("/home/url/data/boost/boost_eval_in/preflight_tools/local/usr/bin/jpegtran")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def equispaced_rows(mask):
    indices = np.flatnonzero(mask)
    if len(indices) < 4:
        raise ValueError("Need at least four rows in each dataset split")
    return indices[(np.arange(4) * 2 + 1) * len(indices) // 8]


def load_row(rows, index, source, alignment, *, head_jpegtran=None):
    trial = str(rows["trial_names"][rows["row_trial"][index]])
    trial_path = source / trial
    entries = runtime._read_image_index(trial_path / "images_index.csv")
    identity = {
        "trial": trial, "global_row": int(index), "source_row": int(rows["row_ids"][index]),
        "exact_training_sequences": {}, "training_image_sha256": {},
    }
    obs = {"proprio": rows["state_raw"][index, 128:]}
    timestamp = rows["row_times_ns"][index:index + 1]
    with np.load(runtime.EMBED_ROOT / f"{trial}.npz", allow_pickle=False) as saved:
        for camera in CAMERAS:
            sequences = saved[f"{camera}_frame_sequence"]
            pooled = saved[f"{camera}_pooled"]
            linked, valid = runtime._link_rows(
                trial_path, timestamp, camera, int(alignment[trial][camera]["offset_ns"]),
                {"sequence": sequences, "features": pooled},
            )
            if not valid[0]:
                raise ValueError(f"No cached training frame for row {index}, {trial}/{camera}")
            sequence = int(linked[0])
            position, = np.flatnonzero(sequences == sequence)
            entry = next(item for item in entries[camera] if int(item["frame_sequence"]) == sequence)
            obs[runtime.OBS_IMAGE_KEYS[camera]] = pooled[position].astype(np.float32)
            identity["exact_training_sequences"][camera] = sequence
            path = trial_path / entry["image_file"]
            if camera == "head" and head_jpegtran is not None:
                upright = subprocess.check_output([
                    head_jpegtran, "-rotate", "180", "-perfect", "-copy", "all", str(path),
                ])
                digest = hashlib.sha256(upright).hexdigest()
            else:
                digest = sha256_file(path)
            identity["training_image_sha256"][camera] = digest
    identity["reference"] = {
        "state": rows["states"][index].tolist(), "proprio": obs["proprio"].tolist(),
        "previous": rows["zhat_raw"][index].tolist(), "valid": bool(rows["mprev"][index]),
    }
    return obs, identity


def check_training_rows(bundle, rows, source, alignment, *, head_jpegtran=None):
    checkpoints = {policy: runtime._load_policy(policy) for policy in ("bc", "gc_abs")}
    step = str(runtime.DEFAULT_CHECKPOINT)
    bc = PolicyInference(bundle, None, step, "bc", device=checkpoints["bc"][1])
    gc = PolicyInference(bundle, None, step, "gc_abs", device=checkpoints["gc_abs"][1])
    results = []
    for index in equispaced_rows(rows["train_mask"]):
        obs, identity = load_row(rows, index, source, alignment, head_jpegtran=head_jpegtran)
        state = gc.state_from_pooled(obs["head_pooled"], obs["right_wrist_pooled"], obs["proprio"])
        previous, valid = rows["zhat_raw"][index], rows["mprev"][index]
        action = bc.predict(state, previous, valid)
        goal = transform_from_absolute(gc.predict(state, previous, valid))
        runtime_goal = runtime.gc_abs_act(obs, {
            "q_now29": rows["q29"][index], "current_command_arm": rows["arm_command"][index],
            "zhat_raw": previous, "mprev": valid,
        }, "raw")["T_goal"]
        maximum = {
            "state_max_abs": float(np.max(np.abs(state - rows["states"][index]))),
            "bc_max_abs": float(np.max(np.abs(action - runtime.bc_act(obs, "raw")))),
            "gc_abs_transform_max_abs": float(np.max(np.abs(goal - runtime_goal))),
        }
        results.append({"trial": identity["trial"], "global_row": int(index), **maximum})
    print(json.dumps({"R1_R2": results}, indent=2, allow_nan=False), flush=True)
    if any(record[key] > limit for record in results for key, limit in (
            ("state_max_abs", 1e-5), ("bc_max_abs", 1e-5), ("gc_abs_transform_max_abs", 1e-6))):
        raise ValueError("Gray training state or policy equivalence check failed")


def make_bundle(args, bundle, *, head_jpegtran=None):
    graph = args.derived_root / "img_graph_theia_t"
    runtime.POLICY_ROOT = args.derived_root / "policy_v2"
    runtime.NORM_PATH = runtime.POLICY_ROOT / "norm.npz"
    runtime.GRAPH_ROOT = graph
    runtime.PCA_ROOT = graph / "graph"
    runtime.EMBED_ROOT = graph / "emb"
    rows_path = runtime.POLICY_ROOT / "data/rows.npz"
    copies = [runtime.NORM_PATH]
    copies.extend(runtime.POLICY_ROOT / policy / f"ema_{step}.pt"
                  for policy in ("bc", "gc_abs") for step in CHECKPOINT_STEPS)
    pca = [runtime.PCA_ROOT / f"pca_{camera}.npz" for camera in CAMERAS]
    alignment_path = runtime.PCA_ROOT / "time_align.json"
    missing = [path for path in (*copies, *pca, args.theta_summary, rows_path, alignment_path,
                                  runtime.PCA_ROOT / "nodes.npz") if not path.is_file()]
    if missing:
        raise FileNotFoundError("Gray training inputs missing:\n" + "\n".join(map(str, missing)))
    for path in copies:
        target = bundle / "policy_v2" / path.relative_to(runtime.POLICY_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    (bundle / "pca").mkdir()
    for path in pca:
        shutil.copyfile(path, bundle / "pca" / path.name)
    centers = runtime._projection_centers()
    # Preserve the graph component indices used by PolicyInference.
    blocks = np.zeros((5, 64), dtype=np.float32)
    blocks[2], blocks[4] = (centers[camera] for camera in CAMERAS)
    np.savez(bundle / "pca/features_mu_sigma.npz", mu=blocks.ravel(), component_dims=np.full(5, 64))
    summary = json.loads(args.theta_summary.read_text())
    theta = [trial["arms"]["right"]["theta"] for trial in summary["per_trial"].values()
             if trial["arms"]["right"]["theta"] is not None]
    if not theta or not np.isfinite(theta).all():
        raise ValueError(f"No finite right Dex1 thresholds in {args.theta_summary}")
    write_json(bundle / "real_config.json", {
        "dataset": "gray", "grip_close_threshold_rad": float(np.median(theta)),
        "theta_source": str(args.theta_summary.resolve()),
    })
    alignment = json.loads(alignment_path.read_text())["per_trial"]
    needed = ("train_mask", "states", "state_raw", "row_trial", "row_ids", "row_times_ns",
              "trial_names", "q29", "arm_command", "zhat_raw", "mprev")
    with np.load(rows_path, allow_pickle=False) as saved:
        rows = {key: saved[key] for key in needed}
    selected = []
    for pair, index in enumerate(equispaced_rows(~rows["train_mask"].astype(bool)), start=1):
        _, identity = load_row(rows, index, args.source_data, alignment, head_jpegtran=head_jpegtran)
        selected.append({"pair": pair, **identity})
    write_json(bundle / "identity.json", {"rows": selected})
    check_training_rows(bundle, rows, args.source_data, alignment, head_jpegtran=head_jpegtran)
    write_json(bundle / "manifest.json", {"sha256": bundle_hashes(bundle)})
    verify_bundle(bundle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derived-root", type=Path, default=DERIVED_ROOT)
    parser.add_argument("--source-data", type=Path, default=DATA_ROOT)
    parser.add_argument("--theta-summary", type=Path, default=ANALYSIS_ROOT / "grasp_rule/summary.json")
    parser.add_argument("--output", type=Path, default=Path("/media/yjw/Extreme SSD/boost_eval_in_gray"))
    parser.add_argument("--head-source", choices=("rotated", "original"), default="rotated")
    parser.add_argument("--jpegtran", type=Path, default=Path(shutil.which("jpegtran") or THOR_JPEGTRAN))
    args = parser.parse_args()
    if BOOST_DATASET != "gray":
        parser.error("set BOOST_DATASET=gray")
    if args.output.exists():
        threshold = verify_bundle(args.output)
        print(f"Verified existing gray bundle {args.output} (theta={threshold:.6f} rad)")
        return
    if not args.output.parent.is_dir():
        parser.error(f"output parent directory is missing: {args.output.parent}")
    head_jpegtran = args.jpegtran.resolve() if args.head_source == "original" else None
    if head_jpegtran is not None and shutil.which(str(head_jpegtran)) is None:
        parser.error(f"jpegtran is missing or not executable: {head_jpegtran}")
    with TemporaryDirectory(prefix=".boost_eval_in_gray-", dir=args.output.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        make_bundle(args, bundle, head_jpegtran=head_jpegtran)
        bundle.rename(args.output)
    print(f"Saved and verified gray bundle {args.output}")


if __name__ == "__main__":
    main()
