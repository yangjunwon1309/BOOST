from __future__ import annotations

import errno
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Beta

from .common import (
    OUTPUT_ROOT, PolicyLearningError, finish_stage, load_manifest,
    sha256_file, sha256_json, validate_done, write_json_once,
)
from .dataset import ROWS_PATH
from .flow_model import ConditionalFlowVectorField


FLOW_BATCH = 256
FLOW_STEPS = 100_000
FLOW_CHECKPOINTS = (25_000, 50_000, 75_000, 100_000)
FLOW_EVAL_STEPS = 10
FLOW_HIDDEN = 512
FLOW_BLOCKS = 4
FLOW_CONDITION_HIDDEN = 256
PEAK_LR = 3e-4
WARMUP_STEPS = 500


def _output_paths(policy: str) -> list[Path]:
    directory = OUTPUT_ROOT / policy
    return [directory / f"ema_{step}.pt" for step in FLOW_CHECKPOINTS] + [directory / "summary.json"]


def _stage_input_sha(manifest_sha: str, policy: str) -> str:
    paths = [ROWS_PATH, OUTPUT_ROOT / "norm.npz", OUTPUT_ROOT / "split.json"]
    if policy == "gc":
        paths.extend(OUTPUT_ROOT / "labels" / name for name in (
            "states.npy", "zhat.npy", "mprev.npy", "goals.npy", "weights.npy", "source.npy", "summary.json"))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PolicyLearningError(f"{policy} training inputs are missing: {missing}")
    return sha256_json({
        "inputs_manifest_sha256": manifest_sha,
        "artifacts": {str(path): sha256_file(path) for path in paths},
    })


def _learning_rate(step: int) -> float:
    if step < WARMUP_STEPS:
        return PEAK_LR * step / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / (FLOW_STEPS - WARMUP_STEPS)
    return PEAK_LR * 0.5 * (1.0 + math.cos(math.pi * progress))


def _ema_decay(step: int) -> float:
    schedule_step = max(0, step - 1)
    if schedule_step <= 0:
        return 0.0
    return min(0.9999, max(0.0, 1.0 - (1.0 + schedule_step) ** -0.75))


def _write_checkpoint_once(path: Path, state: dict[str, torch.Tensor]) -> str:
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise PolicyLearningError(f"stale checkpoint temporary exists: {temporary}")
    torch.save(state, temporary)
    try:
        os.link(temporary, path)
    except FileExistsError as exc:
        raise PolicyLearningError(f"refusing to overwrite checkpoint: {path}") from exc
    except OSError as exc:
        # exFAT does not support hard links. The temporary file is a sibling,
        # so rename remains an atomic same-filesystem publish operation.
        unsupported_link = {errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP}
        if exc.errno not in unsupported_link:
            raise
        if path.exists():
            raise PolicyLearningError(f"refusing to overwrite checkpoint: {path}") from exc
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return sha256_file(path)


def _checkpoint_trees_equal(expected, actual) -> bool:
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and expected.keys() == actual.keys()
                and all(_checkpoint_trees_equal(expected[key], actual[key]) for key in expected))
    if torch.is_tensor(expected):
        return (torch.is_tensor(actual) and expected.dtype == actual.dtype
                and expected.shape == actual.shape and torch.equal(expected, actual))
    return expected == actual


def _write_checkpoint_verified(path: Path, state: dict[str, torch.Tensor]) -> str:
    digest = _write_checkpoint_once(path, state)
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise PolicyLearningError(f"checkpoint read-back failed: {path}") from exc
    if not _checkpoint_trees_equal(state, saved):
        raise PolicyLearningError(f"checkpoint read-back differs from saved state: {path}")
    return digest


def _checkpoint_write_preflight(directory: Path) -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / f".checkpoint_write_probe_{os.getpid()}_{time.time_ns()}.pt"
    if probe.exists() or probe.with_suffix(probe.suffix + ".tmp").exists():
        raise PolicyLearningError(f"checkpoint preflight path already exists: {probe}")
    state = {"probe": torch.tensor([1.0, -1.0], dtype=torch.float32)}
    try:
        digest = _write_checkpoint_verified(probe, state)
        return {"passed": True, "bytes": probe.stat().st_size, "sha256": digest}
    finally:
        probe.unlink(missing_ok=True)
        probe.with_suffix(probe.suffix + ".tmp").unlink(missing_ok=True)


def _train_config(policy: str, condition_dim: int, action_dim: int) -> dict:
    return {
        "policy": policy, "condition_dim": condition_dim, "action_dim": action_dim,
        "hidden_dim": FLOW_HIDDEN, "condition_hidden_dim": FLOW_CONDITION_HIDDEN,
        "residual_blocks": FLOW_BLOCKS, "flow_time_frequencies": 64,
        "batch_size": FLOW_BATCH, "steps": FLOW_STEPS, "seed": 0,
        "optimizer": "Adam beta=(0.9,0.999) eps=1e-8 no weight decay",
        "learning_rate": {"peak": PEAK_LR, "warmup_steps": WARMUP_STEPS,
                           "schedule": "linear warmup then cosine to zero"},
        "ema": {"power": 0.75, "max_decay": 0.9999},
        "flow_time": "0.999 * (1 - Beta(1.5,1))",
        "sampling": "Euler 10 steps, evaluation epsilon=0",
        "loss": "mean((v(c,(1-t)epsilon+t*y,t) - (y-epsilon))**2)",
        "checkpoints": list(FLOW_CHECKPOINTS),
    }


def run_training(policy: str) -> dict:
    if policy not in ("bc", "gc"):
        raise ValueError(f"unsupported policy training stage: {policy}")
    started = time.perf_counter()
    manifest, manifest_sha = load_manifest()
    input_sha = _stage_input_sha(manifest_sha, policy)
    condition_dim, action_dim = (220, 8) if policy == "bc" else (228, 7)
    config = _train_config(policy, condition_dim, action_dim)
    config_sha = sha256_json(config)
    outputs = _output_paths(policy)
    stage_name = f"{policy}_training"
    if validate_done(stage_name, input_sha, config_sha, outputs):
        from .common import read_json
        done = read_json(OUTPUT_ROOT / f"{stage_name}.done.json")
        return {"stage": stage_name, "skipped": True, **done.get("result", {})}
    if not torch.cuda.is_available():
        raise PolicyLearningError("flow training requires the configured CUDA device")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np_rng = np.random.default_rng(0)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    if policy == "bc":
        with np.load(ROWS_PATH, allow_pickle=False) as data:
            train_mask = data["train_mask"].astype(bool)
            condition_np = data["states"][train_mask].astype(np.float32)
            target_np = data["actions_normalized"][train_mask].astype(np.float32)
        weight_np = None
    else:
        condition_state = np.asarray(np.load(OUTPUT_ROOT / "labels" / "states.npy", mmap_mode="r", allow_pickle=False), dtype=np.float32)
        zhat_np = np.asarray(np.load(OUTPUT_ROOT / "labels" / "zhat.npy", mmap_mode="r", allow_pickle=False), dtype=np.float32)
        mprev_np = np.asarray(np.load(OUTPUT_ROOT / "labels" / "mprev.npy", mmap_mode="r", allow_pickle=False), dtype=np.float32)
        goals_np = np.asarray(np.load(OUTPUT_ROOT / "labels" / "goals.npy", mmap_mode="r", allow_pickle=False), dtype=np.float32)
        weight_np = np.asarray(np.load(OUTPUT_ROOT / "labels" / "weights.npy", mmap_mode="r", allow_pickle=False), dtype=np.float32)
        condition_np = np.concatenate((condition_state, mprev_np[:, None] * zhat_np,
                                       mprev_np[:, None]), axis=1).astype(np.float32)
        target_np = goals_np
        if condition_np.shape[1] != condition_dim or goals_np.shape[1:] != (17, action_dim):
            raise PolicyLearningError(f"GC flow data dimensions differ: {condition_np.shape}, {goals_np.shape}")

    if len(condition_np) == 0 or not np.all(np.isfinite(condition_np)):
        raise PolicyLearningError(f"{policy} flow has empty or non-finite conditions")
    condition = torch.from_numpy(condition_np).to(device=device)
    if policy == "bc":
        target = torch.from_numpy(target_np).to(device=device)
        goal_tensor = None
        weights_cpu = None
    else:
        goal_tensor = torch.from_numpy(target_np).to(device=device)
        target = None
        weights_cpu = weight_np
    model = ConditionalFlowVectorField(condition_dim, action_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    ema = {name: value.detach().clone() for name, value in model.state_dict().items()}
    checkpoints: dict[str, dict[str, torch.Tensor]] = {}
    loss_curve = []
    sampled_map_slot_count = 0
    sampled_target_count = 0
    beta_dist = Beta(torch.tensor(1.5, device=device), torch.tensor(1.0, device=device))
    training_count = len(condition_np)

    for step in range(FLOW_STEPS):
        selected = np_rng.choice(training_count, size=FLOW_BATCH)
        selected_t = torch.as_tensor(selected, dtype=torch.long, device=device)
        batch_condition = condition[selected_t]
        if policy == "bc":
            batch_target = target[selected_t]
        else:
            probabilities = weights_cpu[selected]
            cumulative = np.cumsum(probabilities, axis=1)
            uniform = np_rng.random(FLOW_BATCH)[:, None] * cumulative[:, -1:]
            slots = np.count_nonzero(cumulative <= uniform, axis=1)
            if np.any(slots >= 17):
                raise PolicyLearningError(f"GC categorical slot out of range: {int(slots.max())}")
            sampled_map_slot_count += int(np.count_nonzero(slots == 16))
            sampled_target_count += FLOW_BATCH
            slot_t = torch.as_tensor(slots, dtype=torch.long, device=device)
            batch_target = goal_tensor[selected_t, slot_t]
        noise = torch.randn(batch_target.shape, dtype=batch_target.dtype, device=device)
        beta_value = beta_dist.sample((FLOW_BATCH, 1))
        times = 0.999 * (1.0 - beta_value)
        mixed = (1.0 - times) * noise + times * batch_target
        prediction = model(batch_condition, mixed, times)
        loss = torch.mean((prediction - (batch_target - noise)) ** 2)
        if not torch.isfinite(loss):
            raise PolicyLearningError(f"{policy} flow loss became non-finite at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step)
        optimizer.step()
        decay = _ema_decay(step)
        with torch.no_grad():
            current = model.state_dict()
            for name, value in current.items():
                ema[name].mul_(decay).add_(value, alpha=1.0 - decay)
        completed = step + 1
        if completed % 5000 == 0:
            value = float(loss.detach().cpu())
            loss_curve.append({"step": completed, "mse": value})
            print(f"{policy.upper()}_F step={completed}/{FLOW_STEPS} mse={value:.8g}", flush=True)
        if completed in FLOW_CHECKPOINTS:
            checkpoints[str(completed)] = {name: value.detach().cpu().clone() for name, value in ema.items()}

    output_dir = OUTPUT_ROOT / policy
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_hashes = {}
    for step in FLOW_CHECKPOINTS:
        path = output_dir / f"ema_{step}.pt"
        checkpoint_hashes[str(step)] = _write_checkpoint_once(path, checkpoints[str(step)])
    summary = {
        "stage": stage_name, "policy": policy, "skipped": False,
        "training_rows": int(training_count), "condition_dim": condition_dim,
        "action_dim": action_dim, "steps": FLOW_STEPS,
        "loss_every_5000": loss_curve, "checkpoint_sha256": checkpoint_hashes,
        "sampled_map_slot_fraction": (sampled_map_slot_count / sampled_target_count
                                       if sampled_target_count else None),
        "torch_version": torch.__version__, "device": torch.cuda.get_device_name(device),
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "thread_environment": {name: os.environ.get(name) for name in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "seconds": time.perf_counter() - started,
        "config": config,
    }
    write_json_once(output_dir / "summary.json", summary)
    return finish_stage(stage_name, input_sha, config_sha, outputs, summary)

