from __future__ import annotations

import os
import time

import numpy as np
import torch
from torch.distributions import Beta

from .common import PolicyLearningError, sha256_json, write_json_once
from .flow_model import ConditionalFlowVectorField
from .training import (
    FLOW_BATCH, FLOW_CHECKPOINTS, FLOW_STEPS, _ema_decay, _learning_rate,
    _write_checkpoint_once,
)
from .v2_common import V2_ROOT, finish_stage, stage_hash, validate_stage
from .v2_dataset import NORM_PATH, ROWS_PATH


def run_v2_gc_abs_training(variant: str = "base") -> dict:
    if variant not in ("base", "fullE"):
        raise PolicyLearningError(f"unknown absolute GC training variant: {variant}")
    started = time.perf_counter()
    labels_name = "labels_abs" if variant == "base" else "labels_abs_fullE"
    stage_name = "gc_abs" if variant == "base" else "gc_abs_fullE"
    labels_dir = V2_ROOT / labels_name
    output = V2_ROOT / stage_name
    input_paths = [
        ROWS_PATH, NORM_PATH, V2_ROOT / "state.done.json",
        *(labels_dir / name for name in (
            "states.npy", "zhat.npy", "mprev.npy", "goals.npy", "weights.npy", "summary.json",
        )),
        V2_ROOT / f"{labels_name}.done.json",
    ]
    input_hashes, input_sha = stage_hash(input_paths)
    config = {
        "policy": "gc_abs", "condition_dim": 164, "action_dim": 10,
        "hidden_dim": 512, "condition_hidden_dim": 256, "residual_blocks": 4,
        "time_frequencies": 64, "batch_size": FLOW_BATCH, "steps": FLOW_STEPS,
        "seed": 0, "optimizer": "Adam beta=(0.9,0.999) eps=1e-8 no weight decay",
        "learning_rate": "linear warmup 500 steps at 3e-4 then cosine to zero",
        "ema": "power 0.75; max decay 0.9999", "checkpoints": list(FLOW_CHECKPOINTS),
        "sampling": "Beta(1.5,1), t=0.999*(1-beta); Euler 10-step epsilon=0 at inference",
        "loss": "mean((v(c,(1-t)*epsilon+t*y,t) - (y-epsilon))**2)",
        "target_sampling": "stored labels_abs categorical weights over 64 candidates plus optional MAP slot",
    }
    if variant == "fullE":
        config["labels"] = "labels_abs_fullE"
    config_sha = sha256_json(config)
    outputs = [output / f"ema_{step}.pt" for step in FLOW_CHECKPOINTS] + [output / "summary.json"]
    done = validate_stage(stage_name, input_sha, config_sha, outputs)
    if done is not None:
        return {**done["result"], "stage": stage_name, "skipped": True}
    if not torch.cuda.is_available():
        raise PolicyLearningError("GC absolute flow training requires CUDA")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np_rng = np.random.default_rng(0)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    condition_state = np.asarray(np.load(labels_dir / "states.npy", mmap_mode="r", allow_pickle=False), dtype=np.float32)
    zhat = np.asarray(np.load(labels_dir / "zhat.npy", mmap_mode="r", allow_pickle=False), dtype=np.float32)
    mprev = np.asarray(np.load(labels_dir / "mprev.npy", mmap_mode="r", allow_pickle=False), dtype=np.float32)
    goals = np.array(np.load(labels_dir / "goals.npy", mmap_mode="r", allow_pickle=False),
                      dtype=np.float32, copy=True)
    weights = np.array(np.load(labels_dir / "weights.npy", mmap_mode="r", allow_pickle=False),
                       dtype=np.float32, copy=True)
    condition_np = np.concatenate((condition_state, mprev[:, None] * zhat, mprev[:, None]), axis=1).astype(np.float32)
    if condition_np.shape != (len(condition_state), 164) or goals.shape != (len(condition_state), 65, 10):
        raise PolicyLearningError(f"GC abs condition/goal shapes differ: {condition_np.shape}, {goals.shape}")
    if weights.shape != (len(condition_state), 65):
        raise PolicyLearningError(f"GC v2 label weight shape differs: {weights.shape}")
    if not all(np.all(np.isfinite(value)) for value in (condition_np, goals, weights)):
        raise PolicyLearningError("GC abs training input contains non-finite values")
    if not np.all(np.abs(weights.sum(axis=1) - 1.0) <= 1e-6):
        raise PolicyLearningError("GC abs categorical weights do not sum to one")
    condition = torch.from_numpy(condition_np).to(device=device)
    goal_tensor = torch.from_numpy(goals).to(device=device)
    model = ConditionalFlowVectorField(164, 10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    ema = {name: value.detach().clone() for name, value in model.state_dict().items()}
    checkpoints: dict[str, dict[str, torch.Tensor]] = {}
    loss_curve = []
    sampled_map_count = 0
    sampled_count = 0
    beta_dist = Beta(torch.tensor(1.5, device=device), torch.tensor(1.0, device=device))
    training_count = len(condition_np)
    for step in range(FLOW_STEPS):
        selected = np_rng.choice(training_count, size=FLOW_BATCH)
        selected_t = torch.as_tensor(selected, dtype=torch.long, device=device)
        probabilities = weights[selected]
        cumulative = np.cumsum(probabilities, axis=1)
        uniform = np_rng.random(FLOW_BATCH)[:, None] * cumulative[:, -1:]
        slots = np.count_nonzero(cumulative <= uniform, axis=1)
        if np.any(slots >= 65):
            raise PolicyLearningError(f"GC abs categorical target slot out of range: {int(slots.max())}")
        sampled_map_count += int(np.count_nonzero(slots == 64))
        sampled_count += FLOW_BATCH
        slot_t = torch.as_tensor(slots, dtype=torch.long, device=device)
        batch_target = goal_tensor[selected_t, slot_t]
        noise = torch.randn(batch_target.shape, dtype=batch_target.dtype, device=device)
        beta_value = beta_dist.sample((FLOW_BATCH, 1))
        times = 0.999 * (1.0 - beta_value)
        mixed = (1.0 - times) * noise + times * batch_target
        prediction = model(condition[selected_t], mixed, times)
        loss = torch.mean((prediction - (batch_target - noise)) ** 2)
        if not torch.isfinite(loss):
            raise PolicyLearningError(f"GC abs flow loss became non-finite at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step)
        optimizer.step()
        decay = _ema_decay(step)
        with torch.no_grad():
            for name, value in model.state_dict().items():
                ema[name].mul_(decay).add_(value, alpha=1.0 - decay)
        completed = step + 1
        if completed % 5000 == 0:
            loss_value = float(loss.detach().cpu())
            loss_curve.append({"step": completed, "mse": loss_value})
            print(f"GC_V2 step={completed}/{FLOW_STEPS} mse={loss_value:.8g}", flush=True)
        if completed in FLOW_CHECKPOINTS:
            checkpoints[str(completed)] = {name: value.detach().cpu().clone() for name, value in ema.items()}
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_hashes = {
        str(step): _write_checkpoint_once(output / f"ema_{step}.pt", checkpoints[str(step)])
        for step in FLOW_CHECKPOINTS
    }
    summary = {
        "stage": stage_name, "policy": stage_name, "skipped": False,
        **({"labels": labels_name} if variant == "fullE" else {}),
        "training_rows": int(training_count), "condition_dim": 164, "action_dim": 10,
        "steps": FLOW_STEPS, "loss_every_5000": loss_curve,
        "sampled_map_slot_fraction": sampled_map_count / sampled_count,
        "checkpoint_sha256": checkpoint_hashes,
        "torch_version": torch.__version__, "device": torch.cuda.get_device_name(device),
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "thread_environment": {name: os.environ.get(name) for name in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "seconds": time.perf_counter() - started, "config": config,
    }
    write_json_once(output / "summary.json", summary)
    return finish_stage(stage_name, input_sha, config_sha, outputs, summary)
