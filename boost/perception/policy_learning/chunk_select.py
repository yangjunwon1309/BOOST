"""Compare GC action chunks at matching times in the robot pelvis frame."""

import numpy as np

from .v2_absolute import transform_from_absolute


WAYPOINT_DT_S = 0.2
SPAN_S = 0.8


def chunk_pads(chunk, o_f_tip):
    """Return pad positions in metres for a chunk or batch of chunks."""
    transforms = transform_from_absolute(chunk)
    return transforms[..., :3, 3] + transforms[..., :3, :3] @ o_f_tip


def select_continuous(samples, zero_chunk, prev_chunk, dt_s, o_f_tip):
    """Rank sampled chunks against the accepted chunk, or against the zero-noise chunk."""
    samples = np.asarray(samples)
    if samples.ndim != 3 or samples.shape[1:] != (5, 10) or not len(samples):
        raise ValueError("samples must have shape (N, 5, 10) with N > 0")
    if np.shape(zero_chunk) != (5, 10) or (prev_chunk is not None and np.shape(prev_chunk) != (5, 10)):
        raise ValueError("zero and previous chunks must have shape (5, 10)")
    if not np.isfinite(dt_s):
        raise ValueError("chunk observation interval must be finite")
    offset = np.asarray(o_f_tip, dtype=np.float64)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("pad offset must be a finite three-vector")

    times = WAYPOINT_DT_S * np.arange(5)
    query_times = dt_s + times
    overlap = (np.flatnonzero(query_times <= SPAN_S + 1e-9)
               if prev_chunk is not None and dt_s >= 0 else np.empty(0, dtype=int))
    sample_pads = chunk_pads(samples, offset)
    zero_pads = chunk_pads(zero_chunk, offset)
    if not overlap.size:
        mode = "first"
        errors = sample_pads - zero_pads
        zero_score = None
    else:
        mode = "continuity"
        prev_pads = chunk_pads(prev_chunk, offset)
        reference = np.column_stack([np.interp(query_times[overlap], times, axis) for axis in prev_pads.T])
        errors = sample_pads[:, overlap] - reference
        zero_score = float(1e3 * np.linalg.norm(zero_pads[overlap] - reference, axis=-1).mean())
    scores = 1e3 * np.linalg.norm(errors, axis=-1).mean(axis=1)
    return {
        "index": int(np.argmin(scores)),
        "mode": mode,
        "dt_ms": float(dt_s * 1e3),
        "overlap_k": overlap.tolist(),
        "score_mm": scores.tolist(),
        "J_zero_mm": zero_score,
    }
