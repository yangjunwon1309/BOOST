"""Small multipart JSON/float64 protocol for the GC walk simulator."""

from __future__ import annotations

import json
from typing import Any

import numpy as np


def encode_message(payload: dict[str, Any], arrays: dict[str, np.ndarray] | None = None) -> list[bytes]:
    body = dict(payload)
    frames: list[bytes] = []
    descriptions = []
    for name, value in (arrays or {}).items():
        array = np.asarray(value, dtype="<f8", order="C")
        descriptions.append({"name": str(name), "shape": list(array.shape)})
        frames.append(array.tobytes(order="C"))
    body["arrays"] = descriptions
    return [json.dumps(body, separators=(",", ":"), allow_nan=False).encode("utf-8"), *frames]


def decode_message(frames: list[bytes]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if not frames:
        raise ValueError("multipart message has no JSON header")
    payload = json.loads(frames[0].decode("utf-8"))
    descriptions = payload.pop("arrays", [])
    if len(frames) != len(descriptions) + 1:
        raise ValueError("multipart array frame count does not match JSON header")
    arrays: dict[str, np.ndarray] = {}
    for description, raw in zip(descriptions, frames[1:]):
        name = str(description["name"])
        shape = tuple(int(value) for value in description["shape"])
        expected = int(np.prod(shape, dtype=np.int64)) * np.dtype("<f8").itemsize
        if len(raw) != expected:
            raise ValueError(f"array {name!r} has {len(raw)} bytes; expected {expected}")
        arrays[name] = np.frombuffer(raw, dtype="<f8").reshape(shape).copy()
    return payload, arrays
