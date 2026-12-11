from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .common import sha256_file


CHECKPOINT_STEPS = (25_000, 50_000, 75_000, 100_000)
REQUIRED = (
    "policy_v3/norm_cmd.npz", "policy_v2/norm.npz", "pca/pca_right_wrist.npz",
    "pca/features_mu_sigma.npz", "real_config.json", "identity.json",
    *(f"policy_v3/{policy}/ema_{step}.pt" for policy in ("bc", "gc") for step in CHECKPOINT_STEPS),
)


def _payload_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in ("manifest.json", "manifest.sha256")
    }


def write_manifest(root: Path) -> None:
    payload = _payload_hashes(root)
    (root / "manifest.json").write_text(
        json.dumps({"sha256": payload}, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    lines = []
    for relative, digest in sorted({**payload, "manifest.json": sha256_file(root / "manifest.json")}.items()):
        lines.append(f"{digest}  {relative}")
    (root / "manifest.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_bundle(root: str | Path) -> float:
    root = Path(root)
    missing = [relative for relative in REQUIRED if not (root / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"Gray v3 real bundle at {root} is missing: {', '.join(missing)}")
    if not (root / "models/theia-base").is_dir():
        raise FileNotFoundError("Gray v3 bundle has no models/theia-base directory")
    metadata = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    expected = metadata.get("sha256")
    actual = _payload_hashes(root)
    if actual != expected:
        bad = [key for key in sorted(actual.keys() | expected.keys()) if actual.get(key) != expected.get(key)]
        raise ValueError(f"Gray v3 bundle SHA256 mismatch: {', '.join(bad[:20])}")
    sums = {}
    for line in (root / "manifest.sha256").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        sums[relative] = digest
    check = {**actual, "manifest.json": sha256_file(root / "manifest.json")}
    if sums != check:
        bad = [key for key in sorted(sums.keys() | check.keys()) if sums.get(key) != check.get(key)]
        raise ValueError(f"Gray v3 manifest.sha256 mismatch: {', '.join(bad[:20])}")
    config = json.loads((root / "real_config.json").read_text(encoding="utf-8"))
    threshold = float(config["grip_close_threshold_rad"])
    if config.get("dataset") != "gray" or not 0.0 < threshold < 5.4:
        raise ValueError("Invalid gray v3 real_config.json")
    return threshold
