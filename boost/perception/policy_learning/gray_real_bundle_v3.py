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


def _is_runtime_cache_file(relative: str) -> bool:
    """Return whether a bundle path is Python bytecode created at import time."""
    return "__pycache__" in Path(relative).parts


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
    config_path = root / "real_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Gray v3 real bundle at {root} is missing: real_config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    policies = config.get("policies")
    if policies is None:
        required = REQUIRED
    else:
        if (not isinstance(policies, list) or not policies or len(policies) != len(set(policies))
                or any(policy not in ("bc", "gc") for policy in policies)):
            raise ValueError("Invalid policies in gray v3 real_config.json")
        required = (
            "policy_v3/norm_cmd.npz", "policy_v2/norm.npz", "pca/pca_right_wrist.npz",
            "pca/features_mu_sigma.npz", "real_config.json", "identity.json",
            *(f"policy_v3/{policy}/ema_{step}.pt"
              for policy in policies for step in CHECKPOINT_STEPS),
        )
    missing = [relative for relative in required if not (root / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"Gray v3 real bundle at {root} is missing: {', '.join(missing)}")
    if not (root / "models/theia-base").is_dir():
        raise FileNotFoundError("Gray v3 bundle has no models/theia-base directory")
    metadata = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    expected = metadata.get("sha256")
    actual = _payload_hashes(root)
    # Keep checking every stable file recorded by the bundle manifest.  Ignore
    # Python bytecode and only unmanifested additions beneath the bundled HF
    # module cache, which Transformers may materialize during local inference.
    expected_stable = {key: value for key, value in expected.items()
                       if not _is_runtime_cache_file(key)}
    actual_stable = {key: value for key, value in actual.items()
                     if not _is_runtime_cache_file(key)
                     and (key in expected or not key.startswith("hf_modules_extra/"))}
    if actual_stable != expected_stable:
        bad = [key for key in sorted(actual_stable.keys() | expected_stable.keys())
               if actual_stable.get(key) != expected_stable.get(key)]
        raise ValueError(f"Gray v3 bundle SHA256 mismatch: {', '.join(bad[:20])}")
    sums = {}
    for line in (root / "manifest.sha256").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        sums[relative] = digest
    sums_stable = {key: value for key, value in sums.items()
                   if not _is_runtime_cache_file(key)}
    check = {**actual_stable, "manifest.json": sha256_file(root / "manifest.json")}
    if sums_stable != check:
        bad = [key for key in sorted(sums_stable.keys() | check.keys())
               if sums_stable.get(key) != check.get(key)]
        raise ValueError(f"Gray v3 manifest.sha256 mismatch: {', '.join(bad[:20])}")
    threshold = float(config["grip_close_threshold_rad"])
    if config.get("dataset") != "gray" or not 0.0 < threshold < 5.4:
        raise ValueError("Invalid gray v3 real_config.json")
    return threshold
