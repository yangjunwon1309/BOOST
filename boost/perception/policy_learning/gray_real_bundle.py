"""Input contract for gray BC and absolute GC real inference."""

import json

from .common import sha256_file


CHECKPOINT_STEPS = (25000, 50000, 75000, 100000)
ARTIFACTS = (
    "policy_v2/norm.npz",
    *(f"policy_v2/{policy}/ema_{step}.pt" for policy in ("bc", "gc_abs") for step in CHECKPOINT_STEPS),
    "pca/pca_head.npz", "pca/pca_right_wrist.npz", "pca/features_mu_sigma.npz",
    "real_config.json", "identity.json",
)


def bundle_hashes(root):
    missing = [name for name in ARTIFACTS if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Gray real bundle at {root} is missing: {', '.join(missing)}")
    return {name: sha256_file(root / name) for name in ARTIFACTS}


def verify_bundle(root):
    hashes = bundle_hashes(root)
    expected = json.loads((root / "manifest.json").read_text())["sha256"]
    if hashes != expected:
        mismatched = [name for name in sorted(hashes.keys() | expected.keys())
                      if hashes.get(name) != expected.get(name)]
        raise ValueError(f"Gray bundle SHA256 mismatch: {', '.join(mismatched)}")
    metadata = json.loads((root / "real_config.json").read_text())
    threshold = float(metadata["grip_close_threshold_rad"])
    if metadata.get("dataset") != "gray" or not 0 < threshold < 5.4 or not metadata.get("theta_source"):
        raise ValueError("Invalid gray real_config.json")
    return threshold
