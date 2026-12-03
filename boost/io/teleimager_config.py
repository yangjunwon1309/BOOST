"""Shared Teleimager host and camera-config resolution for TIM2 clients."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


_BOOST_ROOT = Path(__file__).resolve().parents[2]


def load_teleimager_config(
    relay_config_path: str | Path,
    camera_names: tuple[str, ...] | list[str],
) -> tuple[dict[str, Any], dict[str, str], Path, Path | None]:
    """Load stream config and hosts using the recorder's existing env rules."""
    import yaml

    relay_path = Path(relay_config_path)
    if not relay_path.is_absolute():
        relay_path = _BOOST_ROOT / relay_path
    relay = yaml.safe_load(relay_path.read_text(encoding="utf-8"))

    g1_host = str(os.environ.get("G1_TELEIMAGER_HOST", relay["g1_host"]))
    camera_path = Path(os.environ.get(
        "BOOST_TELEIMAGER_G1_CONFIG", relay["teleimager_config"]
    ))
    if not camera_path.is_absolute():
        camera_path = _BOOST_ROOT / camera_path
    camera_config = yaml.safe_load(camera_path.read_text(encoding="utf-8"))
    camera_hosts = {name: g1_host for name in camera_names}

    head_config_value = os.environ.get(
        "BOOST_HEAD_TELEIMAGER_CONFIG",
        relay.get("head_teleimager_config"),
    )
    head_config_path = None
    if head_config_value:
        head_config_path = Path(head_config_value)
        if not head_config_path.is_absolute():
            head_config_path = _BOOST_ROOT / head_config_path
        head_server_config = yaml.safe_load(
            head_config_path.read_text(encoding="utf-8")
        )
        head_camera = head_server_config.get("head_camera")
        if not isinstance(head_camera, dict):
            raise ValueError(
                f"head Teleimager config has no head_camera section: {head_config_path}"
            )
        camera_config["head_camera"] = head_camera
        if "head_camera" in camera_hosts:
            camera_hosts["head_camera"] = str(
                os.environ.get("BOOST_HEAD_TELEIMAGER_HOST")
                or relay.get("head_host", g1_host)
            )

    return camera_config, camera_hosts, camera_path, head_config_path
