#!/usr/bin/env python3
"""Check the ARM64 Televuer/PATH Pixi runtime, excluding JAX/CUDA workloads."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import sys
from pathlib import Path


def main() -> int:
    machine = platform.machine().lower()
    if machine not in {"aarch64", "arm64"}:
        raise SystemExit(
            f"Thor teleoperation environment requires ARM64; active machine is {machine}"
        )

    project_root = Path(__file__).resolve().parents[1]
    xrobotoolkit_root = Path(
        os.environ.get(
            "PATH_XROBO_ROOT",
            str(project_root / "external" / "XRoboToolkit-PC-Service-Pybind_X86_and_ARM64"),
        )
    )
    try:
        importlib.import_module("xrobotoolkit_sdk")
    except ImportError as error:
        raise SystemExit(
            "xrobotoolkit_sdk import failed. Check the XRoboToolkit Python module "
            f"and shared libraries under {xrobotoolkit_root / 'build'}; "
            "set PATH_XROBO_ROOT if the checkout is elsewhere."
        ) from error

    for module_name in (
        "televuer",
        "unitree_sdk2py",
        "unitree_sdk2py.idl.unitree_go.msg.dds_",
        "lcm",
        "pinocchio",
        "casadi",
        "boost.control.dex1.publisher",
    ):
        importlib.import_module(module_name)
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
    del MotorCmds_, MotorStates_

    print(f"python={sys.version.split()[0]} arch={machine}")
    for package in ("numpy", "televuer", "unitree-sdk2py", "pin", "casadi", "lcm"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "importable/source"
        print(f"{package}={version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
