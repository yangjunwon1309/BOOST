"""Simulation hand backends and their command mappings."""

from dataclasses import dataclass

import numpy as np

from boost.control.hand_mppi.revo2 import (
    REVO2_COMMAND_SUFFIXES,
    REVO2_JOINT_SUFFIXES,
    Revo2CommandAdapter,
)

DEX3_BACKEND = "dex3"
DEX1_BACKEND = "dex1"
REVO2_BACKEND = "brainco_revo2"
DEX1_JOINT_SUFFIXES = ("dex1_finger_joint_1", "dex1_finger_joint_2")


@dataclass(frozen=True)
class Dex1Stroke:
    """Convert one motor's DDS radians to the travel of each linked jaw."""

    closed_rad: float
    open_rad: float
    closed_m: float
    open_m: float

    @property
    def meters_per_rad(self) -> float:
        return (self.open_m - self.closed_m) / (self.open_rad - self.closed_rad)

    def joint_target(self, motor_q):
        return self.closed_m + (motor_q - self.closed_rad) * self.meters_per_rad

    def motor_position(self, joint_q: float) -> float:
        return float(np.clip(
            self.closed_rad + (joint_q - self.closed_m) / self.meters_per_rad,
            self.closed_rad, self.open_rad,
        ))

__all__ = [
    "DEX1_BACKEND",
    "DEX1_JOINT_SUFFIXES",
    "Dex1Stroke",
    "DEX3_BACKEND",
    "REVO2_BACKEND",
    "REVO2_COMMAND_SUFFIXES",
    "REVO2_JOINT_SUFFIXES",
    "Revo2CommandAdapter",
]
