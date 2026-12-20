"""Scripted expert for "walk to the named object". It reads simulator ground truth (robot pose, target
position) plus one thing the camera could also tell it: whether the target is visible. Pure Python.

Behaviour, chosen so that every label is a function of what the IMAGE shows (a model with no memory can
learn it):
  * target not visible       -> turn in place, always counter-clockwise (never "toward where it really is",
                               which an image of an empty floor cannot reveal)
  * visible, off-axis       -> turn toward it; walk only when it is within TURN_IN_PLACE of straight ahead
  * visible, aligned        -> walk; command tapers from the cruise value to the 0.3 floor as the object gets
                               closer, because the slew limit makes braking take about a second
  * close enough and facing -> stop (latched), command (0, 0)

The expert's command is the LABEL. What is executed on the robot is the label plus noise (CommandNoise), so
the dataset also contains the recovery states a perfect demonstrator never visits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vla_common import (LOG_DT, STOP_SURFACE, VX_FLOOR, WZ_MAX, clamp, snap_command, wrap)

TURN_IN_PLACE = 0.6  # rad: beyond this bearing the expert turns without walking
ARRIVE_BEARING = 0.12  # rad (~7 deg): well aligned to count as arrived; braking and the close-range
# geometry add several degrees afterwards, and success needs <= 15 deg
K_YAW = 1.8
SEARCH_WZ = 0.6  # rad/s, counter-clockwise
LOST_STEPS = 3  # log steps (0.6 s) without seeing the target before the expert starts searching
TAPER_LEN = 1.0  # m over which the speed falls from cruise to the floor
TAPER_OFFSET = 0.3  # m before the stop point at which the floor speed is reached

PHASES = {"search": 0, "turn": 1, "walk": 2, "arrived": 3}


@dataclass
class ExpertOut:
    vx: float
    wz: float
    stop: int
    phase: str
    surface: float  # trunk -> target surface distance, m
    bearing: float  # rad, + = target to the left


class Expert:
    def __init__(self, cruise: float = 0.5, stop_surface: float = STOP_SURFACE):
        self.cruise = cruise
        self.stop_surface = stop_surface
        self.lost = LOST_STEPS  # start in search until the target has been seen
        self.arrived = False

    def reset(self) -> None:
        self.lost, self.arrived = LOST_STEPS, False

    def command(self, x: float, y: float, yaw: float, tx: float, ty: float, t_radius: float,
                visible: bool) -> ExpertOut:
        dx, dy = tx - x, ty - y
        surface = math.hypot(dx, dy) - t_radius
        bearing = wrap(math.atan2(dy, dx) - yaw)
        self.lost = 0 if visible else self.lost + 1

        if self.arrived or (visible and surface <= self.stop_surface and abs(bearing) < ARRIVE_BEARING):
            self.arrived = True
            return ExpertOut(0.0, 0.0, 1, "arrived", surface, bearing)

        if self.lost >= LOST_STEPS:  # not visible for a while: spin counter-clockwise
            return ExpertOut(0.0, SEARCH_WZ, 0, "search", surface, bearing)

        wz = clamp(K_YAW * bearing, -WZ_MAX, WZ_MAX)
        if abs(bearing) > TURN_IN_PLACE or surface <= self.stop_surface:
            return ExpertOut(0.0, wz, 0, "turn", surface, bearing)
        ramp = clamp((surface - self.stop_surface - TAPER_OFFSET) / TAPER_LEN, 0.0, 1.0)
        v = VX_FLOOR + (self.cruise - VX_FLOOR) * ramp
        v = max(VX_FLOOR, v * max(0.0, math.cos(bearing)))
        vx, wz = snap_command(v, wz)
        return ExpertOut(vx, wz, 0, "walk", surface, bearing)


class CommandNoise:
    """Executed command = expert label + temporally correlated Gaussian noise, and in a few short windows
    a random command instead (a 'shove'). Switched off once the expert has arrived."""

    def __init__(self, noise: dict, seed: int):
        self.n = noise
        self.rng = np.random.default_rng(seed)
        self.e = np.zeros(2)  # Ornstein-Uhlenbeck state for (vx, wz)

    def apply(self, vx: float, wz: float, t: float, arrived: bool, allow_shove: bool = True) -> tuple:
        if arrived:
            return 0.0, 0.0
        a = math.exp(-LOG_DT / self.n["tau"])
        s = np.array([self.n["sigma_vx"], self.n["sigma_wz"]])
        self.e = a * self.e + math.sqrt(1 - a * a) * s * self.rng.standard_normal(2)
        for t0, t1, pvx, pwz in self.n["windows"]:
            if allow_shove and t0 <= t < t1:
                return pvx, pwz
        return vx + self.e[0], wz + self.e[1]
