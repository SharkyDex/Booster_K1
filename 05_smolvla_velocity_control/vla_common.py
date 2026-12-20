"""Constants and action rules shared by the data generator, the expert, and (later) every model and the
closed-loop evaluator. Pure Python: no MuJoCo, no torch.

Numbers marked [calibrated] come from calibrate_walk.py on k1_walk (your run): the walk policy ignores forward
commands below ~0.2, gives ~0.17 m/s at 0.3, ~0.55 m/s at 0.6, and tracks yaw well up to 0.8 rad/s.
"""

from __future__ import annotations

import math

# ---- timing
POLICY_DT = 0.02  # s, walk policy rate (50 Hz)                                   [booster_deploy]
LOG_DT = 0.2  # s, rate at which images are logged and the VLA is queried (5 Hz)
STEPS_PER_LOG = round(LOG_DT / POLICY_DT)  # 10 policy steps per logged frame

# ---- action space: command = (vx [m/s], wz [rad/s]); vy is never used
VX_FLOOR = 0.3  # smallest forward command that actually walks                    [calibrated]
VX_CMD_MAX = 0.6  # forward command cap (~0.55 m/s achieved)                      [calibrated]
WZ_MAX = 0.8  # yaw command cap (tracked well)                                    [calibrated]
VX_ZERO_BELOW = 0.15  # model outputs below this mean "do not walk"
MAX_ACCEL = 0.6  # m/s^2, slew limit on the command (same as navigator.NavCfg)
MAX_YAW_ACCEL = 2.0  # rad/s^2

# ---- head: frozen for the VLA task
HEAD_YAW = 0.0
HEAD_PITCH = 0.1  # rad (+ = down). ESTIMATE from the fake walker with the observed posture; confirm with `check_camera.py --walker booster`.
# 0.40 was picked with an upright, non-moving trunk; the real walk policy crouches and leans while moving, which
# pushed targets >3.5 m out of the top of the image (episode log: 60 s of spinning, target never seen).

# ---- task
STOP_SURFACE = 0.55  # m: the expert stops when the trunk is this far from the object's surface
SUCCESS_SURFACE = 0.60  # m: success needs surface distance <= this ...
SUCCESS_BEARING = math.radians(15)  # ... and the object within this angle of straight ahead
TOO_CLOSE_SURFACE = 0.25  # m: closer than this is flagged as a bump
HOLD_SECONDS = 1.0  # stay stopped this long after arriving; the episode then ends
TIME_LIMIT = 60.0  # s
SEARCH_GIVEUP = 20.0  # s without seeing the target (about 2 full turns at the search rate): end the episode as 'unfindable'

# ---- robot health, checked by the generator independently of the controller's own flag
SETTLE_SECONDS = 3.0  # zero-command standing time before an episode starts (calibrate_walk.py settles 3 s too)
FALL_TILT = 1.0  # rad (~57 deg): trunk tilted more than this counts as fallen
FALL_HEIGHT = 0.30  # m: trunk lower than this counts as fallen (it stands at ~0.55)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def snap_command(vx: float, wz: float) -> tuple:
    """Make a raw (model or expert) command obey the walker's rules: clip to the caps, and resolve the
    forward deadband: below VX_ZERO_BELOW means stop, otherwise at least VX_FLOOR."""
    vx = clamp(vx, 0.0, VX_CMD_MAX)
    vx = 0.0 if vx < VX_ZERO_BELOW else max(vx, VX_FLOOR)
    return vx, clamp(wz, -WZ_MAX, WZ_MAX)


class SafetyFilter:
    """Between any policy and the walker: snap to the allowed range, then slew-limit (the walk policy copes
    badly with step changes). Call step() once per policy step (50 Hz)."""

    def __init__(self):
        self.vx = 0.0
        self.wz = 0.0

    def reset(self) -> None:
        self.vx = self.wz = 0.0

    def step(self, vx: float, wz: float) -> tuple:
        vx, wz = snap_command(vx, wz)
        self.vx += clamp(vx - self.vx, -MAX_ACCEL * POLICY_DT, MAX_ACCEL * POLICY_DT)
        self.wz += clamp(wz - self.wz, -MAX_YAW_ACCEL * POLICY_DT, MAX_YAW_ACCEL * POLICY_DT)
        return self.vx, self.wz
