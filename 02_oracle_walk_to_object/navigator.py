"""Steering for "walk up to the object": turns detections into a walk command and a head command.

Pure Python, no MuJoCo or torch, so it can be unit-tested and reused unchanged on the real robot.

Conventions: body frame x forward, y left, z up. Positive yaw rate turns left (counter-clockwise).
Walk commands are PHYSICAL units (m/s, rad/s), which is what booster_deploy's MuJoCo controller expects.
Head: positive yaw turns the head left, positive pitch looks down (joint axis +y).

Booster's own ball-chasing logic (robocup_demo/src/brain) is the model for this: turn to face the
target first, then walk and correct heading on the way, with speed falling off with misalignment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class State(Enum):
    IDLE = "idle"
    SEARCH = "search"
    APPROACH = "approach"
    ARRIVED = "arrived"
    FAILED = "failed"


@dataclass
class NavCfg:
    stop_distance: float = 0.6  # m, measured camera -> near surface of the object
    arrive_tol: float = 0.10
    vx_max: float = 0.35  # the walk policy allows 1.6; keep the demo gentle
    vyaw_max: float = 0.8
    k_yaw: float = 1.2
    k_dist: float = 0.6
    vx_min: float = 0.30  # k1_walk ignores forward commands below ~0.2 (calibrate_walk.py); 0.3 gives ~0.17 m/s
    turn_in_place_bearing: float = 0.6  # rad; beyond this, turn without walking forward
    search_yaw_rate: float = 0.5  # body turn rate between head sweeps
    search_turn: float = math.radians(120)  # body turn between sweeps; one sweep covers about +-85 deg
    sweep_rate: float = 0.7  # rad/s head pan speed while looking around
    sweep_amp: float = 0.85  # rad, how far left/right the head pans (joint range is wider)
    search_timeout: float = 40.0  # s of searching before giving up (a bit more than one full circle)
    lost_timeout: float = 1.5  # s without a detection before an approach falls back to searching
    ema: float = 0.6  # weight of the newest measurement
    max_accel: float = 0.6  # m/s^2, slew limit on vx
    max_yaw_accel: float = 2.0  # rad/s^2
    head_pitch_search: float = 0.0
    head_gain: float = 0.5  # fraction of the pixel error corrected per detection
    head_yaw_range: tuple = (-0.9, 0.9)
    head_pitch_range: tuple = (-0.25, 0.75)  # joint limits are (-0.314, 0.794)


class Navigator:
    def __init__(self, cfg: NavCfg | None = None):
        self.cfg = cfg or NavCfg()
        self.state = State.IDLE
        self.target: str | None = None
        self.stop_distance = self.cfg.stop_distance
        self.head_yaw = 0.0
        self.head_pitch = self.cfg.head_pitch_search
        self._est: tuple | None = None  # smoothed (x, y) in the body frame
        self._last_seen = -1e9
        self._search_start = 0.0
        self._search_dir = 1.0
        self._phase = "sweep"  # while searching: "sweep" (head pans, body still) or "turn" (body turns)
        self._wp = 0  # next head waypoint of the sweep
        self._turn_until = 0.0
        self._cmd = (0.0, 0.0, 0.0)
        self._last_t: float | None = None
        self.message = ""

    # ------------------------------------------------------------------ commands
    def set_target(self, target: str, t: float, stop_distance: float | None = None) -> None:
        self.target = target
        self.stop_distance = stop_distance if stop_distance is not None else self.cfg.stop_distance
        self._est = None
        self._last_seen = -1e9
        self._begin_search(t)
        self.message = f"looking for '{target}'"

    def cancel(self) -> None:
        self.target = None
        self.state = State.IDLE
        self._est = None
        self.message = "stopped"

    # ------------------------------------------------------------------ search: pan the head, then turn the body
    def _begin_search(self, t: float) -> None:
        self.state = State.SEARCH
        self._search_start = t
        self._phase, self._wp = "sweep", 0

    def _sweep_waypoints(self) -> list:
        a, d = self.cfg.sweep_amp, self._search_dir
        return [d * a, -d * a, 0.0]  # one side, the other side, back to centre

    def _search_step(self, t: float, dt: float) -> float:
        """Advance the search; returns the body yaw-rate command. The body stands still while the head
        pans, then turns search_turn radians (open loop, by time) and pans again."""
        c = self.cfg
        self.head_pitch += _clamp(c.head_pitch_search - self.head_pitch, -0.8 * dt, 0.8 * dt)
        if self._phase == "sweep":
            wps = self._sweep_waypoints()
            goal = wps[self._wp]
            self.head_yaw += _clamp(goal - self.head_yaw, -c.sweep_rate * dt, c.sweep_rate * dt)
            if abs(goal - self.head_yaw) < 0.02:
                self._wp += 1
                if self._wp >= len(wps):
                    self._phase = "turn"
                    self._turn_until = t + c.search_turn / c.search_yaw_rate
                    self.message = f"nothing yet, turning to look further around for '{self.target}'"
            return 0.0
        # turn phase: keep the head centred
        self.head_yaw += _clamp(0.0 - self.head_yaw, -c.sweep_rate * dt, c.sweep_rate * dt)
        if t >= self._turn_until:
            self._phase, self._wp = "sweep", 0
            self.message = f"looking for '{self.target}'"
            return 0.0
        return self._search_dir * c.search_yaw_rate

    # ------------------------------------------------------------------ perception update
    def observe(self, t: float, xy_body: tuple | None, pix_angles: tuple | None) -> None:
        """Call at the perception rate. xy_body is the target in the body frame, None if not seen."""
        if self.state not in (State.SEARCH, State.APPROACH):
            return
        if xy_body is None or pix_angles is None:
            return
        a = self.cfg.ema
        if self._est is None or math.hypot(xy_body[0] - self._est[0], xy_body[1] - self._est[1]) > 0.8:
            self._est = (xy_body[0], xy_body[1])  # first sighting or a jump: don't blend
        else:
            self._est = (a * xy_body[0] + (1 - a) * self._est[0], a * xy_body[1] + (1 - a) * self._est[1])
        self._last_seen = t
        if self.state == State.SEARCH:
            self.state = State.APPROACH
            self.message = f"found '{self.target}', approaching"

        yaw_err, pitch_err = pix_angles  # right-of / below the image centre
        g = self.cfg.head_gain
        self.head_yaw = _clamp(self.head_yaw - g * yaw_err, *self.cfg.head_yaw_range)
        self.head_pitch = _clamp(self.head_pitch + g * pitch_err, *self.cfg.head_pitch_range)

    # ------------------------------------------------------------------ control update
    def step(self, t: float) -> tuple:
        """Return the walk command (vx, vy, wz) for this control step."""
        dt = 0.02 if self._last_t is None else max(t - self._last_t, 1e-3)
        self._last_t = t
        c = self.cfg
        vx_t, wz_t = 0.0, 0.0

        if self.state == State.APPROACH and t - self._last_seen > c.lost_timeout:
            self._begin_search(t)
            self.message = "lost the target, searching"

        if self.state == State.SEARCH:
            if t - self._search_start > c.search_timeout:
                self.state = State.FAILED
                self.message = f"could not find '{self.target}'"
            else:
                wz_t = self._search_step(t, dt)

        elif self.state == State.APPROACH and self._est is not None:
            x, y = self._est
            bearing = math.atan2(y, x)
            dist = math.hypot(x, y)
            self._search_dir = 1.0 if bearing >= 0 else -1.0
            wz_t = _clamp(c.k_yaw * bearing, -c.vyaw_max, c.vyaw_max)
            if abs(bearing) < c.turn_in_place_bearing:
                align = max(0.0, math.cos(bearing))
                vx_t = _clamp(c.k_dist * (dist - self.stop_distance), 0.0, c.vx_max) * align
                if vx_t > 0.02:
                    vx_t = max(vx_t, c.vx_min)  # policy deadband: command either walks or nothing
            if dist <= self.stop_distance + c.arrive_tol and abs(bearing) < 0.25:
                self.state = State.ARRIVED
                self.message = f"arrived at '{self.target}' ({dist:.2f} m)"
                vx_t, wz_t = 0.0, 0.0

        # slew-rate limit: the walk policy copes badly with step changes in the command
        vx = _slew(self._cmd[0], vx_t, c.max_accel * dt)
        wz = _slew(self._cmd[2], wz_t, c.max_yaw_accel * dt)
        self._cmd = (vx, 0.0, wz)
        return self._cmd

    # ------------------------------------------------------------------ introspection
    @property
    def estimate(self) -> tuple | None:
        """(distance, bearing) of the smoothed target estimate, or None."""
        if self._est is None:
            return None
        return math.hypot(*self._est), math.atan2(self._est[1], self._est[0])

    @property
    def done(self) -> bool:
        return self.state in (State.ARRIVED, State.FAILED)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _slew(cur: float, target: float, max_step: float) -> float:
    return cur + _clamp(target - cur, -max_step, max_step)
