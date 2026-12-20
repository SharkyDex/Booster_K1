"""The autonomous policy: explore the unknown, or find and walk to a named object, without hitting anything.

Pure Python + numpy (no MuJoCo, no torch). Each control step it receives the robot's pose, the occupancy
grid and the object memory, and returns a walk command (vx, wz) plus head targets. The pose is whatever
the caller believes it to be: ground truth today, an estimate once localisation exists.

States
    START    decide whether the map is empty enough to need an initial scan
    SPIN     turn on the spot through 360 degrees so the first map has something in it
    FOLLOW   travel along a planned path to a goal (a frontier, or a spot near the target object)
    SCAN     arrived at a frontier: stand still and sweep the head left, right, centre once, then replan
    FACE     arrived near the target: turn to look at it
    DONE / FAILED

What it does while travelling
    * replans every replan_period seconds on the newest map, and at once if something blocks the way;
    * path planning keeps robot_radius clear of every wall and object (see planner.py);
    * a separate safety check looks at the raw map and the object memory straight ahead and stops the
      forward motion if anything is closer than about half a metre, turning toward the path instead;
    * if the robot makes no progress for stuck_window seconds the goal is abandoned and another is chosen.

The head never steers the body
    The walk command is computed from the body pose (x, y, trunk yaw), the path and the map, and from
    nothing else. The head is a separate output (head_yaw, head_pitch): it may sweep left and right
    while the robot walks, to widen what the camera sees, and the robot keeps walking along its path.
    Nothing in the control path reads a head angle. test_explore.py checks this by running the same
    mission with the head sweeping and with the head still and comparing the two trajectories.

Searching room by room
    Frontiers that are narrow openings between walls (doorways) get a cost penalty, so the open edges
    of the current room are cleared first and the robot only goes through a door when nothing is left
    to look at in the room it is in. On reaching a doorway it turns on the spot once to look into the
    new space, then continues the same way. If the target is already in the object memory (the area
    was mapped before), none of this happens: it plans straight to it.

Choosing where to go
    explore: the reachable frontier with the lowest (path cost - bonus for frontier size). A frontier
             that has been visited is not chosen again, so a spot that cannot be resolved cannot trap it.
    go to X: if X is in the object memory, a free spot at the stop distance with a clear line of sight to
             it; if X is known but not reachable yet, frontiers nearer to X are preferred; if X has not
             been seen, plain exploration, and the plan switches to X as soon as it is seen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from planner import CostMap, PlanCfg


class State(Enum):
    IDLE = "idle"
    START = "start"
    SPIN = "scanning around"
    FOLLOW = "travelling"
    SCAN = "looking around"
    FACE = "facing target"
    DONE = "done"
    FAILED = "failed"


@dataclass
class ExplorerCfg:
    vx_cruise: float = 0.35  # commanded forward speed (the walk policy ignores commands below ~0.2)
    vx_min: float = 0.30
    wz_max: float = 0.8
    k_yaw: float = 1.5
    turn_in_place: float = 0.5  # rad of heading error above which the robot turns without walking
    lookahead: float = 0.6  # m along the path
    goal_tol: float = 0.25  # m
    replan_period: float = 1.5  # s
    spin_rate: float = 0.6  # rad/s for the initial scan
    min_spin_scans: int = 30  # depth frames in the map below which an initial scan is done
    scan_amp: float = 0.85  # rad, head sweep amplitude
    scan_leg: float = 2.4  # s allowed for each side of the look-around (head speed is sweep_rate)
    sweep_rate: float = 0.7  # rad/s head speed
    head_pitch: float = 0.15
    visit_radius: float = 0.7  # m: a visited or failed goal rules out frontiers this close to it
    max_accel: float = 0.6  # m/s^2 slew limit on vx
    max_yaw_accel: float = 2.0  # rad/s^2
    stuck_window: float = 8.0  # s without progress before a goal is given up
    stuck_dist: float = 0.12  # m
    max_stuck: int = 4
    stop_distance: float = 0.6  # m from the object's near surface when going to an object
    door_penalty: float = 6.0  # added to the cost of a doorway-like frontier: finish the room first
    walk_head_sweep: bool = True  # sweep the head while travelling to a frontier (body heading is unaffected)
    walk_sweep_amp: float = 0.7  # rad
    walk_sweep_period: float = 7.0  # s
    safety_len: float = 0.55  # m ahead that must be clear of raw obstacles to keep walking
    safety_half_width: float = 0.20
    plan: PlanCfg = field(default_factory=PlanCfg)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _slew(cur, target, step):
    return cur + _clamp(target - cur, -step, step)


class Explorer:
    def __init__(self, cfg: ExplorerCfg | None = None):
        self.cfg = cfg or ExplorerCfg()
        self.state = State.IDLE
        self.mission: str | None = None  # "explore" | "goto"
        self.label: str | None = None
        self.stop_distance = self.cfg.stop_distance
        self.message = ""
        self.head_yaw = 0.0
        self.head_pitch = self.cfg.head_pitch
        self.path: list = []
        self.goal: tuple | None = None
        self.goal_kind: str | None = None  # "frontier" | "object"
        self.frontier_pts: list = []  # for drawing
        self.visited: list = []  # frontier goals reached and looked at
        self.failed: list = []  # goals given up on (blocked, stuck, unreachable)
        self.goal_narrow = False
        self._retries = 0
        self._head_goal = (0.0, self.cfg.head_pitch)
        self._cmd = (0.0, 0.0)
        self._last_t: float | None = None
        self._plan_t = -1e9
        self._need_replan = False
        self._pi = 0
        self._scan_t0 = 0.0
        self._spin_prev = 0.0
        self._spin_acc = 0.0
        self._spin_t0 = 0.0
        self._prog = None
        self._stuck_n = 0
        self._blocked_since: float | None = None

    # ------------------------------------------------------------------ mission control
    @property
    def active(self) -> bool:
        return self.state not in (State.IDLE, State.DONE, State.FAILED)

    @property
    def done(self) -> bool:
        return self.state in (State.DONE, State.FAILED)

    def start_explore(self, t: float) -> None:
        self._begin("explore", None, None, t)
        self.message = "exploring the unknown"

    def start_goto(self, label: str, t: float, stop_distance: float | None = None) -> None:
        self._begin("goto", label, stop_distance, t)
        self.message = f"going to '{label}'"

    def cancel(self) -> None:
        self.state, self.mission = State.IDLE, None
        self.path, self.goal, self.goal_kind = [], None, None
        self._head_goal = (0.0, self.cfg.head_pitch)
        self.message = "stopped"

    def _begin(self, mission, label, stop_distance, t) -> None:
        self.mission, self.label = mission, label
        self.stop_distance = stop_distance if stop_distance is not None else self.cfg.stop_distance
        self.state = State.START
        self.path, self.goal, self.goal_kind = [], None, None
        self.visited, self.failed, self._retries = [], [], 0
        self._stuck_n = 0
        self._need_replan = True
        self._blocked_since = None
        self._prog = None
        self._head_goal = (0.0, self.cfg.head_pitch)

    # ------------------------------------------------------------------ control step
    def step(self, t: float, pose: tuple, grid, memory) -> tuple:
        """Returns (vx, wz). pose = (x, y, yaw) in the map frame."""
        c = self.cfg
        dt = 0.02 if self._last_t is None else max(t - self._last_t, 1e-3)
        self._last_t = t
        x, y, yaw = pose
        vx_t = wz_t = 0.0
        self._head_goal = (0.0, c.head_pitch)  # default; the states below may override it

        if self.state == State.START:
            if grid.n_scans < c.min_spin_scans:
                self.state = State.SPIN
                self._spin_prev, self._spin_acc, self._spin_t0 = yaw, 0.0, t
                self.message = "turning on the spot to look around"
            else:
                self._replan(t, pose, grid, memory)

        if self.state == State.SPIN:
            if self._spin_prev is not None:
                self._spin_acc += _wrap(yaw - self._spin_prev)
            self._spin_prev = yaw
            if self._spin_acc >= 2 * math.pi - 0.25 or t - self._spin_t0 > 30.0:
                self._replan(t, pose, grid, memory)
            else:
                wz_t = c.spin_rate

        if self.state == State.SCAN:
            # A fixed time schedule, not "until the head gets there": the logic never reads a head angle,
            # so how long the robot stands here cannot depend on what the head happened to be doing.
            a, k = c.scan_amp, t - self._scan_t0
            if k < c.scan_leg:
                self._head_goal = (a, c.head_pitch)
            elif k < 2 * c.scan_leg:
                self._head_goal = (-a, c.head_pitch)
            elif k < 2 * c.scan_leg + 1.4:
                self._head_goal = (0.0, c.head_pitch)
            else:
                self._replan(t, pose, grid, memory)

        if self.state == State.FOLLOW:
            if self._need_replan or t - self._plan_t >= c.replan_period:
                self._replan(t, pose, grid, memory)
        if self.state == State.FOLLOW:
            vx_t, wz_t = self._follow(t, pose, grid, memory)
            if c.walk_head_sweep and self.goal_kind == "frontier":
                # HEAD ONLY: the walk command above was already computed and does not depend on this
                self._head_goal = (c.walk_sweep_amp * math.sin(2 * math.pi * t / c.walk_sweep_period), c.head_pitch)

        if self.state == State.FACE:
            obj = memory.find(self.label) if self.label else None
            if obj is None:
                self.state, self.message = State.FAILED, "lost track of the target"
            else:
                err = _wrap(math.atan2(obj.y - y, obj.x - x) - yaw)
                if abs(err) < 0.15:
                    d = math.hypot(obj.x - x, obj.y - y) - obj.radius
                    self.state = State.DONE
                    self.message = f"arrived at '{self.label}' ({d:.2f} m from its surface)"
                else:
                    wz_t = math.copysign(max(0.3, min(c.wz_max, c.k_yaw * abs(err))), err)

        if not self.active:
            vx_t = wz_t = 0.0
        vx = _slew(self._cmd[0], vx_t, c.max_accel * dt)
        wz = _slew(self._cmd[1], wz_t, c.max_yaw_accel * dt)
        self._cmd = (vx, wz)
        self._ease_head(dt)
        return self._cmd

    def _ease_head(self, dt: float) -> None:
        gy, gp = self._head_goal
        r = self.cfg.sweep_rate * dt
        self.head_yaw += _clamp(gy - self.head_yaw, -r, r)
        self.head_pitch += _clamp(gp - self.head_pitch, -r, r)

    # ------------------------------------------------------------------ planning
    def _replan(self, t: float, pose: tuple, grid, memory) -> None:
        c = self.cfg
        self._plan_t, self._need_replan = t, False
        x, y, _ = pose
        cm = CostMap(grid, (x, y), memory.confirmed(), c.plan)
        cm.dijkstra()
        fr = cm.frontiers()
        self.frontier_pts = [cm.to_world(*f.best) for f in fr][:200]

        obj = memory.find(self.label) if self.mission == "goto" else None
        if obj is not None:
            g = self._object_goal(cm, grid, obj)
            if g is not None:
                self._set_goal(cm, g, "object", f"going to '{self.label}'")
                return

        cands = []
        for f in fr:
            wx, wy = cm.to_world(*f.best)
            if any(math.hypot(wx - vx, wy - vy) < c.visit_radius for vx, vy in self.visited + self.failed):
                continue
            score = f.best_dist - 0.05 * min(f.size, 40)
            if f.narrow:
                score += c.door_penalty  # finish the room before going through a door
            if obj is not None:  # target seen but not reachable yet: prefer frontiers toward it
                score += 0.8 * math.hypot(wx - obj.x, wy - obj.y)
            cands.append((score, (wx, wy), f.narrow))
        if not cands:
            if self.failed and self._retries < 2:  # places we gave up on get another chance before we stop
                self._retries += 1
                self.failed = []
                self._need_replan = True
                return
            n = len(self.failed)
            extra = f" ({n} spot{'s' if n != 1 else ''} could not be reached)" if n else ""
            if self.mission == "explore":
                self.state = State.DONE
                self.message = "exploration finished: nothing reachable is left unexplored" + extra
            elif obj is not None:
                self.state, self.message = State.FAILED, f"saw '{self.label}' but cannot find a way to it" + extra
            else:
                self.state = State.FAILED
                self.message = f"searched everything reachable and did not find '{self.label}'" + extra
            self.path, self.goal = [], None
            return
        cands.sort(key=lambda c_: c_[0])
        pick = cands[0]
        if self.goal_kind == "frontier" and self.goal is not None:  # hysteresis: keep a goal that is still good
            for cand in cands:
                if math.hypot(cand[1][0] - self.goal[0], cand[1][1] - self.goal[1]) < 0.7 and cand[0] <= pick[0] + 1.0:
                    pick = cand
                    break
        self.goal_narrow = pick[2]
        msg = (f"'{self.label}' not seen yet, exploring" if self.mission == "goto" and obj is None
               else f"'{self.label}' seen but not reachable yet, exploring toward it" if self.mission == "goto"
               else "exploring")
        self._set_goal(cm, pick[1], "frontier", msg)

    def _set_goal(self, cm: CostMap, goal: tuple, kind: str, msg: str) -> None:
        cell = cm.to_cell(*goal)
        pts = cm.path_to(cell)
        if pts is None or len(pts) < 1:
            self.failed.append(goal)  # cannot get there: do not pick it again (yet)
            self._need_replan = True
            return
        changed = (self.goal is None or kind != self.goal_kind
                   or math.hypot(goal[0] - self.goal[0], goal[1] - self.goal[1]) > 0.7)
        self.path = cm.smooth(pts)
        self._pi = 0
        self.goal, self.goal_kind = goal, kind
        self.state = State.FOLLOW
        if changed:
            self.message = msg
        self._prog = None

    def _object_goal(self, cm: CostMap, grid, obj):
        """A reachable free spot at the stop distance from the object, with a clear view of it."""
        want = obj.radius + self.stop_distance
        W, H = cm.cnx, cm.cny
        xs = cm.x0 + (np.arange(W) + 0.5) * cm.res
        ys = cm.y0 + (np.arange(H) + 0.5) * cm.res
        X, Y = np.meshgrid(xs, ys)
        d = np.hypot(X - obj.x, Y - obj.y)
        ok = np.isfinite(cm.dist) & (np.abs(d - want) <= 0.25)
        js, is_ = np.nonzero(ok)
        cand = sorted(((float(cm.dist[j, i]) + 2.0 * abs(float(d[j, i]) - want), i, j) for j, i in zip(js, is_)))
        for _, i, j in cand[:40]:
            wx, wy = cm.to_world(i, j)
            if self._sees(grid, (wx, wy), (obj.x, obj.y), obj.radius):
                return (wx, wy)
        return None

    @staticmethod
    def _sees(grid, a: tuple, b: tuple, stop_r: float) -> bool:
        """Clear straight line from a to b on the raw map, ignoring the last stop_r + 0.15 m before b."""
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(int(dist / (grid.res * 0.5)), 1)
        for k in range(n + 1):
            s = dist * k / n
            if dist - s < stop_r + 0.15:
                break
            ix, iy = grid.world_to_cell(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
            if 0 <= ix < grid.nx and 0 <= iy < grid.ny and grid.L[iy, ix] > grid.occ_thresh:
                return False
        return True

    # ------------------------------------------------------------------ path following
    def _follow(self, t: float, pose: tuple, grid, memory) -> tuple:
        c = self.cfg
        x, y, yaw = pose
        gx, gy = self.goal
        tol = 0.15 if self.goal_kind == "object" else c.goal_tol  # stop closer to the spot chosen next to an object
        if math.hypot(gx - x, gy - y) < tol:
            self._arrive()
            return 0.0, 0.0

        # progress / stuck detection
        if self._prog is None:
            self._prog = (t, x, y, yaw)
        elif t - self._prog[0] > c.stuck_window:
            moved = math.hypot(x - self._prog[1], y - self._prog[2]) + 0.3 * abs(_wrap(yaw - self._prog[3]))
            if moved < c.stuck_dist:
                self._stuck_n += 1
                self.failed.append(self.goal)
                self._need_replan = True
                self.message = "no progress, trying somewhere else"
                if self._stuck_n >= c.max_stuck:
                    self.state, self.message = State.FAILED, "stuck: gave up after repeated attempts"
                    return 0.0, 0.0
            self._prog = (t, x, y, yaw)

        # nearest path point, then a lookahead point
        pts = self.path
        best, bd = self._pi, 1e9
        for k in range(self._pi, min(self._pi + 40, len(pts))):
            d = math.hypot(pts[k][0] - x, pts[k][1] - y)
            if d < bd:
                best, bd = k, d
        self._pi = best
        k, acc = best, 0.0
        while k < len(pts) - 1 and acc < c.lookahead:
            acc += math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
            k += 1
        tx, ty = pts[k]
        err = _wrap(math.atan2(ty - y, tx - x) - yaw)
        wz = _clamp(c.k_yaw * err, -c.wz_max, c.wz_max)
        vx = c.vx_cruise if abs(err) < c.turn_in_place else 0.0
        if vx > 0.02:
            vx = max(vx, c.vx_min)  # the walk policy either walks or does nothing

        # safety: never walk into something the map or the object memory says is just ahead
        blocked, side = self._blocked_ahead(grid, memory, x, y, yaw) if vx > 0.0 else (False, 0)
        if blocked:
            vx = 0.0
            # turn away from the side the obstacle is on; if it is dead ahead, toward the path
            wz = -0.5 * side if side else math.copysign(0.5, err if abs(err) > 0.05 else 1.0)
            self._need_replan = True
            if self._blocked_since is None:
                self._blocked_since = t
            elif t - self._blocked_since > 6.0:
                self.failed.append(self.goal)
                self._blocked_since = None
        elif vx > 0.0:
            self._blocked_since = None
        return vx, wz

    def _blocked_ahead(self, grid, memory, x: float, y: float, yaw: float) -> tuple:
        """(blocked, side): is something solid in the corridor just ahead of the BODY (along the trunk
        heading), and on which side (+1 left, -1 right, 0 dead ahead) is the nearest bit of it?"""
        c = self.cfg
        cs, sn = math.cos(yaw), math.sin(yaw)
        for d in np.arange(0.2, c.safety_len + 1e-6, 0.05):
            for lat in (-c.safety_half_width, 0.0, c.safety_half_width):
                px, py = x + d * cs - lat * sn, y + d * sn + lat * cs
                ix, iy = grid.world_to_cell(px, py)
                if 0 <= ix < grid.nx and 0 <= iy < grid.ny and grid.L[iy, ix] > grid.occ_thresh:
                    return True, int(np.sign(lat))
                for o in memory.confirmed():
                    if (px - o.x) ** 2 + (py - o.y) ** 2 < o.radius ** 2:
                        return True, int(np.sign(lat))
        return False, 0

    def _arrive(self) -> None:
        self._stuck_n = 0
        if self.goal_kind == "object":
            self.state = State.FACE
            self.message = f"near '{self.label}', turning to face it"
        else:
            self.visited.append(self.goal)
            if self.goal_narrow:  # a doorway: turn on the spot once to see the new space
                self.state = State.SPIN
                self._spin_prev, self._spin_acc, self._spin_t0 = None, 0.0, self._last_t or 0.0
                self.message = "at a doorway, turning to look into the next space"
            else:
                self.state = State.SCAN
                self._scan_t0 = self._last_t or 0.0
                self.message = "reached the edge of the known area, looking around"
