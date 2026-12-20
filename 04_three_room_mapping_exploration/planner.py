"""Path planning on the occupancy grid. Pure numpy and the standard library.

CostMap takes a snapshot of the map and turns it into something a robot with a body can plan on:

  1. Obstacles = occupied cells, plus a solid disc for every remembered object (so an object stays an
     obstacle even if the depth map is patchy there or the object is out of sight).
  2. Unknown space is NOT traversable. The robot only plans through cells it has actually seen to be free.
     Speckle (isolated unknown cells inside seen floor) is ignored, real unexplored regions are not.
  3. Obstacles are inflated by the robot radius into a no-go zone, and by two further margins into
     "near" and "far" bands that cost more to cross. The planner therefore keeps clear of walls and
     goes through the middle of a doorway instead of grazing the frame.
  4. Planning runs on a coarser grid (2 x 2 map cells = 0.1 m) with Dijkstra's algorithm from the robot,
     which gives the cost of reaching every reachable cell at once. Frontier selection and goal selection
     read that one result, and a path is read back through the parent pointers.

A frontier is a traversable cell next to unexplored space: the edge of what the robot knows. Exploring
means repeatedly driving to a frontier and looking, until none is left.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from mapping import dilate


@dataclass
class PlanCfg:
    factor: int = 2  # planning cell = factor x map cell
    robot_radius: float = 0.30  # m: no-go distance from any obstacle (body + arms + sway)
    near_margin: float = 0.15  # m beyond the radius that still costs extra
    far_margin: float = 0.30
    near_cost: float = 3.0  # added cost per metre in the near band
    far_cost: float = 1.5
    clear_radius: float = 0.5  # m around the robot assumed free (it is standing there; the camera cannot see it)
    min_frontier_cells: int = 4  # planning cells (0.1 m each) a frontier needs to be worth visiting
    speckle: int = 1  # unknown blobs thinner than 2*speckle+1 cells are treated as noise
    escape_radius: float = 0.25  # m: obstacle margins are ignored this close to the robot, so it can back out of a tight spot
    narrow_cells: int = 18  # a frontier at most this many cells wide, touching obstacle margins, is "doorway-like"


def erode(m: np.ndarray, n: int = 1) -> np.ndarray:
    return ~dilate(~m, n)


def dilate4(m: np.ndarray) -> np.ndarray:
    p = np.pad(m, 1)
    return p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


def disk_dilate(m: np.ndarray, r_cells: float) -> np.ndarray:
    """Dilation with a disc of radius r_cells (cells)."""
    r = int(math.floor(r_cells))
    if r <= 0:
        return m.copy()
    ny, nx = m.shape
    p = np.pad(m, r)
    out = m.copy()
    rr = r_cells * r_cells
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if (dx or dy) and dx * dx + dy * dy <= rr:
                out |= p[r + dy: r + dy + ny, r + dx: r + dx + nx]
    return out


@dataclass
class Frontier:
    cells: list  # [(i, j)] planning cells
    size: int
    best: tuple  # (i, j): the reachable member that is cheapest to get to
    best_dist: float  # cost of that path
    narrow: bool = False  # doorway-like: a narrow opening between obstacles


_NBRS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]


class CostMap:
    def __init__(self, grid, robot_xy, objects=(), cfg: PlanCfg | None = None):
        self.cfg = cfg = cfg or PlanCfg()
        f = cfg.factor
        ny, nx = grid.ny // f * f, grid.nx // f * f
        occ = grid.occupied()[:ny, :nx].copy()
        free = grid.free()[:ny, :nx]
        self.grid_res, self.x0, self.y0 = grid.res, grid.x0, grid.y0
        self.res = grid.res * f
        self.cny, self.cnx = ny // f, nx // f

        if len(objects):
            xs = grid.x0 + (np.arange(nx) + 0.5) * grid.res
            ys = grid.y0 + (np.arange(ny) + 0.5) * grid.res
            X, Y = np.meshgrid(xs, ys)
            for o in objects:
                occ |= (X - o.x) ** 2 + (Y - o.y) ** 2 <= o.radius ** 2

        unk = ~(occ | free)
        unk_real = dilate(erode(unk, cfg.speckle), cfg.speckle)  # opening: drops speckle, keeps real regions
        trav_fine = ~occ & ~unk_real

        def block(m, fn):
            return fn(m.reshape(self.cny, f, self.cnx, f), axis=(1, 3))

        self.occ = block(occ, np.any)
        self.unk = block(unk_real, np.any)
        trav = block(trav_fine, np.all)

        rc = self.res
        lethal = disk_dilate(self.occ, cfg.robot_radius / rc)
        near = disk_dilate(self.occ, (cfg.robot_radius + cfg.near_margin) / rc) & ~lethal
        far = disk_dilate(self.occ, (cfg.robot_radius + cfg.far_margin) / rc) & ~lethal & ~near
        self.lethal = lethal

        ci, cj = self.to_cell(*robot_xy)
        yy, xx = np.ogrid[: self.cny, : self.cnx]
        d2 = (xx - ci) ** 2 + (yy - cj) ** 2
        zone_unknown = d2 <= (cfg.clear_radius / rc) ** 2  # unseen ground around the robot counts as floor
        zone_escape = d2 <= (cfg.escape_radius / rc) ** 2  # and the robot may leave an obstacle margin it is already in
        # Unknown cells near the robot become traversable, but a wall's no-go zone is never overridden
        # except right at the robot's feet.
        self.trav = (trav | zone_unknown) & ~self.occ & (~lethal | zone_escape)
        self.cost = 1.0 + cfg.near_cost * near + cfg.far_cost * far
        self.dist = np.full((self.cny, self.cnx), np.inf)
        self._parent: list = []
        self._start = (ci, cj)
        self._robot = robot_xy

        # frontier candidates: traversable cells that touch real unknown space
        self.frontier_mask = self.trav & dilate4(self.unk)

    # ------------------------------------------------------------------ coordinates
    def to_cell(self, x: float, y: float) -> tuple:
        return int(math.floor((x - self.x0) / self.res)), int(math.floor((y - self.y0) / self.res))

    def to_world(self, i: int, j: int) -> tuple:
        return self.x0 + (i + 0.5) * self.res, self.y0 + (j + 0.5) * self.res

    def inside(self, i: int, j: int) -> bool:
        return 0 <= i < self.cnx and 0 <= j < self.cny

    # ------------------------------------------------------------------ Dijkstra from the robot
    def dijkstra(self) -> None:
        W, H = self.cnx, self.cny
        trav = self.trav.ravel().tolist()
        cost = self.cost.ravel().tolist()
        i0, j0 = self._start
        if not self.inside(i0, j0):
            return
        if not trav[j0 * W + i0]:  # snap to the nearest traversable cell
            best = None
            for r in range(1, 6):
                for dj in range(-r, r + 1):
                    for di in range(-r, r + 1):
                        ni, nj = i0 + di, j0 + dj
                        if self.inside(ni, nj) and trav[nj * W + ni]:
                            d = di * di + dj * dj
                            if best is None or d < best[0]:
                                best = (d, ni, nj)
                if best:
                    break
            if best is None:
                return
            i0, j0 = best[1], best[2]
        INF = float("inf")
        dist = [INF] * (W * H)
        parent = [-1] * (W * H)
        s = j0 * W + i0
        dist[s] = 0.0
        heap = [(0.0, s)]
        half = self.res * 0.5
        push, pop = heapq.heappush, heapq.heappop
        while heap:
            d, u = pop(heap)
            if d > dist[u]:
                continue
            uj, ui = divmod(u, W)
            cu = cost[u]
            for di, dj, ln in _NBRS:
                ni, nj = ui + di, uj + dj
                if ni < 0 or ni >= W or nj < 0 or nj >= H:
                    continue
                v = nj * W + ni
                if not trav[v]:
                    continue
                if di and dj and not (trav[uj * W + ni] and trav[nj * W + ui]):
                    continue  # no cutting corners
                nd = d + ln * half * (cu + cost[v])
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    push(heap, (nd, v))
        self.dist = np.array(dist).reshape(H, W)
        self._parent = parent
        self._start = (i0, j0)

    def reachable(self, i: int, j: int) -> bool:
        return self.inside(i, j) and bool(np.isfinite(self.dist[j, i]))

    def path_to(self, cell: tuple):
        """World-coordinate path from the robot to a reachable cell, or None."""
        i, j = cell
        if not self.reachable(i, j):
            return None
        W = self.cnx
        out = []
        u = j * W + i
        while u != -1:
            uj, ui = divmod(u, W)
            out.append(self.to_world(ui, uj))
            u = self._parent[u]
        out.reverse()
        if out:
            out[0] = self._robot
        return out

    # ------------------------------------------------------------------ frontiers
    def frontiers(self) -> list:
        """Reachable frontier clusters (8-connected), each with the cheapest member to drive to."""
        mask = self.frontier_mask & np.isfinite(self.dist)
        cells = set(zip(*[a.tolist() for a in np.nonzero(mask)[::-1]]))  # {(i, j)}
        out = []
        while cells:
            seed = cells.pop()
            stack, comp = [seed], [seed]
            while stack:
                ci, cj = stack.pop()
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        n = (ci + di, cj + dj)
                        if n in cells:
                            cells.remove(n)
                            stack.append(n)
                            comp.append(n)
            if len(comp) < self.cfg.min_frontier_cells:
                continue
            best = min(comp, key=lambda c: self.dist[c[1], c[0]])
            narrow = len(comp) <= self.cfg.narrow_cells and any(self.cost[j, i] > 1.0 for i, j in comp)
            out.append(Frontier(comp, len(comp), best, float(self.dist[best[1], best[0]]), narrow))
        return out

    # ------------------------------------------------------------------ geometry helpers
    def line_free(self, a: tuple, b: tuple) -> bool:
        """True if the straight segment a -> b stays on traversable cells."""
        n = max(int(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.res * 0.5)), 1)
        for k in range(n + 1):
            t = k / n
            i, j = self.to_cell(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if not self.inside(i, j) or not self.trav[j, i]:
                return False
        return True

    def smooth(self, pts: list) -> list:
        """Shortcut a grid path to the fewest straight legs that stay on traversable cells, then
        re-sample it every 0.1 m so that following it is simple."""
        if len(pts) < 3:
            legs = list(pts)
        else:
            legs, i = [pts[0]], 0
            while i < len(pts) - 1:
                j = len(pts) - 1
                while j > i + 1 and not self.line_free(pts[i], pts[j]):
                    j -= 1
                legs.append(pts[j])
                i = j
        out = [legs[0]]
        for a, b in zip(legs[:-1], legs[1:]):
            n = max(int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.1), 1)
            for k in range(1, n + 1):
                out.append((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
        return out
