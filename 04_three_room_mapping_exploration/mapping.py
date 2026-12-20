"""Occupancy mapping from the head depth camera. Pure numpy: no MuJoCo, no torch.

Pipeline, one call per depth frame:

    depth image --depth_to_points--> 3D points in the world frame
                --OccupancyGrid.integrate--> log-odds grid (2D, top-down)

The mapper never reads the simulator. It is handed a camera pose (rotation R_wc and position t_wc) and
a depth image, nothing else. Today the demo hands it the simulator's ground-truth pose. When
localisation is added, the pose it is handed will be an estimate instead, and this file does not change.

Conventions (MuJoCo's, same as perception.py): camera frame x right, y up, looking along -z;
world frame x forward at start, y left, z up; the depth image is z-depth in metres.

How a depth frame becomes a map
    * each pixel with a valid depth is a 3D point in the world frame;
    * points near the floor (z < floor_z) are evidence of free space: the ray from the sensor to
      them is empty, and nothing is learned about the cell they land in;
    * points between floor_z and ceil_z are obstacles: the ray to them is empty and the cell they
      land in is occupied;
    * points higher than ceil_z are ignored (a ceiling is not an obstacle for a walking robot).
    * free space is only credited where the ray is close to the floor (free_z_max, default 0.15 m).
      A ray that passes 0.5 m above a ball says nothing about the ball, and crediting it would erase low
      objects from a top-down map as soon as the camera, which is higher than they are, looks past them.
    Each cell holds log-odds L = log(p / (1 - p)). A hit adds l_occ, a pass-through adds l_free
    (negative), and L is clamped so that a cell can change its mind. L = 0 means "never observed".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------- geometry
def yaw_of_quat(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def depth_to_points(depth: np.ndarray, cam, R_wc: np.ndarray, t_wc: np.ndarray,
                    stride=(8, 8), max_depth: float = 30.0) -> np.ndarray:
    """Depth image -> (N, 3) world points. `cam` needs fx, fy, cx, cy (scene.CameraCfg).

    stride = (row step, column step). Azimuth resolution matters for a top-down map and elevation
    resolution sets how closely the floor hits are spaced, which matters because free space is credited
    near the floor end of each ray. The default is every 8th row and column (80 x 60 = 4800 rays for a
    640 x 480 image)."""
    h, w = depth.shape[:2]
    vs = np.arange(stride[0] // 2, h, stride[0])
    us = np.arange(stride[1] // 2, w, stride[1])
    uu, vv = np.meshgrid(us, vs)
    d = depth[vv, uu].astype(np.float64)
    ok = np.isfinite(d) & (d > 0.05) & (d < max_depth)
    u, v, d = uu[ok], vv[ok], d[ok]
    p_cam = np.stack([(u - cam.cx) / cam.fx * d, -(v - cam.cy) / cam.fy * d, -d], axis=1)
    return p_cam @ np.asarray(R_wc).reshape(3, 3).T + np.asarray(t_wc)


def dilate(m: np.ndarray, n: int = 1) -> np.ndarray:
    """Binary dilation with a 3x3 square, n times."""
    out = m.copy()
    for _ in range(n):
        p = np.pad(out, 1)
        out = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
               | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])
    return out


_PALETTE = [(200, 40, 40), (30, 120, 220), (200, 120, 0), (130, 40, 170), (0, 150, 130),
            (190, 60, 150), (90, 130, 0), (60, 60, 200), (160, 90, 40)]


def _label_color(label: str) -> tuple:
    return _PALETTE[sum(ord(c) for c in label) % len(_PALETTE)]


# ----------------------------------------------------------------------------- the grid
class OccupancyGrid:
    def __init__(self, bounds, res: float = 0.05, max_range: float = 5.0,
                 l_occ: float = 0.85, l_free: float = -0.4, l_clamp: float = 3.0,
                 occ_thresh: float = 0.5, free_thresh: float = -0.2,
                 floor_z: float = 0.06, ceil_z: float = 1.8, free_z_max: float = 0.15):
        self.x0, self.y0, x1, y1 = bounds
        self.res = res
        self.nx = int(round((x1 - self.x0) / res))
        self.ny = int(round((y1 - self.y0) / res))
        self.max_range = max_range
        self.l_occ, self.l_free, self.l_clamp = l_occ, l_free, l_clamp
        self.occ_thresh, self.free_thresh = occ_thresh, free_thresh
        self.floor_z, self.ceil_z, self.free_z_max = floor_z, ceil_z, free_z_max
        self.L = np.zeros((self.ny, self.nx), np.float32)  # indexed [iy, ix]
        self.n_scans = 0

    # -- cells <-> world
    def world_to_cell(self, x, y):
        return (np.floor((np.asarray(x) - self.x0) / self.res).astype(np.int64),
                np.floor((np.asarray(y) - self.y0) / self.res).astype(np.int64))

    def _inside(self, ix, iy):
        return (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)

    # -- state
    def occupied(self) -> np.ndarray:
        return self.L > self.occ_thresh

    def free(self) -> np.ndarray:
        return self.L < self.free_thresh

    def unknown(self) -> np.ndarray:
        return ~(self.occupied() | self.free())

    # -- the update
    def integrate(self, sensor_xyz, points: np.ndarray) -> None:
        """Ray-cast one scan into the grid. `points` are world-frame (N, 3)."""
        if len(points) == 0:
            return
        sx, sy, hs = float(sensor_xyz[0]), float(sensor_xyz[1]), float(sensor_xyz[2])
        dx, dy, z = points[:, 0] - sx, points[:, 1] - sy, points[:, 2]
        r = np.hypot(dx, dy)
        use = (r > 0.15) & (z <= self.ceil_z)
        dx, dy, z, r = dx[use], dy[use], z[use], r[use]
        if r.size == 0:
            return
        is_obstacle = z >= self.floor_z
        hit = is_obstacle & (r <= self.max_range)  # beyond max_range a hit is not trusted
        r_free = np.minimum(r, self.max_range) - self.res  # free space stops one cell short
        ux, uy = dx / r, dy / r

        # Free space only where the ray is within free_z_max of the floor. The ray height falls linearly
        # from hs (sensor) to z (the hit), so it first reaches free_z_max at this fraction of the way:
        drop = hs - z
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(drop > 1e-6, (hs - self.free_z_max) / drop, np.inf)
        frac = np.clip(frac, 0.0, 1.0)  # inf -> 1: a ray that never gets that low credits nothing
        s_start = frac * r
        seg = np.maximum(r_free - s_start, 0.0)
        step = self.res * 0.5
        K = int(seg.max() / step) + 1
        s = s_start[:, None] + np.arange(K)[None, :] * step
        along = s <= r_free[:, None]
        ix = np.floor((sx + ux[:, None] * s - self.x0) / self.res).astype(np.int64)
        iy = np.floor((sy + uy[:, None] * s - self.y0) / self.res).astype(np.int64)
        along &= self._inside(ix, iy)
        free_cells = np.unique(iy[along] * self.nx + ix[along])

        hix, hiy = self.world_to_cell(sx + dx[hit], sy + dy[hit])
        ok = self._inside(hix, hiy)
        occ_cells = np.unique(hiy[ok] * self.nx + hix[ok])

        # a cell that is a hit in this scan is not also counted as free in the same scan
        free_cells = np.setdiff1d(free_cells, occ_cells, assume_unique=True)
        flat = self.L.reshape(-1)  # view
        flat[free_cells] += self.l_free
        flat[occ_cells] += self.l_occ
        np.clip(flat, -self.l_clamp, self.l_clamp, out=flat)
        self.n_scans += 1

    def clear_unknown(self, x: float, y: float, r: float = 0.7, l: float = -0.4) -> None:
        """Mark never-observed cells within r of (x, y) as free. The robot is standing there, and the
        camera, which looks ahead and down, cannot see the ground right at its feet (about 0.6 m for the
        K1's head camera). Without this, that blind patch would look like unexplored territory."""
        ix0, iy0 = (int(v) for v in self.world_to_cell(x - r, y - r))
        ix1, iy1 = (int(v) for v in self.world_to_cell(x + r, y + r))
        ix0, iy0, ix1, iy1 = max(ix0, 0), max(iy0, 0), min(ix1, self.nx - 1), min(iy1, self.ny - 1)
        if ix1 < ix0 or iy1 < iy0:
            return
        sub = self.L[iy0: iy1 + 1, ix0: ix1 + 1]  # a view
        yy, xx = np.mgrid[iy0: iy1 + 1, ix0: ix1 + 1]
        near = np.hypot(self.x0 + (xx + 0.5) * self.res - x, self.y0 + (yy + 0.5) * self.res - y) <= r
        sub[near & (sub == 0)] = l

    # -- scoring against a known layout (simulation only)
    def score(self, truth: "Truth") -> dict:
        """recall: share of the true obstacle cells that have a mapped obstacle within one cell.
        precision: share of mapped obstacle cells that lie within two cells of a true obstacle.
        free: share of the true free floor inside the rooms that the map has marked free."""
        occ = self.occupied()
        t = truth.occ
        return {
            "recall": float((dilate(occ, 1) & t).sum() / max(int(t.sum()), 1)),
            "precision": float((occ & dilate(t, 2)).sum() / max(int(occ.sum()), 1)),
            "free": float((self.free() & truth.free).sum() / max(int(truth.free.sum()), 1)),
        }

    # -- drawing
    def to_image(self, scale: int = 2, robot=None, fov=None, truth: "Truth | None" = None,
                 objects=None, path=None, goal=None, frontiers=None) -> np.ndarray:
        """RGB image of the map, +x to the right and +y up. robot = (x, y, yaw); fov = (heading,
        half_angle, length_m) draws the camera's view wedge. truth (optional) tints the true obstacle
        cells that the map has not found yet, so you can see what is still missing. Overlays: objects =
        list of MapObject (footprint circle + label), path = [(x, y), ...], goal = (x, y), frontiers =
        [(x, y), ...] (orange dots: edges of the explored area the explorer may head for)."""
        img = np.full((self.ny, self.nx, 3), (112, 112, 122), np.uint8)
        occ, free = self.occupied(), self.free()
        img[free] = (238, 238, 238)
        if truth is not None:
            img[truth.occ & ~occ & ~free] = (255, 190, 190)
        img[occ] = (15, 15, 25)
        img = img[::-1]
        img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1).copy()
        if frontiers:
            for fx, fy in frontiers:
                px, py = self._px(fx, fy, scale)
                xi, yi = int(px), int(py)
                if 1 <= xi < img.shape[1] - 1 and 1 <= yi < img.shape[0] - 1:
                    img[yi - 1: yi + 2, xi - 1: xi + 2] = (255, 150, 0)
        if path and len(path) > 1:
            for (ax_, ay_), (bx_, by_) in zip(path[:-1], path[1:]):
                self._line(img, ax_, ay_, bx_, by_, scale, (30, 170, 70))
        if goal is not None:
            gx, gy = goal
            for dx_, dy_ in ((0.12, 0.12), (0.12, -0.12)):
                self._line(img, gx - dx_, gy - dy_, gx + dx_, gy + dy_, scale, (0, 150, 0))
        for o in objects or []:
            self._circle(img, o.x, o.y, o.radius, scale, _label_color(o.label))
        if fov is not None and robot is not None:
            hd, half, ln = fov
            for sgn in (-1, 1):
                a = hd + sgn * half
                self._line(img, robot[0], robot[1], robot[0] + ln * math.cos(a),
                           robot[1] + ln * math.sin(a), scale, (60, 140, 255))
        if robot is not None:
            x, y, yaw = robot
            self._line(img, x, y, x + 0.35 * math.cos(yaw), y + 0.35 * math.sin(yaw), scale, (220, 40, 40))
            px, py = self._px(x, y, scale)
            yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
            img[(xx - px) ** 2 + (yy - py) ** 2 <= (2.2 * scale) ** 2] = (220, 40, 40)
        if objects:
            try:
                from PIL import Image, ImageDraw

                im = Image.fromarray(img)
                dr = ImageDraw.Draw(im)
                for o in objects:
                    px, py = self._px(o.x, o.y, scale)
                    dr.text((px + o.radius / self.res * scale + 2, py - 5), o.label, fill=_label_color(o.label))
                img = np.asarray(im).copy()
            except ImportError:
                pass  # without pillow the circles are still drawn, just not labelled
        return img

    def _circle(self, img, wx, wy, r_m, scale, color) -> None:
        px, py = self._px(wx, wy, scale)
        r = r_m / self.res * scale
        x0, x1 = int(max(px - r - 2, 0)), int(min(px + r + 3, img.shape[1]))
        y0, y1 = int(max(py - r - 2, 0)), int(min(py + r + 3, img.shape[0]))
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (xx - px) ** 2 + (yy - py) ** 2
        img[y0:y1, x0:x1][(d2 <= r * r) & (d2 >= (r - 1.6) ** 2)] = color
        img[y0:y1, x0:x1][d2 <= 2.0] = color

    def _px(self, wx: float, wy: float, scale: int):
        return (wx - self.x0) / self.res * scale, (self.ny - (wy - self.y0) / self.res) * scale

    def _line(self, img, x0, y0, x1, y1, scale, color) -> None:
        ax, ay = self._px(x0, y0, scale)
        bx, by = self._px(x1, y1, scale)
        n = int(max(abs(bx - ax), abs(by - ay))) + 1
        xs = np.round(np.linspace(ax, bx, n)).astype(int)
        ys = np.round(np.linspace(ay, by, n)).astype(int)
        ok = (xs >= 0) & (xs < img.shape[1]) & (ys >= 0) & (ys < img.shape[0])
        img[ys[ok], xs[ok]] = color

    def save_png(self, filename: str, **kw) -> None:
        from PIL import Image

        Image.fromarray(self.to_image(**kw)).save(filename)


# ----------------------------------------------------------------------------- objects
@dataclass
class MapObject:
    label: str
    x: float  # estimated centre on the floor plan, world frame
    y: float
    radius: float = 0.2  # footprint radius; only ever grows (see ObjectMemory.observe)
    n: int = 1  # detections so far
    last_seen: float = 0.0
    best_range: float = 1e9  # closest camera distance any sighting came from: nearer views are more accurate


def _box_median_depth(depth: np.ndarray, box: tuple, far: float = 30.0):
    """Depth of the object's near surface: the 25th percentile over the middle of the pixel box.
    Not the median: a table or chair is mostly gaps, and the median of its box lands on the wall
    behind it. Whatever is behind an object is farther than the object, so a low percentile
    picks the object itself."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    w, h = x1 - x0, y1 - y0
    ya, yb = y0 + int(0.2 * h), y1 - int(0.2 * h)
    xa, xb = x0 + int(0.2 * w), x1 - int(0.2 * w)
    patch = depth[max(ya, 0): max(yb, ya + 1), max(xa, 0): max(xb, xa + 1)]
    patch = patch[(patch > 0.05) & (patch < far)]
    return float(np.percentile(patch, 25)) if patch.size else None


def _ground_contact(box: tuple, cam, R_wc, t_wc, img_h: int):
    """Where the bottom edge of a detection box meets the floor, as a world point; None if the box is cut
    off by the bottom of the image or its bottom ray does not reach the floor. For an object standing on
    the floor this is the near edge of its footprint. It needs no depth reading, so it works for sparse
    objects (a table is mostly gaps) where a depth lookup inside the box lands on the wall behind."""
    x0, y0, x1, y1 = box
    if y1 >= img_h - 3:
        return None
    u, v = (x0 + x1) / 2, y1 + 1.0
    d = np.asarray(R_wc).reshape(3, 3) @ np.array([(u - cam.cx) / cam.fx, -(v - cam.cy) / cam.fy, -1.0])
    if d[2] > -0.02:
        return None
    return np.asarray(t_wc) + (-float(t_wc[2]) / d[2]) * d


class ObjectMemory:
    """Named objects the robot has seen, with a position and a footprint.

    Why it exists: the occupancy grid is built from a camera that is higher than most objects and has a
    blind zone near the feet, so low objects can be thin, patchy or missing in it. Each detection gives a
    label, a depth and a pixel box; from those the memory keeps a footprint circle that the planner stamps
    into its obstacle map as a solid disc, and that the robot remembers once it is out of sight.

    The near edge of the footprint comes from where the bottom of the detection box meets the floor (or,
    if the box is cut off at the bottom of the image, from a depth reading). The centre is that point
    pushed away from the camera by the radius, and the radius is half the width of the pixel box converted
    to metres at that range. A box that touches the side of the image is cut off, so it is not allowed
    to set the radius (it would be too small)."""

    def __init__(self, gate: float = 1.0, ema: float = 0.35, default_radius: float = 0.2,
                 min_radius: float = 0.10, max_radius: float = 0.6, max_range: float = 4.5,
                 min_obs: int = 3):
        self.items: list[MapObject] = []
        self.min_obs = min_obs  # sightings before an object counts (one bad depth reading must not make a ghost)
        self.gate, self.ema = gate, ema
        self.default_radius, self.min_radius, self.max_radius = default_radius, min_radius, max_radius
        self.max_range = max_range

    def confirmed(self) -> list:
        """Objects seen at least min_obs times. Planning and avoidance use only these."""
        return [o for o in self.items if o.n >= self.min_obs]

    def observe(self, t: float, label: str, box: tuple, depth: np.ndarray, cam, R_wc, t_wc, grid=None):
        """Fold one detection in. Returns (MapObject, is_new_and_confirmed) or None if rejected.
        If a grid is given, an observation whose footprint lies on cells the map has confidently seen
        as bare floor is rejected: free space is only credited near the floor, so an object cannot
        really be standing there and the position must be wrong (typically a depth reading that
        picked up a door frame or the wall behind)."""
        x0, y0, x1, y1 = box
        p = _ground_contact(box, cam, R_wc, t_wc, depth.shape[0])
        if p is not None:
            z = float(np.hypot(*(p[:2] - np.asarray(t_wc)[:2])))  # horizontal range, used for the width
        else:  # bottom cut off: fall back to a depth reading inside the box
            z = _box_median_depth(depth, box)
            if z is None:
                return None
            u, v = (x0 + x1) / 2, (y0 + y1) / 2
            p_cam = np.array([(u - cam.cx) / cam.fx * z, -(v - cam.cy) / cam.fy * z, -z])
            p = np.asarray(R_wc).reshape(3, 3) @ p_cam + np.asarray(t_wc)
        if z > self.max_range:
            return None
        d = p[:2] - np.asarray(t_wc)[:2]
        rng = float(np.hypot(*d))
        if rng < 1e-6:
            return None
        u_dir = d / rng
        truncated = x0 <= 2 or x1 >= depth.shape[1] - 3
        width = (x1 - x0) * z / cam.fx
        r_obs = float(np.clip(width / 2, self.min_radius, self.max_radius))

        best, best_d = None, self.gate
        for o in self.items:
            if o.label != label:
                continue
            dd = float(np.hypot(o.x - p[0], o.y - p[1]))
            if dd < best_d:
                best, best_d = o, dd
        is_new = best is None
        radius = (self.default_radius if truncated else r_obs) if is_new else (
            best.radius if truncated else max(best.radius, r_obs))
        cx, cy = p[0] + u_dir[0] * radius, p[1] + u_dir[1] * radius
        if grid is not None and self._on_known_floor(grid, cx, cy, radius):
            return None
        if is_new:
            best = MapObject(label, float(cx), float(cy), radius, 0, t, rng)
            self.items.append(best)
        else:
            best.radius = radius
            # Trust near views over far ones: a table seen edge-on from 4 m is a sliver of pixels and its
            # depth is unreliable, while the same table from 2 m is easy. A nearer sighting pulls the
            # estimate hard, a similar one nudges it, a much farther one is ignored for position.
            if rng <= best.best_range:
                a = 0.6
            elif rng <= 1.3 * best.best_range:
                a = self.ema * 0.7
            else:
                a = 0.0
            best.x, best.y = a * float(cx) + (1 - a) * best.x, a * float(cy) + (1 - a) * best.y
        best.best_range = min(best.best_range, rng)
        best.n += 1
        best.last_seen = t
        return best, best.n == self.min_obs

    @staticmethod
    def _on_known_floor(grid, cx: float, cy: float, radius: float) -> bool:
        pts = [(cx, cy)] + [(cx + 0.5 * radius * math.cos(a), cy + 0.5 * radius * math.sin(a))
                            for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        free = 0
        for x, y in pts:
            ix, iy = (int(v) for v in grid.world_to_cell(x, y))
            if 0 <= ix < grid.nx and 0 <= iy < grid.ny and grid.L[iy, ix] < grid.free_thresh:
                free += 1
        return free >= 8

    def find(self, label: str):
        """The most-seen confirmed entry with this label (labels are canonical names, e.g. 'water bottle')."""
        c = [o for o in self.confirmed() if o.label == label]
        return max(c, key=lambda o: o.n) if c else None


# ----------------------------------------------------------------------------- ground truth (for scoring only)
@dataclass
class Truth:
    occ: np.ndarray  # bool (ny, nx): cells covered by a wall or object
    free: np.ndarray  # bool (ny, nx): floor inside a room, clear of obstacles by a cell


def rasterize_truth(grid: OccupancyGrid, footprints: list, room_rects: list) -> Truth:
    """footprints from scene.World.footprints(); room_rects = [(x0, y0, x1, y1), ...]."""
    xs = grid.x0 + (np.arange(grid.nx) + 0.5) * grid.res
    ys = grid.y0 + (np.arange(grid.ny) + 0.5) * grid.res
    X, Y = np.meshgrid(xs, ys)
    pad = 0.5 * grid.res  # thin objects would otherwise fall between cell centres
    occ = np.zeros((grid.ny, grid.nx), bool)
    for fp in footprints:
        if fp[0] == "rect":
            _, cx, cy, hx, hy, yaw = fp
            c, s = math.cos(yaw), math.sin(yaw)
            u = (X - cx) * c + (Y - cy) * s
            v = -(X - cx) * s + (Y - cy) * c
            occ |= (np.abs(u) <= hx + pad) & (np.abs(v) <= hy + pad)
        else:
            _, cx, cy, r = fp
            occ |= (X - cx) ** 2 + (Y - cy) ** 2 <= (r + pad) ** 2
    free = np.zeros_like(occ)
    for x0, y0, x1, y1 in room_rects:
        free |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    free &= ~dilate(occ, 1)
    return Truth(occ, free)
