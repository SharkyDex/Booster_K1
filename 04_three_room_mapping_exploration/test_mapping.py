"""Headless check of mapping.py. No robot, no walk policy, no GL context.

A small numpy ray-caster plays the part of the depth camera: it shoots one ray per pixel against the
walls of scene.three_room_world() and returns a z-depth image, using the same camera conventions as
MuJoCo. A scripted "robot" tours the rooms with its head panning, and the map is scored against the
true layout.

    python 04_three_room_mapping_exploration/test_mapping.py            # prints the scores, exits non-zero on failure
    python 04_three_room_mapping_exploration/test_mapping.py --save /tmp/map.png
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapping  # noqa: E402
import scene  # noqa: E402

CAM_HEIGHT = 0.82  # m above the floor (K1 head camera: trunk 0.57 + head offsets)
CAM_PITCH = 0.26  # rad looking down: the 15 deg mount plus a little head pitch


def camera_pose(x, y, heading):
    """R_wc, t_wc for a camera at (x, y), looking along `heading`, pitched down. Columns of R_wc are
    the camera's right, up and backward axes in world coordinates (MuJoCo convention)."""
    f = np.array([math.cos(CAM_PITCH) * math.cos(heading), math.cos(CAM_PITCH) * math.sin(heading), -math.sin(CAM_PITCH)])
    right = np.array([math.sin(heading), -math.cos(heading), 0.0])
    up = np.cross(right, f)
    return np.stack([right, up, -f], axis=1), np.array([x, y, CAM_HEIGHT])


def render_depth(world, cam, R, t):
    """z-depth image of the walls and the floor."""
    h, w = cam.height, cam.width
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    d_cam = np.stack([(uu - cam.cx) / cam.fx, -(vv - cam.cy) / cam.fy, -np.ones_like(uu, float)], -1).reshape(-1, 3)
    d = d_cam @ R.T  # world directions, scaled so that the camera z-depth equals the ray parameter
    best = np.full(len(d), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = -t[2] / d[:, 2]  # floor
        best = np.where((d[:, 2] < 0) & (tf > 0), tf, best)
        for wall in world.walls:
            lo = np.array([wall.cx - wall.hx, wall.cy - wall.hy, 0.0])
            hi = np.array([wall.cx + wall.hx, wall.cy + wall.hy, wall.height])
            t1, t2 = (lo - t) / d, (hi - t) / d
            tmin = np.nanmax(np.minimum(t1, t2), axis=1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=1)
            ok = (tmax >= np.maximum(tmin, 0)) & (tmin > 0)
            best = np.where(ok & (tmin < best), tmin, best)
    best[~np.isfinite(best)] = 100.0
    return best.reshape(h, w)


def tour():
    """(x, y, heading) samples: spin in A, through the A|B door, across B, through the B|C door, spin in C."""
    pts = []
    for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):  # spin in place in A
        pts.append((0.0, 0.0, a))
    way = [(0, 0), (1.2, -0.8), (2.8, -0.8), (4.0, 0.0), (4.8, 1.2), (4.8, 2.8), (4.0, 4.0)]
    for (xa, ya), (xb, yb) in zip(way[:-1], way[1:]):
        hd = math.atan2(yb - ya, xb - xa)
        for s in np.linspace(0, 1, 8, endpoint=False):
            pts.append((xa + s * (xb - xa), ya + s * (yb - ya), hd))
    for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):  # spin in place in C
        pts.append((4.0, 4.0, a))
    for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):  # and in B, back at the door
        pts.append((4.8, 1.2, a))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default=None, help="write the final map as a PNG (needs pillow)")
    args = ap.parse_args()

    world = scene.three_room_world()
    walls_only = scene.World(world.rooms, world.walls, [], world.bounds)  # the test camera sees walls only
    grid = mapping.OccupancyGrid(world.bounds)
    truth = mapping.rasterize_truth(grid, walls_only.footprints(), [(r.x0, r.y0, r.x1, r.y1) for r in world.rooms])
    cam = scene.CameraCfg(width=320, height=240)

    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {name} {detail}")

    # 1. one scan from the middle of room A: the four walls must appear where they really are
    one = mapping.OccupancyGrid(world.bounds)
    for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
        R, t = camera_pose(0.0, 0.0, a)
        one.integrate(t, mapping.depth_to_points(render_depth(walls_only, cam, R, t), cam, R, t, stride=(8, 4)))
    s1 = one.score(truth)
    print("room A only, 12 headings:", {k: round(v, 2) for k, v in s1.items()})
    check("walls land on the true walls", s1["precision"] > 0.95, f"precision {s1['precision']:.2f}")

    # 2. the tour
    for x, y, hd in tour():
        for off in (-0.5, 0.0, 0.5):  # head pan during the step
            R, t = camera_pose(x, y, hd + off)
            pts = mapping.depth_to_points(render_depth(walls_only, cam, R, t), cam, R, t, stride=(8, 4))
            grid.integrate(t, pts)
    s = grid.score(truth)
    print(f"full tour, {grid.n_scans} scans:", {k: round(v, 2) for k, v in s.items()})
    check("most true wall cells found", s["recall"] > 0.80, f"recall {s['recall']:.2f}")
    check("mapped walls are real walls", s["precision"] > 0.93, f"precision {s['precision']:.2f}")
    check("most of the floor marked free", s["free"] > 0.70, f"free {s['free']:.2f}")

    # 3. both doorways must be open in the map, and the wall beside them closed
    def cell_state(x, y):
        ix, iy = grid.world_to_cell(x, y)
        return "occ" if grid.occupied()[iy, ix] else "free" if grid.free()[iy, ix] else "unknown"

    check("A|B doorway is free", cell_state(2.0, -0.8) == "free", cell_state(2.0, -0.8))
    check("B|C doorway is free", cell_state(4.8, 2.0) == "free", cell_state(4.8, 2.0))
    check("wall beside the A|B door is occupied", cell_state(2.0, 1.0) == "occ", cell_state(2.0, 1.0))

    if args.save:
        grid.save_png(args.save, scale=3, truth=truth)
        print("saved", args.save)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
