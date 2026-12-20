"""Scene for the K1 "walk to the named object" demo.

Loads Booster's K1 MJCF with MuJoCo's MjSpec API, then adds
  * a head camera attached to the (empty) `head_realsense_rgb_link` body that the XML already has
  * a handful of static everyday objects (chair, table, bottle, ...) built from primitive shapes

Everything is added in memory, so booster_assets is not modified.

Important: the objects are STATIC geoms (no joints). booster_deploy reads the robot's joints as
`qpos[7:]`, so any free-floating object would corrupt the joint vector.
Requires MuJoCo >= 3.2 (MjSpec).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

HEAD_CAM_BODY = "head_realsense_rgb_link"
HEAD_CAM_NAME = "head_cam"

# The URDF/MJCF realsense frame is an *optical* frame (z forward, x right, y down), pitched ~15 deg
# down. A MuJoCo camera looks along -z with +y up, so it is that frame rotated 180 deg about x.
_CAM_XYAXES = [1, 0, 0, 0, -1, 0]


@dataclass
class CameraCfg:
    width: int = 640
    height: int = 480
    fovy_deg: float = 58.0  # ASSUMPTION: close to a D435-class RGB camera (~70 deg horizontal)

    @property
    def fy(self) -> float:
        return (self.height / 2) / np.tan(np.radians(self.fovy_deg) / 2)

    @property
    def fx(self) -> float:
        return self.fy  # square pixels

    @property
    def cx(self) -> float:
        return self.width / 2

    @property
    def cy(self) -> float:
        return self.height / 2


@dataclass
class Part:
    """One primitive of a composite object. pos is the part centre relative to the object's floor
    point (x, y, z up); size follows MuJoCo: box/ellipsoid (x,y,z) half-sizes, cylinder (radius,
    half_height), sphere (radius,), capsule (radius, half_length)."""

    shape: str
    size: tuple
    pos: tuple
    rgba: tuple


@dataclass
class SceneObject:
    name: str  # canonical name, e.g. "chair"
    parts: list
    xy: tuple  # world position on the floor (robot starts at the origin facing +x)
    yaw: float = 0.0  # radians, rotation of the whole object about z
    aliases: tuple = ()  # other words a user may use for it

    def names(self) -> tuple:
        return (self.name,) + tuple(self.aliases)

    def geom_name(self, i: int) -> str:
        return "obj_" + self.name.replace(" ", "_") + f"_{i}"


def find_object(objects: list, query: str):
    """The scene object a typed phrase refers to ("the water bottle", "bin", ...), or None.
    Whole-word match on the canonical name or an alias; the longest matching phrase wins."""
    q = " " + " ".join(query.lower().replace("-", " ").split()) + " "
    best, best_len = None, 0
    for o in objects:
        for n in o.names():
            if f" {n} " in q and len(n) > best_len:
                best, best_len = o, len(n)
    return best


_WOOD = (0.55, 0.36, 0.18, 1)
_DARK = (0.12, 0.12, 0.14, 1)


def _chair(xy, yaw=0.0):
    p = [Part("box", (0.21, 0.21, 0.02), (0, 0, 0.45), _WOOD),  # seat
         Part("box", (0.02, 0.21, 0.24), (-0.19, 0, 0.69), _WOOD)]  # back
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.append(Part("box", (0.02, 0.02, 0.215), (0.18 * sx, 0.18 * sy, 0.215), _WOOD))
    return SceneObject("chair", p, xy, yaw, ("seat",))


def _table(xy, yaw=0.0):
    c = (0.78, 0.62, 0.42, 1)
    p = [Part("box", (0.45, 0.30, 0.025), (0, 0, 0.72), c)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.append(Part("box", (0.025, 0.025, 0.35), (0.40 * sx, 0.25 * sy, 0.35), c))
    return SceneObject("table", p, xy, yaw, ("desk",))


def _plant(xy, yaw=0.0):
    p = [Part("cylinder", (0.13, 0.12), (0, 0, 0.12), (0.72, 0.35, 0.22, 1)),  # terracotta pot
         Part("ellipsoid", (0.24, 0.24, 0.30), (0, 0, 0.50), (0.12, 0.55, 0.15, 1)),
         Part("ellipsoid", (0.15, 0.15, 0.20), (0.07, 0.06, 0.82), (0.16, 0.65, 0.20, 1))]
    return SceneObject("potted plant", p, xy, yaw, ("plant", "houseplant"))


def _trash(xy, yaw=0.0):
    p = [Part("cylinder", (0.17, 0.27), (0, 0, 0.27), (0.25, 0.28, 0.32, 1)),
         Part("cylinder", (0.185, 0.015), (0, 0, 0.545), (0.18, 0.20, 0.23, 1))]
    return SceneObject("trash can", p, xy, yaw, ("trash", "bin", "garbage can", "rubbish bin", "waste bin"))


def _backpack(xy, yaw=0.0):
    p = [Part("box", (0.14, 0.22, 0.25), (0, 0, 0.25), (0.15, 0.25, 0.60, 1)),
         Part("box", (0.06, 0.18, 0.12), (0.17, 0, 0.14), (0.12, 0.20, 0.50, 1)),  # front pocket
         Part("capsule", (0.03, 0.12), (0, 0, 0.52), (0.10, 0.10, 0.12, 1))]  # top handle
    return SceneObject("backpack", p, xy, yaw, ("bag", "rucksack"))


def _bottle(xy, yaw=0.0):
    p = [Part("cylinder", (0.05, 0.14), (0, 0, 0.14), (0.25, 0.55, 0.90, 1)),
         Part("cylinder", (0.025, 0.05), (0, 0, 0.33), (0.25, 0.55, 0.90, 1)),
         Part("cylinder", (0.03, 0.02), (0, 0, 0.40), (0.95, 0.95, 0.95, 1))]  # cap
    return SceneObject("water bottle", p, xy, yaw, ("bottle",))


def _carton(xy, yaw=0.0):
    p = [Part("box", (0.22, 0.17, 0.15), (0, 0, 0.15), (0.75, 0.58, 0.36, 1)),
         Part("box", (0.225, 0.04, 0.152), (0, 0, 0.15), (0.85, 0.75, 0.55, 1))]  # tape strip
    return SceneObject("cardboard box", p, xy, yaw, ("box", "package", "carton"))


def _ball(xy, yaw=0.0):
    p = [Part("sphere", (0.11,), (0, 0, 0.11), (0.96, 0.96, 0.96, 1))]
    for dx, dy, dz in ((0.10, 0, 0.11), (-0.05, 0.09, 0.14), (-0.05, -0.09, 0.14), (0, 0, 0.22)):
        p.append(Part("sphere", (0.035,), (dx, dy, dz), (0.08, 0.08, 0.08, 1)))
    return SceneObject("soccer ball", p, xy, yaw, ("ball", "football"))


def _suitcase(xy, yaw=0.0):
    p = [Part("box", (0.20, 0.30, 0.32), (0, 0, 0.32), (0.70, 0.10, 0.12, 1)),
         Part("box", (0.03, 0.12, 0.10), (0, 0, 0.72), (0.15, 0.15, 0.15, 1))]  # handle
    return SceneObject("suitcase", p, xy, yaw, ("luggage",))


def default_objects() -> list[SceneObject]:
    """Nine everyday objects: six ahead of the robot, one to its left, one to its right, one behind it.
    The robot starts at the origin facing +x. They are rough primitive-built stand-ins, not scans."""
    return [
        _chair((3.0, 1.3), yaw=math.pi),
        _table((4.4, -0.6)),
        _bottle((2.4, -1.6)),
        _carton((3.6, 2.2)),
        _plant((0.8, 2.6)),
        _trash((1.2, -2.6)),
        _backpack((-2.4, 0.4)),
        _ball((5.4, 1.4)),
        _suitcase((5.2, -1.6), yaw=0.4),
    ]


# ----------------------------------------------------------------------------- rooms and walls
@dataclass
class Wall:
    """An axis-aligned wall segment: centre, half extents in x/y, height (z from 0 to height)."""

    cx: float
    cy: float
    hx: float
    hy: float
    height: float = 1.6
    rgba: tuple = (0.86, 0.85, 0.80, 1)


@dataclass
class Room:
    """A rectangular room. Only used for the floor tint and for scoring the map."""

    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    rgba: tuple = (0.9, 0.9, 0.9, 1)

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


def _part_zspan(p: Part) -> tuple:
    z = p.pos[2]
    if p.shape == "box" or p.shape == "ellipsoid":
        h = p.size[2]
    elif p.shape == "cylinder":
        h = p.size[1]
    elif p.shape == "capsule":
        h = p.size[1] + p.size[0]
    else:  # sphere
        h = p.size[0]
    return z - h, z + h


@dataclass
class World:
    rooms: list
    walls: list
    objects: list
    bounds: tuple  # (x0, y0, x1, y1) in metres: the area the occupancy map covers

    def room_at(self, x: float, y: float):
        for r in self.rooms:
            if r.contains(x, y):
                return r.name
        return None

    def footprints(self) -> list:
        """Floor-plan shapes of everything solid, for scoring a map against the truth:
        ("rect", cx, cy, hx, hy, yaw) and ("circle", cx, cy, r). Parts that are entirely below the
        floor band or above the sensor band are left out, the same way the mapper ignores them."""
        fp = [("rect", w.cx, w.cy, w.hx, w.hy, 0.0) for w in self.walls]
        for o in self.objects:
            c, s = math.cos(o.yaw), math.sin(o.yaw)
            for p in o.parts:
                zlo, zhi = _part_zspan(p)
                if zhi < 0.06 or zlo > 1.8:
                    continue
                lx, ly, _ = p.pos
                cx, cy = o.xy[0] + c * lx - s * ly, o.xy[1] + s * lx + c * ly
                if p.shape == "box":
                    fp.append(("rect", cx, cy, p.size[0], p.size[1], o.yaw))
                elif p.shape == "ellipsoid":
                    fp.append(("circle", cx, cy, max(p.size[0], p.size[1])))
                else:
                    fp.append(("circle", cx, cy, p.size[0]))
        return fp


def axis_wall(p0, p1, gaps=(), thick=0.1, height=1.6) -> list:
    """Wall along an axis-aligned line from p0 to p1, with doorway gaps given as (start, end)
    coordinates along the wall (x for a horizontal wall, y for a vertical one). Segment ends that are
    not next to a gap are pushed out by half the thickness so corners close."""
    (x0, y0), (x1, y1) = p0, p1
    horizontal = abs(y1 - y0) < 1e-9
    a0, a1 = (min(x0, x1), max(x0, x1)) if horizontal else (min(y0, y1), max(y0, y1))
    edges = [a0]
    for g0, g1 in sorted(gaps):
        edges += [g0, g1]
    edges.append(a1)
    out = []
    for s0, s1 in zip(edges[0::2], edges[1::2]):
        if s1 - s0 < 1e-6:
            continue
        lo = s0 - thick / 2 if s0 == a0 else s0
        hi = s1 + thick / 2 if s1 == a1 else s1
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        if horizontal:
            out.append(Wall(mid, y0, half, thick / 2, height))
        else:
            out.append(Wall(x0, mid, thick / 2, half, height))
    return out


def three_room_world() -> World:
    """Three 4 x 4 m rooms in an L:

            y=6  +---------+
                 |    C    |
            y=2  +----  ---+---------+        door B|C at x 4.2..5.4
                 |    B    |
        y=-2 +---+---------+
             | A  (start)  |                  door A|B at y -1.4..-0.2 (wall x=2)
             +----+

    The robot starts at the origin in room A facing +x, i.e. toward the wall with the doorway
    off to its right. Doorways are 1.2 m wide. Objects are spread over the rooms so that most of
    them cannot be seen from the start."""
    walls = []
    walls += axis_wall((-2, -2), (-2, 2))  # A west
    walls += axis_wall((-2, -2), (6, -2))  # south, A and B
    walls += axis_wall((-2, 2), (2, 2))  # A north
    walls += axis_wall((6, -2), (6, 6))  # east, B and C
    walls += axis_wall((2, 6), (6, 6))  # C north
    walls += axis_wall((2, 2), (2, 6))  # C west
    walls += axis_wall((2, -2), (2, 2), gaps=[(-1.4, -0.2)])  # A | B
    walls += axis_wall((2, 2), (6, 2), gaps=[(4.2, 5.4)])  # B | C
    rooms = [
        Room("room A", -2, -2, 2, 2, (0.80, 0.86, 0.95, 1)),
        Room("room B", 2, -2, 6, 2, (0.84, 0.93, 0.81, 1)),
        Room("room C", 2, 2, 6, 6, (0.96, 0.88, 0.80, 1)),
    ]
    objects = [
        _backpack((-1.4, -1.2), yaw=0.5),  # room A
        _plant((-1.3, 1.3)),
        _table((4.3, -0.5)),  # room B
        _bottle((5.4, -1.4)),
        _trash((2.6, 1.4)),
        _chair((3.2, 4.8), yaw=math.pi),  # room C
        _suitcase((5.3, 5.2), yaw=0.4),
        _ball((3.2, 2.9)),
        _carton((5.4, 3.4)),
    ]
    return World(rooms, walls, objects, bounds=(-2.5, -2.5, 6.5, 6.5))


_TYPES = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID,
}


def build_model(
    mjcf_path: str,
    objects: list[SceneObject] | None = None,
    camera: CameraCfg | None = None,
    world: World | None = None,
    customize=None,
) -> mujoco.MjModel:
    """customize: optional callable(spec) run just before compiling, for per-episode changes such as
    lights (used by the VLA data generator). Existing callers are unaffected."""
    camera = camera or CameraCfg()
    if objects is None:
        objects = world.objects if world is not None else default_objects()

    spec = mujoco.MjSpec.from_file(mjcf_path)

    body = spec.body(HEAD_CAM_BODY)
    if body is None:
        raise RuntimeError(f"body '{HEAD_CAM_BODY}' not found in {mjcf_path}")
    body.add_camera(
        name=HEAD_CAM_NAME,
        pos=[0, 0, 0],
        xyaxes=_CAM_XYAXES,
        fovy=camera.fovy_deg,
    )

    if world is not None:
        for i, r in enumerate(world.rooms):  # floor tint: visual only, no collisions
            spec.worldbody.add_geom(
                name=f"floor_{i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[(r.x1 - r.x0) / 2, (r.y1 - r.y0) / 2, 0.005],
                pos=[(r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, 0.005],
                rgba=list(r.rgba),
                contype=0,
                conaffinity=0,
            )
        for i, w in enumerate(world.walls):
            spec.worldbody.add_geom(
                name=f"wall_{i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[w.hx, w.hy, w.height / 2],
                pos=[w.cx, w.cy, w.height / 2],
                rgba=list(w.rgba),
            )

    for o in objects:
        c, s = math.cos(o.yaw), math.sin(o.yaw)
        for i, part in enumerate(o.parts):
            lx, ly, lz = part.pos
            spec.worldbody.add_geom(
                name=o.geom_name(i),
                type=_TYPES[part.shape],
                size=list(part.size) + [0.0] * (3 - len(part.size)),
                pos=[o.xy[0] + c * lx - s * ly, o.xy[1] + s * lx + c * ly, lz],
                quat=[math.cos(o.yaw / 2), 0, 0, math.sin(o.yaw / 2)],
                rgba=list(part.rgba),
            )

    # The checker floor is reflective by default; mirror images of the objects confuse detectors.
    try:
        spec.material("matplane").reflectance = 0.0
    except Exception:
        pass  # material name differs in some booster_assets versions; harmless

    if customize is not None:
        customize(spec)

    # Offscreen buffer must be at least as large as the render size.
    spec.visual.global_.offwidth = max(camera.width, 640)
    spec.visual.global_.offheight = max(camera.height, 480)
    return spec.compile()
