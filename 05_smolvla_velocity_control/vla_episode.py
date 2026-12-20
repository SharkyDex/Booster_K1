"""Episode specification for the K1 walk-to-object VLA task: what is in the scene, how episodes are sampled,
which combinations are held out, and how a spec becomes a MuJoCo world. Pure Python + numpy (MuJoCo is only
touched by scene.build_model, which the generator calls).

Design (agreed in the planning chat):
  * 5 shapes x 5 colors = 25 combinations; the 5 on the diagonal below are HELD OUT of every training scene
    (neither as target nor as distractor), so "red box" is never seen in training but "red" and "box" both are.
  * the instruction always names color AND shape, because distractors share the target's color or its shape.
  * 2-4 distractors; at least one shares the target's color, at least one shares its shape.
  * splits: train / val / test_pos (new layouts) / test_combo (held-out target) / test_bg (new floors, walls, light)
  * everything about an episode is a function of (split, index), so any episode can be regenerated exactly.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

import scene

SHAPES = ["ball", "box", "can", "pill", "egg"]
COLORS = {  # nominal RGB; each object gets a small random jitter so colors are classes, not exact values
    "red": (0.85, 0.10, 0.10),
    "green": (0.10, 0.70, 0.15),
    "blue": (0.12, 0.25, 0.90),
    "yellow": (0.95, 0.85, 0.10),
    "purple": (0.55, 0.20, 0.75),
}
HELD_OUT = (("red", "box"), ("green", "can"), ("blue", "pill"), ("yellow", "egg"), ("purple", "ball"))
TRAIN_COMBOS = [(c, s) for c in COLORS for s in SHAPES if (c, s) not in HELD_OUT]

SPLITS = ("train", "val", "test_pos", "test_combo", "test_bg")
_SPLIT_ID = {s: i for i, s in enumerate(SPLITS)}

TEMPLATES = ["go to the {c} {s}", "walk to the {c} {s}", "walk up to the {c} {s}",
             "head to the {c} {s}", "move to the {c} {s}"]

FLOORS_TRAIN = [(0.68, 0.68, 0.70), (0.30, 0.30, 0.32), (0.52, 0.38, 0.26), (0.88, 0.89, 0.92)]
FLOORS_TEST = [(0.22, 0.28, 0.36), (0.80, 0.72, 0.55), (0.46, 0.54, 0.46)]
WALLS_TRAIN = [(0.86, 0.85, 0.80), (0.70, 0.74, 0.80), (0.60, 0.60, 0.60), (0.92, 0.92, 0.92)]
WALLS_TEST = [(0.35, 0.40, 0.45), (0.85, 0.78, 0.65)]

# geometry limits of the sampler
D_MIN, D_MAX = 1.5, 4.5  # robot -> target distance (centre), m
P_IN_VIEW = 0.5  # share of episodes where the target starts roughly ahead of the robot
IN_VIEW_HALF = math.radians(30)
SEPARATION = 0.8  # min centre-to-centre distance between objects
CORRIDOR = 0.6  # distractors keep this far from the straight line robot -> target
ROBOT_CLEAR = 1.0  # distractors keep this far from the robot's start


@dataclass
class ObjSpec:
    color: str
    shape: str
    x: float
    y: float
    yaw: float
    scale: tuple  # per-axis size multipliers
    rgb_jitter: tuple  # added to the nominal RGB

    @property
    def name(self) -> str:
        return f"{self.color} {self.shape}"


@dataclass
class Episode:
    index: int
    split: str
    instruction: str
    target: ObjSpec
    distractors: list
    start_yaw: float
    floor_rgb: tuple
    wall_rgb: tuple
    headlight: float  # headlight diffuse level
    ambient: float
    sun: float  # directional light strength
    sun_dir: tuple
    head_yaw_off: float  # constant per-episode camera mount offsets (rad)
    head_pitch_off: float
    cruise: float  # expert's cruise command (m/s)
    noise: dict
    seed: tuple = field(default=(0, 0))

    def to_json(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- objects
def _dims(shape: str, sc: tuple):
    """(MuJoCo part, footprint radius). Every part rests on the floor: its lowest point is z = 0."""
    sx, sy, sz = sc
    if shape == "ball":
        r = 0.12 * sx
        return ("sphere", (r,), (0, 0, r)), r
    if shape == "box":
        hx, hy, hz = 0.12 * sx, 0.12 * sy, 0.12 * sz
        return ("box", (hx, hy, hz), (0, 0, hz)), math.hypot(hx, hy)
    if shape == "can":
        r, hh = 0.09 * sx, 0.14 * sz
        return ("cylinder", (r, hh), (0, 0, hh)), r
    if shape == "pill":
        r, hl = 0.08 * sx, 0.10 * sz
        return ("capsule", (r, hl), (0, 0, hl + r)), r
    if shape == "egg":
        a, c = 0.09 * sx, 0.13 * sz
        return ("ellipsoid", (a, a, c), (0, 0, c)), a
    raise ValueError(shape)


def object_rgba(o: ObjSpec) -> tuple:
    base = COLORS[o.color]
    return tuple(float(np.clip(b + j, 0, 1)) for b, j in zip(base, o.rgb_jitter)) + (1.0,)


def footprint_radius(o: ObjSpec) -> float:
    return _dims(o.shape, o.scale)[1]


def to_scene_object(o: ObjSpec) -> "scene.SceneObject":
    (shape, size, pos), _ = _dims(o.shape, o.scale)
    return scene.SceneObject(o.name, [scene.Part(shape, size, pos, object_rgba(o))], (o.x, o.y), o.yaw)


# ----------------------------------------------------------------------------- sampling
def _rng(split: str, index: int) -> np.random.Generator:
    return np.random.default_rng([_SPLIT_ID[split], int(index)])


def _obj(rng, combo, x, y) -> ObjSpec:
    s = float(rng.uniform(0.85, 1.2))
    return ObjSpec(combo[0], combo[1], float(x), float(y), float(rng.uniform(-math.pi, math.pi)),
                   tuple(float(s * (1 + rng.uniform(-0.1, 0.1))) for _ in range(3)),
                   tuple(float(v) for v in rng.uniform(-0.05, 0.05, 3)))


def _seg_dist(px, py, ax, ay, bx, by) -> float:
    """Distance from point p to segment a-b."""
    abx, aby = bx - ax, by - ay
    t = clamp01(((px - ax) * abx + (py - ay) * aby) / max(abx * abx + aby * aby, 1e-9))
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def clamp01(v):
    return max(0.0, min(1.0, v))


def sample_episode(split: str, index: int) -> Episode:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    rng = _rng(split, index)
    test_bg = split == "test_bg"
    for _attempt in range(100):
        start_yaw = float(rng.uniform(-math.pi, math.pi))
        tcombo = HELD_OUT[rng.integers(len(HELD_OUT))] if split == "test_combo" else TRAIN_COMBOS[rng.integers(len(TRAIN_COMBOS))]
        d = float(rng.uniform(D_MIN, D_MAX))
        if rng.random() < P_IN_VIEW:
            brg = float(rng.uniform(-IN_VIEW_HALF, IN_VIEW_HALF))
        else:
            brg = float(rng.uniform(-math.pi, math.pi))
        ang = start_yaw + brg
        target = _obj(rng, tcombo, d * math.cos(ang), d * math.sin(ang))

        # distractor combinations: one shares the colour, one shares the shape, the rest are random
        used = {tcombo}
        same_color = [c for c in TRAIN_COMBOS if c[0] == tcombo[0] and c not in used]
        combos = [same_color[rng.integers(len(same_color))]]
        used |= set(combos)
        same_shape = [c for c in TRAIN_COMBOS if c[1] == tcombo[1] and c not in used]
        combos.append(same_shape[rng.integers(len(same_shape))])
        used |= set(combos)
        for _ in range(int(rng.integers(0, 3))):  # 2 + (0..2) = 2..4 distractors
            rest = [c for c in TRAIN_COMBOS if c not in used]
            combos.append(rest[rng.integers(len(rest))])
            used.add(combos[-1])

        placed = [(target.x, target.y)]
        dis, ok = [], True
        for combo in combos:
            for _try in range(200):
                r, a = float(rng.uniform(1.2, 5.5)), float(rng.uniform(-math.pi, math.pi))
                x, y = r * math.cos(a), r * math.sin(a)
                if math.hypot(x, y) < ROBOT_CLEAR:
                    continue
                if any(math.hypot(x - px, y - py) < SEPARATION for px, py in placed):
                    continue
                if _seg_dist(x, y, 0.0, 0.0, target.x, target.y) < CORRIDOR:
                    continue
                placed.append((x, y))
                dis.append(_obj(rng, combo, x, y))
                break
            else:
                ok = False
                break
        if ok:
            break
    else:
        raise RuntimeError("could not place a layout")

    floors, walls = (FLOORS_TEST, WALLS_TEST) if test_bg else (FLOORS_TRAIN, WALLS_TRAIN)
    if test_bg:  # darker or brighter than anything in training
        headlight = float(rng.choice([rng.uniform(0.25, 0.40), rng.uniform(0.95, 1.0)]))
    else:
        headlight = float(rng.uniform(0.5, 0.9))
    sun_az = float(rng.uniform(-math.pi, math.pi))
    windows = []
    if rng.random() < 0.5:  # DART-style perturbations: the executed command is replaced for a moment, the
        for _ in range(int(rng.integers(1, 3))):  # label stays the expert's, so the data contains recoveries
            t0 = float(rng.uniform(2.0, 20.0))
            windows.append((t0, t0 + float(rng.uniform(1.0, 2.0)), float(rng.uniform(0.0, 0.5)),
                            float(rng.uniform(-0.6, 0.6))))
    noise = {"sigma_vx": 0.05, "sigma_wz": 0.10, "tau": 1.0, "windows": windows}
    tmpl = TEMPLATES[rng.integers(len(TEMPLATES))]
    return Episode(
        index=int(index), split=split, instruction=tmpl.format(c=tcombo[0], s=tcombo[1]),
        target=target, distractors=dis, start_yaw=start_yaw,
        floor_rgb=tuple(floors[rng.integers(len(floors))]), wall_rgb=tuple(walls[rng.integers(len(walls))]),
        headlight=headlight, ambient=float(rng.uniform(0.15, 0.35)), sun=float(rng.uniform(0.2, 0.6)),
        sun_dir=(math.cos(sun_az) * 0.5, math.sin(sun_az) * 0.5, -1.0),
        head_yaw_off=float(rng.uniform(-0.04, 0.04)), head_pitch_off=float(rng.uniform(-0.05, 0.05)),
        cruise=float(rng.uniform(0.35, 0.6)), noise=noise, seed=(_SPLIT_ID[split], int(index)),
    )


# ----------------------------------------------------------------------------- world
def build_world(ep: Episode) -> "scene.World":
    objs = [to_scene_object(ep.target)] + [to_scene_object(o) for o in ep.distractors]
    rgba = lambda c: tuple(c) + (1.0,)  # noqa: E731
    h, e = 8.0, 0.1
    walls = [scene.Wall(0, h, h + e, e, 2.5, rgba(ep.wall_rgb)), scene.Wall(0, -h, h + e, e, 2.5, rgba(ep.wall_rgb)),
             scene.Wall(h, 0, e, h + e, 2.5, rgba(ep.wall_rgb)), scene.Wall(-h, 0, e, h + e, 2.5, rgba(ep.wall_rgb))]
    rooms = [scene.Room("floor", -h - e, -h - e, h + e, h + e, rgba(ep.floor_rgb))]
    return scene.World(rooms, walls, objs, bounds=(-h - e, -h - e, h + e, h + e))


def make_customize(ep: Episode):
    """Per-episode lighting, applied to the MjSpec just before it compiles (scene.build_model(customize=...))."""

    def apply(spec):
        hl = spec.visual.headlight
        hl.ambient = [ep.ambient] * 3
        hl.diffuse = [ep.headlight] * 3
        hl.specular = [0.05] * 3
        spec.worldbody.add_light(pos=[0, 0, 4.0], dir=list(ep.sun_dir), diffuse=[ep.sun] * 3,
                                 specular=[0.05] * 3, castshadow=False)

    return apply
