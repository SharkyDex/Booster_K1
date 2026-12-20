"""Objects the model has never seen, for testing it in the demo. Nothing here touches the training or evaluation code.

Four kinds of "unknown", from mild to hard:
  pairs   a known color and a known shape in a combination that was held out of training (red box, green can, ...)
  colors  a color the model never saw (orange, pink, cyan, white, black) on a known shape
  shapes  a shape it never saw (pole, disc, cone, totem) in a known color
  both    a new color AND a new shape
  mixed   a random draw from the four kinds above

Shapes are built from MuJoCo primitives only; the cone is a stack of cylinders and the totem a sphere, a stick and a
smaller sphere. They sit on the floor and are static, like every other object.
"""

from __future__ import annotations

import numpy as np

import scene
from vla_episode import COLORS, HELD_OUT, SHAPES, TRAIN_COMBOS, ObjSpec, _dims

NOVEL_COLORS = {
    "orange": (1.00, 0.50, 0.00),
    "pink": (1.00, 0.45, 0.70),
    "cyan": (0.00, 0.75, 0.80),
    "white": (0.95, 0.95, 0.95),
    "black": (0.07, 0.07, 0.07),
}
NOVEL_SHAPES = ["pole", "disc", "cone", "totem"]

MODES = ("none", "pairs", "colors", "shapes", "both", "mixed")
MODE_LABELS = {
    "none": "none (trained objects only)",
    "pairs": "unseen pairs (red box, green can, ...)",
    "colors": "new colors (orange, pink, cyan, white, black)",
    "shapes": "new shapes (pole, disc, cone, totem)",
    "both": "new color and new shape",
    "mixed": "mixed unknowns",
}


def kind_of(spec: ObjSpec) -> str:
    """'known', 'unseen pair', 'new color', 'new shape' or 'new color+shape'."""
    c_new, s_new = spec.color not in COLORS, spec.shape not in SHAPES
    if c_new and s_new:
        return "new color+shape"
    if c_new:
        return "new color"
    if s_new:
        return "new shape"
    return "unseen pair" if (spec.color, spec.shape) not in TRAIN_COMBOS else "known"


def is_unknown(spec: ObjSpec) -> bool:
    return kind_of(spec) != "known"


def rgb_of(color: str):
    return COLORS[color] if color in COLORS else NOVEL_COLORS[color]


def rgba_of(spec: ObjSpec) -> tuple:
    return tuple(float(np.clip(b + j, 0, 1)) for b, j in zip(rgb_of(spec.color), spec.rgb_jitter)) + (1.0,)


def parts_of(spec: ObjSpec):
    """(list of scene.Part, footprint radius, height). Every part rests on the floor or on the one below it."""
    sx, sy, sz = spec.scale
    rgba = rgba_of(spec)
    P = scene.Part
    if spec.shape in SHAPES:
        (kind, size, pos), r = _dims(spec.shape, spec.scale)
        parts = [P(kind, size, pos, rgba)]
    elif spec.shape == "pole":  # thin and tall
        r, hh = 0.04 * sx, 0.30 * sz
        parts = [P("cylinder", (r, hh), (0, 0, hh), rgba)]
    elif spec.shape == "disc":  # flat and wide
        r, hh = 0.17 * sx, 0.03 * sz
        parts = [P("cylinder", (r, hh), (0, 0, hh), rgba)]
    elif spec.shape == "cone":  # four stacked cylinders, narrowing upward
        r = 0.15 * sx
        parts = [P("cylinder", (rr * sx, 0.04 * sz), (0, 0, z * sz), rgba)
                 for rr, z in ((0.15, 0.04), (0.11, 0.12), (0.07, 0.20), (0.035, 0.28))]
    elif spec.shape == "totem":  # sphere, stick, smaller sphere
        r = 0.09 * sx
        stick_z = 0.18 * sx + 0.08 * sz
        parts = [P("sphere", (0.09 * sx,), (0, 0, 0.09 * sx), rgba),
                 P("cylinder", (0.025 * sx, 0.08 * sz), (0, 0, stick_z), rgba),
                 P("sphere", (0.07 * sx,), (0, 0, stick_z + 0.08 * sz + 0.07 * sx), rgba)]
    else:
        raise ValueError(f"unknown shape '{spec.shape}'")
    height = max(scene._part_zspan(p)[1] for p in parts)
    return parts, float(r), float(height)


def scene_object(spec: ObjSpec) -> "scene.SceneObject":
    parts, _, _ = parts_of(spec)
    return scene.SceneObject(spec.name, parts, (spec.x, spec.y), spec.yaw)


def radius_of(spec: ObjSpec) -> float:
    return parts_of(spec)[1]


def _pick(mode: str, rng) -> tuple:
    if mode == "mixed":
        mode = ("pairs", "colors", "shapes", "both")[rng.integers(4)]
    if mode == "pairs":
        return HELD_OUT[rng.integers(len(HELD_OUT))]
    nc, ns = list(NOVEL_COLORS), NOVEL_SHAPES
    colors, shapes = list(COLORS), list(SHAPES)
    if mode == "colors":
        return nc[rng.integers(len(nc))], shapes[rng.integers(len(shapes))]
    if mode == "shapes":
        return colors[rng.integers(len(colors))], ns[rng.integers(len(ns))]
    if mode == "both":
        return nc[rng.integers(len(nc))], ns[rng.integers(len(ns))]
    raise ValueError(mode)


def unknown_combos(mode: str, rng, k: int, exclude=()) -> list:
    """k distinct (color, shape) combinations of the requested kind, none in `exclude`."""
    out = []
    for _ in range(500):
        c = _pick(mode, rng)
        if c not in out and c not in exclude:
            out.append(c)
        if len(out) == k:
            return out
    raise RuntimeError(f"could not draw {k} distinct unknown objects for mode '{mode}'")
