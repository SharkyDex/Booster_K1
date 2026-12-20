"""The interface every model (ResNet baseline, SmolVLA, the custom VLA, OpenVLA) plugs into, plus the pieces
they all share: how the instruction is parsed, how actions are normalised, and the JPEG round trip.
No torch here, so the evaluator and the tests can use it without a GPU stack.

A policy sees ONLY what a robot would: the head-camera image and the instruction text. It returns a chunk of
future commands and a stop probability per step. How the chunk is executed (how many steps before asking the
model again) is the evaluator's job, so models with different inference speeds are compared the same way.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

import vla_common as C
from vla_episode import COLORS, SHAPES

CHUNK = 5  # future steps predicted per query (1 s at 5 Hz)
COLOR_IDS = {c: i for i, c in enumerate(COLORS)}
SHAPE_IDS = {s: i for i, s in enumerate(SHAPES)}
JPEG_QUALITY = 92  # what gen_data.py stores; the evaluator must show the model the same compression


def parse_instruction(text: str) -> tuple:
    """'walk to the red box' -> (color_id, shape_id). Only used by models that take structured language
    (the ResNet baseline). Real VLAs get the raw text."""
    words = text.lower().replace(",", " ").split()
    colors = [w for w in words if w in COLOR_IDS]
    shapes = [w for w in words if w in SHAPE_IDS]
    if len(colors) != 1 or len(shapes) != 1:
        raise ValueError(f"expected exactly one color and one shape in {text!r}")
    return COLOR_IDS[colors[0]], SHAPE_IDS[shapes[0]]


def encode_action(vx, wz) -> tuple:
    """Physical command -> the normalised values models are trained on: vx in [0, 1], wz in [-1, 1]."""
    return np.asarray(vx) / C.VX_CMD_MAX, np.asarray(wz) / C.WZ_MAX


def decode_action(vx_n, wz_n) -> tuple:
    """Model outputs -> physical command, clipped to the caps. The deadband snap happens later, in SafetyFilter."""
    return (np.clip(np.asarray(vx_n), 0.0, 1.0) * C.VX_CMD_MAX, np.clip(np.asarray(wz_n), -1.0, 1.0) * C.WZ_MAX)


@dataclass
class PolicyOut:
    chunk: np.ndarray  # (CHUNK, 2) physical (vx m/s, wz rad/s); entry 0 is for "now"
    stop: np.ndarray  # (CHUNK,) probability that the robot should be stopped at that step


class Policy:
    name = "policy"

    def reset(self) -> None:
        """Called at the start of every episode (clear any frame history)."""

    def act(self, rgb: np.ndarray, instruction: str) -> PolicyOut:
        """rgb: (H, W, 3) uint8, the head camera. instruction: e.g. 'walk to the red box'."""
        raise NotImplementedError


def jpeg_roundtrip(rgb: np.ndarray, quality: int = JPEG_QUALITY) -> np.ndarray:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))
