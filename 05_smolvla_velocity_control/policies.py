"""Policies that need no training. No torch.

ColorBlobPolicy: finds the biggest blob of the instruction's color, turns toward it, walks, and stops when the
blob fills a large part of the image. It ignores the SHAPE word, and every scene contains a distractor of the
target's color, so it should pick the wrong object a good part of the time. That makes it a useful floor for
"is language grounding on the shape word doing anything?", and a check that the evaluator can score a policy
that is not the expert. Its stop threshold is a guess, not tuned.
"""

from __future__ import annotations

import numpy as np

import vla_common as C
from perception import ColorDetector
from policy_api import CHUNK, COLOR_IDS, Policy, PolicyOut
from vla_expert import SEARCH_WZ


class ColorBlobPolicy(Policy):
    name = "color_blob"

    def __init__(self, cam):
        self.cam = cam
        self.det = ColorDetector()

    def act(self, rgb: np.ndarray, instruction: str) -> PolicyOut:
        color = next((w for w in instruction.lower().split() if w in COLOR_IDS), None)
        if color is None:  # a color word this heuristic has no threshold for: it cannot look for it, so it just searches
            return PolicyOut(np.tile([[0.0, SEARCH_WZ]], (CHUNK, 1)), np.zeros(CHUNK))
        dets = self.det.detect(rgb, color)
        H = rgb.shape[0]
        vx, wz, stop = 0.0, SEARCH_WZ, 0.0  # nothing seen: spin counter-clockwise, like the expert
        if dets:
            x0, y0, x1, y1 = dets[0].box
            yaw_err = float(np.arctan(((x0 + x1) / 2 - self.cam.cx) / self.cam.fx))  # + = target to the right
            wz = float(np.clip(-1.8 * yaw_err, -C.WZ_MAX, C.WZ_MAX))
            close = (y1 - y0) >= 0.40 * H or y1 >= H - 3
            if close and abs(yaw_err) < 0.2:
                vx, wz, stop = 0.0, 0.0, 1.0
            elif abs(yaw_err) < 0.35:
                vx = 0.45
        return PolicyOut(np.tile([[vx, wz]], (CHUNK, 1)), np.full(CHUNK, stop))
