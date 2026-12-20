"""Object detection and back-projection to the robot's body frame.

Detector backends share one interface:  detect(rgb, query) -> list[Detection]
  * ColorDetector      - HSV colour threshold on the colour word in the query. No ML, no downloads.
                         Used to test the navigation loop; it only works on plain coloured objects.
  * YoloWorldDetector  - open-vocabulary YOLO-World through ultralytics (local model, GPU optional).
  * OracleDetector     - simulator ground truth: MuJoCo's segmentation render says which pixels belong to
                         the object the query names. No model. Use it to test navigation and the search
                         behaviour independently of detector quality (it is not a perception model).

Everything runs locally. The MuJoCo camera and depth maths follow MuJoCo's conventions:
camera frame x right, y up, looking along -z; the depth image is z-depth in metres.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from scene import CameraCfg, find_object


@dataclass
class Detection:
    label: str
    score: float
    box: tuple  # (x0, y0, x1, y1) pixels

    @property
    def center(self) -> tuple:
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)


# ----------------------------------------------------------------------------- detectors
_COLOR_HUES = {  # hue in degrees (min, max) for rendered object colours
    "red": [(0, 12), (345, 360)],
    "orange": [(18, 40)],
    "yellow": [(45, 70)],
    "green": [(90, 150)],
    "blue": [(215, 255)],
    "purple": [(270, 310)],
}


class ColorDetector:
    """Finds the largest blob of the colour named in the query. For tests without any model."""

    def __init__(self, min_pixels: int = 25):
        self.min_pixels = min_pixels

    def detect_many(self, rgb: np.ndarray, labels: list) -> list[Detection]:
        return []  # a colour threshold cannot name objects; use the oracle or yoloworld for mapping

    def detect(self, rgb: np.ndarray, query: str) -> list[Detection]:
        words = query.lower().split()
        color = next((w for w in words if w in _COLOR_HUES), None)
        if color is None:
            return []
        x = rgb.astype(np.float32) / 255.0
        mx, mn = x.max(-1), x.min(-1)
        sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
        # hue, vectorised
        r, g, b = x[..., 0], x[..., 1], x[..., 2]
        d = np.maximum(mx - mn, 1e-6)
        h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
        mask = np.zeros(h.shape, bool)
        for lo, hi in _COLOR_HUES[color]:
            mask |= (h >= lo) & (h <= hi)
        mask &= (sat > 0.55) & (mx > 0.35)
        ys, xs = np.nonzero(mask)
        if len(xs) < self.min_pixels:
            return []
        # keep the largest connected-ish blob: use pixels near the median to reject strays
        mx_, my_ = np.median(xs), np.median(ys)
        keep = (abs(xs - mx_) < 150) & (abs(ys - my_) < 150)
        xs, ys = xs[keep], ys[keep]
        if len(xs) < self.min_pixels:
            return []
        return [Detection(query, min(1.0, len(xs) / 2000), (xs.min(), ys.min(), xs.max(), ys.max()))]


class YoloWorldDetector:
    """Open-vocabulary detection with YOLO-World (pip install ultralytics).

    The weights ('yolov8s-worldv2.pt') download on first use. Not run in the authoring environment:
    check the first detections on your machine and tune `conf`.
    """

    def __init__(self, weights: str = "yolov8s-worldv2.pt", conf: float = 0.15, device: str | None = None):
        from ultralytics import YOLOWorld  # imported lazily so the other backends need no torch

        self.model = YOLOWorld(weights)
        self.conf = conf
        self.device = device
        self._classes: list[str] | None = None
        # Load CLIP (needed by set_classes) now, so any download/install happens at startup and
        # not in the middle of the walking loop.
        self.model.set_classes(["object"])
        self._classes = ["object"]

    def detect_many(self, rgb: np.ndarray, labels: list) -> list[Detection]:
        """Everything in `labels` that is visible, in one pass (used to build the object memory)."""
        if self._classes != list(labels):
            self.model.set_classes(list(labels))
            self._classes = list(labels)
        res = self.model.predict(rgb[..., ::-1], conf=self.conf, verbose=False, device=self.device)[0]
        out = []
        for b in res.boxes:
            x0, y0, x1, y1 = (float(v) for v in b.xyxy[0].tolist())
            out.append(Detection(labels[int(b.cls[0])], float(b.conf[0]), (x0, y0, x1, y1)))
        return sorted(out, key=lambda d: -d.score)

    def detect(self, rgb: np.ndarray, query: str) -> list[Detection]:
        if self._classes != [query]:
            self.model.set_classes([query])
            self._classes = [query]
        # ultralytics treats numpy arrays as BGR
        res = self.model.predict(rgb[..., ::-1], conf=self.conf, verbose=False, device=self.device)[0]
        out = []
        for b in res.boxes:
            x0, y0, x1, y1 = (float(v) for v in b.xyxy[0].tolist())
            out.append(Detection(query, float(b.conf[0]), (x0, y0, x1, y1)))
        return sorted(out, key=lambda d: -d.score)


class OracleDetector:
    """Ground-truth detector from MuJoCo's segmentation render (needs bind() before use)."""

    def __init__(self, objects: list | None = None, min_pixels: int = 12):
        self.objects = objects
        self.min_pixels = min_pixels
        self._ready = False

    def bind(self, model, data, renderer, cam_name: str, objects: list) -> None:
        self.model, self.data, self.renderer, self.cam_name = model, data, renderer, cam_name
        self.objects = objects
        self._geom_to_obj = {}
        for oi, o in enumerate(objects):
            for i in range(len(o.parts)):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, o.geom_name(i))
                self._geom_to_obj[gid] = oi
        self._gid2obj = np.full(model.ngeom, -1, np.int32)
        for gid, oi in self._geom_to_obj.items():
            if gid >= 0:
                self._gid2obj[gid] = oi
        self._ready = True

    def detect_many(self, rgb: np.ndarray, labels: list | None = None) -> list[Detection]:
        """Every scene object that is visible, from one segmentation render (walls hide what is behind them)."""
        if not self._ready:
            raise RuntimeError("OracleDetector.bind() has not been called")
        r = self.renderer
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=self.cam_name)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        ids = seg[..., 0]
        ok = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0) & (ids < len(self._gid2obj))
        owner = np.full(ids.shape, -1, np.int32)
        owner[ok] = self._gid2obj[ids[ok]]
        out = []
        for oi, o in enumerate(self.objects):
            ys, xs = np.nonzero(owner == oi)
            if len(xs) >= self.min_pixels:
                out.append(Detection(o.name, 1.0, (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))))
        return out

    def detect(self, rgb: np.ndarray, query: str) -> list[Detection]:
        if not self._ready:
            raise RuntimeError("OracleDetector.bind() has not been called")
        obj = find_object(self.objects, query)
        if obj is None:
            return []
        oi = self.objects.index(obj)
        r = self.renderer
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=self.cam_name)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        ids = np.where(is_geom, seg[..., 0], -1)
        mask = np.zeros(ids.shape, bool)
        for gid, o in self._geom_to_obj.items():
            if o == oi:
                mask |= ids == gid
        ys, xs = np.nonzero(mask)
        if len(xs) < self.min_pixels:
            return []
        return [Detection(obj.name, 1.0, (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())))]


def detect_all(detector, rgb, labels: list) -> list[Detection]:
    """All the named kinds of object visible in this frame, for building the object memory."""
    fn = getattr(detector, "detect_many", None)
    if fn is not None:
        return fn(rgb, labels)
    out = []
    for q in labels:
        out += detector.detect(rgb, q)
    return out


def make_detector(name: str, weights: str = "yolov8s-worldv2.pt"):
    if name == "oracle":
        return OracleDetector()
    if name == "color":
        return ColorDetector()
    if name in ("yoloworld", "yolo-world"):
        return YoloWorldDetector(weights=weights)
    raise ValueError(f"unknown detector '{name}' (use 'oracle', 'color' or 'yoloworld')")


# ----------------------------------------------------------------------------- geometry
def box_depth(depth: np.ndarray, box: tuple, far: float = 30.0) -> float | None:
    """Median depth over the central half of the box, ignoring sky/background pixels."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    w, h = x1 - x0, y1 - y0
    xa, xb = x0 + w // 4, x1 - w // 4
    ya, yb = y0 + h // 4, y1 - h // 4
    patch = depth[max(ya, 0): max(yb, ya + 1), max(xa, 0): max(xb, xa + 1)]
    patch = patch[(patch > 0.05) & (patch < far)]
    if patch.size == 0:
        return None
    return float(np.median(patch))


def target_in_body_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    cam: CameraCfg,
    pixel: tuple,
    depth_m: float,
) -> np.ndarray:
    """Pixel + depth -> point in the robot's trunk frame (x forward, y left, z up).

    Uses the camera pose from forward kinematics (which includes the head joints) and the trunk pose
    (qpos[0:7]). On the real robot the same maths works with joint-angle FK and no world pose.
    """
    u, v = pixel
    p_cam = np.array([(u - cam.cx) / cam.fx * depth_m, -(v - cam.cy) / cam.fy * depth_m, -depth_m])
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    p_world = data.cam_xpos[cid] + data.cam_xmat[cid].reshape(3, 3) @ p_cam

    trunk_pos = data.qpos[0:3]
    r_trunk = np.zeros(9)
    mujoco.mju_quat2Mat(r_trunk, data.qpos[3:7])
    return r_trunk.reshape(3, 3).T @ (p_world - trunk_pos)


def pixel_angles(cam: CameraCfg, pixel: tuple) -> tuple:
    """(yaw_err, pitch_err) in radians: how far the pixel is right-of / below the image centre."""
    u, v = pixel
    return float(np.arctan((u - cam.cx) / cam.fx)), float(np.arctan((v - cam.cy) / cam.fy))
