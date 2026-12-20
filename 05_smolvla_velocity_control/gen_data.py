"""Generate expert demonstrations for the K1 walk-to-object VLA task.

    # headless, fake walker (no booster_deploy needed), 20 train episodes (uses the bundled stand-in robot):
    python gen_data.py --walker fake --split train --n 20

    # the real k1_walk policy (booster_deploy is found via --booster-root, default ~/booster_deploy):
    python gen_data.py --walker booster --split train --n 20

Per episode (directory <out>/<split>/ep_000123/, default <out> = ./data next to this file):
    images/0000.jpg ...   head-camera frames at 5 Hz (256x192 by default)
    steps.npz             per-frame arrays (see STEP_KEYS)
    meta.json             the episode spec + outcome
and one line per episode appended to <out>/<split>/index.jsonl. Re-running skips finished episodes.

Labels vs. what the robot did: `expert` is the label (what the expert wanted). `exec` is label + noise, what
was sent to the safety filter. `applied` is the filtered command the walker was actually running at the frame.
Models are trained on `expert`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402

import scene  # noqa: E402
import vla_common as C  # noqa: E402
from vla_episode import (SPLITS, Episode, build_world, footprint_radius, make_customize,  # noqa: E402
                         sample_episode)
from vla_expert import PHASES, CommandNoise, Expert  # noqa: E402

MIN_VISIBLE_PX = 30  # target pixels needed to count as visible
ROBOT_RADIUS = 0.2  # m, for the collision check against distractors
STEP_KEYS = ("t", "pose", "expert", "stop", "phase", "exec", "applied", "achieved", "surface", "bearing",
             "visible_px", "bbox", "z", "tilt")


@dataclass
class Setup:
    """Everything needed to run one episode: the compiled model, the renderer and the target's geometry."""
    world: object
    model: object
    data: object
    renderer: object
    tgeom: int
    tx: float
    ty: float
    tr: float
    others: list  # (x, y, radius) of the distractors
    head_yaw: float
    head_pitch: float


def setup_episode(ep: Episode, walker, cam: "scene.CameraCfg") -> Setup:
    """Build the scene for `ep`, put the walker in it and open a renderer. Shared by the data generator and the
    closed-loop evaluator, so both see exactly the same world and camera."""
    world = build_world(ep)
    model = scene.build_model(walker.mjcf, world.objects, cam, world, customize=make_customize(ep))
    head_yaw, head_pitch = C.HEAD_YAW + ep.head_yaw_off, C.HEAD_PITCH + ep.head_pitch_off
    walker.reset(model, ep.start_yaw, head_yaw, head_pitch)
    model, data = walker.model, walker.data
    tgeom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, world.objects[0].geom_name(0))
    others = [(o.x, o.y, footprint_radius(o)) for o in ep.distractors]
    renderer = mujoco.Renderer(model, cam.height, cam.width)
    return Setup(world, model, data, renderer, tgeom, ep.target.x, ep.target.y, footprint_radius(ep.target),
                 others, head_yaw, head_pitch)


def robot_health(data) -> tuple:
    """(trunk height m, trunk tilt rad) from the free joint, independent of the controller's own fall flag."""
    qp = data.qpos
    return float(qp[2]), math.acos(max(-1.0, min(1.0, 1 - 2 * (qp[4] ** 2 + qp[5] ** 2))))


def run_episode(ep: Episode, walker, cam: "scene.CameraCfg", out_dir: str | None = None,
                jpeg_quality: int = 92, keep_images: bool = False) -> dict:
    wall0 = time.perf_counter()
    S = setup_episode(ep, walker, cam)
    model, data, renderer = S.model, S.data, S.renderer
    tgeom, tx, ty, tr, others = S.tgeom, S.tx, S.ty, S.tr, S.others
    head_yaw, head_pitch = S.head_yaw, S.head_pitch

    expert = Expert(ep.cruise)
    noise = CommandNoise(ep.noise, seed=int(np.random.default_rng(list(ep.seed) + [7]).integers(2**31)))
    filt = C.SafetyFilter()
    if out_dir:
        os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
        from PIL import Image

    rows = {k: [] for k in STEP_KEYS}
    images = []
    t, k, hold, fell, min_clear = 0.0, 0, 0, False, 1e9
    prev = None
    max_tilt, min_z, last_seen = 0.0, 1e9, 0.0
    reason = "timeout"
    while True:
        walker.sync()
        x, y, yaw = walker.pose()
        renderer.update_scene(data, camera=scene.HEAD_CAM_NAME)
        rgb = renderer.render().copy()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=scene.HEAD_CAM_NAME)
        seg = renderer.render().copy()
        renderer.disable_segmentation_rendering()
        mask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] == tgeom)
        px = int(mask.sum())
        ys, xs = np.nonzero(mask)
        bbox = (xs.min(), ys.min(), xs.max(), ys.max()) if px else (-1, -1, -1, -1)

        if px >= MIN_VISIBLE_PX:
            last_seen = t
        out = expert.command(x, y, yaw, tx, ty, tr, visible=px >= MIN_VISIBLE_PX)
        evx, ewz = noise.apply(out.vx, out.wz, t, expert.arrived, allow_shove=out.surface > 1.0)
        if prev is None:
            ach = (0.0, 0.0)
        else:  # body-frame velocity over the last log step
            dx, dy = x - prev[0], y - prev[1]
            ach = ((dx * math.cos(prev[2]) + dy * math.sin(prev[2])) / C.LOG_DT, C.wrap(yaw - prev[2]) / C.LOG_DT)
        prev = (x, y, yaw)
        for cx, cy, cr in others:
            min_clear = min(min_clear, math.hypot(cx - x, cy - y) - cr - ROBOT_RADIUS)

        rows["t"].append(t)
        rows["pose"].append((x, y, yaw))
        rows["expert"].append((out.vx, out.wz))
        rows["stop"].append(out.stop)
        rows["phase"].append(PHASES[out.phase])
        rows["exec"].append((evx, ewz))
        rows["applied"].append((filt.vx, filt.wz))
        rows["achieved"].append(ach)
        rows["surface"].append(out.surface)
        rows["bearing"].append(out.bearing)
        rows["visible_px"].append(px)
        rows["bbox"].append(bbox)
        z, tilt = robot_health(data)
        rows["z"].append(z)
        rows["tilt"].append(tilt)
        max_tilt, min_z = max(max_tilt, tilt), min(min_z, z)
        if out_dir:
            Image.fromarray(rgb).save(os.path.join(out_dir, "images", f"{k:04d}.jpg"), quality=jpeg_quality)
        if keep_images:
            images.append(rgb)

        if tilt > C.FALL_TILT or z < C.FALL_HEIGHT:  # fallen, whatever the controller's own flag says
            fell, reason = True, "fell"
            break
        if expert.arrived:
            hold += 1
            if hold * C.LOG_DT >= C.HOLD_SECONDS:
                reason = "arrived"
                break
        if t - last_seen > C.SEARCH_GIVEUP and not expert.arrived:
            reason = "unfindable"
            break
        if t >= C.TIME_LIMIT:
            break
        alive = True
        for _ in range(C.STEPS_PER_LOG):
            alive = walker.step(*filt.step(evx, ewz), head_yaw, head_pitch)
            if not alive:
                break
        if not alive:
            fell, reason = True, "fell"
            break
        t += C.LOG_DT
        k += 1
    renderer.close()

    walker.sync()
    x, y, yaw = walker.pose()
    surface = math.hypot(tx - x, ty - y) - tr
    bearing = C.wrap(math.atan2(ty - y, tx - x) - yaw)
    collided = min_clear < 0
    too_close = surface < C.TOO_CLOSE_SURFACE
    success = (reason == "arrived" and surface <= C.SUCCESS_SURFACE and abs(bearing) <= C.SUCCESS_BEARING
               and not collided and not too_close)
    sim_time = len(rows["t"]) * C.LOG_DT
    wall = time.perf_counter() - wall0
    result = {
        "success": bool(success), "reason": reason, "fell": fell, "collided": bool(collided),
        "too_close": bool(too_close), "final_surface": surface, "final_bearing_deg": math.degrees(bearing),
        "min_clearance": None if min_clear > 1e8 else min_clear, "frames": len(rows["t"]), "sim_time": sim_time,
        "wall_time": wall, "realtime_factor": sim_time / max(wall, 1e-9),
        "start_visible": bool(rows["visible_px"][0] >= MIN_VISIBLE_PX),
        "max_tilt_deg": math.degrees(max_tilt), "min_height": min_z,
    }
    arrays = {key: np.asarray(v, dtype=np.float32 if key != "phase" and key != "stop" else np.int8)
              for key, v in rows.items()}
    if out_dir:
        np.savez_compressed(os.path.join(out_dir, "steps.npz"), **arrays)
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump({"episode": ep.to_json(), "result": result, "walker": walker.name,
                       "image_size": [cam.width, cam.height], "fovy_deg": cam.fovy_deg,
                       "log_dt": C.LOG_DT}, f, indent=1)
    return {"result": result, "arrays": arrays, "images": images if keep_images else None, "episode": ep}


HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--walker", choices=["fake", "booster"], default="fake")
    ap.add_argument("--xml", default=os.path.join(HERE, "stub_k1.xml"),
                    help="robot MJCF for --walker fake (default: the bundled stand-in; booster takes it from its config)")
    ap.add_argument("--booster-root", default="~/booster_deploy", help="booster_deploy checkout (--walker booster)")
    ap.add_argument("--task", default="k1_walk")
    ap.add_argument("--split", default="train", choices=SPLITS)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--start", type=int, default=0, help="first episode index")
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    ap.add_argument("--size", default="256x192")
    ap.add_argument("--fovy", type=float, default=58.0, help="vertical FOV, degrees (the K1 value is an assumption)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    args.out = os.path.abspath(os.path.expanduser(args.out))  # BoosterWalker changes the working directory
    w, h = (int(v) for v in args.size.lower().split("x"))
    cam = scene.CameraCfg(width=w, height=h, fovy_deg=args.fovy)
    if args.walker == "fake":
        from vla_walker import FakeWalker
        walker = FakeWalker(os.path.expanduser(args.xml))
    else:
        from vla_walker import BoosterWalker
        walker = BoosterWalker(args.task, args.device, args.booster_root)

    root = os.path.join(args.out, args.split)
    os.makedirs(root, exist_ok=True)
    done = ok = 0
    t0 = time.perf_counter()
    for i in range(args.start, args.start + args.n):
        d = os.path.join(root, f"ep_{i:06d}")
        if os.path.exists(os.path.join(d, "meta.json")):
            print(f"[{args.split} {i}] exists, skipping")
            continue
        ep = sample_episode(args.split, i)
        r = run_episode(ep, walker, cam, d)["result"]
        done += 1
        ok += r["success"]
        with open(os.path.join(root, "index.jsonl"), "a") as f:
            f.write(json.dumps({"index": i, "instruction": ep.instruction, **r}) + "\n")
        print(f"[{args.split} {i}] {ep.instruction:26s} {r['reason']:8s} success={r['success']!s:5} "
              f"frames={r['frames']:3d} final={r['final_surface']:.2f} m  tilt<={r['max_tilt_deg']:.0f}deg  "
              f"{r['realtime_factor']:.1f}x realtime")
    if done:
        print(f"\n{ok}/{done} succeeded, {time.perf_counter() - t0:.0f}s wall")


if __name__ == "__main__":
    main()
