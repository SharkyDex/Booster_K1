"""Headless checks of the VLA data pipeline. No booster_deploy, no torch: the robot is a stand-in MJCF and a
kinematic walker fitted to calibrate_walk.py.

    python test_vla_data.py [--xml <K1 xml>]            # exits non-zero on failure
    python test_vla_data.py --save-dir out              # also writes example PNGs

What it proves: the sampler obeys the agreed rules, every shape/color renders as named and rests on the floor,
the expert reaches the target with the fake walker without hitting anything, its labels follow the action
rules, and the files written to disk are complete. What it does NOT prove: that the real k1_walk policy follows
the commands (run gen_data.py --walker booster for that).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import perception  # noqa: E402
import scene  # noqa: E402
import vla_common as C  # noqa: E402
import vla_episode as E  # noqa: E402
from gen_data import MIN_VISIBLE_PX, run_episode  # noqa: E402
from vla_walker import FakeWalker  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {detail}")


def test_sampler(n=300):
    print("sampler")
    held = set(E.HELD_OUT)
    train_floor_max = max(E.FLOORS_TRAIN, key=lambda c: sum(c))
    stats = {}
    for split in E.SPLITS:
        eps = [E.sample_episode(split, i) for i in range(n)]
        names = lambda ep: [ep.target.name] + [d.name for d in ep.distractors]  # noqa: E731
        combos = lambda ep: [(o.color, o.shape) for o in [ep.target] + ep.distractors]  # noqa: E731
        if split == "test_combo":
            check(f"{split}: target is always a held-out combination", all((e.target.color, e.target.shape) in held for e in eps))
            check(f"{split}: distractors never held-out", all(not (set(combos(e)[1:]) & held) for e in eps))
        else:
            check(f"{split}: no held-out combination anywhere in the scene", all(not (set(combos(e)) & held) for e in eps))
        check(f"{split}: 2-4 distractors, unique objects",
              all(2 <= len(e.distractors) <= 4 and len(set(names(e))) == len(names(e)) for e in eps))
        check(f"{split}: a distractor shares the color and one shares the shape",
              all(any(d.color == e.target.color and d.shape != e.target.shape for d in e.distractors)
                  and any(d.shape == e.target.shape and d.color != e.target.color for d in e.distractors) for e in eps))
        pos = lambda e: [(e.target.x, e.target.y)] + [(d.x, d.y) for d in e.distractors]  # noqa: E731
        sep = min(math.hypot(a[0] - b[0], a[1] - b[1]) for e in eps for i, a in enumerate(pos(e)) for b in pos(e)[i + 1:])
        corr = min(E._seg_dist(d.x, d.y, 0, 0, e.target.x, e.target.y) for e in eps for d in e.distractors)
        clear = min(math.hypot(d.x, d.y) for e in eps for d in e.distractors)
        check(f"{split}: separation >= {E.SEPARATION}, corridor >= {E.CORRIDOR}, robot clearance >= {E.ROBOT_CLEAR}",
              sep >= E.SEPARATION - 1e-9 and corr >= E.CORRIDOR - 1e-9 and clear >= E.ROBOT_CLEAR - 1e-9,
              f"(min {sep:.2f} / {corr:.2f} / {clear:.2f})")
        check(f"{split}: instruction names the target's color and shape",
              all(e.target.color in e.instruction and e.target.shape in e.instruction for e in eps))
        d = np.array([math.hypot(e.target.x, e.target.y) for e in eps])
        stats[split] = (d.min(), d.max())
        if split == "test_bg":
            check("test_bg: floors and lighting differ from training",
                  all(tuple(e.floor_rgb) in E.FLOORS_TEST and (e.headlight < 0.5 or e.headlight > 0.9) for e in eps))
        elif split != "test_combo":
            check(f"{split}: training floors and lighting", all(tuple(e.floor_rgb) in E.FLOORS_TRAIN and 0.5 <= e.headlight <= 0.9 for e in eps))
    check("target distance within 1.5-4.5 m", all(0 <= s[0] and s[1] <= 4.5 + 1e-9 and s[0] >= 1.5 - 1e-9 for s in stats.values()))
    a, b = E.sample_episode("train", 7), E.sample_episode("train", 7)
    check("sampling is deterministic", a.to_json() == b.to_json())
    c = E.sample_episode("val", 7)
    check("splits use different random streams", a.to_json() != c.to_json())


def test_objects(xml, cam):
    print("objects and rendering")
    base = E.sample_episode("train", 3)
    nominal = {k: np.array(v) / sum(v) for k, v in E.COLORS.items()}
    n_ok_color = n_ok_mask = n_floor = 0
    walker = FakeWalker(xml)
    for color in E.COLORS:
        for shape in E.SHAPES:
            t = E.ObjSpec(color, shape, 2.0, 0.0, 0.3, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
            ep = dataclasses.replace(base, target=t, distractors=[], start_yaw=0.0, head_yaw_off=0.0, head_pitch_off=0.0,
                                     headlight=0.7, ambient=0.25, sun=0.4)
            world = E.build_world(ep)
            model = scene.build_model(walker.mjcf, world.objects, cam, world, customize=E.make_customize(ep))
            walker.reset(model, 0.0, C.HEAD_YAW, C.HEAD_PITCH)
            r = mujoco.Renderer(model, cam.height, cam.width)
            r.update_scene(walker.data, camera=scene.HEAD_CAM_NAME)
            rgb = r.render().copy()
            r.enable_segmentation_rendering()
            r.update_scene(walker.data, camera=scene.HEAD_CAM_NAME)
            seg = r.render().copy()
            r.close()
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, world.objects[0].geom_name(0))
            mask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] == gid)
            if mask.sum() >= MIN_VISIBLE_PX:
                n_ok_mask += 1
                m = rgb[mask].astype(float).mean(0)
                chroma = m / m.sum()
                pred = min(nominal, key=lambda k: np.linalg.norm(nominal[k] - chroma))
                n_ok_color += pred == color
            lo = model.geom_pos[gid][2] + model.geom_aabb[gid][2] - model.geom_aabb[gid][5]
            n_floor += abs(lo) < 1e-6
    check("every shape x color is visible 2 m ahead", n_ok_mask == 25, f"({n_ok_mask}/25)")
    check("rendered color matches its name (nearest nominal chromaticity)", n_ok_color == 25, f"({n_ok_color}/25)")
    check("every shape rests on the floor (lowest point z = 0)", n_floor == 25, f"({n_floor}/25)")

    # the existing perception.OracleDetector: with unique 'color shape' names it is already color-aware
    a = E.ObjSpec("red", "box", 2.0, 0.6, 0.0, (1, 1, 1), (0, 0, 0))
    b = E.ObjSpec("blue", "box", 2.0, -0.6, 0.0, (1, 1, 1), (0, 0, 0))
    ep = dataclasses.replace(base, target=a, distractors=[b], start_yaw=0.0, head_yaw_off=0.0, head_pitch_off=0.0)
    world = E.build_world(ep)
    model = scene.build_model(walker.mjcf, world.objects, cam, world)
    walker.reset(model, 0.0, C.HEAD_YAW, C.HEAD_PITCH)
    r = mujoco.Renderer(model, cam.height, cam.width)
    det = perception.OracleDetector()
    det.bind(model, walker.data, r, scene.HEAD_CAM_NAME, world.objects)
    r.update_scene(walker.data, camera=scene.HEAD_CAM_NAME)
    rgb = r.render().copy()
    red, blue = det.detect(rgb, "red box"), det.detect(rgb, "blue box")
    r.close()
    check("OracleDetector separates 'red box' from 'blue box'",
          len(red) == 1 and len(blue) == 1 and red[0].center[0] != blue[0].center[0],
          f"(red x={red[0].center[0]:.0f}, blue x={blue[0].center[0]:.0f})" if red and blue else "")


def test_expert(xml, cam, per_split, save_dir):
    print("expert in closed loop (fake walker)")
    walker = FakeWalker(xml)
    results, runs = {}, []
    for split in E.SPLITS:
        rs = []
        for i in range(per_split):
            run = run_episode(E.sample_episode(split, 1000 + i), walker, cam, keep_images=bool(save_dir))
            rs.append(run["result"])
            runs.append(run)
        results[split] = rs
        sr = np.mean([r["success"] for r in rs])
        fin = np.array([r["final_surface"] for r in rs])
        print(f"    {split:11s} success {sr * 100:4.0f}%  final surface {fin.mean():.2f} m "
              f"[{fin.min():.2f}, {fin.max():.2f}]  mean {np.mean([r['sim_time'] for r in rs]):.0f}s sim, "
              f"{np.mean([r['realtime_factor'] for r in rs]):.0f}x realtime")
    allr = [r for rs in results.values() for r in rs]
    check("expert success >= 95% in every split", all(np.mean([r["success"] for r in rs]) >= 0.95 for rs in results.values()))
    check("no collisions with distractors", not any(r["collided"] for r in allr),
          f"(min clearance {min(r['min_clearance'] for r in allr if r['min_clearance'] is not None):.2f} m)")
    check("never stops closer than the bump limit", not any(r["too_close"] for r in allr))
    check("no episode times out", not any(r["reason"] == "timeout" for r in allr))

    exp = np.concatenate([r["arrays"]["expert"] for r in runs])
    ph = np.concatenate([r["arrays"]["phase"] for r in runs])
    px = np.concatenate([r["arrays"]["visible_px"] for r in runs])
    ex = np.concatenate([r["arrays"]["exec"] for r in runs])
    check("labels obey the action rules (vx = 0 or >= floor, |wz| <= cap)",
          np.all((exp[:, 0] == 0) | ((exp[:, 0] >= C.VX_FLOOR - 1e-6) & (exp[:, 0] <= C.VX_CMD_MAX + 1e-6)))
          and np.all(np.abs(exp[:, 1]) <= C.WZ_MAX + 1e-6))
    hidden = (px < MIN_VISIBLE_PX) & (ph != 3)
    stale = float(np.mean(ph[hidden] != 0)) if hidden.any() else 0.0
    check("target not visible -> label is 'search' (image-determinable), apart from a 0.6 s grace", stale < 0.15,
          f"({stale * 100:.0f}% of {int(hidden.sum())} hidden frames are grace-period labels)")
    check("executed commands differ from labels (noise / perturbations are in the data)",
          np.mean(np.abs(ex - exp).max(1) > 0.02) > 0.2, f"({np.mean(np.abs(ex - exp).max(1) > 0.02) * 100:.0f}% of frames)")
    print("    phase share (search/turn/walk/arrived): " + " ".join(f"{np.mean(ph == k) * 100:.0f}%" for k in range(4)))
    print(f"    target visible at the first frame: {np.mean([r['start_visible'] for r in allr]) * 100:.0f}%")
    return runs


def test_files(xml, cam):
    print("files on disk")
    tmp = tempfile.mkdtemp()
    try:
        walker = FakeWalker(xml)
        ep = E.sample_episode("val", 5)
        d = os.path.join(tmp, "ep_000005")
        run = run_episode(ep, walker, cam, d)
        n = run["result"]["frames"]
        s = np.load(os.path.join(d, "steps.npz"))
        meta = json.load(open(os.path.join(d, "meta.json")))
        imgs = sorted(os.listdir(os.path.join(d, "images")))
        check("one image per frame", len(imgs) == n, f"({len(imgs)} images, {n} frames)")
        check("every array has one row per frame", all(len(s[k]) == n for k in s.files), f"({sorted(s.files)})")
        check("meta.json carries the episode and its outcome", meta["episode"]["instruction"] == ep.instruction and "success" in meta["result"])
        from PIL import Image
        im = Image.open(os.path.join(d, "images", imgs[0]))
        check("images have the configured size", im.size == (cam.width, cam.height), f"({im.size})")
        check("the last frames carry the stop flag", s["stop"][-1] == 1 and run["result"]["reason"] == "arrived")
        kb = sum(os.path.getsize(os.path.join(d, "images", f)) for f in imgs) / 1024 / n
        print(f"    {kb:.1f} KB per JPEG frame, {n} frames -> about {kb * 150 / 1024:.1f} MB per 150-frame episode")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def save_examples(runs, save_dir):
    from PIL import Image, ImageDraw
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)
    by_split = {}
    for r in runs:
        by_split.setdefault(r["episode"].split, []).append(r)
    W, H = 256, 192
    sheet = Image.new("RGB", (W * 5, H * 3))
    for col, split in enumerate(E.SPLITS):
        r = by_split[split][1]
        n = len(r["images"])
        for row, frac in enumerate((0.0, 0.5, 1.0)):
            im = Image.fromarray(r["images"][min(n - 1, int(frac * (n - 1)))])
            ImageDraw.Draw(im).text((4, 4), f"{split}: {r['episode'].instruction}" if row == 0 else f"t={r['arrays']['t'][min(n - 1, int(frac * (n - 1)))]:.1f}s", fill=(255, 255, 0))
            sheet.paste(im, (col * W, row * H))
    sheet.save(os.path.join(save_dir, "example_splits.png"))

    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    cm = {"red": "r", "green": "g", "blue": "b", "yellow": "y", "purple": "m"}
    for a, split in zip(ax, ("train", "test_combo")):
        for r in by_split[split][:6]:
            ep, p = r["episode"], r["arrays"]["pose"]
            a.plot(p[:, 0], p[:, 1], "-", color="0.4", lw=1)
            a.plot(0, 0, "k^")
            for o in [ep.target] + ep.distractors:
                a.plot(o.x, o.y, "o" if o is ep.target else "s", color=cm[o.color], ms=8 if o is ep.target else 5, mec="k")
        a.set_title(f"{split}: expert paths from the origin (circle = target)")
        a.set_aspect("equal")
        a.set_xlim(-5.5, 5.5)
        a.set_ylim(-5.5, 5.5)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "example_trajectories.png"), dpi=90)
    print("    wrote example_splits.png and example_trajectories.png to", save_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "stub_k1.xml"),
                    help="robot MJCF (default: the bundled stand-in; use the real K1 xml for check_camera.py)")
    ap.add_argument("--per-split", type=int, default=8)
    ap.add_argument("--save-dir", default=None)
    args = ap.parse_args()
    xml = os.path.expanduser(args.xml)
    cam = scene.CameraCfg(width=256, height=192)
    test_sampler()
    test_objects(xml, cam)
    runs = test_expert(xml, cam, args.per_split, args.save_dir)
    test_files(xml, cam)
    if args.save_dir:
        save_examples(runs, args.save_dir)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
