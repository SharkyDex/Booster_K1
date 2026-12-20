"""Check that a converted dataset says what the source episodes said. Run it after every conversion, before training.

    python verify_lerobot_dataset.py --root ~/k1_lerobot/train --repo-id k1/walk_to_object_train

It reloads the dataset through LeRobot (the same code training will use) and compares it with the original files:
frame counts, images (pixel for pixel), actions, instructions, timestamps, and the statistics file. The statistics
check matters most: if the saved mean/std are wrong, training still runs and the loss still falls, but every action
the model produces comes out at the wrong scale.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CAMERA_KEY = "observation.images.camera1"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {detail}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the folder convert_to_lerobot.py wrote (<out>/<split>)")
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--samples", type=int, default=40, help="random frames to compare pixel for pixel")
    args = ap.parse_args()
    root = os.path.expanduser(args.root)
    info = json.load(open(os.path.join(root, "conversion_info.json")))
    ds = LeRobotDataset(args.repo_id, root=root)

    print("structure")
    check("frame count matches the source", len(ds) == info["frames"], f"({len(ds)} vs {info['frames']})")
    check("episode count matches", ds.meta.total_episodes == info["episodes"], f"({ds.meta.total_episodes} vs {info['episodes']})")
    check("frame rate is 5", ds.fps == 5, f"({ds.fps})")
    check("the camera is named camera1", CAMERA_KEY in ds.features, f"(features: {sorted(ds.features)})")

    # per-frame comparison with the source, using a global frame -> (episode, frame) map built from the info file
    starts = np.cumsum([0] + [s["frames"] for s in info["sources"]])
    rng = np.random.default_rng(0)
    img_err, act_err, task_bad, ts_bad = 0.0, 0.0, 0, 0
    for g in rng.choice(len(ds), min(args.samples, len(ds)), replace=False):
        e = int(np.searchsorted(starts, g, side="right") - 1)
        t = int(g - starts[e])
        src = info["sources"][e]["dir"]
        steps = np.load(os.path.join(src, "steps.npz"))
        item = ds[int(g)]
        want_img = np.asarray(Image.open(os.path.join(src, "images", f"{t:04d}.jpg")).convert("RGB"), dtype=np.float32) / 255.0
        got_img = item[CAMERA_KEY].permute(1, 2, 0).numpy()  # LeRobot gives CHW floats in [0, 1]
        img_err = max(img_err, float(np.abs(got_img - want_img).max()))
        want_act = np.array([steps["expert"][t][0], steps["expert"][t][1], steps["stop"][t]], np.float32)
        act_err = max(act_err, float(np.abs(item["action"].numpy().reshape(-1)[:3] - want_act).max()))
        task_bad += item["task"] != info["sources"][e]["instruction"]
        ts_bad += abs(float(item["timestamp"]) - t / 5.0) > 1e-4
    print(f"values, {min(args.samples, len(ds))} random frames")
    check("images are identical to the source JPEG pixels", img_err < 1.5 / 255, f"(max difference {img_err:.5f})")
    check("actions are identical to the expert labels", act_err < 1e-6, f"(max difference {act_err:.2e})")
    check("instructions match", task_bad == 0)
    check("timestamps are frame / 5", ts_bad == 0)

    print("statistics (what training will normalise with)")
    stats = ds.meta.stats
    a_mean, a_std = np.asarray(stats["action"]["mean"]).reshape(-1), np.asarray(stats["action"]["std"]).reshape(-1)
    allx = np.concatenate([np.stack([np.load(os.path.join(s["dir"], "steps.npz"))["expert"][:, 0],
                                     np.load(os.path.join(s["dir"], "steps.npz"))["expert"][:, 1],
                                     np.load(os.path.join(s["dir"], "steps.npz"))["stop"].astype(np.float32)], 1)
                           for s in info["sources"]])
    print(f"    saved   action mean {np.round(a_mean, 3)}  std {np.round(a_std, 3)}")
    print(f"    source  action mean {np.round(allx.mean(0), 3)}  std {np.round(allx.std(0), 3)}")
    check("saved action statistics match the source", np.allclose(a_mean, allx.mean(0), atol=1e-3) and np.allclose(a_std, allx.std(0), atol=1e-3))
    s_std = np.asarray(stats["observation.state"]["std"]).reshape(-1)
    print(f"    state std {s_std}  (zeros: the state carries no information, as intended)")
    check("state statistics contain no NaN or inf", np.all(np.isfinite(s_std)) and np.all(np.isfinite(np.asarray(stats['observation.state']['mean']))))
    check("action statistics contain no NaN or inf", np.all(np.isfinite(a_mean)) and np.all(np.isfinite(a_std)))
    check("vx has mean near 0.3 and stop mean near 0.1 (sanity)", 0.15 < a_mean[0] < 0.45 and 0.02 < a_mean[2] < 0.2,
          f"(vx mean {a_mean[0]:.2f}, stop mean {a_mean[2]:.2f})")
    tasks = ds.meta.tasks
    print(f"    {len(tasks)} distinct instructions, e.g. {list(tasks.index[:3])}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
