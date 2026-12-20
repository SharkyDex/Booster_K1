"""Convert the episodes written by gen_data.py into a LeRobot dataset for SmolVLA fine-tuning.

    python convert_to_lerobot.py --data ~/k1_data --split train --out ~/k1_lerobot --max-episodes 5     # try 5 first
    python convert_to_lerobot.py --data ~/k1_data --split train --out ~/k1_lerobot                      # then all

Run it in the lerobot environment. It needs only lerobot, numpy and PIL.

THE DECISIONS (each one is a line in this file you can change):
  1. action  = (vx m/s, wz rad/s, stop 0/1): three numbers per frame, the expert's LABEL, not the noisy executed command
  2. units   = physical. LeRobot computes mean/std and normalises for you; do NOT also scale by hand
  3. state   = constant zeros, size 2. The model has a state input but we give it no information, because the baseline
               saw only the image and the instruction and the comparison has to be fair
  4. camera  = one camera named camera1 (the name the base model uses), stored at its native 256x192 as lossless images
               (not video), so training sees exactly the pixels the evaluator will later show the model
  5. rate    = 5 fps. Chunk size is set at training time (--policy.chunk_size=5), not here
  6. splits  = convert train only; failed expert episodes are skipped, like the baseline. Never convert a test split

Inputs it reads per episode (and nothing else): images/NNNN.jpg, steps.npz['expert'] and ['stop'], and
meta.json['episode']['instruction'] and ['result']['success']. The simulator's privileged numbers (pose, surface, bearing,
bbox, phase, ...) are deliberately never copied into the dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

FPS = 5
CAMERA_KEY = "observation.images.camera1"
STATE_DIM = 2


def episode_dirs(root: str, split: str, max_episodes: int | None):
    sdir = os.path.join(root, split)
    names = sorted(d for d in os.listdir(sdir) if d.startswith("ep_") and os.path.exists(os.path.join(sdir, d, "meta.json")))
    return [os.path.join(sdir, n) for n in (names[:max_episodes] if max_episodes else names)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="root written by gen_data.py (contains train/, val/, ...)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True, help="folder to create the LeRobot dataset in")
    ap.add_argument("--repo-id", default=None, help="a name for the dataset (default k1/walk_to_object_<split>); it is not uploaded")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true", help="delete the output folder if it exists")
    args = ap.parse_args()

    if args.split.startswith("test"):
        sys.exit("refusing to convert a test split: test data must never reach training")
    data = os.path.expanduser(args.data)
    out = os.path.join(os.path.expanduser(args.out), args.split)
    repo_id = args.repo_id or f"k1/walk_to_object_{args.split}"
    if os.path.exists(out):
        if not args.overwrite:
            sys.exit(f"{out} already exists; pass --overwrite to replace it")
        shutil.rmtree(out)

    dirs = episode_dirs(data, args.split, args.max_episodes)
    if not dirs:
        sys.exit(f"no episodes under {data}/{args.split}")
    first = np.asarray(Image.open(os.path.join(dirs[0], "images", "0000.jpg")).convert("RGB"))
    h, w, _ = first.shape
    features = {
        CAMERA_KEY: {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (STATE_DIM,), "names": [f"state_{i}" for i in range(STATE_DIM)]},
        "action": {"dtype": "float32", "shape": (3,), "names": ["vx", "wz", "stop"]},
    }
    ds = LeRobotDataset.create(repo_id, fps=FPS, features=features, root=out, robot_type="booster_k1", use_videos=False)

    kept, skipped, frames, sources = 0, [], 0, []
    for i, d in enumerate(dirs):
        meta = json.load(open(os.path.join(d, "meta.json")))
        if not meta["result"]["success"]:
            skipped.append(os.path.basename(d))
            continue
        steps = np.load(os.path.join(d, "steps.npz"))
        n = len(steps["t"])
        n_images = len([f for f in os.listdir(os.path.join(d, "images")) if f.endswith(".jpg")])
        assert n == n_images, f"{d}: {n} rows but {n_images} images"
        instruction = meta["episode"]["instruction"]
        for t in range(n):
            ds.add_frame({
                CAMERA_KEY: np.asarray(Image.open(os.path.join(d, "images", f"{t:04d}.jpg")).convert("RGB")),
                "observation.state": np.zeros(STATE_DIM, np.float32),
                "action": np.array([steps["expert"][t][0], steps["expert"][t][1], steps["stop"][t]], np.float32),
                "task": instruction,
            })
        ds.save_episode()  # closes the episode: one call per episode
        kept += 1
        frames += n
        sources.append({"dir": d, "frames": n, "instruction": instruction})
        if kept % 25 == 0 or i == len(dirs) - 1:
            print(f"  {kept} episodes, {frames} frames", flush=True)
    ds.finalize()  # REQUIRED: without it the dataset files are incomplete and will not load

    info = {"source": data, "split": args.split, "repo_id": repo_id, "fps": FPS, "episodes": kept, "frames": frames,
            "skipped_failed": skipped, "image_hw": [h, w], "sources": sources}
    json.dump(info, open(os.path.join(out, "conversion_info.json"), "w"), indent=1)
    print(f"done: {kept} episodes, {frames} frames ({len(skipped)} failed episodes skipped) -> {out}")
    print(f"next: python verify_lerobot_dataset.py --root {out} --repo-id {repo_id}")


if __name__ == "__main__":
    main()
