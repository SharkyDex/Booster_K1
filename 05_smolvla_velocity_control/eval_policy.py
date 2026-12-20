"""Closed-loop evaluation: a policy drives the robot in the simulator and is scored.

    python eval_policy.py --policy baseline --ckpt ~/k1_runs/base1/best.pt --walker booster --split test_combo --n 50
    python eval_policy.py --policy blob --walker fake --split val --n 20      # trained-model-free reference
    python eval_policy.py --policy custom --policy-class smol_vla.policy_smolvla:SmolVLAPolicyAdapter \
        --ckpt ~/k1_runs/smolvla_pilot/checkpoints/last/pretrained_model --walker fake --split val --n 20
    # --policy remote asks a policy_server.py running in another environment (e.g. SmolVLA in lerobot_venv while this
    # process runs the real walker in booster_deploy's venv):  --policy remote --walker booster [--server-url http://127.0.0.1:8765]
    # --policy custom loads ANY class "package.module:ClassName" that implements policy_api.Policy and whose constructor
    # accepts ckpt= and device= keywords. The module must be importable from this folder (K1_VLA/).

Every policy is shown exactly what a robot would have: the head-camera image (JPEG round-tripped like the training
data) and the instruction text. It answers with a chunk of commands and a stop probability per step. The first
`--execute` steps of each chunk are run before it is asked again (1 = re-plan at every 5 Hz frame; use more for
a slow model). The simulation waits for the model, so slow inference costs wall time, not robot time.

The robot is stopped when the stop probability exceeds 0.5 on two queries in a row. It is then held still for
1 s and scored with the same criteria as the expert: within 0.6 m of the target's surface and within 15 deg of
facing it, no fall, no bump. A failure gets exactly one label, in this order:
    fell, timeout, stopped_wrong_object (nearest object at the stop is a distractor), stopped_far,
    stopped_misaligned, bump.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

import scene  # noqa: E402
import vla_common as C  # noqa: E402
from gen_data import ROBOT_RADIUS, robot_health, setup_episode  # noqa: E402
from policy_api import Policy, jpeg_roundtrip  # noqa: E402
from vla_episode import SPLITS, Episode, footprint_radius, sample_episode  # noqa: E402

STOP_THRESHOLD = 0.5
STOP_CONFIRM = 2  # consecutive queries above the threshold
WRONG_OBJECT_SURFACE = 0.8  # m: a stop this close to a distractor (and not to the target) is a wrong-object stop
OUTCOMES = ("success", "stopped_wrong_object", "stopped_far", "stopped_misaligned", "bump", "timeout", "fell")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def run_policy_episode(ep: Episode, walker, cam, policy: Policy, execute: int = 1,
                       time_limit: float = C.TIME_LIMIT, keep_images: bool = False) -> dict:
    wall0 = time.perf_counter()
    S = setup_episode(ep, walker, cam)
    objects = [(ep.target.name, S.tx, S.ty, S.tr)] + [(d.name, d.x, d.y, footprint_radius(d)) for d in ep.distractors]
    policy.reset()
    filt = C.SafetyFilter()
    rows, images, infer = [], [], []
    pending, stop_run, stopped, hold, t = [], 0, False, 0, 0.0
    fell, min_clear, max_tilt = False, 1e9, 0.0
    reason = "timeout"
    while True:
        walker.sync()
        x, y, yaw = walker.pose()
        z, tilt = robot_health(S.data)
        max_tilt = max(max_tilt, tilt)
        if tilt > C.FALL_TILT or z < C.FALL_HEIGHT:
            fell, reason = True, "fell"
            break
        S.renderer.update_scene(S.data, camera=scene.HEAD_CAM_NAME)
        rgb = jpeg_roundtrip(S.renderer.render().copy())
        if not pending:
            t0 = time.perf_counter()
            out = policy.act(rgb, ep.instruction)
            infer.append(time.perf_counter() - t0)
            pending = [(out.chunk[i], float(out.stop[i])) for i in range(min(execute, len(out.chunk)))]
        (vx, wz), sp = pending.pop(0)
        if stopped:
            cmd = (0.0, 0.0)
        else:
            stop_run = stop_run + 1 if sp > STOP_THRESHOLD else 0
            if stop_run >= STOP_CONFIRM:
                stopped, cmd = True, (0.0, 0.0)
            else:
                cmd = (float(vx), float(wz))
        surface = math.hypot(S.tx - x, S.ty - y) - S.tr
        bearing = C.wrap(math.atan2(S.ty - y, S.tx - x) - yaw)
        for cx, cy, cr in S.others:
            min_clear = min(min_clear, math.hypot(cx - x, cy - y) - cr - ROBOT_RADIUS)
        rows.append((t, x, y, yaw, cmd[0], cmd[1], sp, surface, bearing))
        if keep_images:
            images.append(rgb)
        if stopped:
            hold += 1
            if hold * C.LOG_DT >= C.HOLD_SECONDS:
                reason = "stopped"
                break
        if t >= time_limit:
            break
        alive = True
        for _ in range(C.STEPS_PER_LOG):
            alive = walker.step(*filt.step(*cmd), S.head_yaw, S.head_pitch)
            if not alive:
                break
        if not alive:
            fell, reason = True, "fell"
            break
        t += C.LOG_DT
    S.renderer.close()

    walker.sync()
    x, y, yaw = walker.pose()
    surface = math.hypot(S.tx - x, S.ty - y) - S.tr
    bearing = C.wrap(math.atan2(S.ty - y, S.tx - x) - yaw)
    nearest = min(objects, key=lambda o: math.hypot(o[1] - x, o[2] - y) - o[3])
    nearest_surface = math.hypot(nearest[1] - x, nearest[2] - y) - nearest[3]
    collided, too_close = min_clear < 0, surface < C.TOO_CLOSE_SURFACE
    if fell:
        outcome = "fell"
    elif reason == "timeout":
        outcome = "timeout"
    elif nearest[0] != ep.target.name and nearest_surface <= WRONG_OBJECT_SURFACE:
        outcome = "stopped_wrong_object"
    elif surface > C.SUCCESS_SURFACE:
        outcome = "stopped_far"
    elif abs(bearing) > C.SUCCESS_BEARING:
        outcome = "stopped_misaligned"
    elif collided or too_close:
        outcome = "bump"
    else:
        outcome = "success"
    result = {"outcome": outcome, "success": outcome == "success", "final_surface": surface,
              "final_bearing_deg": math.degrees(bearing), "nearest_object": nearest[0],
              "nearest_surface": nearest_surface, "sim_time": len(rows) * C.LOG_DT,
              "wall_time": time.perf_counter() - wall0, "max_tilt_deg": math.degrees(max_tilt),
              "infer_ms": 1000 * float(np.mean(infer)) if infer else 0.0, "queries": len(infer)}
    return {"result": result, "rows": np.array(rows, dtype=np.float32), "images": images, "episode": ep}


def summarize(results: list, title: str = "") -> None:
    n = len(results)
    k = sum(r["success"] for r in results)
    lo, hi = wilson(k, n)
    print(f"\n{title}{n} episodes: success {100 * k / n:.1f}% (95% CI {100 * lo:.0f}-{100 * hi:.0f}%)")
    for o in OUTCOMES[1:]:
        c = sum(r["outcome"] == o for r in results)
        if c:
            print(f"    {o:22s} {c:4d}  ({100 * c / n:.0f}%)")
    ok = [r for r in results if r["outcome"] != "timeout" and r["outcome"] != "fell"]
    if ok:
        print(f"    stopped at {np.mean([r['final_surface'] for r in ok]):.2f} m on average; "
              f"inference {np.mean([r['infer_ms'] for r in results]):.0f} ms per query")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=["baseline", "blob", "custom", "remote"], required=True)
    ap.add_argument("--server-url", default="http://127.0.0.1:8765", help="for --policy remote")
    ap.add_argument("--policy-class", help="for --policy custom: module:ClassName, e.g. smol_vla.policy_smolvla:SmolVLAPolicyAdapter")
    ap.add_argument("--ckpt", help="checkpoint for --policy baseline")
    ap.add_argument("--walker", choices=["fake", "booster"], default="booster")
    ap.add_argument("--xml", default=os.path.join(HERE, "stub_k1.xml"))
    ap.add_argument("--booster-root", default="~/booster_deploy")
    ap.add_argument("--task", default="k1_walk")
    ap.add_argument("--split", default="val", choices=SPLITS)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--execute", type=int, default=1, help="chunk steps run before the model is asked again")
    ap.add_argument("--out", default=os.path.join(HERE, "eval_runs"))
    ap.add_argument("--save-fail-images", action="store_true", help="write the camera frames of failed episodes")
    ap.add_argument("--device", default=None)
    ap.add_argument("--size", default="256x192")
    ap.add_argument("--fovy", type=float, default=58.0)
    args = ap.parse_args()

    args.out = os.path.abspath(os.path.expanduser(args.out))  # BoosterWalker changes the working directory
    if args.ckpt:
        args.ckpt = os.path.abspath(os.path.expanduser(args.ckpt))
    w, h = (int(v) for v in args.size.lower().split("x"))
    cam = scene.CameraCfg(width=w, height=h, fovy_deg=args.fovy)
    if args.walker == "fake":
        from vla_walker import FakeWalker
        walker = FakeWalker(os.path.expanduser(args.xml))
    else:
        from vla_walker import BoosterWalker
        walker = BoosterWalker(args.task, "cpu", args.booster_root)
    if args.policy == "baseline":
        if not args.ckpt:
            sys.exit("--ckpt is required for --policy baseline")
        from baseline_model import BaselinePolicy
        policy = BaselinePolicy(args.ckpt, args.device)
    elif args.policy == "remote":
        from remote_policy import RemotePolicy
        policy = RemotePolicy(args.server_url)
        print(f"connected to policy server at {args.server_url}: '{policy.name}'")
    elif args.policy == "custom":
        if not args.policy_class or ":" not in args.policy_class:
            sys.exit("--policy custom needs --policy-class module:ClassName")
        if not args.ckpt:
            sys.exit("--policy custom needs --ckpt")
        import importlib
        mod_name, cls_name = args.policy_class.split(":")
        policy = getattr(importlib.import_module(mod_name), cls_name)(ckpt=args.ckpt, device=args.device or "cuda")
        if not isinstance(policy, Policy):
            sys.exit(f"{args.policy_class} must subclass policy_api.Policy")
    else:
        from policies import ColorBlobPolicy
        policy = ColorBlobPolicy(cam)

    tag = f"{policy.name}_{args.split}"
    os.makedirs(args.out, exist_ok=True)
    jsonl = os.path.join(args.out, f"{tag}.jsonl")
    results = []
    for i in range(args.start, args.start + args.n):
        ep = sample_episode(args.split, i)
        run = run_policy_episode(ep, walker, cam, policy, args.execute, keep_images=args.save_fail_images)
        r = run["result"]
        results.append(r)
        with open(jsonl, "a") as f:
            f.write(json.dumps({"index": i, "instruction": ep.instruction, **r}) + "\n")
        if args.save_fail_images and not r["success"]:
            from PIL import Image
            d = os.path.join(args.out, tag, f"ep_{i:06d}_{r['outcome']}")
            os.makedirs(d, exist_ok=True)
            for k, im in enumerate(run["images"]):
                Image.fromarray(im).save(os.path.join(d, f"{k:04d}.jpg"), quality=90)
            np.save(os.path.join(d, "rows.npy"), run["rows"])
        print(f"[{args.split} {i}] {ep.instruction:26s} {r['outcome']:22s} final {r['final_surface']:.2f} m "
              f"bearing {r['final_bearing_deg']:+4.0f} deg  tilt<={r['max_tilt_deg']:.0f}")
    summarize(results, f"{policy.name} on {args.split}: ")
    print(f"per-episode results appended to {jsonl}")


if __name__ == "__main__":
    main()
