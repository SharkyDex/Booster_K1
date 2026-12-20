"""Collect a balanced set of successful forward walking demonstrations."""

import argparse
from collections import Counter
import json
from pathlib import Path

import walk_2m as walk

DISTANCES = (0.75, 1.0, 1.5, 2.0, 2.5, 3.0)
TEMPLATES = (
    "Walk {distance:g} {unit} forward and stop.",
    "Move forward {distance:g} {unit}, then stop.",
    "Go straight ahead for {distance:g} {unit} and stop.",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/forward_demos"))
    parser.add_argument("--distances", type=float, nargs="+", default=DISTANCES)
    parser.add_argument("--per-distance", type=int, default=5)
    parser.add_argument("--seed", type=int, default=381)
    args = parser.parse_args()
    output = (walk.PROJECT / args.output).resolve()
    if not output.is_relative_to(walk.PROJECT) or output == walk.PROJECT:
        parser.error("Output must be a new directory inside the Module 06 directory")
    if output.exists() or args.per_distance < 1 or len(args.distances) != len(set(args.distances)):
        parser.error("Use a new output directory, a positive count, and unique distances")
    for goal in args.distances:
        walk.validate_distance(goal)

    walk.torch.set_num_threads(1)
    rng = walk.np.random.default_rng(args.seed)
    teacher = walk.WalkSim(teacher=True)
    evaluator = walk.WalkSim(teacher=False)
    output.mkdir(parents=True)
    kept, tried = Counter(), Counter()
    with (
        walk.mujoco.Renderer(teacher.mj_model, height=walk.RGB_SIZE, width=walk.RGB_SIZE) as camera,
        (output / "manifest.jsonl").open("x") as manifest,
    ):
        for goal in args.distances:
            for _ in range(max(30, 16 * args.per_distance)):
                tried[goal] += 1
                settings = {
                    "cruise": float(rng.uniform(0.60, 0.78)),
                    "approach": float(rng.uniform(0.36, 0.48)),
                    "brake_margin": float(rng.uniform(0.04, 0.19)),
                    "settle_seconds": float(rng.uniform(1.8, 2.4)),
                }
                task = walk.task_for(goal, TEMPLATES[kept[goal] % len(TEMPLATES)])
                episode, metrics = walk.record(teacher, goal, task=task, **settings)
                if not metrics["success"]:
                    continue
                report = walk.replay({key: walk.np.asarray(val) for key, val in episode.items()}, evaluator)
                if not report["replay_matches"] or not report["success"]:
                    raise RuntimeError(f"Replay verification failed for {task}")
                episode["rgb"] = walk.render_rgb(teacher, camera, episode["qpos"][:-1])
                name = f"walk_{goal:g}m_{kept[goal] + 1:02d}.npz"
                walk.save_episode(output / name, episode)
                kept[goal] += 1
                row = dict(path=name, task=task, frames=len(episode["action"]), attempt=tried[goal],
                           seed=args.seed, teacher=settings, metrics=report)
                manifest.write(json.dumps(row) + "\n")
                manifest.flush()
                print(f"{name}: {row['frames']} frames, {report['position_error_m']:.3f} m error "
                      f"(accepted {kept[goal]}/{args.per_distance}, attempt {tried[goal]})", flush=True)
                if kept[goal] == args.per_distance:
                    break
            if kept[goal] < args.per_distance:
                print(f"Collected {kept[goal]} of {args.per_distance} demos at {goal:g} m", flush=True)
    print(json.dumps({"kept": dict(kept), "attempts": dict(tried)}, indent=2))
    return int(any(kept[goal] < args.per_distance for goal in args.distances))


if __name__ == "__main__":
    raise SystemExit(main())
