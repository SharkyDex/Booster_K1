"""Generate replay-verified teacher recovery segments from learned-policy states."""

import argparse
import json
from pathlib import Path

import walk_2m as walk
import mujoco
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parent
GOAL_M = 2.0
SEED = 914
SOURCE_DIRS = ("forward_v1", "forward_v1_long_chunks")


def verified_snapshots(sim, trace, cutoffs):
    model, data = sim.mj_model, sim.mj_data
    mujoco.mj_resetData(model, data)
    mujoco.mj_setState(model, data, trace["initial_integration_state"], walk.STATE_SPEC)
    states = {}
    for index, action in enumerate(trace["action"][:max(cutoffs)]):
        sim.apply_leg_targets(action)
        if index + 1 in cutoffs:
            row = index + 1
            if not np.allclose(data.qpos, trace["qpos"][row], rtol=0, atol=walk.REPLAY_ATOL):
                raise ValueError(f"Cannot reconstruct learned state at frame {row}")
            states[row] = sim.integration_state()
    return states


def start_teacher(sim, trace, frame, snapshot, settings, *, origin=None, history_commands=None):
    model, data = sim.mj_model, sim.mj_data
    if origin is None:
        origin = trace["qpos"][0]
    mujoco.mj_resetData(model, data)
    sim.start()
    history = sim.policy.actor_obs_history_length
    for index in range(max(0, frame - 2 * history), frame):
        data.qpos[:] = trace["qpos"][index]
        data.qvel[:] = trace["qvel"][index]
        if history_commands is None:
            vx, yaw_rate = walk.teacher_command(
                data.qpos, origin, GOAL_M, settings["cruise"], settings["approach"]
            )
            sim.vel_command.lin_vel_x = vx
            sim.vel_command.ang_vel_yaw = yaw_rate
        else:
            sim.vel_command.lin_vel_x = float(history_commands[index, 0])
            sim.vel_command.ang_vel_yaw = float(history_commands[index, 2])
        sim.update_state()
        sim.policy_step()
        if not sim.is_running:
            return False
    mujoco.mj_setState(model, data, snapshot, walk.STATE_SPEC)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=18)
    parser.add_argument("--per-source", type=int, default=4)
    parser.add_argument("--sources", nargs="+", default=SOURCE_DIRS,
                        help="evaluation directory names containing policy traces")
    parser.add_argument("--min-forward-m", type=float, default=0.0)
    parser.add_argument("--max-forward-m", type=float, default=2.0)
    parser.add_argument("--braking", action="store_true",
                        help="sample slower approaches and speed-dependent braking in the training teacher")
    parser.add_argument("--output", type=Path, default=Path("outputs/balance_recovery"))
    args = parser.parse_args()
    output = (PROJECT / args.output).resolve()
    if (not output.is_relative_to(PROJECT) or output == PROJECT
            or output.exists() or args.count < 1 or args.per_source < 1):
        parser.error("Use a fresh local output directory and positive counts")

    if not (0.0 <= args.min_forward_m < args.max_forward_m <= GOAL_M):
        parser.error("Branch bounds must be ordered and within the two-metre command")
    directories = [(PROJECT / "evaluation" / name).resolve() for name in args.sources]
    if any(path.parent != PROJECT / "evaluation" or not path.is_dir() for path in directories):
        parser.error("Choose existing source directories directly under evaluation")
    rng = np.random.default_rng(SEED)
    torch.set_num_threads(1)
    physics = walk.WalkSim(teacher=False)
    teacher = walk.WalkSim(teacher=True)
    groups = [[], []]
    sources = [path for group in directories for path in sorted(group.glob("*.npz"))]
    for source in sources:
        with np.load(source, allow_pickle=False) as ep:
            trace = {key: ep[key] for key in ("initial_integration_state", "qpos", "qvel", "action")}
        last = len(trace["action"])
        fractions = np.linspace(0.27, 0.94, 24) if args.braking else np.linspace(0.27, 0.87, 13)
        cutoffs = sorted(set(int(frac * last) for frac in fractions))
        cutoffs = [
            i for i in cutoffs
            if 12 <= i < last and trace["qpos"][i, 2] > 0.42
            and args.min_forward_m <= walk.relative_pose(trace["qpos"][i], trace["qpos"][0])[0]
            <= args.max_forward_m
            and max(abs(walk.orientation(trace["qpos"][i])[:2])) < np.deg2rad(24)
        ]
        if not cutoffs:
            continue
        states = verified_snapshots(physics, trace, cutoffs)
        group = []
        for frame in reversed(cutoffs):
            angle = np.rad2deg(walk.orientation(trace["qpos"][frame])[:2])
            group.append((source, trace, frame, states[frame], float(np.max(np.abs(angle)))))
        groups[0].append(group[::2])
        groups[1].append(group[1::2])

    # Give each original rollout a turn before collecting more recoveries from it.
    from itertools import zip_longest

    output.mkdir(parents=True)
    counts = {source: 0 for source in sources}
    accepted = attempts = 0
    with (
        mujoco.Renderer(teacher.mj_model, height=walk.RGB_SIZE, width=walk.RGB_SIZE) as camera,
        (output / "manifest.jsonl").open("x") as manifest,
    ):
        for entries in groups:
            for block in zip_longest(*entries):
                for candidate in block:
                    if candidate is None:
                        continue
                    source, trace, frame, initial, entry_tilt = candidate
                    if counts[source] >= args.per_source:
                        continue
                    attempts += 1
                    for _ in range(3):
                        settings = {
                            "cruise": float(rng.uniform(0.59, 0.76)),
                            "approach": float(rng.uniform(0.36, 0.48)),
                            "brake_margin": float(rng.uniform(0.04, 0.18)),
                        }
                        if args.braking:
                            settings.update(cruise=float(rng.uniform(0.43, 0.64)),
                                            approach=float(rng.uniform(0.33, 0.42)),
                                            brake_speed_time=float(rng.uniform(0.15, 0.40)))
                        if not start_teacher(teacher, trace, frame, initial, settings):
                            continue
                        episode, metrics = walk.record_segment(
                            teacher, GOAL_M, origin=trace["qpos"][0], **settings
                        )
                        if not metrics["success"]:
                            continue
                        report = walk.replay({key: np.asarray(val) for key, val in episode.items()}, physics)
                        if not report["replay_matches"] or not report["success"]:
                            raise RuntimeError(f"Recovery did not replay at {source.name}, frame {frame}")
                        episode["rgb"] = walk.render_rgb(teacher, camera, episode["qpos"][:-1])
                        accepted += 1
                        name = f"recover_{accepted:02d}.npz"
                        walk.save_episode(output / name, episode)
                        row = dict(path=name, task=episode["task"], frames=len(episode["action"]),
                                   source=str(source.relative_to(PROJECT)), branch_frame=frame,
                                   entry_tilt_deg=entry_tilt,
                                   entry_forward_m=float(walk.relative_pose(trace["qpos"][frame], trace["qpos"][0])[0]),
                                   metrics=report, teacher=settings)
                        print(f"{name}: {source.parent.name}/{source.stem} frame {frame}, "
                              f"tilt {entry_tilt:.1f} deg, {row['frames']} steps", flush=True)
                        manifest.write(json.dumps(row) + "\n")
                        manifest.flush()
                        counts[source] += 1
                        break
                    if accepted >= args.count:
                        print(f"Kept {accepted} recovery segments from {attempts} branch points")
                        return 0
    print(f"Kept {accepted} recovery segments from {attempts} branch points")
    return int(accepted == 0)


if __name__ == "__main__":
    raise SystemExit(main())
