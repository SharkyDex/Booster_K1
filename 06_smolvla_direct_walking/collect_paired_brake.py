"""Record counterfactual K1 walk and stop branches and freeze an independent test set."""

import argparse
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

import walk_2m as walk
from collect_balance_recovery import start_teacher, verified_snapshots
from collect_stop_hold import GOAL_M, hold_metrics
from walk_features import forward_speed

TRAIN_SOURCES = ("forward_speed_v4_step500", "forward_speed_v4_step500_followup", "forward_balance_v2",
                 "forward_speed_v4", "forward_brake_signal_v6")
WALK_SECONDS = 0.56
BRAKE_TRAIN_SECONDS = 1.10
HOLD_SECONDS = 4.2


def branch_candidates(path, trace, physics, rng):
    origin = trace.get("origin_qpos", trace["qpos"][0])
    qpos, qvel = trace["qpos"], trace["qvel"]
    speed = forward_speed(qpos, qvel)
    poses = np.array([walk.relative_pose(pose, origin) for pose in qpos])
    frames = []
    for i in range(20, len(trace["action"]), 6):
        x, y, yaw = poses[i]
        tilt = np.max(np.abs(walk.orientation(qpos[i])[:2]))
        if (1.65 <= x <= 1.94 and abs(y) <= 0.105 and abs(yaw) <= np.deg2rad(10)
                and 0.19 <= speed[i] <= 0.9 and qpos[i, 2] >= 0.45 and tilt < np.deg2rad(15)):
            frames.append(i)
    if not frames:
        return []
    snapshots = verified_snapshots(physics, trace, set(frames))
    rng.shuffle(frames)
    return [(path, trace, origin, i, snapshots[i], poses[i, 0], speed[i]) for i in frames]


def teacher_source(teacher, rng, index):
    settings = dict(cruise=float(rng.uniform(0.46, 0.77)),
                    approach=float(rng.uniform(0.30, 0.56)),
                    brake_margin=float(rng.uniform(0.03, 0.11)),
                    settle_seconds=float(rng.uniform(1.3, 2.7)))
    episode, _ = walk.record(teacher, GOAL_M, **settings)
    return f"generated_approach_{index:02d}", episode


def make_pair(candidate, teacher, physics):
    source, trace, origin, frame, snapshot, x, speed = candidate
    settings = dict(cruise=float(np.clip(speed, 0.42, 0.72)), approach=0.38)
    history = trace.get("teacher_velocity")
    episodes = {}
    for phase in ("walk", "brake"):
        if not start_teacher(teacher, trace, frame, snapshot, settings, origin=origin,
                             history_commands=history):
            return None
        episode, _ = walk.record_segment(
            teacher, GOAL_M, origin=origin, **settings, initial_hold=phase == "brake",
            hold_seconds=HOLD_SECONDS, walk_only_seconds=WALK_SECONDS if phase == "walk" else None,
        )
        replay = walk.replay({key: np.asarray(value) for key, value in episode.items()}, physics)
        if not replay["replay_matches"]:
            raise RuntimeError(f"Paired branch failed replay from {source}, frame {frame}")
        if phase == "walk":
            expected = round(WALK_SECONDS / episode["dt_s"])
            advance = walk.relative_pose(episode["qpos"][-1], origin)[0] - x
            if (replay["fell"] or len(episode["action"]) != expected or advance < 0.10
                    or episode["stop_index"] != -1 or not (episode["teacher_velocity"][:, 0] > 0).all()):
                return None
            metrics = dict(advance_m=float(advance))
        else:
            metrics = hold_metrics(episode)
            if (not replay["success"] or metrics is None or episode["stop_index"] != 0
                    or not (episode["teacher_velocity"] == 0).all()):
                return None
        episodes[phase] = (episode, {**replay, **metrics})

    a, b = (episodes[phase][0] for phase in ("walk", "brake"))
    for key in ("initial_integration_state", "origin_qpos"):
        np.testing.assert_array_equal(a[key], b[key])
    for key in ("qpos", "qvel", "state"):
        np.testing.assert_array_equal(a[key][0], b[key][0])
    separation = float(np.sqrt(np.mean((a["action"][:10] - b["action"][:10]) ** 2)))
    if separation < 0.012:
        return None
    return episodes, dict(source=source, branch_frame=frame, entry_forward_m=float(x),
                          entry_forward_speed_mps=float(speed), first_chunk_difference_rad=separation,
                          teacher=settings)


def collect(groups, count, dest, teacher, physics, camera, *, held_out, resume=False):
    dest.mkdir(exist_ok=resume)
    kept = Counter()
    used_frames = {}
    total = 0
    manifest_path = dest / "manifest.jsonl"
    if resume:
        rows = [json.loads(line) for line in manifest_path.read_text().splitlines()]
        pairs = {(row["pair_id"], row["phase"]) for row in rows}
        complete = [row for row in rows if row["phase"] == "walk"]
        if len(rows) != 2 * len(complete) or any(
            (row["pair_id"], "brake") not in pairs for row in complete
        ):
            raise ValueError("The existing manifest contains an incomplete pair")
        for row in complete:
            kept[row["source"]] += 1
            used_frames.setdefault(row["source"], []).append(row["branch_frame"])
        total = len(complete)
        if total >= count:
            return total
    with manifest_path.open("a" if resume else "x") as manifest:
        for block in zip_longest(*groups):
            for candidate in block:
                if candidate is None:
                    continue
                source, _, _, frame, *_ = candidate
                if kept[source] >= (1 if held_out else 4):
                    continue
                if any(abs(frame - old) < 9 for old in used_frames.get(source, ())):
                    continue
                result = make_pair(candidate, teacher, physics)
                if result is None:
                    continue
                episodes, metadata = result
                total += 1
                kept[source] += 1
                used_frames.setdefault(source, []).append(frame)
                pair_id = f"{'test' if held_out else 'train'}_{total:02d}"
                if held_out:
                    episode = episodes["brake"][0]
                    path = f"{pair_id}.npz"
                    keys = ("initial_integration_state", "origin_qpos", "goal_m", "dt_s")
                    snapshot = {key: episode[key] for key in keys}
                    snapshot.update(qpos=episode["qpos"][0], qvel=episode["qvel"][0])
                    walk.save_episode(dest / path, snapshot)
                    row = dict(pair_id=pair_id, path=path, oracle=episodes["brake"][1], **metadata)
                    manifest.write(json.dumps(row) + "\n")
                else:
                    walk_ep = episodes["walk"][0]
                    brake_ep = episodes["brake"][0]
                    # Render the shared observation once to avoid renderer-history rounding.
                    first_rgb = walk.render_rgb(teacher, camera, walk_ep["qpos"][:1])
                    for episode in (walk_ep, brake_ep):
                        remaining_rgb = walk.render_rgb(teacher, camera, episode["qpos"][1:-1])
                        episode["rgb"] = np.concatenate((first_rgb, remaining_rgb))
                    for phase, (episode, metrics) in episodes.items():
                        path = f"{pair_id}_{phase}.npz"
                        walk.save_episode(dest / path, episode)
                        frames = len(episode["action"])
                        window = frames if phase == "walk" else round(BRAKE_TRAIN_SECONDS / episode["dt_s"])
                        manifest.write(json.dumps(dict(pair_id=pair_id, path=path, frames=frames,
                                                       training_frames=window, task=episode["task"],
                                                       phase=phase, metrics=metrics, **metadata)) + "\n")
                manifest.flush()
                print(f"{pair_id} {source} frame={frame} x={metadata['entry_forward_m']:.2f} m "
                      f"speed={metadata['entry_forward_speed_mps']:.2f} m/s", flush=True)
                if total >= count:
                    return total
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=32)
    parser.add_argument("--test-count", type=int, default=6)
    parser.add_argument("--extend-train", action="store_true",
                        help="keep completed pairs and collect additional training trajectories")
    args = parser.parse_args()
    dest = (walk.PROJECT / args.output).resolve()
    if (dest == walk.PROJECT or not dest.is_relative_to(walk.PROJECT)
            or min(args.train_count, args.test_count) < 1 or dest.exists() != args.extend_train):
        parser.error("Choose a local path and positive counts. Use --extend-train for an existing collection.")
    torch.set_num_threads(1)
    physics = walk.WalkSim(teacher=False)
    teacher = walk.WalkSim(teacher=True)
    train_rng, test_rng = np.random.default_rng(457), np.random.default_rng(8602)
    train_groups, test_groups = [], []
    if args.extend_train:
        test_manifest = dest / "held_out" / "manifest.jsonl"
        if len(test_manifest.read_text().splitlines()) != args.test_count:
            parser.error("The frozen test split has a different number of starts")
        existing = [json.loads(line) for line in (dest / "train" / "manifest.jsonl").read_text().splitlines()]
        previous_ids = [int(row["source"].rsplit("_", 1)[1]) for row in existing
                        if row["source"].startswith("generated_approach_")]
        next_id = max(previous_ids, default=-1) + 1
        train_rng = np.random.default_rng(457 + next_id)
        source_indices = range(next_id, min(100, next_id + 46))
    else:
        for dirname in TRAIN_SOURCES:
            for path in sorted((walk.PROJECT / "evaluation" / dirname).glob("seed_*.npz")):
                with np.load(path, allow_pickle=False) as archive:
                    keys = ("initial_integration_state", "origin_qpos", "qpos", "qvel", "action")
                    trace = {key: archive[key] for key in keys if key in archive}
                group = branch_candidates(str(path.relative_to(walk.PROJECT)), trace, physics, train_rng)
                if group:
                    train_groups.append(group)
        source_indices = range(65)
    for index in source_indices:
        name, episode = teacher_source(teacher, train_rng, index)
        train_groups.append(branch_candidates(name, episode, physics, train_rng))
    if not args.extend_train:
        for index in range(100, 100 + args.test_count * 3):
            name, episode = teacher_source(teacher, test_rng, index)
            test_groups.append(branch_candidates(name, episode, physics, test_rng))
        dest.mkdir(parents=True)
        test = collect(test_groups, args.test_count, dest / "held_out", teacher, physics, None, held_out=True)
        if test < args.test_count:
            raise RuntimeError(f"Kept {test}/{args.test_count} independent starts")
    with mujoco.Renderer(teacher.mj_model, height=walk.RGB_SIZE, width=walk.RGB_SIZE) as camera:
        train = collect(train_groups, args.train_count, dest / "train", teacher, physics, camera,
                        held_out=False, resume=args.extend_train)
    if train < args.train_count:
        raise RuntimeError(f"Collected {train}/{args.train_count} training pairs")


if __name__ == "__main__":
    main()
