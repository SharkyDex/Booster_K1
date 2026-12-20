"""Collect verified two-metre approach-to-stop and disturbed standing demonstrations."""

import argparse
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path

import walk_2m as walk
from collect_balance_recovery import start_teacher, verified_snapshots
import mujoco
import numpy as np
import torch
from walk_features import forward_speed

ROOT = Path(__file__).resolve().parent
GOAL_M = 2.0
HOLD_SECONDS = 4.2
REQUIRED_HOLD_SECONDS = 2.0
TRACE_FIELDS = ("qpos", "qvel", "action", "initial_integration_state")


def prepare_sources(paths, physics, phase):
    groups = []
    for source in paths:
        with np.load(source, allow_pickle=False) as data:
            trace = {key: data[key] for key in TRACE_FIELDS}
            origin = data["origin_qpos"] if "origin_qpos" in data else trace["qpos"][0]
            measured_commands = data["teacher_velocity"] if "teacher_velocity" in data else None
            stop_index = data["stop_index"].item() if "stop_index" in data else -1
        states, velocities = trace["qpos"], trace["qvel"]
        candidates = []
        for i in range(14, len(trace["action"]), 3 if phase == "brake" else 9):
            x, y, yaw = walk.relative_pose(states[i], origin)
            tip = float(np.max(np.abs(walk.orientation(states[i])[:2])))
            velocity = float(np.linalg.norm(velocities[i, :2]))
            if phase == "brake":
                selected = (
                    1.32 <= x <= 2.02 and abs(y) < 0.20
                    and forward_speed(states[i], velocities[i]) >= 0.16
                    and tip <= np.deg2rad(20) and states[i, 2] >= 0.43
                )
            else:
                selected = (
                    i >= stop_index + 55 and stop_index >= 0 and velocity <= 0.05
                    and np.hypot(x - GOAL_M, y) < 0.115 and abs(yaw) < np.deg2rad(8)
                )
            if selected:
                candidates.append((i, x))
        if not candidates:
            continue
        snapshots = verified_snapshots(physics, trace, {i for i, _ in candidates})
        candidates.sort(key=lambda item: abs(item[1] - (1.75 if phase == "brake" else 2.0)))
        groups.append([(source, trace, origin, measured_commands, i, snapshots[i], x)
                       for i, x in candidates])
    return groups


def hold_metrics(episode):
    dt = episode["dt_s"]
    n = round(REQUIRED_HOLD_SECONDS / dt) + 1
    q, v = episode["qpos"], episode["qvel"]
    if len(q) < n:
        return None
    if len(q) - n < episode["stop_index"]:
        return None
    frames = q[-n:]
    pose = np.stack([walk.relative_pose(frame, episode["origin_qpos"]) for frame in frames])
    xy_error = np.linalg.norm(pose[:, :2] - [GOAL_M, 0], axis=1)
    planar_speed = np.linalg.norm(v[-n:, :2], axis=1)
    peak_yaw_rate = float(np.abs(np.diff(np.unwrap(pose[:, 2]))).max() / dt)
    if (xy_error.max() > walk.POSITION_TOLERANCE_M or planar_speed.max() > walk.MAX_STOP_SPEED_MPS
            or np.abs(pose[:, 2]).max() > walk.YAW_TOLERANCE_RAD
            or peak_yaw_rate > walk.MAX_STOP_YAW_RATE_RAD_S):
        return None
    return dict(hold_s=REQUIRED_HOLD_SECONDS, max_position_error_m=float(xy_error.max()),
                peak_planar_speed_mps=float(planar_speed.max()), peak_yaw_rate_rad_s=peak_yaw_rate)


def collect_phase(phase, groups, desired, teacher, physics, camera, rng, output, manifest):
    count = 0
    by_source = Counter()
    for block in zip_longest(*groups):
        for candidate in block:
            if candidate is None:
                continue
            source, trace, origin, commands, frame, snapshot, entry_x = candidate
            if by_source[source] >= (7 if "forward_speed_v4_step500/" in str(source) else 3):
                continue
            for _ in range(3):
                settings = dict(cruise=float(rng.uniform(0.38, 0.57)),
                                approach=float(rng.uniform(0.28, 0.39)),
                                brake_margin=float(rng.uniform(0.055, 0.14)),
                                brake_speed_time=float(rng.uniform(0.22, 0.45)),
                                deceleration_mps2=float(rng.uniform(0.40, 0.85)))
                if not start_teacher(teacher, trace, frame, snapshot, settings, origin=origin,
                                     history_commands=commands):
                    break
                disturbance = None
                if phase == "hold":
                    disturbance = rng.uniform(-1.0, 1.0, 5) * [0.08, 0.08, 0.24, 0.24, 0.14]
                    teacher.mj_data.qvel[[0, 1, 3, 4, 5]] += disturbance
                    mujoco.mj_forward(teacher.mj_model, teacher.mj_data)
                episode, metrics = walk.record_segment(
                    teacher, GOAL_M, origin=origin, initial_hold=phase == "hold",
                    hold_seconds=HOLD_SECONDS, **settings,
                )
                held = hold_metrics(episode) if metrics["success"] else None
                if held is None:
                    continue
                replay = walk.replay({k: np.asarray(v) for k, v in episode.items()}, physics)
                if not replay["replay_matches"] or not replay["success"]:
                    raise RuntimeError(f"Stop demonstration did not replay from {source.name}, frame {frame}")
                episode["rgb"] = walk.render_rgb(teacher, camera, episode["qpos"][:-1])
                count += 1
                by_source[source] += 1
                name = f"{phase}_{count:02d}.npz"
                walk.save_episode(output / name, episode)
                manifest.write(json.dumps(dict(
                    path=name, task=episode["task"], frames=len(episode["action"]), phase=phase,
                    source=str(source.relative_to(ROOT)), branch_frame=frame, entry_forward_m=entry_x,
                    entry_forward_speed_mps=float(forward_speed(trace["qpos"][frame], trace["qvel"][frame])),
                    metrics=replay, verified_hold=held, teacher=settings,
                    initial_velocity_change=None if disturbance is None else disturbance.tolist(),
                )) + "\n")
                manifest.flush()
                print(f"{name}: {source.parent.name}/{source.stem}, x={entry_x:.2f} m, "
                      f"held for {held['hold_s']:.1f} s", flush=True)
                break
            if count >= desired:
                return count
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/stop_hold_demos"))
    parser.add_argument("--brake-count", type=int, default=12)
    parser.add_argument("--hold-count", type=int, default=10)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if (output.exists() or output == ROOT or not output.is_relative_to(ROOT)
            or min(args.brake_count, args.hold_count) < 1):
        parser.error("Use a new project-local output directory and positive counts")
    rng = np.random.default_rng(1394)
    torch.set_num_threads(1)
    teacher = walk.WalkSim(teacher=True)
    physics = walk.WalkSim(teacher=False)
    learned_paths = [
        path for group in ("forward_speed_v4_step500", "forward_speed_v4_step500_followup",
                           "forward_balance_v2", "forward_speed_v4")
        for path in sorted((ROOT / "evaluation" / group).glob("seed_*.npz"))
    ]
    teacher_paths = [ROOT / "outputs/walk_2m_rgb.npz",
                     *sorted((ROOT / "outputs/forward_demos").glob("walk_2m_*.npz")),
                     *sorted((ROOT / "outputs/braking_recovery").glob("*.npz"))]
    brake_groups = prepare_sources(learned_paths, physics, "brake")
    hold_groups = prepare_sources(teacher_paths, physics, "hold")
    output.mkdir(parents=True)
    with (mujoco.Renderer(teacher.mj_model, height=walk.RGB_SIZE, width=walk.RGB_SIZE) as camera,
          (output / "manifest.jsonl").open("x") as manifest):
        braking = collect_phase("brake", brake_groups, args.brake_count, teacher, physics,
                                camera, rng, output, manifest)
        standing = collect_phase("hold", hold_groups, args.hold_count, teacher, physics,
                                 camera, rng, output, manifest)
    print(json.dumps(dict(braking=braking, standing=standing, total=braking + standing)))
    return int(braking < args.brake_count or standing < args.hold_count)


if __name__ == "__main__":
    raise SystemExit(main())
