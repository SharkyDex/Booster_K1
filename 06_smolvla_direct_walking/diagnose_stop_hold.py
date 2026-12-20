"""Measure whether the 500-update rollout slowed, stopped, or walked through the goal."""

import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
from walk_features import forward_speed

ROOT = Path(__file__).resolve().parent
GOAL = 2.0
TARGET_RADIUS = 0.15
STOP_SPEED = 0.10
STOP_YAW_RATE = 0.35


def measure(path):
    with np.load(path, allow_pickle=False) as ep:
        q, vel, dt = ep["qpos"], ep["qvel"], ep["dt_s"].item()
        targets = ep["action"]
        task = ep["task"].item()
        reference = ep["origin_qpos"] if "origin_qpos" in ep else q[0]
        stop_index = ep["stop_index"].item() if "stop_index" in ep else None
    w, x, y, z = q[:, 3:7].T
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    w, x, y, z = reference[3:7]
    heading = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    axis = np.array([np.cos(heading), np.sin(heading)])
    along = (q[:, :2] - reference[:2]) @ axis
    lateral = (q[:, :2] - reference[:2]) @ np.array([-axis[1], axis[0]])
    speed = np.linalg.norm(vel[:, :2], axis=1)
    forward = forward_speed(q, vel)
    wrapped = (yaw - heading + np.pi) % (2*np.pi) - np.pi
    yaw_rate = np.r_[0., np.diff(np.unwrap(yaw))/dt]
    in_goal = np.hypot(along - GOAL, lateral) <= TARGET_RADIUS
    still = (speed <= STOP_SPEED) & (np.abs(yaw_rate) <= STOP_YAW_RATE)
    stop_ok = in_goal & still & (np.abs(wrapped) <= np.deg2rad(10))
    edges = np.diff(np.r_[False, stop_ok, False].astype(int))
    hold_steps = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    longest_hold_steps = max(hold_steps, default=0)
    terminal_hold_steps = int(hold_steps[-1]) if stop_ok[-1] else 0
    enter = np.flatnonzero(in_goal)
    progress_idx = np.flatnonzero(along >= GOAL)
    leave_idx = np.flatnonzero(along > GOAL + TARGET_RADIUS)
    after_first_entry = slice(int(enter[0]), None) if enter.size else slice(0, 0)

    def sample(i):
        return dict(time_s=i*dt, forward_m=float(along[i]), lateral_m=float(lateral[i]),
                    forward_speed_mps=float(forward[i]), planar_speed_mps=float(speed[i]))

    return dict(
        source=str(path.relative_to(ROOT)), task=task,
        teacher_switch=sample(stop_index) if stop_index is not None and stop_index >= 0 else None,
        goal_entry=sample(int(enter[0])) if enter.size else None,
        first_crossing_2m=sample(int(progress_idx[0])) if progress_idx.size else None,
        first_overshoot=sample(int(leave_idx[0])) if leave_idx.size else None,
        terminal=sample(len(q)-1),
        goal_seconds=float(in_goal.sum()*dt),
        goal_and_still_seconds=float(stop_ok.sum()*dt),
        longest_goal_hold_s=float(max(longest_hold_steps-1, 0)*dt),
        terminal_goal_hold_s=float(max(terminal_hold_steps-1, 0)*dt),
        velocity_lowest_after_entry_mps=float(speed[after_first_entry].min()) if enter.size else None,
        mean_forward_speed_after_entry_mps=float(forward[after_first_entry].mean()) if enter.size else None,
        travel_after_first_crossing_m=float(along[-1]-along[int(progress_idx[0])]) if progress_idx.size else None,
        target_motion_rms_last_second_rad=float(np.sqrt(np.mean(np.diff(targets[-51:],axis=0)**2))),
    )


def main():
    demos = [ROOT / "outputs/walk_2m_rgb.npz",
            *sorted((ROOT / "outputs/forward_demos").glob("walk_2m_*.npz"))]
    recovery = [path for name in ("balance_recovery", "braking_recovery")
                for path in sorted((ROOT / "outputs" / name).glob("*.npz"))]
    overshoot = ROOT / "evaluation/forward_speed_v4_step500/seed_382.npz"
    result = dict(learned=measure(overshoot), original_demos=[measure(path) for path in demos],
                  prior_recoveries=[measure(path) for path in recovery])
    report = ROOT / "evaluation/stop_hold_diagnosis.json"
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["learned"], indent=2))
    for key in ("original_demos", "prior_recoveries"):
        rows = result[key]
        vals = [r["goal_entry"]["forward_speed_mps"] for r in rows if r["goal_entry"]]
        print(key, "goal-entry speed range", np.round([min(vals), max(vals)], 3),
              "median hold seconds", np.median([r["longest_goal_hold_s"] for r in rows]),
              "median last-second target RMS", np.median([r["target_motion_rms_last_second_rad"] for r in rows]))


if __name__ == "__main__":
    main()
