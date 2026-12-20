"""Compare actual speeds during the approach from saved K1 trajectories."""

import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
from diagnose_balance import signals
from walk_features import FORWARD_SPEED_STATE_WIDTH, forward_speed

ROOT = Path(__file__).resolve().parent
GOAL_M = 2.0
POSITION_TOLERANCE_M = 0.15


def measure(path):
    with np.load(path, allow_pickle=False) as data:
        pose, velocity, dt = data["qpos"], data["qvel"], data["dt_s"].item()
        pitch = signals(data)["angle"][:, 1]
        body_speed = forward_speed(pose, velocity)
        if "observed_states" in data and data["observed_states"].shape[1] == FORWARD_SPEED_STATE_WIDTH:
            steps = data["chunk_start_steps"]
            np.testing.assert_array_equal(data["observed_states"][:, -1], body_speed[steps])
    w, x, y, z = pose[0, 3:7]
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    heading = np.array([np.cos(yaw), np.sin(yaw)])
    displacement = pose[:, :2] - pose[0, :2]
    progress = displacement @ heading
    goal_error = np.linalg.norm(displacement - GOAL_M * heading, axis=1)
    command_forward_speed = velocity[:, :2] @ heading

    def first_sample(mask):
        matches = np.flatnonzero(mask)
        if not matches.size:
            return None
        index = int(matches[0])
        return dict(time_s=index*dt, distance_m=float(progress[index]),
                    command_forward_speed_mps=float(command_forward_speed[index]),
                    measured_body_speed_mps=float(body_speed[index]), pitch_deg=float(pitch[index]))

    return {
        "trace": str(path.relative_to(ROOT)),
        "past_1_5m": first_sample(progress >= 1.5),
        "past_1_7m": first_sample(progress >= 1.7),
        "goal_entry": first_sample(goal_error <= POSITION_TOLERANCE_M),
        "max_forward_m": float(progress.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", help="directory names directly under evaluation")
    args = parser.parse_args()
    dirs = [(ROOT / "evaluation" / name).resolve() for name in args.groups]
    if any(path.parent != ROOT / "evaluation" or not path.is_dir() for path in dirs):
        parser.error("Choose existing directories directly under evaluation")
    demo_paths = [ROOT / "outputs/walk_2m_rgb.npz",
                  *sorted((ROOT / "outputs/forward_demos").glob("walk_2m_*.npz"))]
    report = {"teacher": [measure(path) for path in demo_paths]}
    for directory in dirs:
        report[directory.name] = [measure(path) for path in sorted(directory.glob("*.npz"))]
    (ROOT / "evaluation/forward_speed_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    for group, rows in report.items():
        entries = [r["goal_entry"]["command_forward_speed_mps"] for r in rows if r["goal_entry"]]
        print(group, f"{len(entries)}/{len(rows)} goal entries", np.round(entries, 3).tolist())


if __name__ == "__main__":
    main()
