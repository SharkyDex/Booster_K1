"""Measure what the k1_walk policy actually does for a given velocity command.

Applies constant commands (no camera, no navigator) and reports the achieved forward speed and yaw rate.
Use it to see the policy's minimum walking speed and how well it tracks small commands.

    cd ~/booster_deploy
    python demo/calibrate_walk.py
"""

from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(".")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import scene  # noqa: E402
from navigator import Navigator  # noqa: E402
from run_demo import DemoController, load_task  # noqa: E402


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def trial(ctl: DemoController, vx: float, wz: float, settle=3.0, ramp=1.0, measure=4.0):
    m, d = ctl.mj_model, ctl.mj_data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = np.concatenate(
        [ctl.cfg.mujoco.init_pos, ctl.cfg.mujoco.init_quat, ctl.robot.default_joint_pos.numpy()]
    )
    mujoco.mj_forward(m, d)
    ctl.start()
    dt = ctl.cfg.policy_dt
    total = settle + ramp + measure
    start_pose = None
    while ctl.is_running and d.time < total:
        t = d.time
        k = min(max((t - settle) / ramp, 0.0), 1.0)
        ctl._cmd = (vx * k, 0.0, wz * k)
        ctl.update_vel_command()
        ctl.update_state()
        targets = ctl.policy_step()
        ctl.ctrl_step(targets)
        if start_pose is None and t >= settle + ramp:
            start_pose = (d.qpos[0], d.qpos[1], yaw_of(d.qpos[3:7]), t)
    if not ctl.is_running or start_pose is None:
        return None  # fell
    x0, y0, yaw0, t0 = start_pose
    T = d.time - t0
    dx, dy = d.qpos[0] - x0, d.qpos[1] - y0
    fwd = (dx * math.cos(yaw0) + dy * math.sin(yaw0)) / T
    dyaw = (yaw_of(d.qpos[3:7]) - yaw0 + math.pi) % (2 * math.pi) - math.pi
    return fwd, dyaw / T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="k1_walk")
    args = ap.parse_args()
    cfg = load_task(args.task)
    cfg.policy.device = "cpu"
    ctl = DemoController(cfg, [], scene.CameraCfg(), None, Navigator())

    print(f"{'cmd vx':>8} {'cmd wz':>8} | {'got vx':>8} {'got wz':>8}")
    for vx, wz in [(0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (0.3, 0.0), (0.4, 0.0), (0.6, 0.0), (1.0, 0.0),
                   (0.0, 0.2), (0.0, 0.4), (0.0, 0.6), (0.0, 0.8), (0.0, 1.2),
                   (0.3, 0.4), (0.4, 0.4)]:
        r = trial(ctl, vx, wz)
        if r is None:
            print(f"{vx:8.2f} {wz:8.2f} | fell")
        else:
            print(f"{vx:8.2f} {wz:8.2f} | {r[0]:8.2f} {r[1]:8.2f}")


if __name__ == "__main__":
    main()
