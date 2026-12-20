"""Test fixed standing targets through the existing K1 MuJoCo PD controller."""

import argparse
import json
from pathlib import Path

from walk_2m import PROJECT, STATE_SPEC, WalkSim, fallen, save_episode, score
import mujoco
import numpy as np
import torch


def run(sim, path, target):
    model, data = sim.mj_model, sim.mj_data
    mujoco.mj_resetData(model, data)
    if path is None:
        data.qpos[:] = np.r_[sim.cfg.mujoco.init_pos, sim.cfg.mujoco.init_quat, sim.fixed_targets]
        mujoco.mj_forward(model, data)
        origin, goal = data.qpos.copy(), 0.0
    else:
        with np.load(path, allow_pickle=False) as snapshot:
            mujoco.mj_setState(model, data, snapshot["initial_integration_state"], STATE_SPEC)
            origin, goal = snapshot["origin_qpos"], snapshot["goal_m"].item()
    initial = sim.integration_state()
    dt = sim.cfg.policy_dt
    poses, velocities = [data.qpos.copy()], [data.qvel.copy()]
    for _ in range(round(6.0 / dt)):
        sim.apply_leg_targets(target)
        poses.append(data.qpos.copy())
        velocities.append(data.qvel.copy())
        if fallen(poses[-1], velocities[-1]):
            break
    qpos, qvel = np.stack(poses), np.stack(velocities)
    report = score(qpos, qvel, None, dt, goal, origin)
    drift = np.linalg.norm(qpos[:, :2] - qpos[0, :2], axis=1)
    report.update(max_drift_m=float(drift.max()), min_height_m=float(qpos[:, 2].min()))
    trace = dict(qpos=qpos, qvel=qvel, action=np.repeat(target[None], len(qpos)-1, axis=0),
                 action_names=sim.leg_names, goal_m=goal, dt_s=dt,
                 initial_integration_state=initial, origin_qpos=origin)
    return report, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = (PROJECT / args.output).resolve()
    if not out.is_relative_to(PROJECT) or out.exists():
        parser.error("Choose a fresh output path inside the Module 06 directory")
    torch.set_num_threads(1)
    sim = WalkSim(teacher=False)
    sources = sorted((PROJECT / "outputs/forward_demos").glob("walk_2m_*.npz"))
    starts = sorted((PROJECT / "outputs/stop_hold_demos").glob("hold_*.npz"))
    if not sources or not starts:
        raise ValueError("The standing test needs settled demonstrations and separate disturbed snapshots")
    tails = []
    for path in sources:
        with np.load(path, allow_pickle=False) as episode:
            tails.append(episode["action"][-50:])
    targets = dict(default=sim.fixed_targets[sim.leg_indices],
                   demo_median=np.median(np.concatenate(tails), axis=0).astype(np.float32))
    out.mkdir(parents=True)
    results = {}
    for name, target in targets.items():
        rows = []
        for path in (None, *starts):
            label = "nominal" if path is None else path.stem
            report, trace = run(sim, path, target)
            archive = f"{name}_{label}.npz"
            save_episode(out / archive, trace)
            rows.append(dict(start=label, trace=archive, **report))
        results[name] = dict(target_rad=target.tolist(), passed=sum(r["success"] for r in rows),
                             total=len(rows), runs=rows)
        print(name, results[name]["passed"], "/", len(rows), flush=True)
    summary = dict(controller="fixed_joint_target_pd", action_names=sim.leg_names,
                   mujoco_version=mujoco.__version__, targets=results)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
