"""Reconstruct geometric foot contacts to compare balance before a fall."""

from pathlib import Path
import json

import walk_2m as walk
import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def contact_offsets(sim, poses, velocities):
    model, data = sim.mj_model, sim.mj_data
    ground = model.geom("ground").id
    feet = {model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")}
    trunk = model.body("trunk").id
    gaps = np.full(len(poses), np.nan)
    contact_count = np.zeros(len(poses), dtype=int)
    for i, (pose, velocity) in enumerate(zip(poses, velocities, strict=True)):
        data.qpos[:], data.qvel[:] = pose, velocity
        mujoco.mj_fwdPosition(model, data)
        heading = walk.orientation(pose)[2]
        forward = np.array([np.cos(heading), np.sin(heading)])
        support = []
        for contact in data.contact:
            a, b = contact.geom1, contact.geom2
            other = a if b == ground else b if a == ground else None
            if other is not None and model.geom_bodyid[other] in feet and contact.dist <= 0.001:
                support.append(float(contact.pos[:2] @ forward))
        contact_count[i] = len(support)
        if support:
            gaps[i] = data.subtree_com[trunk, :2] @ forward - max(support)
    return gaps, contact_count


def describe(items):
    gaps = np.concatenate([g for g, _ in items])
    count = np.concatenate([c for _, c in items])
    active = gaps[np.isfinite(gaps)]
    return dict(samples=len(gaps), no_foot_contact_fraction=float(np.mean(count == 0)),
                com_ahead_of_frontmost_contact_p95_m=float(np.percentile(active, 95)),
                com_ahead_of_frontmost_contact_max_m=float(active.max()))


def main():
    demos = [ROOT / "outputs/walk_2m_rgb.npz", *sorted((ROOT / "outputs/forward_demos").glob("walk_2m_*.npz"))]
    learned = [path for name in ("forward_v1", "forward_v1_long_chunks")
               for path in sorted((ROOT / "evaluation" / name).glob("*.npz"))]
    torch.set_num_threads(1)
    sim = walk.WalkSim(teacher=False)
    first_second, approach = {}, {}
    for name, sources in (("demos", demos), ("failed", learned)):
        first, before_tip = [], []
        for source in sources:
            with np.load(source, allow_pickle=False) as episode:
                poses, velocities = episode["qpos"], episode["qvel"]
            g, c = contact_offsets(sim, poses, velocities)
            first.append((g[:50], c[:50]))
            pitch = np.rad2deg(np.asarray([walk.orientation(pose)[1] for pose in poses]))
            first_tip = np.flatnonzero(pitch > 15.0)
            if first_tip.size:
                end = int(first_tip[0])
                before_tip.append((g[max(0, end-15):end+1], c[max(0, end-15):end+1]))
        first_second[name] = describe(first)
        if before_tip:
            approach[name] = describe(before_tip)
    report = dict(early_window_s=1.0, first_second=first_second,
                  in_300_ms_before_first_forward_pitch_over_15_deg=approach)
    (ROOT / "evaluation/balance_support.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
