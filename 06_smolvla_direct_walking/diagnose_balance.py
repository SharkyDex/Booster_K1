"""Compare direct-control rollouts and successful two-metre demonstrations."""

import argparse
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


def signals(data):
    qpos, qvel, action = data["qpos"], data["qvel"], data["action"]
    w, x, y, z = qpos[:, 3:7].T
    angles = np.rad2deg(np.column_stack((
        np.arctan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
        np.arcsin(np.clip(2 * (w*y - z*x), -1, 1)),
    )))
    jumps = np.abs(np.diff(action, axis=0))
    return dict(angle=angles, height=qpos[:, 2], speed=np.linalg.norm(qvel[:, :2], axis=1),
                angular_speed=np.linalg.norm(qvel[:, 3:5], axis=1),
                tracking=np.sqrt(np.mean((qpos[:-1, -12:] - action)**2, axis=1)),
                jump=jumps.max(axis=1), action=action)


def window(values, stop):
    return np.concatenate([v[:stop] for v in values])


def describe(values):
    return dict(zip(("median", "p95", "max"), map(float, np.percentile(values, (50, 95, 100)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", nargs="+", default=("forward_v1", "forward_v1_long_chunks"))
    parser.add_argument("--report", default="balance_diagnosis.json")
    args = parser.parse_args()
    if Path(args.report).name != args.report or any(Path(name).name != name or name in (".", "..")
                                                   for name in args.evaluations):
        parser.error("Use names directly under the local evaluation directory")
    demos = [ROOT / "outputs/walk_2m_rgb.npz", *sorted((ROOT / "outputs/forward_demos").glob("walk_2m_*.npz"))]
    folders = args.evaluations
    learned = [path for name in folders for path in sorted((ROOT / "evaluation" / name).glob("*.npz"))]
    references = []
    for path in demos:
        with np.load(path, allow_pickle=False) as data:
            references.append(signals(data))

    early_frames = 50
    rows, junctions, interiors, comparison_junctions = [], [], [], []
    observed = {}
    for path in learned:
        with np.load(path, allow_pickle=False) as data:
            row = signals(data)
            learned_junctions = data["chunk_start_steps"][1:] - 1
            observed[path] = row
        early_steps = min(early_frames - 1, len(row["jump"]))
        early_junctions = learned_junctions[learned_junctions < early_steps]
        mask = np.ones(early_steps, dtype=bool)
        mask[early_junctions] = False
        junctions.extend(row["jump"][early_junctions])
        interiors.extend(row["jump"][:early_steps][mask])
        for ref in references:
            comparison_junctions.extend(ref["jump"][early_junctions])
        first_15 = np.flatnonzero(np.max(np.abs(row["angle"]), axis=1) > 15)
        rows.append({
            "trace": str(path.relative_to(ROOT)),
            "seconds_until_fall": 0.02 * len(row["action"]),
            "first_roll_or_pitch_over_15_degrees_s": 0.02 * int(first_15[0]) if first_15.size else None,
            "early_target_jump_p95_rad": describe(row["jump"][:early_frames-1])["p95"],
            "pitch_at_fall_deg": float(row["angle"][-1, 1]),
            "roll_at_fall_deg": float(row["angle"][-1, 0]),
        })
    report = {"demos": len(demos), "rollouts": len(learned), "early_window_s": 1.0}
    report["early"] = {}
    for key in ("tracking", "speed", "angular_speed", "height"):
        report["early"][key] = {
            "teacher": describe(window([r[key] for r in references], early_frames)),
            "learned": describe(window([r[key] for r in observed.values()], early_frames)),
        }
    for index, key in enumerate(("abs_roll_deg", "abs_pitch_deg")):
        report["early"][key] = {
            "teacher": describe(window([np.abs(r["angle"][:, index]) for r in references], early_frames)),
            "learned": describe(window([np.abs(r["angle"][:, index]) for r in observed.values()], early_frames)),
        }
    report["target_jump_max_joint_rad"] = {
        "teacher_at_matching_steps": describe(comparison_junctions),
        "teacher_all_steps": describe(window([r["jump"] for r in references], early_frames - 1)),
        "learned_chunk_boundary": describe(junctions),
        "learned_inside_chunk": describe(interiors),
    }
    report["rollouts_by_file"] = rows
    out = ROOT / "evaluation" / args.report
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
