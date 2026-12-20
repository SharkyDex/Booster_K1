"""Evaluate the brake intervention on held-out moving starts with a matched walk control."""

import argparse
import json
from pathlib import Path

from evaluate_smolvla import (HEAD_CAM_NAME, JointPolicy, RGB_SIZE, WalkSim,
                             demonstrated_target_steps, local_path, mujoco, np,
                             rollout, save_rollout, task_for, torch)
from walk_features import forward_speed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True, help="speed-aware warm-start checkpoint")
    parser.add_argument("--starts", type=Path, required=True, help="held-out directory with a manifest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    starts, output = local_path(args.starts), local_path(args.output)
    if output.exists():
        parser.error("Choose a fresh project-local output directory")
    cases = [json.loads(line) for line in (starts / "manifest.jsonl").read_text().splitlines()]
    if not cases or len({row["source"] for row in cases}) != len(cases):
        parser.error("Each test start must come from a different approach trajectory")
    torch.set_num_threads(1)
    sim = WalkSim(teacher=False)
    if sim.policy is not None:
        raise RuntimeError("The Booster actor must be disabled at evaluation")
    model = JointPolicy(local_path(args.checkpoint), "cuda")
    if not model.uses_brake:
        parser.error("The fine-tuned checkpoint must accept the brake signal")
    slew = demonstrated_target_steps(1.15)
    rows = []
    first_observations = {}
    camera_data = mujoco.MjData(sim.mj_model)
    output.mkdir(parents=True)
    with mujoco.Renderer(sim.mj_model, height=RGB_SIZE, width=RGB_SIZE) as camera:
        for index, row in enumerate(cases):
            snapshot = (starts / row["path"]).resolve()
            if snapshot.parent != starts:
                raise ValueError("Held-out snapshots must be in the manifest directory")
            with np.load(snapshot, allow_pickle=False) as archive:
                camera_data.qpos[:] = archive["qpos"]
            mujoco.mj_forward(sim.mj_model, camera_data)
            camera.update_scene(camera_data, camera=HEAD_CAM_NAME)
            first_rgb = camera.render().copy()
            first_observations[row["pair_id"]] = first_rgb
            seed = 1900 + index
            conditions = {}
            traces = {}
            for condition in ("brake", "walk"):
                report, trace = rollout(
                    model, sim, camera, snapshot, goal=2.0, instruction=task_for(2.0),
                    seed=seed, duration=5.0, execute=4, blend_old=0.45, target_step_limit=slew,
                    brake_at_start=True, mask_brake=condition == "walk", initial_rgb=first_rgb,
                )
                traces[condition] = trace
                save_rollout(output / f"{row['pair_id']}_{condition}.npz", report, trace)
                conditions[condition] = report
            brake, walk = traces["brake"], traces["walk"]
            np.testing.assert_array_equal(brake["qpos"][0], walk["qpos"][0])
            np.testing.assert_array_equal(brake["qvel"][0], walk["qvel"][0])
            np.testing.assert_array_equal(brake["observed_states"][0, :-1], walk["observed_states"][0, :-1])
            if not brake["brake_requested"].all() or walk["brake_requested"].any():
                raise RuntimeError("The matched interventions have inconsistent brake requests")
            response = float(np.sqrt(np.mean((brake["raw_chunks"][0] - walk["raw_chunks"][0]) ** 2)))
            steps = round(0.4 / brake["dt_s"])
            speed_04 = {}
            for condition, trace in traces.items():
                speed_04[condition] = (
                    float(forward_speed(trace["qpos"][steps], trace["qvel"][steps]))
                    if len(trace["qpos"]) > steps else None
                )
            rows.append(dict(start=row, first_chunk_difference_rad_rms=response,
                             forward_speed_at_0_4_s_mps=speed_04, **conditions))
            print(json.dumps(rows[-1]), flush=True)
        del model
        parent = JointPolicy(local_path(args.parent), "cuda")
        if parent.uses_brake or not parent.uses_forward_speed:
            raise ValueError("The parent must be a speed-aware checkpoint without a brake input")
        for row in rows:
            start = row["start"]
            report, trace = rollout(
                parent, sim, camera, starts / start["path"], goal=2.0, instruction=task_for(2.0),
                seed=row["brake"]["seed"], duration=5.0, execute=4, blend_old=0.45,
                target_step_limit=slew, initial_rgb=first_observations[start["pair_id"]],
            )
            save_rollout(output / f"{start['pair_id']}_parent.npz", report, trace)
            row["parent"] = report
            print(json.dumps(dict(pair_id=start["pair_id"], parent=report)), flush=True)

    aggregate = {}
    for condition in ("brake", "walk", "parent"):
        records = [row[condition] for row in rows]
        aggregate[condition] = dict(
            entered_goal=sum(r["first_goal_time_s"] is not None for r in records),
            fell=sum(r["fell"] for r in records),
            passed=sum(r["success"] for r in records),
            terminal_two_second_holds=sum(r["held_goal_for_two_seconds"] for r in records),
        )
    summary = dict(controller="smolvla_joint_position_pd", booster_actor=False,
                   checkpoint=str(args.checkpoint), parent=str(args.parent), starts=str(args.starts),
                   mujoco_version=mujoco.__version__, total=len(rows), aggregate=aggregate, runs=rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
