"""Run successive forward walking commands in one live MuJoCo session."""

import argparse
import os
from pathlib import Path
import re
import select
import sys
import time

DEFAULT_GOAL = 2.0
DEFAULT_INSTRUCTION = "Walk 2 metres forward and stop."
MIN_DISTANCE, MAX_DISTANCE = 0.75, 3.0
NUMBER_WORDS = {"one": 1.0, "two": 2.0, "three": 3.0}
DISTANCE = r"(?:[0-9]+(?:\.[0-9]+)?|\.\d+|one|two|three)\s*(?:metres?|meters?|m)"
DIRECTION = r"(?:forward|straight(?: ahead)?|ahead)"
WALK_COMMAND = re.compile(
    rf"(?:please\s+)?(?:walk|move|go)\s+"
    rf"(?:(?P<before>{DISTANCE})\s+{DIRECTION}|{DIRECTION}(?:\s+(?:for\s+)?(?P<after>{DISTANCE}))?)"
    r"(?:(?:\s*,\s*(?:and\s+then\s+|and\s+|then\s+)|\s+(?:and\s+then\s+|and\s+|then\s+))stop)?"
    r"\s*[.!]?",
    re.IGNORECASE,
)


def parse_command(instruction):
    command = WALK_COMMAND.fullmatch(instruction.strip())
    if command is None:
        raise ValueError(f"Use a single forward command, for example: {DEFAULT_INSTRUCTION}")
    distance = command["before"] or command["after"]
    if distance is None:
        return DEFAULT_INSTRUCTION, DEFAULT_GOAL
    value = re.match(r"(?:[0-9.]+|one|two|three)", distance.lower())[0]
    goal = NUMBER_WORDS[value] if value in NUMBER_WORDS else float(value)
    if not MIN_DISTANCE <= goal <= MAX_DISTANCE:
        raise ValueError(f"Use a distance between {MIN_DISTANCE:g} and {MAX_DISTANCE:g} metres.")
    return instruction, goal


def terminal_lines(viewer):
    fd = sys.stdin.fileno()
    encoding = sys.stdin.encoding or "utf-8"
    pending = b""
    while viewer.is_running():
        line, separator, rest = pending.partition(b"\n")
        if separator:
            pending = rest
            yield line.decode(encoding, errors="replace")
            continue
        viewer.sync()
        readable, _, _ = select.select([fd], [], [], 0.05)
        if readable:
            data = os.read(fd, 4096)
            if not data:
                if pending:
                    yield pending.decode(encoding, errors="replace")
                return
            pending += data


def read_command(lines, case):
    while True:
        print(f"Walking command [Enter for {DEFAULT_INSTRUCTION}]: ",
              end="", flush=True)
        instruction = next(lines, None)
        if instruction is None:
            print()
            return None
        instruction = instruction.strip()
        if instruction.casefold() in ("quit", "exit"):
            return None
        instruction = instruction or DEFAULT_INSTRUCTION
        try:
            command, goal = parse_command(instruction)
            if case is not None and goal != DEFAULT_GOAL:
                raise ValueError("Saved moving starts use the original 2 m goal. "
                                 "Relaunch without --case to use another distance.")
        except ValueError as exc:
            print(exc)
            continue
        if command != instruction:
            print(f"No distance given. Using the {goal:g} m goal.", flush=True)
        return command, goal


def configure_view(viewer, pose, origin, goal, moving_start):
    from evaluate_smolvla import POSITION_TOLERANCE_M, mujoco, np
    from walk_2m import orientation

    heading = orientation(origin)[2]
    goal_xy = origin[:2] + goal * np.array([np.cos(heading), np.sin(heading)])
    center = pose[:2] if moving_start else 0.5 * (origin[:2] + goal_xy)
    with viewer.lock():
        viewer.cam.lookat[:] = [*center, 0.30]
        viewer.cam.distance = 1.65 if moving_start else max(1.65, 1.45 * goal)
        viewer.cam.azimuth = 115.0 + np.degrees(heading)
        viewer.cam.elevation = -19.0
        scene = viewer.user_scn
        mujoco.mjv_initGeom(
            scene.geoms[0], mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([POSITION_TOLERANCE_M, 0.003, 0.0]),
            np.r_[goal_xy, 0.004], np.eye(3).ravel(),
            np.array([0.07, 0.66, 0.64, 0.55], dtype=np.float32),
        )
        scene.ngeom = 1


def run_live(args):
    print(f"Loading the local SmolVLA checkpoint on {args.device}...", flush=True)
    from evaluate_smolvla import (
        HEAD_CAM_NAME, JointPolicy, PROJECT, RGB_SIZE, WalkSim, demonstrated_target_steps,
        mujoco, reset_sim, rollout, torch,
    )
    from mujoco import viewer as mj_viewer

    case = args.case
    moving_start = case is not None
    checkpoint = PROJECT / args.checkpoint.expanduser()
    default_snapshot = ("outputs/walk_2m_rgb.npz" if not moving_start
                        else f"outputs/paired_brake_v7/held_out/test_{case:02d}.npz")
    snapshot = PROJECT / (args.snapshot.expanduser() if args.snapshot else default_snapshot)
    torch.set_num_threads(1)
    policy = JointPolicy(checkpoint, args.device)
    sim = WalkSim(teacher=False)
    if moving_start and not policy.uses_brake:
        raise ValueError("--case requires a brake-aware checkpoint")
    _, origin = reset_sim(sim, snapshot)
    rate_limit = demonstrated_target_steps(1.15) if policy.uses_brake else None
    model, data = sim.mj_model, sim.mj_data
    with (mujoco.Renderer(model, height=RGB_SIZE, width=RGB_SIZE) as camera,
          mj_viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer):
        camera_data = mujoco.MjData(model)
        configure_view(viewer, data.qpos, origin, DEFAULT_GOAL, moving_start)
        viewer.sync()
        print("MuJoCo is open. Type a command, or type quit to exit.", flush=True)
        lines = terminal_lines(viewer)

        while viewer.is_running():
            command = read_command(lines, case)
            if command is None or not viewer.is_running():
                break
            instruction, goal = command
            _, origin = reset_sim(sim, snapshot)
            camera_data.qpos[:] = data.qpos
            mujoco.mj_forward(model, camera_data)
            camera.update_scene(camera_data, camera=HEAD_CAM_NAME)
            first_rgb = camera.render().copy()
            configure_view(viewer, data.qpos, origin, goal, moving_start)
            viewer.sync()
            start_name = f"moving case {case}" if moving_start else "standing"
            print(f"Running “{instruction}” from {start_name}. Goal: {goal:g} m.", flush=True)
            frame_start = time.monotonic()

            def show_step():
                nonlocal frame_start
                if not viewer.is_running():
                    return False
                viewer.sync()
                remaining = sim.cfg.policy_dt - (time.monotonic() - frame_start)
                if remaining > 0:
                    time.sleep(remaining)
                frame_start = time.monotonic()
                return True

            report, _ = rollout(
                policy, sim, camera, snapshot, goal=goal, instruction=instruction,
                seed=1899 + case if moving_start else 382,
                duration=5.0 if moving_start else max(8.0, goal / 0.35 + 3.0),
                execute=4, blend_old=0.45 if policy.uses_brake else 0.0, target_step_limit=rate_limit,
                brake_at_start=moving_start,
                brake_options=(dict(minimum_distance=0.10, speed_time=0.35)
                               if policy.uses_brake and not moving_start else None),
                initial_rgb=first_rgb, on_step=show_step,
            )
            if viewer.is_running():
                print(f"Final forward position: {report['forward_m']:.2f} m. "
                      f"Stop passed: {'yes' if report['success'] else 'no'}. "
                      f"Fell: {'yes' if report['fell'] else 'no'}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=range(1, 7),
                        help="use a saved 2 m moving start instead of starting from standing")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("runs/paired_brake_v7/checkpoints/000750/pretrained_model"))
    parser.add_argument("--snapshot", type=Path, help="use a specific recorded start")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    try:
        run_live(args)
    except KeyboardInterrupt:
        print("\nClosing the MuJoCo session.")


if __name__ == "__main__":
    main()
