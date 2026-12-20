"""Record and replay K1 joint targets for forward walks in MuJoCo."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

# Keep imports and optional OpenGL rendering from caching files outside this project.
sys.dont_write_bytecode = True
os.environ["MESA_SHADER_CACHE_DISABLE"] = "true"
os.environ["__GL_SHADER_DISK_CACHE"] = "0"

import mujoco
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parent
DEPLOY = Path(os.environ.get("K1_BOOSTER_DEPLOY", PROJECT.parent.parent / "booster_deploy")).expanduser().resolve()
sys.path.append(str(DEPLOY))
sys.path.append(str(DEPLOY.parent / "booster_assets" / "src"))
sys.path.append(str(PROJECT.parent / "05_smolvla_velocity_control"))

from booster_deploy.controllers.mujoco_controller import MujocoController
from scene import CameraCfg, HEAD_CAM_NAME, build_model
from tasks.locomotion.robots.k1 import K1WalkTaskCfg

DEFAULT_GOAL_M = 2.0
SETTLE_SECONDS = 2.0
HOLD_SECONDS = 1.0
TEACHER_STOP_SECONDS = 3.5
POSITION_TOLERANCE_M = 0.15
YAW_TOLERANCE_RAD = math.radians(10)
MAX_STOP_SPEED_MPS = 0.10
MAX_STOP_YAW_RATE_RAD_S = 0.35
RGB_SIZE = 256
REPLAY_ATOL = 1e-7
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


class WalkSim(MujocoController):
    def __init__(self, *, teacher):
        cfg = K1WalkTaskCfg()
        cfg.policy.device = "cpu"
        cfg.mujoco.log_states = None
        if not teacher:
            cfg.policy.constructor = lambda *_: None
        super().__init__(cfg)
        model = build_model(
            self._expand_assets_placeholder(self.robot.cfg.mjcf_path),
            objects=[],
            camera=CameraCfg(width=RGB_SIZE, height=RGB_SIZE),
        )
        model.opt.timestep = cfg.mujoco.physics_dt
        self.mj_model = model
        self.mj_data = mujoco.MjData(model)
        self.joint_names = cfg.robot.joint_names
        expected_joints = [model.joint(j).name for j in range(1, model.njnt)]
        motor_joints = [model.joint(j).name for j in model.actuator_trnid[:, 0]]
        if self.joint_names != expected_joints or self.joint_names != motor_joints:
            raise RuntimeError("K1 configuration, MuJoCo joints, and motor order must agree")
        self.leg_indices = np.array([
            i for i, name in enumerate(self.joint_names)
            if any(part in name for part in ("hip", "knee", "ankle"))
        ])
        if len(self.leg_indices) != 12:
            raise RuntimeError("Expected six controlled joints per leg")
        self.leg_names = [self.joint_names[i] for i in self.leg_indices]
        self.fixed_targets = self.robot.default_joint_pos.numpy().copy()
    def reset_teacher(self):
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        self.mj_data.qpos[:] = np.r_[
            self.cfg.mujoco.init_pos, self.cfg.mujoco.init_quat, self.fixed_targets
        ]
        mujoco.mj_forward(self.mj_model, self.mj_data)
        self.start()

    def update_vel_command(self):
        # The recorder sets the velocity command directly.
        pass

    def apply_leg_targets(self, targets):
        full_targets = self.fixed_targets.copy()
        full_targets[self.leg_indices] = targets
        self.ctrl_step(torch.from_numpy(full_targets))

    def teach(self, vx, yaw_rate):
        self.vel_command.lin_vel_x = vx
        self.vel_command.ang_vel_yaw = yaw_rate
        self.update_state()
        targets = self.policy_step().numpy()[self.leg_indices]
        if self.is_running:
            self.apply_leg_targets(targets)
        return targets

    def integration_state(self):
        state = np.empty(mujoco.mj_stateSize(self.mj_model, STATE_SPEC))
        mujoco.mj_getState(self.mj_model, self.mj_data, state, STATE_SPEC)
        return state


def orientation(qpos):
    w, x, y, z = qpos[3:7]
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x*x + y*y))
    pitch = math.asin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y*y + z*z))
    return np.array([roll, pitch, yaw])


def relative_pose(qpos, origin):
    dx, dy = qpos[:2] - origin[:2]
    heading = orientation(origin)[2]
    c, s = math.cos(heading), math.sin(heading)
    yaw = orientation(qpos)[2] - heading
    return np.array([c * dx + s * dy, -s * dx + c * dy,
                     math.atan2(math.sin(yaw), math.cos(yaw))])


def fallen(qpos, qvel):
    if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise RuntimeError("MuJoCo produced a non-finite state")
    _, x, y, _ = qpos[3:7]
    return bool(qpos[2] < 0.32 or 1 - 2 * (x*x + y*y) < 0.5)


def observation_state(qpos, qvel, origin, leg_indices):
    return np.concatenate((
        qpos[7 + leg_indices], qvel[6 + leg_indices],
        orientation(qpos)[:2], qvel[3:6], relative_pose(qpos, origin),
    )).astype(np.float32)


def score(qpos, qvel, stop_index, dt, goal_m, origin=None):
    origin = qpos[0] if origin is None else origin
    forward, lateral, yaw = relative_pose(qpos[-1], origin)
    hold_steps = round(HOLD_SECONDS / dt)
    # A teacher rollout must have switched to its zero command before this window.
    stop_start = 0 if stop_index is None else stop_index
    held = 0 <= stop_start <= len(qpos) - 1 - hold_steps
    tail = slice(-hold_steps - 1, None)
    speed = np.linalg.norm(qvel[tail, :2], axis=1)
    yaw_rate = np.asarray([
        abs(relative_pose(new, old)[2]) / dt
        for old, new in zip(qpos[tail][:-1], qpos[tail][1:])
    ])
    peak_speed = float(speed.max())
    peak_yaw_rate = float(yaw_rate.max()) if yaw_rate.size else 0.0
    fell = any(fallen(pos, vel) for pos, vel in zip(qpos, qvel))
    distance_error = float(forward - goal_m)
    within_goal = math.hypot(distance_error, lateral) <= POSITION_TOLERANCE_M
    stationary = held and peak_speed <= MAX_STOP_SPEED_MPS and peak_yaw_rate <= MAX_STOP_YAW_RATE_RAD_S
    return {
        "success": bool(within_goal and abs(yaw) <= YAW_TOLERANCE_RAD and stationary and not fell),
        "target_m": goal_m,
        "forward_m": float(forward),
        "forward_error_m": distance_error,
        "lateral_error_m": float(lateral),
        "position_error_m": math.hypot(distance_error, lateral),
        "heading_error_deg": math.degrees(yaw),
        "stop_peak_speed_mps": peak_speed,
        "stop_peak_yaw_rate_rad_s": peak_yaw_rate,
        "held_still": bool(stationary),
        "fell": fell,
        "duration_s": (len(qpos) - 1) * dt,
    }


def task_for(goal_m, template="Walk {distance:g} {unit} forward and stop."):
    unit = "metre" if goal_m == 1.0 else "metres"
    return template.format(distance=goal_m, unit=unit)


def validate_distance(goal_m):
    if not math.isfinite(goal_m) or not 0.5 <= goal_m <= 5.0:
        raise ValueError("Forward target distance must be between 0.5 and 5 metres")
    return goal_m


def render_rgb(sim, camera, poses):
    model = sim.mj_model
    render_data = mujoco.MjData(model)
    images = np.empty((len(poses), RGB_SIZE, RGB_SIZE, 3), dtype=np.uint8)
    for i, pose in enumerate(poses):
        render_data.qpos[:] = pose
        mujoco.mj_forward(model, render_data)
        camera.update_scene(render_data, camera=HEAD_CAM_NAME)
        images[i] = camera.render()
    return images


def teacher_command(pos, origin, goal_m, cruise, approach):
    forward, lateral, yaw = relative_pose(pos, origin)
    vx = float(np.clip(1.3 * (goal_m - forward) + 0.15, approach, cruise))
    yaw_rate = float(np.clip(-1.5 * yaw - 2.0 * lateral, -0.30, 0.30))
    return vx, yaw_rate


def record(sim, goal_m=DEFAULT_GOAL_M, *, task=None, cruise=0.68, approach=0.42,
           brake_margin=0.10, settle_seconds=SETTLE_SECONDS):
    validate_distance(goal_m)
    sim.reset_teacher()
    data = sim.mj_data
    dt = sim.cfg.policy_dt
    for _ in range(round(settle_seconds / dt)):
        sim.teach(0.0, 0.0)
        if not sim.is_running or fallen(data.qpos, data.qvel):
            raise RuntimeError("K1 fell before the recorded walk")

    return record_segment(sim, goal_m, task=task, cruise=cruise, approach=approach,
                          brake_margin=brake_margin)


def record_segment(sim, goal_m, *, task=None, cruise=0.68, approach=0.42,
                   brake_margin=0.10, origin=None, brake_speed_time=0.0,
                   hold_seconds=TEACHER_STOP_SECONDS, initial_hold=False, deceleration_mps2=None,
                   walk_only_seconds=None):
    data = sim.mj_data
    dt = sim.cfg.policy_dt
    original_start = data.qpos.copy() if origin is None else origin
    initial_state = sim.integration_state()
    qpos, qvel = [data.qpos.copy()], [data.qvel.copy()]
    actions, commands = [], []
    stop_index = 0 if initial_hold else -1
    heading = orientation(original_start)[2]
    forward_axis = np.array([math.cos(heading), math.sin(heading)])
    walk_budget = round(max(8.5, goal_m / 0.25) / dt)
    if walk_only_seconds is not None:
        if initial_hold or not math.isfinite(walk_only_seconds) or walk_only_seconds < dt:
            raise ValueError("A walk-only branch must start moving and last at least one policy step")
        walk_budget = round(walk_only_seconds / dt)
    stop_budget = round(hold_seconds / dt)
    for frame in range(walk_budget + stop_budget):
        forward = relative_pose(qpos[-1], original_start)[0]
        remaining = goal_m - forward
        if stop_index < 0:
            if frame >= walk_budget:
                break
            forward_speed = float(qvel[-1][:2] @ forward_axis)
            braking_distance = max(brake_margin, brake_speed_time * forward_speed)
            if walk_only_seconds is None and remaining <= braking_distance:
                stop_index = frame
        if stop_index >= 0:
            vx, yaw_rate = 0.0, 0.0
        else:
            vx, yaw_rate = teacher_command(qpos[-1], original_start, goal_m, cruise, approach)
            if deceleration_mps2 is not None:
                speed_envelope = math.sqrt(2.0 * deceleration_mps2 * max(0.0, remaining - brake_margin))
                vx = min(vx, max(approach, speed_envelope))
        target = sim.teach(vx, yaw_rate)
        if not sim.is_running:
            break
        actions.append(target)
        commands.append([vx, 0.0, yaw_rate])
        qpos.append(data.qpos.copy())
        qvel.append(data.qvel.copy())
        stop_complete = stop_index >= 0 and frame + 1 - stop_index >= stop_budget
        if fallen(qpos[-1], qvel[-1]) or stop_complete:
            break
    if not actions:
        raise RuntimeError("Teacher stopped before recording any joint targets")
    if stop_index == len(actions):
        stop_index = -1

    qpos, qvel = np.stack(qpos), np.stack(qvel)
    state = np.stack([
        observation_state(pos, vel, original_start, sim.leg_indices)
        for pos, vel in zip(qpos[:-1], qvel[:-1], strict=True)
    ])
    episode = dict(schema_version=2, task=task or task_for(goal_m), goal_m=goal_m,
                   action=np.stack(actions), state=state,
                   action_names=sim.leg_names, teacher_velocity=np.asarray(commands, dtype=np.float32),
                   initial_integration_state=initial_state, qpos=qpos, qvel=qvel, dt_s=dt, stop_index=stop_index)
    if origin is not None:
        episode["origin_qpos"] = original_start
    return episode, score(qpos, qvel, stop_index, dt, goal_m, original_start)


def replay(episode, sim=None):
    if sim is None:
        sim = WalkSim(teacher=False)
    version = episode["schema_version"].item()
    goal_m = validate_distance(float(episode["goal_m"].item())) if version == 2 else DEFAULT_GOAL_M
    actions = episode["action"]
    dt, stop_index = episode["dt_s"].item(), episode["stop_index"].item()
    qpos, qvel = episode["qpos"], episode["qvel"]
    initial = episode["initial_integration_state"]
    if (version not in (1, 2) or not episode["task"].item()
            or episode["action_names"].tolist() != sim.leg_names or dt != sim.cfg.policy_dt
            or actions.ndim != 2 or actions.shape[1] != len(sim.leg_names) or len(actions) == 0
            or qpos.shape != (len(actions) + 1, sim.mj_model.nq)
            or qvel.shape != (len(actions) + 1, sim.mj_model.nv)
            or initial.shape != sim.integration_state().shape
            or not -1 <= stop_index < len(actions)
            or not all(np.isfinite(a).all() for a in (actions, qpos, qvel, initial))):
        raise ValueError("Episode does not match the K1 forward replay format")
    data = sim.mj_data
    mujoco.mj_resetData(sim.mj_model, data)
    mujoco.mj_setState(sim.mj_model, data, initial, STATE_SPEC)
    actual_pos, actual_vel = [data.qpos.copy()], [data.qvel.copy()]
    for target in actions:
        sim.apply_leg_targets(target)
        actual_pos.append(data.qpos.copy())
        actual_vel.append(data.qvel.copy())
    actual_pos, actual_vel = np.stack(actual_pos), np.stack(actual_vel)
    origin = episode["origin_qpos"] if "origin_qpos" in episode else None
    if origin is not None and (origin.shape != (sim.mj_model.nq,) or not np.isfinite(origin).all()):
        raise ValueError("Invalid original command-frame pose")
    report = score(actual_pos, actual_vel, stop_index, dt, goal_m, origin)
    report["replay_max_qpos_error"] = float(np.max(np.abs(actual_pos - qpos)))
    report["replay_max_qvel_error"] = float(np.max(np.abs(actual_vel - qvel)))
    report["replay_matches"] = max(report["replay_max_qpos_error"], report["replay_max_qvel_error"]) <= REPLAY_ATOL
    return report


def save_episode(path, episode):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **episode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    recorder = commands.add_parser("record", help="record a Booster teacher episode")
    recorder.add_argument("--output", type=Path, default=Path("outputs/walk_2m.npz"))
    recorder.add_argument("--distance", type=float, default=DEFAULT_GOAL_M, help="forward target in metres")
    recorder.add_argument("--rgb", action="store_true", help="include synchronized head-camera frames")
    evaluator = commands.add_parser("evaluate", help="replay and score recorded joint targets")
    evaluator.add_argument("episode", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        if args.command == "record":
            output = (PROJECT / args.output).resolve()
            if not output.is_relative_to(PROJECT) or output.suffix != ".npz":
                raise ValueError("Output must be an .npz path inside the Module 06 directory")
            if output.exists():
                raise FileExistsError(f"Episode already exists: {output}")
            validate_distance(args.distance)
            sim = WalkSim(teacher=True)
            episode, report = record(sim, args.distance)
            if args.rgb:
                with mujoco.Renderer(sim.mj_model, height=RGB_SIZE, width=RGB_SIZE) as camera:
                    episode["rgb"] = render_rgb(sim, camera, episode["qpos"][:-1])
            save_episode(output, episode)
            report["episode"] = str(output)
            report["frames"] = len(episode["action"])
        else:
            with np.load(args.episode, allow_pickle=False) as episode:
                report = replay(episode)
        print(json.dumps(report, indent=2))
        return 0 if report["success"] and report.get("replay_matches", True) else 1
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
