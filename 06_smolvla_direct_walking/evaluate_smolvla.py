"""Evaluate learned SmolVLA joint targets in MuJoCo on the two-metre stop task."""

import argparse
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
import json
import math
import os
import subprocess
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True

PROJECT = Path(__file__).resolve().parent
# Select the exact MuJoCo engine used by the recorder without switching to its Torch.
deploy = Path(os.environ.get("K1_BOOSTER_DEPLOY", PROJECT.parent.parent / "booster_deploy")).expanduser()
sim_python = Path(os.environ.get("K1_SIM_PYTHON", deploy / ".venv" / "bin" / "python")).expanduser()
sim_packages = Path(subprocess.check_output(
    [str(sim_python), "-c", "import sysconfig; print(sysconfig.get_path('platlib'))"], text=True,
).strip())
sim_spec = PathFinder.find_spec("mujoco", [str(sim_packages)])
if sim_spec is None or sim_spec.loader is None:
    raise ImportError(f"MuJoCo from the recorder environment was not found at {sim_packages}")
mujoco = module_from_spec(sim_spec)
sys.modules["mujoco"] = mujoco
sim_spec.loader.exec_module(mujoco)

import numpy as np
import torch
from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from walk_2m import (HEAD_CAM_NAME, POSITION_TOLERANCE_M, RGB_SIZE, STATE_SPEC, WalkSim, fallen,
                     observation_state, relative_pose, save_episode, score, task_for)

from diagnose_stop_hold import measure as measure_goal_hold
from walk_features import BASE_STATE_WIDTH, BRAKE_STATE_WIDTH, FORWARD_SPEED_STATE_WIDTH, brake_requested, forward_speed

CAMERA = "observation.images.camera1"
STATE = "observation.state"


class JointPolicy:
    def __init__(self, checkpoint, device, rtc_guidance=None, mask_forward_speed=False):
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
        cfg = self.policy.config
        self.rtc_guidance = rtc_guidance
        self.previous_normalized = None
        if rtc_guidance is not None:
            cfg.rtc_config = RTCConfig(max_guidance_weight=rtc_guidance,
                                       prefix_attention_schedule=RTCAttentionSchedule.EXP)
            self.policy.init_rtc_processor()
        state_shape = cfg.input_features[STATE].shape
        if (state_shape not in ((BASE_STATE_WIDTH,), (FORWARD_SPEED_STATE_WIDTH,), (BRAKE_STATE_WIDTH,))
                or cfg.input_features[CAMERA].shape != (3, RGB_SIZE, RGB_SIZE)
                or cfg.output_features["action"].shape != (12,)):
            raise ValueError("Expected a 32-, 33-, or 34-state, one-camera, 12-action K1 checkpoint")
        self.uses_forward_speed = state_shape[0] >= FORWARD_SPEED_STATE_WIDTH
        self.uses_brake = state_shape == (BRAKE_STATE_WIDTH,)
        if mask_forward_speed and not self.uses_forward_speed:
            raise ValueError("Speed masking requires a forward-speed checkpoint")
        self.mask_forward_speed = mask_forward_speed
        self.preprocess, self.postprocess = make_pre_post_processors(
            cfg, checkpoint, preprocessor_overrides={"device_processor": {"device": device}},
        )

    def reset(self):
        self.previous_normalized = None
        self.policy.reset()

    @torch.no_grad()
    def predict(self, rgb, state, instruction, execute):
        observation = {
            CAMERA: torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255),
            STATE: torch.from_numpy(state).unsqueeze(0),
            "task": [instruction],
        }
        kwargs = {}
        if self.rtc_guidance is not None and self.previous_normalized is not None:
            leftover = self.previous_normalized[:, execute:]
            if leftover.shape[1] > 0:
                # Physics pauses during inference, so no actions elapse in this overlap.
                kwargs = {"prev_chunk_left_over": leftover, "inference_delay": 0,
                          "execution_horizon": leftover.shape[1]}
        batch = self.preprocess(observation)
        if self.mask_forward_speed:
            # Zero represents the dataset mean in the checkpoint's normalized state.
            batch[STATE] = batch[STATE].clone()
            batch[STATE][..., BASE_STATE_WIDTH] = 0
        predicted = self.policy.predict_action_chunk(batch, **kwargs)
        if self.rtc_guidance is not None:
            self.previous_normalized = predicted.detach()
        actions = self.postprocess(predicted[0]).detach().float().cpu().numpy()
        if actions.shape != (self.policy.config.chunk_size, 12) or not np.isfinite(actions).all():
            raise RuntimeError("SmolVLA returned invalid K1 joint targets")
        return actions


def reset_sim(sim, snapshot):
    data, model = sim.mj_data, sim.mj_model
    mujoco.mj_resetData(model, data)
    origin = None
    if snapshot is not None:
        with np.load(snapshot, allow_pickle=False) as episode:
            initial_state = episode["initial_integration_state"]
            if "origin_qpos" in episode:
                origin = episode["origin_qpos"]
                if origin.shape != (model.nq,) or not np.isfinite(origin).all():
                    raise ValueError("Invalid original command-frame pose in the snapshot")
            if initial_state.shape != sim.integration_state().shape:
                raise ValueError("The standing-state snapshot does not match this K1 model")
        mujoco.mj_setState(model, data, initial_state, STATE_SPEC)
    else:
        data.qpos[:] = np.r_[sim.cfg.mujoco.init_pos, sim.cfg.mujoco.init_quat, sim.fixed_targets]
        mujoco.mj_forward(model, data)
        # Fixed position targets let the legs bear weight before the policy starts.
        for _ in range(round(0.5 / sim.cfg.policy_dt)):
            sim.apply_leg_targets(sim.fixed_targets[sim.leg_indices])
        if fallen(data.qpos, data.qvel):
            raise RuntimeError("The nominal PD-only standing initialization fell")
    origin = data.qpos.copy() if origin is None else origin
    return sim.integration_state(), origin


def demonstrated_target_steps(scale):
    demos = sorted((PROJECT / "outputs/forward_demos").glob("walk_2m_*.npz"))
    if not demos:
        raise ValueError("The target-rate limit requires the two-metre demonstrations")
    differences = []
    for path in demos:
        with np.load(path, allow_pickle=False) as episode:
            walking = episode["action"][:episode["stop_index"].item()]
            differences.append(np.abs(np.diff(walking, axis=0)))
    return (scale * np.quantile(np.concatenate(differences), 0.995, axis=0)).astype(np.float32)


def blend_chunks(current, previous, execute, weight):
    overlap = len(previous) - execute
    if weight == 0 or overlap <= 0:
        return current
    result = current.copy()
    weights = weight * (1.0 - np.arange(overlap, dtype=np.float32) / overlap)
    result[:overlap] += weights[:, None] * (previous[execute:] - result[:overlap])
    return result


def rollout(policy, sim, camera, snapshot, *, goal, instruction, seed, duration, execute,
            blend_old=0.0, target_step_limit=None, brake_options=None, mask_brake=False,
            brake_at_start=False, initial_rgb=None, on_step=None):
    torch.manual_seed(seed)
    policy.reset()
    initial, origin = reset_sim(sim, snapshot)
    data, model = sim.mj_data, sim.mj_model
    camera_data = mujoco.MjData(model)
    dt = sim.cfg.policy_dt
    qpos, qvel = [data.qpos.copy()], [data.qvel.copy()]
    actions, chunk_starts, times, raw_chunks, observed_states = [], [], [], [], []
    x, y, _ = relative_pose(qpos[0], origin)
    first_goal_time = 0.0 if math.hypot(x - goal, y) <= POSITION_TOLERANCE_M else None
    target_chunk = None
    brake_step = None
    brake_requests = []
    offset = execute
    for step in range(round(duration / dt)):
        trigger = (brake_at_start and step == 0) or (
            brake_options is not None and brake_step is None
            and brake_requested(qpos[-1], qvel[-1], origin, goal, **brake_options)
        )
        if trigger:
            brake_step = step
            # Match the refresh and chunk reset even when the signal is masked.
            target_chunk = None
            policy.previous_normalized = None
            offset = execute
        request_brake = brake_step is not None and not mask_brake
        if offset == execute:
            offset = 0
            rgb = initial_rgb if step == 0 else None
            if rgb is None:
                camera_data.qpos[:] = qpos[-1]
                mujoco.mj_forward(model, camera_data)
                camera.update_scene(camera_data, camera=HEAD_CAM_NAME)
            state = observation_state(qpos[-1], qvel[-1], origin, sim.leg_indices)
            if policy.uses_forward_speed:
                state = np.append(state, forward_speed(qpos[-1], qvel[-1]))
            if policy.uses_brake:
                state = np.append(state, np.float32(request_brake))
            observed_states.append(state)
            start = time.perf_counter()
            if rgb is None:
                rgb = camera.render().copy()
            raw = policy.predict(rgb, state, instruction, execute)
            raw_chunks.append(raw)
            target_chunk = raw if target_chunk is None else blend_chunks(raw, target_chunk, execute, blend_old)
            times.append(time.perf_counter() - start)
            chunk_starts.append(step)
        target = target_chunk[offset]
        brake_requests.append(request_brake)
        offset += 1
        if target_step_limit is not None and actions:
            target = actions[-1] + np.clip(target - actions[-1], -target_step_limit, target_step_limit)
        sim.apply_leg_targets(target)
        actions.append(target)
        qpos.append(data.qpos.copy())
        qvel.append(data.qvel.copy())
        x, y, _ = relative_pose(qpos[-1], origin)
        if first_goal_time is None and math.hypot(x - goal, y) <= POSITION_TOLERANCE_M:
            first_goal_time = (step + 1) * dt
        if on_step is not None and not on_step():
            break
        if fallen(qpos[-1], qvel[-1]):
            break

    qpos, qvel = np.stack(qpos), np.stack(qvel)
    report = score(qpos, qvel, None, dt, goal, origin)
    report.update(
        seed=seed, first_goal_time_s=first_goal_time,
        initial_forward_m=float(relative_pose(qpos[0], origin)[0]),
        max_forward_m=max(float(relative_pose(pos, origin)[0]) for pos in qpos),
        min_trunk_height_m=float(qpos[:, 2].min()),
        median_chunk_time_ms=1000 * float(np.median(times)),
        executed_steps_per_chunk=execute,
    )
    trace = dict(task=instruction, goal_m=goal, seed=seed, action=np.stack(actions),
                 action_names=sim.leg_names, qpos=qpos, qvel=qvel, dt_s=dt,
                 initial_integration_state=initial, origin_qpos=origin, chunk_start_steps=chunk_starts,
                 observed_chunk_seconds=times, raw_chunks=np.stack(raw_chunks),
                 observed_states=np.stack(observed_states))
    if brake_options is not None or brake_at_start:
        report["brake_trigger_time_s"] = None if brake_step is None else brake_step * dt
        report["brake_time_s"] = None if mask_brake else report["brake_trigger_time_s"]
        if brake_step is not None:
            report["brake_forward_m"] = float(relative_pose(qpos[brake_step], origin)[0])
            report["brake_speed_mps"] = float(forward_speed(qpos[brake_step], qvel[brake_step]))
        trace["brake_requested"] = np.asarray(brake_requests, dtype=bool)
    return report, trace


def save_rollout(path, report, trace):
    save_episode(path, trace)
    hold = measure_goal_hold(path)
    report.update(trace=path.name, longest_goal_hold_s=hold["longest_goal_hold_s"],
                  terminal_goal_hold_s=hold["terminal_goal_hold_s"])
    report["held_goal_for_two_seconds"] = report["success"] and report["terminal_goal_hold_s"] >= 2.0


def local_path(path):
    resolved = (PROJECT / path).resolve()
    if not resolved.is_relative_to(PROJECT) or resolved == PROJECT:
        raise ValueError("Use a path inside the Module 06 directory")
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=Path("outputs/walk_2m_rgb.npz"))
    parser.add_argument("--nominal-start", action="store_true", help="settle the default pose using only PD")
    parser.add_argument("--execute", type=int, default=None, help="steps to apply before refreshing observations")
    parser.add_argument("--compare-execute", type=int, nargs="+", default=(),
                        help="try these refresh intervals with the first seed if the main runs fall short")
    parser.add_argument("--blend-old", type=float, default=0.0,
                        help="initial weight on the preceding chunk at matching future steps")
    parser.add_argument("--slew-demo-scale", type=float,
                        help="multiply each joint's demonstrated 99.5th percentile step limit")
    parser.add_argument("--rtc-guidance", type=float,
                        help="apply LeRobot RTC guidance to the unexecuted prediction overlap")
    parser.add_argument("--mask-forward-speed", action="store_true",
                        help="hold the normalized speed input at the dataset mean for comparison")
    parser.add_argument("--mask-brake", action="store_true", help="keep the raw brake input at zero")
    parser.add_argument("--brake-min-distance", type=float, default=0.10)
    parser.add_argument("--brake-speed-time", type=float, default=0.35)
    parser.add_argument("--seeds", type=int, nargs="+", default=(381, 382, 383))
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output = local_path(args.output)
    checkpoint = (PROJECT / args.checkpoint.expanduser()).resolve()
    snapshot = None if args.nominal_start else local_path(args.snapshot)
    if output.exists() or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose a fresh output directory and distinct seeds")
    if not math.isfinite(args.duration) or args.duration < 1.0:
        parser.error("The duration must be finite and at least one second")
    if not 0.0 <= args.blend_old < 1.0:
        parser.error("The blend weight must be in [0, 1)")
    if args.slew_demo_scale is not None and not 0.0 < args.slew_demo_scale < math.inf:
        parser.error("The target-rate scale must be finite and positive")
    target_step_limit = (None if args.slew_demo_scale is None
                         else demonstrated_target_steps(args.slew_demo_scale))
    if args.rtc_guidance is not None and not 0.0 < args.rtc_guidance < math.inf:
        parser.error("RTC guidance must be finite and positive")
    torch.set_num_threads(1)
    policy = JointPolicy(checkpoint, args.device, args.rtc_guidance, args.mask_forward_speed)
    execute = policy.policy.config.n_action_steps if args.execute is None else args.execute
    if not all(1 <= n <= policy.policy.config.chunk_size for n in (execute, *args.compare_execute)):
        parser.error("The execution horizon must be within the action chunk size")

    goal = 2.0
    instruction = task_for(goal)
    sim = WalkSim(teacher=False)
    if args.mask_brake and not policy.uses_brake:
        parser.error("Brake masking requires a brake-signal checkpoint")
    if not all(math.isfinite(v) and v > 0 for v in (args.brake_min_distance, args.brake_speed_time)):
        parser.error("Braking distance and time must be finite and positive")
    brake_options = None
    if policy.uses_brake:
        brake_options = dict(minimum_distance=args.brake_min_distance, speed_time=args.brake_speed_time)
    records, comparisons = [], []
    output.mkdir(parents=True)
    with mujoco.Renderer(sim.mj_model, height=RGB_SIZE, width=RGB_SIZE) as camera:
        for seed in args.seeds:
            report, trace = rollout(policy, sim, camera, snapshot, goal=goal, instruction=instruction,
                                    seed=seed, duration=args.duration, execute=execute,
                                    blend_old=args.blend_old, target_step_limit=target_step_limit,
                                    brake_options=brake_options, mask_brake=args.mask_brake)
            trace_path = output / f"seed_{seed}.npz"
            save_rollout(trace_path, report, trace)
            records.append(report)
            print(json.dumps(report), flush=True)
        if not all(r["success"] for r in records):
            for cadence in dict.fromkeys(args.compare_execute):
                if cadence == execute:
                    continue
                seed = args.seeds[0]
                report, trace = rollout(policy, sim, camera, snapshot, goal=goal, instruction=instruction,
                                        seed=seed, duration=args.duration, execute=cadence,
                                        blend_old=args.blend_old, target_step_limit=target_step_limit,
                                        brake_options=brake_options, mask_brake=args.mask_brake)
                trace_path = output / f"execute_{cadence}_seed_{seed}.npz"
                save_rollout(trace_path, report, trace)
                comparisons.append(report)
                print(json.dumps(report), flush=True)
    summary = dict(
        checkpoint=os.path.relpath(checkpoint, PROJECT), instruction=instruction,
        start=str(snapshot.relative_to(PROJECT)) if snapshot is not None else "nominal_pd",
        max_duration_s=args.duration, controller="smolvla_joint_position_pd", mujoco_version=mujoco.__version__,
        blend_old=args.blend_old, slew_demo_scale=args.slew_demo_scale, rtc_guidance=args.rtc_guidance,
        forward_speed_input=policy.uses_forward_speed, forward_speed_masked=policy.mask_forward_speed,
        target_step_limit_rad=None if target_step_limit is None else target_step_limit.tolist(),
        passed=sum(r["success"] for r in records), total=len(records), runs=records, comparisons=comparisons,
    )
    if policy.uses_brake:
        summary.update(brake_signal_input=True, brake_masked=args.mask_brake,
                       brake_min_distance_m=args.brake_min_distance, brake_speed_time_s=args.brake_speed_time)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
