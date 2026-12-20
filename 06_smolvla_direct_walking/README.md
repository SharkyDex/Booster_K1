# Module 06 · SmolVLA direct walking

This module accompanies Section 5.5 of the report. [Module 05](../05_smolvla_velocity_control/) sends learned body-velocity commands to `k1_walk`. Module 06 fine-tunes SmolVLA to predict **12 absolute leg joint angles** per step. During demonstration collection, `k1_walk` is the teacher. During learned rollouts, SmolVLA supplies the leg targets and the existing joint PD controller tracks them in MuJoCo.

## 1. Set up the two environments

Reuse the [Booster Deploy environment from Module 01](../01_k1_simulation/#setup), including the K1 assets and pretrained walking checkpoint. Reuse the Python 3.12 [LeRobot environment from Module 05](../05_smolvla_velocity_control/#1-prepare-the-two-python-environments) with `lerobot[smolvla,training]==0.7.0`. The evaluator uses the MuJoCo package from the recorder's environment and Torch from the LeRobot environment. Use the same Python major and minor version for both environments. The original experiments used MuJoCo 3.14.0.

From the repository root, set the paths and then run the remaining commands from inside Module 06. Adjust the paths to match your setup.

~~~bash
export K1_BOOSTER_DEPLOY="$(realpath ../booster_deploy)"
export K1_SIM_PYTHON="$PWD/.venv/bin/python"  # Use "$K1_BOOSTER_DEPLOY/.venv/bin/python" if installed there.
export K1_LEROBOT_PYTHON="$HOME/k1-module05/lerobot-venv/bin/python"
cd 06_smolvla_direct_walking
source runtime_env.sh
~~~

CUDA with BF16 support is used by the training script. The live viewer needs a working desktop display. Keep the MuJoCo rendering backend that worked for you in Module 01. The runtime script defaults to EGL for the camera.

## 2. Record, replay, and collect demonstrations

~~~bash
# Record a two-metre walk and stop, with synchronized head-camera RGB.
"$K1_SIM_PYTHON" -B walk_2m.py record --rgb --output outputs/walk_2m_rgb.npz

# Restore the initial simulator state and replay the recorded joint targets.
"$K1_SIM_PYTHON" -B walk_2m.py evaluate outputs/walk_2m_rgb.npz

# Collect five successful demonstrations at each of six distances.
"$K1_SIM_PYTHON" -B collect_forward.py --output outputs/forward_demos

# Convert the batch and the standalone recording into a verified LeRobot dataset.
"$K1_LEROBOT_PYTHON" -B convert_forward.py \
  --demos outputs/forward_demos --include outputs/walk_2m_rgb.npz \
  --output datasets/k1_forward_walk
~~~

The replay report should show `replay_matches: true`. The batch collector uses goals from 0.75 to 3 m and varies approach speed, braking margin, and instruction wording. For a smaller check, add `--distances 2 --per-distance 1` to the collector and use a fresh output directory. The converter verifies the alignment of camera frames, timestamps, state vectors, and action chunks. The full initial experiment used 31 episodes and 11,242 frames at 50 Hz.

## 3. Fine-tune SmolVLA

~~~bash
bash train_forward.sh 2000 16 forward_v1
~~~

The first launch can download the pinned SmolVLA base checkpoint, the vision-language backbone, and the tokenizer. The launcher adapts the base configuration to use one 256 × 256 RGB camera, a 32-value state, and 12 leg targets. It trains on chunks of 10 targets and configures the default rollout to use four per prediction. The positional arguments are training steps, batch size, run name, optional starting checkpoint, and optional dataset directory. Use a new run name for each run.

For a training smoke test on the default converted dataset, use `K1_TRAIN_WORKERS=0 bash train_forward.sh 1 2 smoke`. If you converted into another folder, pass its name as the fifth argument with `""` as the fourth to select the base checkpoint.

## 4. Run the closed-loop evaluation

~~~bash
"$K1_LEROBOT_PYTHON" -B evaluate_smolvla.py \
  --checkpoint runs/forward_v1/checkpoints/last/pretrained_model \
  --snapshot outputs/walk_2m_rgb.npz \
  --output evaluation/forward_v1 --seeds 381 382 383 --execute 4
~~~

The evaluator starts from the recorded standing state, uses SmolVLA and the PD controller for up to eight seconds of simulated time, and saves `summary.json` and one trajectory archive per seed. The score requires a stable stop within 0.15 m of the goal and 10 degrees of the starting heading. Exit code 1 means at least one rollout failed the score. The initial Section 5.5 benchmark had no complete passes and reached at most 1.61 m before falling across its tested settings. Evaluating an existing checkpoint is supported through an absolute `--checkpoint` path.

## 5. Run an interactive demo

~~~bash
"$K1_LEROBOT_PYTHON" -B show_paired_brake.py \
  --checkpoint runs/forward_v1/checkpoints/last/pretrained_model \
  --snapshot outputs/walk_2m_rgb.npz
~~~

When the viewer opens, type `Walk 2 metres forward and stop.` in the terminal. The viewer accepts distances from 0.75 to 3 m, resets to the chosen starting state before each command, and prints the final position, stop result, and fall status. Press Enter for the default two-metre instruction, or type `quit` to close the viewer. The initial 32-state checkpoint controls the entire rollout directly. Brake-aware checkpoints also receive a simulator-derived braking cue in the viewer.

## Recovery and braking follow-ups

The module includes the original recovery and braking scripts from Section 5.5. `collect_balance_recovery.py` branches from failed rollout states, restores the teacher, and saves replay-verified recoveries. `collect_stop_hold.py` records braking and disturbed standing examples. `convert_forward.py --forward-speed` adds measured forward speed, and `--brake-signal` adds the binary brake request as well. `initialize_speed_checkpoint.py` warm-starts a checkpoint with the corresponding extra state channel. `collect_paired_brake.py` builds walking and braking examples from shared moving starts and collects a separate held-out set.

Use the original study artifacts or rebuild the preceding stages before running these follow-up scripts. For example, if you have the paired-brake checkpoint, its forward-speed parent, and the held-out starts, compare the three conditions with:

~~~bash
"$K1_LEROBOT_PYTHON" -B evaluate_paired_brake.py \
  --checkpoint runs/paired_brake_v7/checkpoints/000750/pretrained_model \
  --parent runs/forward_speed_v4/checkpoints/000500/pretrained_model \
  --starts outputs/paired_brake_v7/held_out --output evaluation/paired_brake
~~~

To replay a held-out moving start in the viewer, use the brake-aware checkpoint and add `--case 6` to the viewer command. This uses `outputs/paired_brake_v7/held_out/test_06.npz` instead of the standing snapshot. Set `--snapshot` only to override the selected start. The brake-aware viewer also uses two-metre recordings from `outputs/forward_demos` to set its joint-target rate limit.

Generated data, checkpoints, logs, and evaluation traces are local artifacts. This module publishes the source and collection instructions.
