# Module 05 · SmolVLA velocity control

This module accompanies Section 5.4 of the report. Fine-tuned SmolVLA reads the K1's head-camera RGB image and an instruction such as **walk to the red box**. It predicts five future rows of forward velocity, yaw rate, and stop score. The evaluator filters the selected command and passes it to Booster's pretrained `k1_walk` policy, which generates joint targets in MuJoCo.

## 1. Prepare the two Python environments

Reuse the working [Booster Deploy setup from Module 01](../01_k1_simulation/#setup), including the K1 assets and `k1_walk` checkpoint. Use that environment for data generation, simulation, evaluation, and the desktop window. Use a separate LeRobot environment for dataset conversion, training, and inference.

Run these Bash commands from this repository's root. Adjust `booster` and `sim_python` to match your setup. Set the same variables in both terminals when running the model server and simulator.

~~~bash
module="$PWD/05_smolvla_velocity_control"
booster="$(realpath ../booster_deploy)"
sim_python="$PWD/.venv/bin/python"  # Or "$booster/.venv/bin/python".
work="$HOME/k1-module05"
vla_env="$work/lerobot-venv"
vla_python="$vla_env/bin/python"
repo_id="k1/walk_to_object_full"
export MUJOCO_GL=egl               # Use the backend that worked in Module 01.
mkdir -p "$work"

python3.12 -m venv "$vla_env"
"$vla_python" -m pip install 'lerobot[smolvla,training]==0.7.0' mujoco pillow
~~~

If you already have a compatible LeRobot environment, point `vla_env` at it and skip the venv creation and installation. The original run used CUDA for model training. The first training run can download the pretrained SmolVLA checkpoint, the vision-language backbone, and tokenizer files. Tk is needed for the desktop demo (`python3-tk` on Ubuntu).

## 2. Generate demonstrations

Generate a small batch first. Use a separate output directory for the full run. Both commands use the actual pretrained walking policy in MuJoCo.

~~~bash
"$sim_python" "$module/gen_data.py" --walker booster --booster-root "$booster" \
  --split train --n 5 --out "$work/smoke-raw"

"$sim_python" "$module/gen_data.py" --walker booster --booster-root "$booster" \
  --split train --n 3000 --out "$work/raw"
~~~

Each episode stores head-camera JPEGs at 5 Hz, a `steps.npz` file, and episode metadata. The simulator provides the scripted expert with target visibility and geometry. The expert labels `(vx, wz, stop)` are stored independently of the perturbed commands that moved the robot during collection. The converter skips failed expert episodes. If data generation is interrupted, rerun the same command to skip completed episodes.

## 3. Convert, verify, and fine-tune

The converter writes a LeRobot dataset under `$work/lerobot/train`. It stores RGB, the instruction, a two-element zero state, and expert action labels in physical units. The checkpoint's LeRobot processors handle normalization.

~~~bash
"$vla_python" "$module/smol_vla/convert_to_lerobot.py" \
  --data "$work/raw" --split train --out "$work/lerobot" --repo-id "$repo_id"

"$vla_python" "$module/smol_vla/verify_lerobot_dataset.py" \
  --root "$work/lerobot/train" --repo-id "$repo_id"

"$vla_env/bin/lerobot-train" \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda --policy.chunk_size=5 --policy.n_action_steps=5 \
  --policy.freeze_vision_encoder=true --policy.train_expert_only=true \
  --dataset.repo_id="$repo_id" --dataset.root="$work/lerobot/train" \
  --output_dir="$work/run" --seed=1000 --batch_size=32 --steps=20000 --save_freq=5000 \
  --policy.push_to_hub=false --save_checkpoint_to_hub=false --trackio.enable=false
~~~

Use a fresh output directory for a new training run. For a quick pipeline check, convert `$work/smoke-raw` into a fresh dataset directory and use `--batch_size=2 --steps=1 --save_freq=1 --num_workers=0`. The original full conversion kept 2,999 demonstrations and 169,184 frames. Keep validation and test splits out of the training dataset.

## 4. Serve the fine-tuned checkpoint

In terminal A, start the local model server and wait for its `serving` line. You can point `ckpt` at another local `pretrained_model` directory to evaluate an existing run.

~~~bash
ckpt="$work/run/checkpoints/last/pretrained_model"

"$vla_python" "$module/policy_server.py" \
  --policy-class smol_vla.policy_smolvla:SmolVLAPolicyAdapter \
  --ckpt "$ckpt" --device cuda
~~~

The server listens on `127.0.0.1:8765`. It receives the RGB frame and text, applies the saved checkpoint processors, and returns velocities in m/s and rad/s plus the stop scores.

## 5. Evaluate in MuJoCo

In terminal B, run the closed-loop evaluator. It generates validation scenes from their split and episode indices, so it does not require previously recorded validation trajectories.

~~~bash
"$sim_python" "$module/eval_policy.py" --policy remote --walker booster \
  --booster-root "$booster" --split val --n 20 --execute 1 \
  --save-fail-images --out "$work/eval"
~~~

The evaluator executes the first action row and reads a new image every 0.2 seconds of simulated time. The walking controller updates at 50 Hz. Use a fresh `--out` directory for each run since the evaluator appends episode results to `smolvla_val.jsonl`. It also supports `test_pos`, `test_combo`, and `test_bg`. The saved Section 5.4 validation run succeeded in 18 of 20 episodes with the pretrained K1 gait in MuJoCo.

## 6. Open the desktop demo

Keep terminal A's server running. In terminal B, open the desktop demo and choose an object listed in the window. Start with synchronous mode, which waits for inference before advancing the simulation.

~~~bash
"$sim_python" "$module/demo_vla.py" --policy remote --walker booster \
  --booster-root "$booster" --mode sync --log "$work/demo.jsonl"
~~~

Use `--mode realtime` to let the simulation continue while inference runs. The default text field maps recognized object names to a training-style instruction. Use `--raw-text` to keep the original phrasing for recognized targets, or `--free-text` to submit arbitrary instructions. A quick UI check without model weights is available with `--policy blob --walker fake`. That mode uses a color heuristic and the bundled kinematic stand-in.

The training data, model weights, and generated logs stay outside the repository. This experiment uses the randomized single-room task. Mapping and waypoint planning from Module 04 are outside the model's control loop.
