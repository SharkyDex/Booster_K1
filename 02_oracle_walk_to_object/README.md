# Module 02 · K1 walk-to-object with MuJoCo oracle

Give the K1 a command such as **walk to the chair**. The simulated head camera searches for the named object, the navigator estimates its position from depth and chooses a body velocity, and Booster’s `k1_walk` policy turns that velocity into joint targets.

![RGB view, MuJoCo segmentation, and the estimated target in the K1 trunk frame](figures/k1-oracle-figure.png)

## Run from Module 01

First follow [Module 01 setup](../01_k1_simulation/#setup) and confirm that a manual forward command makes the K1 walk. Module 02 uses the same Python environment, Booster Deploy checkout, K1 assets, and walking checkpoint. Run the commands below from the root of this repository.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/../booster_deploy${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
```

If your Booster Deploy checkout is elsewhere, substitute its absolute path in `PYTHONPATH`. If your machine needs a different MuJoCo rendering backend, use the backend that worked in Module 01.

### Check camera geometry and steering

```bash
python 02_oracle_walk_to_object/selftest.py \
  --xml ../booster_assets/robots/K1/K1_22dof.xml
```

The test runs four target searches with a kinematic walker. Look for `ALL ARRIVED`. It exercises camera rendering, segmentation, depth projection, head tracking, and navigation before introducing the learned gait.

### Run the walking policy

```bash
python 02_oracle_walk_to_object/run_demo.py --command "walk to the chair"
```

This runs the real `k1_walk` checkpoint in MuJoCo. Look for `result: arrived` in the terminal. The demo also prints the simulator's distance from the robot to the object center. The stop condition uses the estimated target from the depth image, so those two distance measurements can differ.

For the original interactive window, install Tk if it is missing (`sudo apt install python3-tk` on Ubuntu) and run:

```bash
python 02_oracle_walk_to_object/run_demo.py
```

The desktop window shows the world and head-camera views. Try `walk to the chair`, `go to the trash can and stop 1 meter away`, or `stop`. To use the native MuJoCo viewer with terminal input, add `--viewer --terminal --realtime` to the command above. Add `--save-frames /tmp/k1-oracle-frames` to save annotated camera images.

## Build the same pipeline from Module 01

Module 01's browser UI supplies `(vx, vy, yaw_rate)`. In this module the navigator supplies that same velocity command. Keep the Booster Deploy locomotion controller and add these pieces in order:

1. **Scene and camera.** In `scene.py`, load the K1 MJCF and attach a camera to the head's `head_realsense_rgb_link`. Add the target objects as static MuJoCo geoms so the robot's joint-state layout stays the same.
2. **Instruction.** In `language.py`, extract the requested object name and optional stop distance. Pass them to the navigator as its current goal.
3. **Oracle detection.** In `perception.py`, map each target's geometry IDs to the pixels from the current segmentation render. Build a bounding box over the visible pixels. A target outside the frame or occluded remains unavailable to the detector.
4. **Depth and coordinate frames.** Sample the median depth in the central part of the box. Back-project the box center through the camera intrinsics, then use the simulated camera and trunk poses to express the resulting point in the K1 body frame.
5. **Navigation and control.** In `navigator.py`, use the body-frame point to compute planar range and bearing. Search by moving the head and turning the body. Once the target is detected, generate forward velocity and yaw rate, then set both to zero on arrival. In `run_demo.py`, `DemoController` feeds those commands to `k1_walk` and sends head yaw and pitch targets separately.

```text
instruction -> target name and stop distance
MuJoCo segmentation -> visible target box
box center + rendered depth -> target in the K1 body frame
body-frame target -> navigator -> body velocity -> k1_walk -> MuJoCo
```

This open-floor baseline steers directly toward the target. It uses simulator segmentation and depth and does not include path planning or obstacle avoidance. The optional `calibrate_walk.py` measures how the checkpoint responds to requested forward speeds.
