# Module 01 · K1 walking simulator

A local browser interface for Booster’s pretrained K1 walking policy in MuJoCo. The three sliders set body-frame forward velocity, lateral velocity, and yaw rate. The spring-centered joystick sets forward velocity and yaw rate. Use the lateral slider for sidestepping.

## Setup

Use Ubuntu or Ubuntu under WSL with a working MuJoCo offscreen backend. The commands below create sibling checkouts of Booster Deploy and Booster Assets next to this repository. Use Python 3.12 for the environment used in development. On Ubuntu, install Git and the Python venv package if needed.

From the root of this project, run:

```bash
git clone https://github.com/BoosterRobotics/booster_deploy.git ../booster_deploy
git clone https://github.com/BoosterRobotics/booster_assets.git ../booster_assets
git -C ../booster_deploy checkout 7bb1462e2ac742eba5c01659b815e2e99fbe617f
git -C ../booster_assets checkout 12a97516f57469078707afb587a5f84c1cb110d1

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ../booster_deploy/requirements.txt
python -m pip install -e ../booster_assets
python -m pip install -r 01_k1_simulation/requirements.txt

python 01_k1_simulation/app.py
```

Open [the simulator](http://127.0.0.1:8765) after the terminal prints the local address. If port 8765 is occupied, use `--port 8766` and open the address printed by the app. If Booster Deploy lives somewhere else, pass `--booster-deploy /path/to/booster_deploy`. Keep the terminal open and stop the server with Ctrl+C.

The server uses offscreen EGL by default. If the viewer shows a context error on Ubuntu, install the software-rendering library with `sudo apt install libosmesa6`, then launch with `MUJOCO_GL=osmesa python 01_k1_simulation/app.py`. The simulator uses the CPU for policy inference. The browser receives images from MuJoCo over localhost.

## First run

1. Wait for the simulator view and the **Running** status.
2. Set **Forward** to about **0.35 m/s**. The K1 should walk forward. Planar speed shows the motion measured in simulation, while the slider displays the requested speed.
3. Drag the joystick toward a corner to walk and turn. Release to zero the command. To use the keyboard, focus the joystick and hold the arrow keys.
4. Try **Stop** (or Escape), **Pause**, and **Reset**. Stop zeros the requested velocity. Pause freezes the simulation and clears the command. Reset restores the initial robot state and walking-policy history. Reset can also recover a fall.

Positive lateral velocity moves left. Positive yaw turns left. Slider settings persist while the page is active. If no control update reaches the simulator for 0.75 seconds, the server zeros the request. Use one control tab at a time.

## What the module runs

The browser sends desired body velocities to Booster Deploy’s `k1_walk` policy. The policy runs at 50 Hz and produces joint position targets. A proportional–derivative controller applies effort commands at each of the ten 2 ms physics steps between policy updates. The new positions and velocities feed the next policy update. The browser preview is rendered independently at up to 15 frames per second.

```text
repeat at the policy rate:
    read the latest desired body velocity
    observe the simulated robot and update observation history
    compute joint position targets with k1_walk
    repeat for ten physics steps:
        compute joint effort from position error and joint velocity
        limit effort and advance MuJoCo
```
