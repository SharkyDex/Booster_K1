# Module 04 · Three-room mapping and exploration

This module accompanies Section 5.3 of the report. The K1 starts in one of three connected rooms. It builds a floor map from head-camera depth, remembers objects it has seen, and explores until it can plan a route to a requested target. The desktop window shows the overhead scene, the live map, the head-camera view, remembered objects, and a joystick.

![Example occupancy map after a complete three-room exploration](example_explored.png)

## Build from Module 03

1. Complete [Module 03 setup](../03_yoloworld_local_llm/#build-from-module-02) through the Module 02 baseline. Reuse the same Python environment, Booster Deploy checkout, K1 assets, and walking checkpoint. Keep the renderer that worked in Module 03.
2. From the repository root, activate that environment and make Booster Deploy importable. If you created the environment inside Booster Deploy, activate `../booster_deploy/.venv/bin/activate` instead.

   ~~~bash
   source .venv/bin/activate
   export PYTHONPATH="$PWD/../booster_deploy${PYTHONPATH:+:$PYTHONPATH}"
   export MUJOCO_GL=egl
   module=04_three_room_mapping_exploration
   ~~~

   Substitute your Booster Deploy path if it lives elsewhere. Omit the `MUJOCO_GL` assignment if you already set a working backend.
3. Start with the default rule parser and MuJoCo segmentation detector. To use YOLO-World or the local LLM, complete the corresponding optional setup in [Module 03](../03_yoloworld_local_llm/#build-from-module-02). The desktop window also needs Tk (`python3-tk` on Ubuntu).

## Run the tests

Run these from the repository root with the same `module` variable. Each test prints `PASS` on success and exits nonzero on failure.

~~~bash
# Synthetic depth and a scripted tour. Exercises occupancy mapping.
python "$module/test_mapping.py" --save /tmp/k1-mapping-test.png

# Closed-loop exploration. Checks coverage, object memory, and collisions.
python "$module/test_explore.py" --save /tmp/k1-exploration-test.png

# Start with an empty map and find the red ball.
python "$module/test_explore.py" --goto "red ball"
~~~

The headless tests use synthetic or ray-cast measurements and can run without an OpenGL context. The exploration test uses a kinematic stand-in calibrated to the K1 gait. Its checks cover exploration, navigation to a remembered object, and body-path independence from head sweeping in a controlled test. Use the live demo below to exercise the learned walking policy and renderer.

## Run the live simulation

~~~bash
# Open the desktop window using segmentation and rules.
python "$module/run_demo.py"

# Run one mission headlessly with the real k1_walk checkpoint.
python "$module/run_demo.py" --command "walk to the red ball" \
  --duration 240 --save-map /tmp/k1-red-ball

# Use YOLO-World for detections and Ollama for instruction parsing.
python "$module/run_demo.py" --detector yoloworld --llm-model qwen2.5:3b
~~~

In the window, try `explore the rooms`, `walk to the red ball`, or `stop`. After exploration, ask for an object on the remembered list to test reuse of the map. The drawing shows free floor in light gray, obstacles in dark gray, unexplored space in gray, frontiers as orange dots, and the current path in green. Manual joystick input cancels the active plan.

Look for the final `result:` line and map coverage in a headless run. `--save-map` writes an occupancy log-odds array (`.npy`) and a visual map (`.png`, requires Pillow). To reuse a downloaded detector checkpoint, add `--yolo-weights /path/to/yolov8s-worldv2.pt`. To use the native MuJoCo viewer with terminal input, add `--viewer --terminal --realtime` to an interactive launch.

## How it extends Module 03

1. [`scene.py`](scene.py) replaces the open floor with three rooms linked by doorways. The head camera and the walking checkpoint continue to supply the same types of input and motion.
2. [`mapping.py`](mapping.py) projects depth into a world-frame occupancy grid using the MuJoCo camera pose. The detector surveys the scene's object labels and adds confirmed positions and circular footprints to object memory.
3. [`planner.py`](planner.py) combines mapped obstacles and remembered footprints into a cost map. It finds reachable frontiers and computes routes with Dijkstra's algorithm.
4. [`explorer.py`](explorer.py) selects a reachable frontier or an approach point near a named target, then replans as the map grows. The body pose and planned path determine the forward velocity and yaw rate sent to `k1_walk`. The head can scan independently.

Map updates use ground-truth camera and body poses from MuJoCo. The reference scene geometry is used for evaluation and the optional map overlay. The floor-contact estimate assumes floor-standing objects. Simulated gait, sensor visibility, and detector errors can affect live results.
