# Booster K1 simulation experiments

Simulation experiments with the Booster K1 humanoid in MuJoCo. Each module documents its inputs, control outputs, and the steps needed to reproduce the experiment.

| Module | What you can run |
| --- | --- |
| [01 · K1 walking simulator](01_k1_simulation/) | Drive Booster’s pretrained walking policy from a browser with a joystick and velocity sliders. |
| [02 · Oracle walk-to-object](02_oracle_walk_to_object/) | Give the K1 a named target and use MuJoCo segmentation and depth to guide the walk. |
| [03 · YOLO-World and local LLM](03_yoloworld_local_llm/) | Compare learned and baseline instruction parsers and object detectors in the same K1 walk-to-object scene. |
| [04 · Three-room mapping and exploration](04_three_room_mapping_exploration/) | Build a floor map, remember objects, and plan routes through three rooms. |
| [05 · SmolVLA velocity control](05_smolvla_velocity_control/) | Generate demonstrations, fine-tune SmolVLA, and use its velocity commands to drive the K1 walking policy. |
| [06 · SmolVLA direct walking](06_smolvla_direct_walking/) | Record leg joint targets, fine-tune SmolVLA to predict them, and evaluate forward walking and stopping in MuJoCo. |

The independent-study report describes the algorithms and controller interfaces in pseudocode. This repository contains the runnable implementation and reproduction instructions.
