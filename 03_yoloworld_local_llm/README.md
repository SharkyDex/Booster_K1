# Module 03 · YOLO-World and local LLM

This module accompanies Section 5.2 of the report. Give the simulated K1 a typed instruction such as **walk to the chair**. Compare the rule-based parser and MuJoCo segmentation detector from [Module 02](../02_oracle_walk_to_object/) with a local language model and an open-vocabulary RGB detector.

## Build from Module 02

1. Complete [Module 02 setup](../02_oracle_walk_to_object/#run-from-module-01), then run its geometry self-test and the one-shot chair demo. Look for `ALL ARRIVED` and `result: arrived`, respectively.
2. Keep the Module 02 environment active. Run the rest of these commands from this repository's root with the same `PYTHONPATH` and MuJoCo rendering backend. Module 03 uses the same Booster Deploy checkout, K1 assets, and `k1_walk` checkpoint.
3. For either YOLO-World mode, install the detector in that environment.

   ~~~bash
   python -m pip install -r 03_yoloworld_local_llm/requirements.txt
   ~~~

   The first launch can download `yolov8s-worldv2.pt` and the CLIP text encoder. To reuse a local YOLO-World checkpoint, pass `--yolo-weights /path/to/yolov8s-worldv2.pt`.
4. For either LLM mode, install [Ollama](https://ollama.com/download). If Ollama is not already running, start `ollama serve` in another terminal. Pull the default model from your working terminal.

   ~~~bash
   ollama pull qwen2.5:3b
   ~~~

   The parser contacts `http://localhost:11434`. Once the dependencies and weights are installed, the parser and detector run locally.

## Run the four comparison modes

Each command runs the same target and scene without opening a window. Run them one at a time.

~~~bash
demo=03_yoloworld_local_llm/run_demo.py

# Rules + MuJoCo segmentation (the Module 02 baseline)
python "$demo" --detector oracle --llm-model "" --command "walk to the chair"

# Local LLM + MuJoCo segmentation (change only instruction parsing)
python "$demo" --detector oracle --llm-model qwen2.5:3b --command "walk to the chair"

# Rules + YOLO-World (change only the detector)
python "$demo" --detector yoloworld --llm-model "" --command "walk to the chair"

# Local LLM + YOLO-World (Section 5.2 configuration and defaults)
python "$demo" --detector yoloworld --llm-model qwen2.5:3b --command "walk to the chair"
~~~

Check the command log for `[llm]` or `[rules]`. If Ollama is unavailable or its response cannot be validated, the parser falls back to rules. See the final `result:` line for the navigation outcome. The reported ground-truth distance is measured to the object's center for evaluation. Steering uses the estimated body-frame position.

### Interactive and diagnostic modes

~~~bash
# Desktop window with a command field and the world and head-camera views
python "$demo"

# Native MuJoCo viewer with terminal input
python "$demo" --viewer --terminal --realtime

# One-shot run with annotated camera frames
python "$demo" --llm-model "" --command "walk to the chair" --save-frames /tmp/k1-yoloworld-frames

# Optional color-threshold detector for objects with a supported color
python "$demo" --detector color --llm-model "" --command "walk to the red box"
~~~

The desktop window uses Tk. On Ubuntu, install `python3-tk` if needed. In the command field, try `walk to the chair and stop 1 meter away` or `stop`. Use `python "$demo" --help` for all options. `--device` selects the walking policy's device. Ultralytics selects the detector's device separately.

## What changes in the pipeline

| Stage | Module 02 | Module 03 with both models enabled |
| --- | --- | --- |
| Instruction parsing | Extract the target and optional stop distance using rules. | Ask Ollama for a JSON action, target phrase, and optional stopping distance. Validate the response and use rules as a fallback. |
| Object detection | Get a box from the target's visible geometry in MuJoCo's segmentation image. | Use the target phrase as a YOLO-World class prompt and select the highest-confidence box from the head camera's RGB frame. |
| Target localization | Use depth and simulated camera and trunk poses. | Sample the simulated depth inside the detected box and project the estimate into the same robot body frame. |
| Walking | Use body-frame range and bearing to set velocity commands for `k1_walk`. | Reuse the Module 02 navigator and the same pretrained walking policy. |

To reproduce the changes in code, start with Module 02's scene, camera, and navigation loop.

1. In [`language.py`](language.py), send the instruction to Ollama's local generate endpoint. Validate the response and return the same goal fields the navigator receives from rules.
2. In [`perception.py`](perception.py), query YOLO-World on the head camera RGB image. Return boxes in the detector format consumed by the demo. Keep the segmentation detector available for the comparison.
3. In [`run_demo.py`](run_demo.py), select the parser and detector with flags. Feed the selected box and MuJoCo depth to the body-frame projection. Reuse Module 02's scene, navigator, and desktop interface.

The scene uses simple rendered shapes. YOLO-World can miss a target or select a different object. Use the annotated frames and the corresponding `--detector oracle` run to see whether detection explains a difference in the walk.
