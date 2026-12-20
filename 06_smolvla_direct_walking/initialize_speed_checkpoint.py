"""Warm-start a local SmolVLA checkpoint after adding a state feature."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from walk_features import BASE_STATE_WIDTH, BRAKE_STATE_WIDTH, FORWARD_SPEED_STATE_WIDTH

ROOT = Path(__file__).resolve().parent
STATE = "observation.state"
PROJECTION = "model.state_proj.weight"


def local_path(path):
    path = (ROOT / path).resolve()
    if path == ROOT or not path.is_relative_to(ROOT):
        raise ValueError("Use checkpoint paths inside the Module 06 directory")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def extend_processors(staged, source_width, target_width):
    for source in staged.glob("policy_*processor.json"):
        processor = read_json(source)
        for step in processor["steps"]:
            mapping = step.get("config", {}).get("features", {})
            if STATE in mapping:
                state = mapping[STATE]
                if state["shape"] != [source_width]:
                    raise ValueError(f"Unexpected state processor width in {source.name}")
                state["shape"] = [target_width]
        write_json(source, processor)
    for source in staged.glob("policy_*processor_step_*.safetensors"):
        with safe_open(source, framework="pt", device="cpu") as file:
            metadata = file.metadata()
            stats = {key: file.get_tensor(key) for key in file.keys()}
        for key, value in stats.items():
            if key.startswith(f"{STATE}.") and value.shape == (source_width,):
                pad = value.new_ones(1) if key.endswith(".std") else value.new_zeros(1)
                stats[key] = torch.cat((value, pad))
        save_file(stats, source, metadata=metadata)


def extend(source, output, *, brake_signal=False):
    source_width, target_width = ((FORWARD_SPEED_STATE_WIDTH, BRAKE_STATE_WIDTH) if brake_signal
                                  else (BASE_STATE_WIDTH, FORWARD_SPEED_STATE_WIDTH))
    cfg = read_json(source / "config.json")
    if (cfg.get("type") != "smolvla" or cfg["max_state_dim"] != source_width
            or cfg["input_features"][STATE]["shape"] != [source_width]
            or cfg["output_features"]["action"]["shape"] != [12]):
        raise ValueError(f"Expected a {source_width}-state, 12-action SmolVLA checkpoint")
    path = source / "model.safetensors"
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata()
    weights = load_file(path, device="cpu")
    previous = weights[PROJECTION]
    if previous.ndim != 2 or previous.shape[1] != source_width:
        raise ValueError("The original state-projection shape does not match the policy config")
    weights[PROJECTION] = torch.cat((previous, previous.new_zeros((previous.shape[0], 1))), dim=1)
    cfg["max_state_dim"] = target_width
    cfg["input_features"][STATE]["shape"] = [target_width]

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".extend-speed-") as temp:
        staged = Path(temp) / "pretrained_model"
        shutil.copytree(source, staged, ignore=shutil.ignore_patterns("model.safetensors", "train_config.json"))
        write_json(staged / "config.json", cfg)
        extend_processors(staged, source_width, target_width)
        save_file(weights, staged / "model.safetensors", metadata=metadata)
        with safe_open(staged / "model.safetensors", framework="pt", device="cpu") as file:
            stored = file.get_tensor(PROJECTION)
            if not torch.equal(stored[:, :-1], previous) or torch.count_nonzero(stored[:, -1]).item():
                raise RuntimeError("State projection failed the warm-start preservation check")
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    print(f"Preserved {previous.shape[1]} state columns and initialized one zero column: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=Path("runs/forward_balance_v2/checkpoints/001500/pretrained_model"))
    parser.add_argument("--output", type=Path, default=Path("weights/smolvla_forward_speed_init"))
    parser.add_argument("--brake-signal", action="store_true", help="extend a forward-speed checkpoint")
    args = parser.parse_args()
    source, output = local_path(args.source), local_path(args.output)
    if output.exists() or output.is_relative_to(source):
        parser.error("Choose a new checkpoint directory outside the source checkpoint")
    extend(source, output, brake_signal=args.brake_signal)


if __name__ == "__main__":
    main()
