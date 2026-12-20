#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source runtime_env.sh

steps="${1:-2000}"
batch_size="${2:-16}"
run="${3:-forward_v1}"
base=weights/smolvla_base_k1
dataset_dir="$(realpath -e -- "${5:-datasets/k1_forward_walk}")"

case "$run" in
  ''|.|..|*[!a-zA-Z0-9_-]*)
    echo "Run name must contain only letters, digits, underscores, and hyphens." >&2
    exit 2
    ;;
esac
if [[ -e "runs/$run" ]]; then
    echo "Run already exists: $run" >&2
    exit 2
fi

if [[ -z "${4:-}" && ! -f "$base/config.json" ]]; then
    "$K1_LEROBOT_PYTHON" - "$base" <<'PYBOOT'
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

target = Path(sys.argv[1]).resolve()
target.parent.mkdir(parents=True, exist_ok=True)
source = Path(snapshot_download(
    "lerobot/smolvla_base",
    revision="5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6",
    allow_patterns=["*.json", "*.safetensors"],
))
with TemporaryDirectory(dir=target.parent) as tmp:
    staged = Path(tmp) / "checkpoint"
    shutil.copytree(source, staged)
    path = staged / "config.json"
    cfg = json.loads(path.read_text())
    cfg["input_features"] = {
        "observation.state": {"type": "STATE", "shape": [32]},
        "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
    }
    cfg["output_features"] = {"action": {"type": "ACTION", "shape": [12]}}
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    staged.rename(target)
PYBOOT
fi

checkpoint="$(realpath -e -- "${4:-$base}")"
repo_id="$("$K1_LEROBOT_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["repo_id"])' "$dataset_dir/conversion_info.json")"
mkdir -p logs
"$K1_LEROBOT_PYTHON" -m lerobot.scripts.lerobot_train \
    --policy.path="$checkpoint" \
    --policy.push_to_hub=false \
    --policy.device=cuda \
    --policy.chunk_size=10 \
    --policy.n_action_steps=4 \
    --policy.resize_imgs_with_padding='[256,256]' \
    --policy.optimizer_lr="${K1_LEARNING_RATE:-0.0001}" \
    --policy.scheduler_warmup_steps="${K1_WARMUP_STEPS:-120}" \
    --policy.scheduler_decay_steps="$steps" \
    --dataset.repo_id="$repo_id" \
    --dataset.root="$dataset_dir" \
    --output_dir="$project/runs/$run" \
    --job_name="$run" \
    --batch_size="$batch_size" \
    --num_workers="${K1_TRAIN_WORKERS:-4}" \
    --steps="$steps" \
    --save_freq=500 \
    --log_freq=50 \
    --env_eval_freq=0 \
    --save_checkpoint_to_hub=false \
    --trackio.enable=false \
    --accelerator.mixed_precision=bf16 \
    --seed=381 2>&1 | tee "logs/$run.log"
