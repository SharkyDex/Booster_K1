# Source this file before running the experiment.
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export K1_BOOSTER_DEPLOY="${K1_BOOSTER_DEPLOY:-$(realpath -m "$project/../../booster_deploy")}"
export K1_SIM_PYTHON="${K1_SIM_PYTHON:-$K1_BOOSTER_DEPLOY/.venv/bin/python}"
export K1_LEROBOT_PYTHON="${K1_LEROBOT_PYTHON:-$(realpath -m "$project/../../lerobot_venv/bin/python")}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-4}"
export PYTHONDONTWRITEBYTECODE=1
