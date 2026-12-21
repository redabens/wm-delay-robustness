#!/usr/bin/env bash
# Build the Python 3.12 environment of scripts/run_diffusion_pusht.py: LeRobot (diffusion policy) and gym-pusht.
# Separate from the jepa-wms environment of scripts/setup_env.sh (Python 3.10, other torch and gym versions).
# Works on Google Colab and Kaggle (internet on). Takes a few minutes.
#
# Usage: bash scripts/setup_diffusion_env.sh [WORK_DIR]
#   WORK_DIR defaults to the parent folder of this repo. It will contain .venv-lerobot/.
#   Then: $WORK_DIR/.venv-lerobot/bin/python scripts/run_diffusion_pusht.py --smoke
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${1:-$(dirname "$REPO_DIR")}"
VENV="$WORK_DIR/.venv-lerobot"

if ! command -v uv >/dev/null 2>&1; then
  echo "==> installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
# Colab sets UV_SYSTEM_PYTHON=true, which makes `uv pip` target the system Python instead of the venv.
unset UV_SYSTEM_PYTHON

if [ ! -x "$VENV/bin/python" ]; then
  echo "==> creating Python 3.12 venv (lerobot requires >= 3.12)"
  uv venv --quiet --python 3.12 "$VENV"
fi

echo "==> installing lerobot (diffusion policy) and gym-pusht"
uv pip install --python "$VENV/bin/python" --quiet -r "$REPO_DIR/envs/requirements-diffusion-pusht.txt"

"$VENV/bin/python" - <<'PY'
import gym_pusht  # noqa: F401
import lerobot
import torch

print(f"lerobot {lerobot.__version__}, torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
PY
echo "==> done. Python: $VENV/bin/python"
