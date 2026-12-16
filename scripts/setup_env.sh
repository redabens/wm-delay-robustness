#!/usr/bin/env bash
# Build a Python 3.10 environment with facebookresearch/jepa-wms (Wall only) and this repo.
# Works on Google Colab and Kaggle (GPU runtime, internet on). Takes about 5 minutes.
#
# Usage: bash scripts/setup_env.sh [WORK_DIR]
#   WORK_DIR defaults to the parent folder of this repo. It will contain:
#     jepa-wms/         pinned checkout of facebookresearch/jepa-wms
#     .venv-jepa/       Python 3.10 virtual environment
#     dreamerv3-torch/  pinned checkout of NM512/dreamerv3-torch, only with WITH_DREAMERV3=1 (week-4 baseline)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${1:-$(dirname "$REPO_DIR")}"
JEPA_WMS_COMMIT="13cf1d9c7e476f53c17714d2e0f1dc239a883ce0"
JEPA_DIR="$WORK_DIR/jepa-wms"
DREAMERV3_COMMIT="6ef8646d807cd10ce0c88e10a7e943211e7fc44c"
DREAMERV3_DIR="$WORK_DIR/dreamerv3-torch"
VENV="$WORK_DIR/.venv-jepa"

echo "==> repo: $REPO_DIR"
echo "==> work dir: $WORK_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "==> installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
# Colab sets UV_SYSTEM_PYTHON=true, which makes `uv pip` target the system Python instead of
# our 3.10 venv. Unset it and also pass --python explicitly below.
unset UV_SYSTEM_PYTHON

if [ ! -d "$JEPA_DIR/.git" ]; then
  echo "==> cloning jepa-wms"
  git clone --quiet https://github.com/facebookresearch/jepa-wms.git "$JEPA_DIR"
fi
git -C "$JEPA_DIR" fetch --quiet origin "$JEPA_WMS_COMMIT" || true
git -C "$JEPA_DIR" checkout --quiet "$JEPA_WMS_COMMIT"

if [ ! -x "$VENV/bin/python" ]; then
  echo "==> creating Python 3.10 venv (jepa-wms requires 3.10)"
  uv venv --quiet --python 3.10 "$VENV"
fi

echo "==> installing dependencies (torch, jepa-wms deps for Wall)"
uv pip install --python "$VENV/bin/python" --quiet -r "$REPO_DIR/envs/requirements-jepa-wall.txt"
# --no-deps: jepa-wms' own dependency list pulls Metaworld/D4RL from git branches that no longer resolve.
uv pip install --python "$VENV/bin/python" --quiet --no-deps -e "$JEPA_DIR"
uv pip install --python "$VENV/bin/python" --quiet -e "$REPO_DIR"

if [ "${WITH_DREAMERV3:-0}" = "1" ]; then
  # Only its networks.py and tools.py are used (src/wmdelay/dreamer_wm.py); tools.py imports tensorboard.
  if [ ! -d "$DREAMERV3_DIR/.git" ]; then
    echo "==> cloning dreamerv3-torch"
    git clone --quiet https://github.com/NM512/dreamerv3-torch.git "$DREAMERV3_DIR"
  fi
  git -C "$DREAMERV3_DIR" fetch --quiet origin "$DREAMERV3_COMMIT" || true
  git -C "$DREAMERV3_DIR" checkout --quiet "$DREAMERV3_COMMIT"
  uv pip install --python "$VENV/bin/python" --quiet tensorboard
fi

"$VENV/bin/python" - <<'PY'
import torch
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

cat > "$WORK_DIR/jepa_env.sh" <<ENV
export JEPA_WMS_DIR="$JEPA_DIR"
export JEPAWM_HOME="$WORK_DIR"
export JEPAWM_LOGS="$WORK_DIR/jepa_logs"
export JEPAWM_DSET="$WORK_DIR/jepa_data"
export PY="$VENV/bin/python"
export DREAMERV3_DIR="$DREAMERV3_DIR"
ENV
echo "==> done. Environment variables written to $WORK_DIR/jepa_env.sh"
