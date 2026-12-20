#!/usr/bin/env bash
# Build a Python 3.10 environment with facebookresearch/jepa-wms (Wall; PointMaze with WITH_POINTMAZE=1; Push-T with
# WITH_PUSHT=1) and this repo.
# Works on Google Colab and Kaggle (GPU runtime, internet on). Takes about 5 minutes.
#
# Usage: bash scripts/setup_env.sh [WORK_DIR]
#   WORK_DIR defaults to the parent folder of this repo. It will contain:
#     jepa-wms/         pinned checkout of facebookresearch/jepa-wms
#     .venv-jepa/       Python 3.10 virtual environment
#     dreamerv3-torch/  pinned checkout of NM512/dreamerv3-torch, only with WITH_DREAMERV3=1 (week-4 baseline)
#     .mujoco/mujoco210 MuJoCo 2.1.0 binaries, only with WITH_POINTMAZE=1 (week-4 PointMaze, see below)
#
# WITH_POINTMAZE=1 also installs what jepa-wms' PointMaze environment needs: mujoco-py 2.1 (compiled once here,
# rendering on the CPU with OSMesa), D4RL (pinned commit, without its dependencies) and the system OpenGL headers
# (apt). mujoco-py needs NumPy < 2, so the whole environment is then resolved with envs/constraints-pointmaze.txt.
# Needs root for apt (true on Colab and Kaggle).
#
# WITH_PUSHT=1 also installs what jepa-wms' Push-T environment needs (pymunk, shapely: envs/requirements-pusht.txt).
# The Push-T start and goal states come from its dataset, downloaded separately:
#   $PY jepa-wms/src/scripts/download_data.py --dataset pusht   (into $JEPAWM_DSET/pusht_noise)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${1:-$(dirname "$REPO_DIR")}"
JEPA_WMS_COMMIT="13cf1d9c7e476f53c17714d2e0f1dc239a883ce0"
JEPA_DIR="$WORK_DIR/jepa-wms"
DREAMERV3_COMMIT="6ef8646d807cd10ce0c88e10a7e943211e7fc44c"
DREAMERV3_DIR="$WORK_DIR/dreamerv3-torch"
VENV="$WORK_DIR/.venv-jepa"
WITH_POINTMAZE="${WITH_POINTMAZE:-0}"
WITH_PUSHT="${WITH_PUSHT:-0}"
D4RL_COMMIT="89141a689b0353b0dac3da5cba60da4b1b16254d"
MUJOCO_DIR="$WORK_DIR/.mujoco/mujoco210"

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
CONSTRAINTS=()
if [ "$WITH_POINTMAZE" = "1" ]; then
  CONSTRAINTS=(-c "$REPO_DIR/envs/constraints-pointmaze.txt")
fi
uv pip install --python "$VENV/bin/python" --quiet -r "$REPO_DIR/envs/requirements-jepa-wall.txt" "${CONSTRAINTS[@]}"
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

if [ "$WITH_POINTMAZE" = "1" ]; then
  echo "==> PointMaze: OpenGL headers (apt), MuJoCo 2.1.0, mujoco-py, D4RL"
  if command -v apt-get >/dev/null 2>&1; then
    SUDO=""
    [ "$(id -u)" = "0" ] || SUDO="sudo"
    $SUDO apt-get update -qq
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libosmesa6-dev libgl1-mesa-dev patchelf >/dev/null
  fi
  if [ ! -f "$MUJOCO_DIR/bin/libmujoco210.so" ]; then
    mkdir -p "$(dirname "$MUJOCO_DIR")"
    curl -fsSL https://github.com/deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz \
      | tar -xz -C "$(dirname "$MUJOCO_DIR")"
  fi
  uv pip install --python "$VENV/bin/python" --quiet -r "$REPO_DIR/envs/requirements-pointmaze.txt" \
    -c "$REPO_DIR/envs/constraints-pointmaze.txt"
  # D4RL's own dependency list pulls mjrl and other git packages that PointMaze does not use.
  uv pip install --python "$VENV/bin/python" --quiet --no-deps \
    "d4rl @ git+https://github.com/Farama-Foundation/D4RL.git@$D4RL_COMMIT"
  # Compile mujoco-py's extension now (about 1 minute), on the CPU/OSMesa path. uv's Python reports its compiler
  # as "cc", for which distutils passes "-R" to gcc; give the linker a proper rpath option instead.
  MUJOCO_PY_MUJOCO_PATH="$MUJOCO_DIR" LD_LIBRARY_PATH="$MUJOCO_DIR/bin:${LD_LIBRARY_PATH:-}" MUJOCO_PY_FORCE_CPU=1 \
    "$VENV/bin/python" - <<'PY'
import distutils.unixccompiler as unixccompiler

unixccompiler.UnixCCompiler.runtime_library_dir_option = lambda self, d: "-Wl,-rpath," + d
import mujoco_py  # noqa: E402

print("mujoco-py", mujoco_py.__version__, "built")
PY
fi

if [ "$WITH_PUSHT" = "1" ]; then
  echo "==> Push-T: pymunk, shapely"
  uv pip install --python "$VENV/bin/python" --quiet -r "$REPO_DIR/envs/requirements-pusht.txt" "${CONSTRAINTS[@]}"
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
if [ "$WITH_POINTMAZE" = "1" ]; then
  cat >> "$WORK_DIR/jepa_env.sh" <<ENV
export MUJOCO_PY_MUJOCO_PATH="$MUJOCO_DIR"
export LD_LIBRARY_PATH="$MUJOCO_DIR/bin:\${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_FORCE_CPU=1
ENV
fi
echo "==> done. Environment variables written to $WORK_DIR/jepa_env.sh"
