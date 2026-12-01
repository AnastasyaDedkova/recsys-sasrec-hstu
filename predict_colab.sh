#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export RECSYS_COLAB=1 RECSYS_DEVICE=cpu
export RECSYS_VENV="${RECSYS_VENV:-/content/recsys-venv}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
# The notebook may pass PYTHON_BIN pointing into the Colab model environment.
# The shared setup uses uv to create that environment; no prior setup required.
bash ./predict.sh "$@"
