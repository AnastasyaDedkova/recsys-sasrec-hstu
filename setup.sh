#!/usr/bin/env bash
# Shared environment setup. Default: original CUDA training environment.
# RECSYS_DEVICE=cpu|gpu; RECSYS_VENV and RECSYS_REQUIREMENTS are optional.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export MPLBACKEND=Agg PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}" OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH PYTHONHOME
DEVICE=${RECSYS_DEVICE:-gpu}
case "$DEVICE" in
    cpu) INDEX=cpu; DEFAULT_VENV=.venv-cpu ;;
    gpu) INDEX=cu128; DEFAULT_VENV=.venv ;;
    *) echo 'RECSYS_DEVICE must be cpu or gpu' >&2; exit 2 ;;
esac
VENV=${RECSYS_VENV:-$DEFAULT_VENV}
REQ=${RECSYS_REQUIREMENTS:-requirements.txt}
[[ -f "$REQ" ]] || { echo "Missing requirements: $REQ" >&2; exit 2; }
# Colab uses uv to obtain Python 3.12 even when the notebook kernel differs.
UV=()
if command -v uv >/dev/null 2>&1; then
    UV=(uv)
elif [[ "${RECSYS_COLAB:-0}" == 1 ]]; then
    BOOTSTRAP=${RECSYS_BOOTSTRAP_PYTHON:-python3}
    "$BOOTSTRAP" -m pip install uv
    UV=("$BOOTSTRAP" -m uv)
fi
if [[ ! -x "$VENV/Scripts/python.exe" && ! -x "$VENV/bin/python" ]]; then
    if (( ${#UV[@]} )); then
        "${UV[@]}" venv --python 3.12 "$VENV"
    else
        "${PYTHON_BIN:-python3.12}" -m venv "$VENV"
    fi
fi
if [[ -x "$VENV/Scripts/python.exe" ]]; then PY="$VENV/Scripts/python.exe"; else PY="$VENV/bin/python"; fi
"$PY" -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12"'
if (( ${#UV[@]} )); then
    INSTALL=("${UV[@]}" pip install --python "$PY")
else
    "$PY" -m ensurepip --upgrade
    INSTALL=("$PY" -m pip install)
fi
"${INSTALL[@]}" 'torch==2.8.0' --index-url "https://download.pytorch.org/whl/$INDEX"
"${INSTALL[@]}" -r "$REQ"
if (( ${#UV[@]} )); then
    "${UV[@]}" pip check --python "$PY"
else
    "$PY" -m pip check
fi
"$PY" - "$DEVICE" <<'PY'
import sys
import torch
import rectools
import pytorch_lightning
import recsys_lab
mode = sys.argv[1]
if mode == 'cpu' and torch.version.cuda is not None:
    raise SystemExit('Expected CPU PyTorch; use a fresh CPU virtual environment.')
if mode == 'gpu' and not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. Check NVIDIA driver or use RECSYS_DEVICE=cpu.')
print('PyTorch:', torch.__version__, '| device:', mode)
PY
if [[ "$REQ" == requirements.txt ]]; then
    "$PY" - <<'PY'
from ipykernel.kernelspec import install
install(user=True, kernel_name='recsys-lab', display_name='Python (Recsys Lab)',
        env={'OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8'})
PY
fi
