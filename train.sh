#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export MPLBACKEND=Agg PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
# Keep GPU as default, but honor the existing CLI --device cpu/gpu/auto.
DEVICE=gpu
ARGS=()
while (( $# )); do
    case "$1" in
        --device) DEVICE=${2:?--device requires cpu, gpu or auto}; shift 2 ;;
        --device=*) DEVICE=${1#*=}; shift ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
case "$DEVICE" in
    auto) if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then DEVICE=gpu; else DEVICE=cpu; fi ;;
    gpu|cpu) ;;
    *) echo '--device must be cpu, gpu or auto' >&2; exit 2 ;;
esac
export RECSYS_DEVICE="$DEVICE"
if [[ "$DEVICE" == cpu ]]; then DEFAULT_VENV=.venv-cpu; else DEFAULT_VENV=.venv; fi
export RECSYS_VENV="${RECSYS_VENV:-$DEFAULT_VENV}"
export RECSYS_REQUIREMENTS=requirements.txt
bash ./setup.sh
if [[ -x "$RECSYS_VENV/Scripts/python.exe" ]]; then PY="$RECSYS_VENV/Scripts/python.exe"; else PY="$RECSYS_VENV/bin/python"; fi
"$PY" recsys_lab.py train "${ARGS[@]}" --device "$DEVICE"
