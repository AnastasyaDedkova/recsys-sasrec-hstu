#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export MPLBACKEND=Agg PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
CKPT=${1:?Usage: bash predict.sh CHECKPOINT [HISTORY_CSV] [TOP_K]}
HISTORY=${2:-$(dirname -- "$CKPT")/demo_history.csv}
TOP_K=${3:-5}
for f in "$CKPT" "$(dirname -- "$CKPT")/config.json" "$HISTORY"; do
    [[ -f "$f" ]] || { echo "Missing file: $f" >&2; exit 2; }
done
export RECSYS_DEVICE=cpu
export RECSYS_VENV="${RECSYS_VENV:-.venv-cpu}"
export RECSYS_REQUIREMENTS=requirements-colab.txt
bash ./setup.sh >&2
if [[ -x "$RECSYS_VENV/Scripts/python.exe" ]]; then PY="$RECSYS_VENV/Scripts/python.exe"; else PY="$RECSYS_VENV/bin/python"; fi
"$PY" recsys_lab.py predict --checkpoint "$CKPT" --history "$HISTORY" --k "$TOP_K" --device cpu
