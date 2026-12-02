#!/usr/bin/env bash
set -euo pipefail
python_bin="$HOME/.venvs/polyphony-mer/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo "ERROR: WSL venv Python missing: $python_bin" >&2
  echo 'Create ~/.venvs/polyphony-mer and install essentia-tensorflow, numpy, soundfile.' >&2
  exit 3
fi
if [[ "${1:-}" == "--preflight" ]]; then
  "$python_bin" -c 'import numpy, soundfile; import essentia.standard; print("WSL preflight OK: numpy, soundfile, essentia.standard", flush=True)'
  exit 0
fi
exec "$python_bin" -u "$(dirname "$0")/mer_compare.py" "$@"
