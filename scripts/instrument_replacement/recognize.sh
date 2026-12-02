#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
backend=muscriptor
args=("$@")
for ((i=0;i<${#args[@]};i++)); do
 case "${args[i]}" in
  --backend) backend=${args[i+1]:-};;
  --backend=*) backend=${args[i]#--backend=};;
 esac
done
case "$backend" in
 muscriptor) py=${MUSCRIPTOR_PYTHON:-$HOME/.venvs/i334c-muscriptor/bin/python};;
 basicpitch-cfp) py=${BP_PYTHON:-$HOME/.venvs/i334b-basicpitch/bin/python};;
 *) echo 'Unknown backend' >&2; exit 2;;
esac
exec "$py" -u "$here/recognize.py" "$@"
