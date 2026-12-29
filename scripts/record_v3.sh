#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=${MUJOCO_GL:-egl}
if [[ ! -x .venv-human/bin/python || ! -f .venv-human/drivearm-ready ]]; then
    ./setup.sh human
fi
if [[ ${1:-} == --package ]]; then exec .venv-human/bin/python src/package_v3.py; fi
exec .venv-human/bin/python -u src/record_v3.py "$@"
