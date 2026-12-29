#!/usr/bin/env bash
# Run in a new clone so private artifacts cannot mask missing public access.
set -euo pipefail
cd "$(dirname "$0")/.."
for path in outputs .env .env.drivearm .venv-fresh; do
  if [[ -e $path ]]; then
    echo "Use a clean clone for this public access test. Found $path." >&2
    exit 1
  fi
done
export DRIVEARM_HEADLESS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
./setup.sh "$@"
./demo.sh doctor
./demo.sh replay
for level in easy normal hard; do
  ./demo.sh map "$level"
done
for level in left right v2-easy v2-normal; do
  ./demo.sh preview "$level"
done
echo "Public setup passed, including one live Easy prediction. Full laps still require separate runs."
