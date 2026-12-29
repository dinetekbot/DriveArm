#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(findmnt -rn -T . -o SOURCE)" = "${DRIVEARM_VOLUME:?Set the expected filesystem source from findmnt}"
source gpu-env.sh
export PYTHONPATH="$PWD/eval-libs" MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 HF_DATASETS_OFFLINE=1
exec 8>>logs/combined84.lock
flock -n 8
space() {
  used=$(du -sB1 . | cut -f1)
  echo "$(date -Is) $used" >> logs/combined84-space.log
  ((used < 40*1024**3-256*1024**2))
}
space
((used < 40*1024**3-800*1024**2))
cd combined84
test "$(find outputs/courses* -name 'drive-*.npz' | wc -l)" = 84
run_stage(){
    nice -n 15 python -Bu "$@" &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        if ! (cd .. && space); then
            kill -TERM "$pid"
            exit 1
        fi
        sleep 10
    done
    wait "$pid"
}
run_stage consolidate.py
run_stage export84.py
echo 'Combined validation finished'
