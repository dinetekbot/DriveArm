#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
phase=$1
shift
source gpu-check.sh
export PYTHONPATH="$PWD/eval-libs" MUJOCO_GL=egl
function quiet_window() {
    for i in {1..150}; do
        read -r u free temp < <(sample_gpu)
        read -r compute graphics < <(nvidia-smi pmon -s u -c 10 | awk '$3=="C" || $3=="C+G" {c+=$4} $3=="G" {g+=$4} END{print c/10,g/10}')
        echo "$(date -Is) $compute $graphics $free $temp" >> logs/run-window.log
        if (( free>32000 && ${temp%.*}<73 && u<45 )) && awk -v c="$compute" -v g="$graphics" 'BEGIN{exit !(c<15 && g<35)}'; then return; fi
    done
    exit 1
}
function stage() {
    local name=$1
    shift
    echo "$(date -Is) $name"
    test "$(du -sB1 . | cut -f1)" -lt $((39*1024**3))
    quiet_window "${WINDOW:-30}"
    WINDOW=10
    python -u "$@" >> "logs/$name.log" 2>&1 &
    local job=$!
    while kill -0 "$job" 2>/dev/null; do
        read -r usage free temp < <(sample_gpu)
        printf '%s %s %s %s %s\n' "$(date -Is)" "$name" "$usage" "$free" "$temp" >> logs/gpu.log
        if (( free < 6000 || ${temp%.*} >= 88 )); then
            kill -TERM "$job"
            echo "Resource limit, stopped DriveArm process"
            exit 1
        fi
        sleep 1
    done
    wait "$job" || { tail -c 1400 "logs/$name.log"; exit 1; }
    echo "Completed $name"
}
case "$phase" in
baseline) stage stress-baseline phase2_baseline.py;;
pilot|screen|expand) stage stress-"$phase" stress_run.py "$phase";;
film) stage stress-film stress_movie.py;;
*) exit 2;;
esac
