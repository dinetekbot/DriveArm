#!/bin/bash
set -euo pipefail
phase=$1
shift
source gpu-check.sh
export PYTHONPATH="$PWD/v2src:$PWD/eval-libs:$PWD" MUJOCO_GL=egl DRIVEARM_METRICS_ONLY=1
trap 'if [[ -n ${job:-} ]]; then kill -TERM "$job" 2>/dev/null || true; fi' EXIT
case "$phase" in
    new|resume) set -- v2src/v2_train.py "$phase";;
    dev-*|final-*) set -- v2src/v2_eval.py "$phase";;
    *) exit 2;;
esac
if [[ "$phase" == dev-* || "$phase" == final-* ]]; then
    # Existing Phase 2 evaluation guard separates graphics from compute.
    function quiet_window() {
    for i in {1..150}; do
        read -r u free temp < <(sample_gpu)
        read -r compute graphics < <(nvidia-smi pmon -s u -c 10 | awk '$3=="C" || $3=="C+G" {c+=$4} $3=="G" {g+=$4} END{print c/10,g/10}')
        echo "$(date -Is) $compute $graphics $free $temp" >> logs/run-window.log
        if (( free>32000 && ${temp%.*}<73 && u<45 )) && awk -v c="$compute" -v g="$graphics" 'BEGIN{exit !(c<5 && g<35)}'; then return; fi
    done
    exit 1
}
fi
quiet_window 15
python -u "$@" >> "logs/v2-$phase.log" 2>&1 &
job=$!
i=0
while kill -0 "$job" 2>/dev/null; do
    read -r usage free temp < <(sample_gpu)
    if (( i%10 == 0 )); then
        size=$(du -sB1 . | cut -f1)
        avail=$(df -B1 --output=avail . | tail -1)
        (( size < 39*1024**3 && avail > 2*1024**3 )) || exit 1
    fi
    echo "$(date -Is) $phase $usage $free $temp $size $avail" >> logs/v2-gpu.log
    (( free >= 6000 && ${temp%.*} < 88 )) || exit 1
    i=$((i+1))
    sleep 2
done
wait "$job"
job=
echo "completed $phase"
