#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:?}
[[ "$mode" = new || "$mode" = resume ]]
shift
source gpu-check.sh
# Wait for other compute users, accounting for ordinary workstation graphics.
function quiet_window() {
    for i in {1..150}; do
        read -r u free temp < <(sample_gpu)
        read -r compute graphics < <(nvidia-smi pmon -s u -c 10 | awk '$3=="C" || $3=="C+G" {c+=$4} $3=="G" {g+=$4} END{print c/10,g/10}')
        echo "$(date -Is) $compute $graphics $free $temp" >> logs/run-window.log
        if (( free>32000 && ${temp%.*}<73 && u<45 )) && awk -v c="$compute" -v g="$graphics" 'BEGIN{exit !(c<5 && g<35)}'; then return; fi
    done
    exit 1
}
stage training verified_run.py "$mode"
