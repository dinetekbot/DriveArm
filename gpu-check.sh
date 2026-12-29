#!/bin/bash
# Run only the requested validation stages, in a quiet GPU window.
set -euo pipefail
cd "$(dirname "$0")"
source gpu-env.sh
[[ -n "$CUDA_VISIBLE_DEVICES" && "$CUDA_VISIBLE_DEVICES" != *,* ]] || exit 2
exec 9>>logs/gpu.lock
flock -n 9
function sample_gpu() {
    nvidia-smi --query-gpu=utilization.gpu,memory.free,temperature.gpu --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" | tr -d ','
}
function quiet_window() {
    local quiet=0
    for i in {1..300}; do
        read -r usage free temp < <(sample_gpu)
        printf '%s %s %s %s\n' "$(date -Is)" "$usage" "$free" "$temp" >> logs/quiet.log
        if (( usage <= 10 && free > 30000 && ${temp%.*} < 76 )); then
            quiet=$((quiet+1))
        else
            quiet=0
        fi
        if (( quiet >= $1 )); then return; fi
        sleep 1
    done
    echo "GPU busy, withholding next stage"
    exit 1
}
function stage() {
    local name=$1
    shift
    echo "$(date -Is) $name"
    test "$(du -sB1 . | cut -f1)" -lt $((36*1024**3))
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
for phase in "$@"; do
    case "$phase" in
        cuda) stage cuda -c 'import torch,lerobot; assert torch.cuda.is_available(); print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),torch.cuda.mem_get_info(),torch.ones(1,device="cuda"))' ;;
        prepare) stage prepare train_colab.py prepare ;;
        inference) stage inference benchmark_smolvla.py --device cuda --threads 2 --dataset train --count 100 ;;
        smoke) stage smoke train_colab.py smoke --batch 4 ;;
        measure|recover) stage "$phase" a6000_baseline.py "$phase" ;;
        *) exit 2 ;;
    esac
done
