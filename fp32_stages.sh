#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
phases=("$@")
set --
source gpu-check.sh
for phase in "${phases[@]}"; do
    case "$phase" in
        smoke|measure|recover) stage "fp32-$phase" fp32_run.py "$phase" ;;
        new|resume) stage training fp32_run.py "$phase" ;;
        *) exit 2 ;;
    esac
done
