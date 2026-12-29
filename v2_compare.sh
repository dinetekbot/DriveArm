#!/bin/bash
set -euo pipefail
source gpu-env.sh
export PYTHONPATH="$PWD/v2src:$PWD"
while tmux -S "$PWD/.drivearm-tmux.sock" has-session -t '=v2-probe' 2>/dev/null; do sleep 10; done
grep -qx 'completed dev-3750' logs/v2-probe.log
for step in 8750 7500; do
    bash v2stage.sh "dev-$step"
    python v2src/v2_score.py "dev-$step"
done
