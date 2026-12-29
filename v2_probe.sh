#!/bin/bash
set -euo pipefail
source gpu-env.sh
while tmux -S "$PWD/.drivearm-tmux.sock" has-session -t '=v2-queue' 2>/dev/null; do sleep 15; done
test -f logs/v2-verified-010000.json
PYTHONPATH="$PWD" python v2src/v2_score.py dev-10000
for step in 7500 8750 3750; do
    DRIVEARM_DEV_PROBE=1 bash v2stage.sh "dev-$step"
done
