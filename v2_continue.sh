#!/bin/bash
# Queue stages behind the first training segment, without overlapping workloads.
set -euo pipefail
source gpu-env.sh
export PYTHONPATH="$PWD/v2src:$PWD"
if [[ ${1:-} != after-dev ]]; then
while tmux -S "$PWD/.drivearm-tmux.sock" has-session -t '=v2-new' 2>/dev/null; do sleep 10; done
grep -qx 'completed new' logs/v2-stage.log
test -f logs/v2-verified-005000.json
bash v2stage.sh dev-5000
fi
python v2src/v2_score.py dev-5000
bash v2stage.sh resume
test -f logs/v2-verified-010000.json
bash v2stage.sh dev-10000
python v2src/v2_score.py dev-5000 dev-10000
