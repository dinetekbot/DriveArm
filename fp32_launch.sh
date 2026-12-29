#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source gpu-env.sh
case "${1:-}" in
    new|resume) ;;
    *) echo 'Specify new or resume'; exit 1 ;;
esac
exec tmux -S "$PWD/.drivearm-tmux.sock" -f /dev/null new-session -d -s drivearm -c "$PWD" \
  bash fp32_stages.sh "$1"
