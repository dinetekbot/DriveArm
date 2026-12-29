#!/bin/bash
# Run from the Fedora project. No webcam unless explicitly choosing teach.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-help}" in
    replay)
        file=outputs/cw-integration/control.ndjson
        echo "62c3a43b148fc9e897a608374244980309b529fad1bcd99e397da2b379c8d28e  $file" | sha256sum -c -
        set -- --file "$file" --show
        ;;
    auto)
        if [[ -f outputs/cw-integration/connection.env ]]; then
            source outputs/cw-integration/connection.env
        fi
        ssh -S "${DRIVEARM_SOCKET:?Set SSH control path}" -O check "${DRIVEARM_HOST:?Set SSH destination}"
        set -- --remote --show
        ;;
    teach)
        export MUJOCO_GL=egl
        set -- --teach --show
        ;;
    *) echo "Use bash scripts/cw_demo.sh replay | auto | teach"; exit 2;;
esac
exec timeout 360 .venv/bin/python -u src/cw_monitor.py "$@"
