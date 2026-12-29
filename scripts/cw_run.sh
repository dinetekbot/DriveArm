#!/bin/bash
# Only stream stdout from a single bounded run on the already authorized host.
set -euo pipefail
: "${DRIVEARM_HOST:?Set the authorized SSH destination}"
: "${DRIVEARM_ROOT:?Set the dedicated remote DriveArm path}"
: "${DRIVEARM_SOCKET:?Set the authenticated SSH control socket}"
[[ "$DRIVEARM_ROOT" =~ ^/[a-zA-Z0-9_./-]+/DriveArm$ && "$DRIVEARM_ROOT" != *..* ]]
[[ "$DRIVEARM_HOST" != -* && -S "$DRIVEARM_SOCKET" ]]
unset CYBERWAVE_API_KEY
ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no -S "$DRIVEARM_SOCKET" "$DRIVEARM_HOST" \
    "cd '$DRIVEARM_ROOT' && test -f outputs/v2-selection.json && timeout 180 bash cw_drive.sh cw-drive"
