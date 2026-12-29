#!/bin/sh
# Run only in an approved private workstation directory. Opens an idle shell.
set -eu
umask 077
cd "$(dirname "$0")"
test -x .venv/bin/python || { echo "Missing project .venv" >&2; exit 1; }
# Use a project-specific socket. Do not inherit another tmux server's environment.
exec tmux -S "$PWD/.drivearm-tmux.sock" -f /dev/null new-session -A -s drivearm -c "$PWD"
