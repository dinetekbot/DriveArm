#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build/frames
for i in 1 2 3 4; do
  nice -n 15 node intro.mjs frames "$1" "$2" && exit 0
  sleep 4
done
exit 1
