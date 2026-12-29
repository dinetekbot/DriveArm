#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
if [[ ${1:-} != --mix-only ]]; then nice -n 12 python part2.py; fi
ffmpeg -v error -y -filter_complex_threads 1 -i build/part2.mp4 \
  -i audio/music-55s-a80ad284b48e.wav -i audio/music-45s-e9ca41105ff1.wav \
  -filter_complex '[2:a]asplit[one][two];[one]atrim=end=42[first];[two]atrim=start=12:end=27,asetpts=PTS-STARTPTS[next];[first][next]acrossfade=d=2,afade=t=in:d=0.6,afade=t=out:st=53:d=2,volume=-8dB[bed];[1:a]highpass=f=75,volume=18dB,acompressor=threshold=0.24:ratio=2.4:attack=6:release=95:makeup=1.36[voice];[voice][bed]amix=inputs=2:normalize=0,alimiter=limit=0.78:level=0:latency=1[mix]' \
  -map 0:v -map '[mix]' -c:v copy -c:a aac -b:a 192k -ar 48000 -t 55 -movflags +faststart preview/part2.mp4
