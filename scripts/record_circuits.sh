#!/usr/bin/env bash
set -euo pipefail
origin=$PWD
cd "$(dirname "$0")/.."
source ./scripts/device.sh
batch=
dry=0
levels=()
while (($#)); do
    case "$1" in
        easy|normal|hard|v2-easy|v2-normal|v2-hard|demo-easy|demo-normal|demo-hard) levels+=("$1");;
        --dry-run) dry=1;;
        --resume) batch=${2:?Specify a recording directory}; shift
            [[ $batch = /* ]] || batch=$origin/$batch;;
        -h|--help)
            echo "Usage: ./scripts/record_circuits.sh [--device auto|cpu|cuda] [--dry-run] [--resume DIR] [easy normal hard]"
            echo "Use v2- for the new routes or demo- for the earlier alternatives. Default: record all three live attempts headlessly. Resume skips finalized attempts, including failed laps."
            exit 0;;
        *) echo "Unknown argument $1. See --help." >&2; exit 2;;
    esac
    shift
done
if ((! ${#levels[@]})); then levels=(easy normal hard); fi
py=.venv-fresh/bin/python
policy=outputs/cw-policy/backup/policy
[[ -x $py && -s $policy/model.safetensors ]] || { echo "Run ./setup.sh first." >&2; exit 1; }
for tool in ffmpeg flock; do command -v "$tool" >/dev/null || { echo "Missing $tool"; exit 1; }; done
if [[ $batch ]]; then
    [[ -f $batch/.drivearm ]] || { echo "Expected a DriveArm recording directory"; exit 2; }
elif ((!dry)); then
    mkdir -p outputs/recordings
    batch=$(mktemp -d "outputs/recordings/$(date +%Y%m%d-%H%M%S)-XXXXXX")
    touch "$batch/.drivearm"
fi
if ((!dry)); then
    exec 9>"$batch/.lock"
    flock -n 9 || { echo "Batch already running"; exit 1; }
    printf 'Resume with ./scripts/record_circuits.sh --device %s --resume %q\n' "$device" "$batch"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=${MUJOCO_GL:-egl} DRIVEARM_HEADLESS=1 PYTHONUNBUFFERED=1
if [[ $device != cuda ]]; then echo "CPU inference can take hours per circuit. Monitor laptop temperatures."; fi
for level in "${levels[@]}"; do
    if [[ $batch && -s $batch/$level.done ]]; then
        echo "Skipping $level, saved in $(cat "$batch/$level.done")"
        continue
    fi
    echo "Live V2-7500 attempt on $level ($device)"
    if ((dry)); then continue; fi
    dir=$(mktemp -d "$batch/$level-XXXXXX")
    out=$dir/run
    cp circuits/"$level".{json,sha256} "$dir/"
    nice -n 10 "$py" src/challenge.py "circuits/$level.json" --evaluate "$policy" \
        --device "$device" --guarded --out "$out" 2>&1 | tee "$dir/run.log"
    status=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$out/result.json")
    case $status in
        resource-stop|user-stop) echo "Stopped. Kept partial attempt in $dir"; exit 1;;
        finish|off-road|timeout|physics-stop|target-limit) ;;
        *) echo "Unexpected status $status"; exit 1;;
    esac
    if [[ -s $out/actions.jsonl ]]; then
        ffmpeg -nostdin -v error -xerror -i "$out/lap.mp4" -an -c:v libx264 -threads 1 \
            -preset veryfast -crf 15 -pix_fmt yuv420p -movflags +faststart "$dir/$level.mp4"
    else
        echo "No recorded actions. No video available."
    fi
    echo "$level ended with $status in $dir"
    basename "$dir" > "$batch/$level.done"
done
