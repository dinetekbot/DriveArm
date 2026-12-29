#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
b=build/final
part=preview/Finale.mp4
full=preview/DriveArm-Final.mp4
duration() { ffprobe -v error -select_streams v -show_entries stream=duration -of csv=p=0 "$1"; }
mix() {
    local length fade
    length=$(duration "$b/visual.mp4")
    fade=$(awk -v n="$length" 'BEGIN{print n-2}')
    local -a extra=()
    local graph="[1:a]asplit[a][b];[a]atrim=end=43[c];[b]atrim=start=4,asetpts=PTS-STARTPTS[d];[c][d]acrossfade=d=3,atrim=end=$length,afade=t=in:d=1,afade=t=out:st=$fade:d=2,volume=-6dB[bed]"
    if [[ -f audio/finale-voice.wav ]]; then
        extra=(-i audio/finale-voice.wav)
        graph+=";[2:a]aresample=48000,highpass=f=70,loudnorm=I=-17:TP=-2:LRA=9,aresample=48000[voice];[bed]volume=-5dB[quiet];[quiet][voice]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.8:level=0:latency=1[mix]"
    else
        graph+=";[bed]anull[mix]"
    fi
    ffmpeg -y -v error -filter_complex_threads 1 -i "$b/visual.mp4" -i audio/music-45s-e9ca41105ff1.wav "${extra[@]}" \
      -filter_complex "$graph" -map 0:v -map '[mix]' -c:v copy -c:a aac -ar 48000 -ac 2 -b:a 224k -movflags +faststart "$part"
}
join() {
    local length
    length=$(duration "$part")
    awk -v n="$length" 'BEGIN{exit !(n<=75)}'
    # Skip AAC priming packets at the join. Retain all 3000 original video frames.
    printf "file '../../preview/DriveArm.mp4'\nduration 100\nfile '../../preview/Finale.mp4'\nduration %s\n" "$length" > "$b/join.txt"
    ffmpeg -y -v error -copyts -f concat -safe 0 -i "$b/join.txt" \
      -map 0:v -map 0:a -c copy -sn \
      -bsf:a "noise=drop='eq(pts,4798976)'" -movflags +faststart "$full"
    ffprobe -v error -show_entries stream=codec_name,start_time,duration,nb_frames -of compact "$full"
}
case ${1:-all} in
    preview) exec vlc --no-spu "$part" ;;
    render) nice -n 12 python finale.py; mix ;;
    mix) mix; join ;;
    full) join ;;
    all) nice -n 12 python finale.py; mix; join ;;
    *) echo "Usage: ./video/finale.sh [preview|render|mix|full|all]"; exit 2 ;;
esac
