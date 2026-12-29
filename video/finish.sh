#!/usr/bin/env bash
# Assemble only. Reuse the rendered studio, existing narration mix and recorded simulation.
set -euo pipefail
cd "$(dirname "$0")"
for ((i=0;i<1146;i++)); do
    printf -v frame 'build/frames/%04d.jpg' "$i"
    [[ -s "$frame" ]] || { echo "Missing $frame"; exit 1; }
done
nice -n 12 ffmpeg -v error -xerror -y -filter_complex_threads 2 \
    -threads 2 -framerate 30 -start_number 0 -i 'build/frames/%04d.jpg' \
    -ss 3 -threads 2 -i ../outputs/film7500/49.mp4 -i build/intro.wav \
    -filter_complex "[0:v]scale=1920:1080:out_range=tv,format=yuv420p,setsar=1,tpad=stop_mode=clone:stop=204[base];
    [1:v]crop=796:554:18:76,scale=920:640:flags=lanczos,setsar=1,fps=30,format=yuva420p,fade=in:st=0:d=0.85:alpha=1,setpts=PTS+37.55/TB[sim];
    [base][sim]overlay=x=926:y=220:eof_action=pass[v]" \
    -map '[v]' -map 2:a -t 45 -c:v libx264 -threads 3 -preset veryfast -crf 17 -pix_fmt yuv420p \
    -c:a aac -b:a 192k -ar 48000 -ac 2 -movflags +faststart build/intro-final.mp4
mv build/intro-final.mp4 preview/intro.mp4
# Browser fallback for systems without AAC support
nice -n 14 ffmpeg -v error -y -threads 2 -i preview/intro.mp4 -vf scale=960:540 \
    -c:v libvpx -deadline realtime -cpu-used 6 -threads 2 -b:v 1350k -c:a libopus -b:a 128k preview/intro.webm
