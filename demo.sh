#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
die(){ echo "$*" >&2; exit 1; }
source ./scripts/device.sh
if [[ ${1:-} == doctor ]]; then
 py=.venv-fresh/bin/python
 [[ -x $py ]] || py=python3.11
 exec "$py" src/deployment.py doctor
fi
archive=outputs/cw-policy/backup/drivearm-v2-7500.tar.gz
menu(){
 cat <<'MENU'
DriveArm
  1  Live inference — watch the robot drive
  2  Record — teach the robot with your webcam
  3  Train — fine-tune a policy on your dataset
MENU
}
if (($#==0)); then
 menu
 read -rp "Choose 1–3 or Q to quit: " choice
 case "$choice" in
  1) set -- live;;
  2) set -- record;;
  3) set -- train;;
  q|Q|0) exit 0;;
  *) die "Choose 1, 2 or 3.";;
 esac
fi
if [[ $1 == live ]]; then
 shift
 if (($#==0)); then
   cat <<'MENU'
Choose a road for live inference
  1  Left turn     8 m
  2  Right turn    8 m
  3  Training S   15 m — successive turns
  4  Long Weave   30 m — alternating bends
MENU
   read -rp "Choose 1–4 or Q to quit: " road
   case "$road" in
    1) set -- left;; 2) set -- right;; 3) set -- training-s;; 4) set -- long-weave;;
    q|Q|0) exit 0;;
    *) die "Choose 1, 2, 3 or 4.";;
   esac
 fi
 case "$1" in left|right|training-s|long-weave) ;; *) die "Run ./demo.sh live to choose a road.";; esac
fi
case "$1" in
 train)
   shift
   if (($#==0)); then
     echo "Training needs a CUDA GPU, the base model and a prepared LeRobot dataset."
     echo "See docs/guides/TRAINING.md. Raw recordings must be converted first."
     read -erp "Dataset directory (Enter to cancel): " dataset
     [[ -n $dataset ]] || exit 0
     [[ -f $dataset/meta/info.json && -d $dataset/data ]] || die "Choose a prepared LeRobot dataset. See docs/guides/TRAINING.md."
     read -erp "New output directory (Enter to cancel): " output
     [[ -n $output ]] || exit 0
     set -- --dataset "$dataset" --output "$output"
   fi
   [[ -x .venv-fresh/bin/python ]] || die "Run ./setup.sh fresh first. See docs/guides/TRAINING.md."
   exec .venv-fresh/bin/python src/train.py "$@";;
 training-s) shift; set -- fresh v2-easy "$@";;
 long-weave) shift; set -- fresh v2-normal "$@";;
 left|right|easy|normal|hard|v2-easy|v2-normal|v2-hard|demo-easy|demo-normal|demo-hard) set -- fresh "$@";;
 -h|--help) menu; echo "Run ./demo.sh live [left|right|training-s|long-weave], ./demo.sh record or ./demo.sh train. Advanced commands: docs/RUNNING.md"; exit 0;;
esac
mode=$1
shift
envname=$mode
case "$mode" in
 smoke) envname=fresh;;
 map) envname=replay;;
 record) exec ./scripts/record_v3.sh "$@";;
 replay|human|preview|fresh|cyberwave|worker) ;;
 *) die "Run ./demo.sh --help to see the available demos.";;
esac
if [[ $mode == preview && -x .venv-fresh/bin/python ]] && grep -qsx ready .venv-fresh/drivearm-ready; then
 envname=fresh
fi
py=.venv-$envname/bin/python

export MUJOCO_GL=${MUJOCO_GL:-egl} OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
policy=outputs/cw-policy/backup/policy
case "$mode" in
 map|preview|fresh|smoke)
 (($# <= 1)) || die "Choose one circuit per run."
 level=${1:-easy}
 case "$level" in left|right|easy|normal|hard|v2-easy|v2-normal|v2-hard|demo-easy|demo-normal|demo-hard) ;; *) die "Run ./demo.sh live to choose a road.";; esac
 config=circuits/$level.json
 echo "$(cat circuits/$level.sha256)  $config" | sha256sum -c -
 ;;
esac
if [[ $mode == cyberwave || $mode == worker ]]; then
 [[ -n ${DRIVEARM_SESSION:-} ]] || die "Configure your simulation session per docs/CYBERWAVE_LOOP.md."
fi
if [[ ! -x $py ]] || ! grep -qsx ready ".venv-$envname/drivearm-ready"; then
 if [[ $envname != replay ]]; then
   if ! python3.11 src/release_assets.py "$envname" --check; then
     if [[ -f $archive.partial && -f outputs/cw-policy/private-import.json && ( $mode == fresh || $mode == worker ) ]]; then
       echo "Private download incomplete. If stopped, resume with .venv/bin/python src/cw_recover.py fetch" >&2
     fi
     exit 1
   fi
 fi
 echo "Preparing $envname for first use..."
 ./setup.sh "$envname"
fi
case "$mode" in
 replay|map)
 sha256sum --quiet -c docs/replay.sha256
 if [[ $mode == replay ]]; then
   echo "Recorded V2-7500 weave at 2x. No fresh inference."
   media=docs/readme/weave.gif
 else
   echo "Static circuit preview. No measured lap."
   media=docs/circuits/$level.jpg
 fi
 echo "$PWD/$media"
 if [[ -n ${DISPLAY:-}${WAYLAND_DISPLAY:-} && ${DRIVEARM_HEADLESS:-0} != 1 ]]; then
   exec "$py" -I -m webbrowser -t "file://$PWD/$media"
 fi;;
 preview) exec "$py" src/challenge.py "$config" --views "outputs/$level-views.jpg";;
 smoke)
   exec "$py" src/challenge.py "$config" --evaluate "$policy" --device "$device" --smoke;;
 fresh)
   out="outputs/$level-$(date +%s)"
   name=$(python3.11 -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$config")
   echo "Starting live V2-7500 on $name. Physics pauses during inference."
   view=()
   telemetry=$(python3.11 src/cw_config.py)
   if [[ $telemetry == on ]]; then
     if [[ ! -x .venv-cyberwave/bin/python ]] || ! grep -qsx ready .venv-cyberwave/drivearm-ready; then
       ./setup.sh cyberwave
     fi
     echo "Cyberwave monitoring enabled. Sending simulated road video and measured joint states."
     view+=(--telemetry)
   fi
   if [[ -n ${DISPLAY:-}${WAYLAND_DISPLAY:-} && ${DRIVEARM_HEADLESS:-0} != 1 ]]; then
     if [[ ! -x .venv-human/bin/python ]]; then
       echo "Preparing the desktop viewer..."
       ./setup.sh human
     fi
     view+=(--viewer-python .venv-human/bin/python)
     echo "Live view enabled. Press Q or Esc in the window to stop after the current operation."
   else
     echo "Headless mode. No desktop window will open."
   fi
   echo "Video preview after the drive: $PWD/$out/lap.mp4"
   exec "$py" src/challenge.py "$config" --evaluate "$policy" --device "$device" --out "$out" "${view[@]}";;
 human) exec "$py" src/drive.py "$@";;
 cyberwave|worker)
 if [[ $mode == worker ]]; then exec "$py" src/cw_loop.py worker policy --device "$device" --policy "$policy" --ticks 3; fi
 exec "$py" src/cw_loop.py runtime policy --ticks 3;;
esac
