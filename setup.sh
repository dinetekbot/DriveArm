#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=${MUJOCO_GL:-egl}
source ./scripts/device.sh
mode=${1:-all}
die(){ echo "$*" >&2; exit 1; }
case "$mode" in
 all|replay|human|preview|fresh|cyberwave|worker) ;;
 *) die "Usage: ./setup.sh [--device auto|cuda|cpu] [replay|preview|human|fresh|cyberwave|worker]";;
esac
command -v python3.11 >/dev/null || die "Install Python 3.11 with venv, then retry."
command -v sha256sum >/dev/null || die "Install GNU coreutils."
if [[ $mode == all ]]; then
 if [[ ! -e .env.drivearm ]]; then
   (umask 077; set -C; cat docs/drivearm.env.example > .env.drivearm)
 fi
 echo "1/5  Checking offline replay and maps"
 ./setup.sh replay
 echo "2/5  Preparing the SO-101 scene and frozen model"
 python3.11 src/release_assets.py fresh --check
 ./setup.sh fresh
 echo "3/5  Preparing webcam driving and recording"
 ./setup.sh human
 echo "4/5  Installing Cyberwave monitoring (no account connection)"
 ./setup.sh cyberwave
 echo "5/5  Checking cameras and one real V2-7500 prediction on Easy"
 py=.venv-fresh/bin/python
 for level in easy normal hard; do
   "$py" src/challenge.py "circuits/$level.json" --views "outputs/$level-views.jpg"
 done
 "$py" src/challenge.py circuits/easy.json --evaluate outputs/cw-policy/backup/policy --smoke --device "$device"
 echo "Local demos ready. Run ./demo.sh or ./demo.sh left"
 exit 0
fi
sha256sum --quiet -c docs/replay.sha256 || die "Restore original media from Git."
envdir=.venv-$mode
ready=$envdir/drivearm-ready
py=$envdir/bin/python
[[ -x $py ]] || python3.11 -m venv --without-pip "$envdir"
"$py" -I -c 'import sys; assert sys.version_info[:2]==(3,11) and sys.prefix!=sys.base_prefix'
echo pending > "$ready"
if [[ $mode == replay ]]; then
 echo ready > "$ready"
 echo "Offline replay and maps ready."
 exit
fi
[[ $(uname -sm) == 'Linux x86_64' ]] || die "Simulation setup targets Linux x86-64."
mkdir -p outputs
if [[ $mode == fresh || $mode == worker ]]; then
 backend=$(python3.11 src/deployment.py "$device")
 echo "Selected PyTorch wheel: $backend"
 command -v ffmpeg >/dev/null || die "Install FFmpeg and rerun setup."
 if ! command -v uv >/dev/null; then
   "$py" -m ensurepip >/dev/null
   "$py" -m pip install uv==0.13.7
   export PATH="$PWD/$envdir/bin:$PATH"
 fi
fi
"$py" src/release_assets.py "$mode"
if [[ $mode == fresh || $mode == worker ]]; then
 extra=()
 if [[ $mode == worker ]]; then extra+=('cyberwave[camera]==0.7.6' aiortc==1.16.0 av==16.1.0 paho-mqtt==2.2.0); fi
 uv pip install --python "$py" --torch-backend "$backend" -r requirements/requirements-colab.txt \
   "torch==2.9.1+$backend" "torchvision==0.24.1+$backend" mujoco==4.1.0 "${extra[@]}"
 uv pip check --python "$py"
 mkdir -p outputs/v2-logs
 cp -n docs/v2-verified-007500.json outputs/v2-logs/
 cmp docs/v2-verified-007500.json outputs/v2-logs/v2-verified-007500.json
 PYTHONPATH=src "$py" - <<'PY'
from fetch_smolvla import fetch, VLM, BACKBONE
from cw_recover import TOKEN_FILES
for name in TOKEN_FILES:
    fetch(VLM, BACKBONE, name)
PY
 sha256sum -c docs/tokenizer.sha256 || die "Check outputs/smolvlm-config against the pinned revision."
 "$py" src/cw_recover.py restore
 "$py" src/cw_recover.py verify
else
 "$py" -m ensurepip >/dev/null
 case "$mode" in
 preview) deps=(-r requirements.txt opencv-python-headless==4.14.0.94);;
 cyberwave) deps=(-r requirements/requirements-cyberwave.txt);;
 human) deps=(-r requirements/requirements-finger.txt)
 mkdir -p outputs/finger
 task=outputs/finger/hand_landmarker.task
 if [[ ! -f $task ]]; then
   curl -fLsS --retry 2 https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -o "$task.part"
   echo "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  $task.part" | sha256sum -c -
   mv "$task.part" "$task"
 fi
 echo "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  $task" | sha256sum -c -;;
 esac
 "$py" -m pip install "${deps[@]}"
 "$py" -m pip check
 if [[ $mode == human ]]; then
   PYTHONPATH=src "$py" -c 'import drive, mediapipe, cv2'
 fi
fi
if [[ $mode != worker ]]; then "$py" src/export_arm.py outputs/cw7.zip; fi
echo ready > "$ready"
echo "Environment ready for $mode."
