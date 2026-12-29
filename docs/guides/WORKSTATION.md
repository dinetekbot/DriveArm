# Private Linux GPU workstation

> Historical commands for retired experiments use [the original checkout](https://github.com/dinetekbot/DriveArm/tree/3ddc38b). For current commands, see the [launcher guide](../RUNNING.md).

This runbook assumes an owner-approved, persistent, private ~/drivearm21
directory on a standalone Linux machine. Use the actual approved location.
Keep the owner’s resource limits. Never override scheduler allocation or
run these steps if a different user is occupying the assigned GPU without
explicit sharing approval.

## Verify access first

Match the owner's current Tailscale IPv4 address with the online peer in
the active Fedora profile. Check the route and tailscale ping. Confirm SSH
port and login with the owner. For OpenSSH compare the host fingerprint
out of band before accepting it. Use a dedicated passphrase-protected
key and register only its public half. No agent forwarding.

After authenticated access, perform these read-only checks in the approved account.

```bash
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,used_memory --format=csv
nproc
free -h
df -h "$HOME"
python3 --version
command -v python3.11 uv tmux rsync ffmpeg
```

Confirm disk quota separately. Free VRAM at one instant does not grant
a reservation. Check driver support for CUDA 12.6 wheels, then verify
PyTorch on the allocated GPU during approved preflight.

## After separate transfer approval

On Fedora set TARGET to the verified user@host. Examples assume port 22
and an SSH identity already configured for this host. Use only a new
directory and stop on any error. Never sync the whole repository.

```bash
ssh -o StrictHostKeyChecking=yes -a "$TARGET" 'umask 077 && mkdir ~/drivearm21' &&
rsync -rt -e 'ssh -a -o StrictHostKeyChecking=yes' src/workstation.py workstation-session.sh requirements/requirements-colab.txt \
  src/train_colab.py src/recovery.py src/drivearm_policy.py src/policy_data.py src/benchmark_smolvla.py \
  src/fetch_smolvla.py outputs/DriveArm-Dataset.zip "$TARGET:drivearm21/"
```

For approved recovery, copy a trusted full resume-*.zip into the private
drivearm21/recovery/ directory. A policy export lacks optimizer and scheduler
state. Verify archive checksums at both ends with sha256sum. Use a separate
directory per run. Do not combine runs.

## After remote installation and download approval

Use existing uv and Python 3.11. Stop if prerequisites are missing.
Do not install system packages.

```bash
cd ~/drivearm21
umask 077
uv venv --no-python-downloads --python 3.11 .venv
uv pip install --python .venv/bin/python --torch-backend cu126 -r requirements/requirements-colab.txt \
  torch==2.9.1+cu126 torchvision==0.24.1+cu126
uv pip check --python .venv/bin/python
```

## Only during an authorized GPU window

From ~/drivearm21 run `sh workstation-session.sh`. This opens or reattaches an idle project shell.
Inside the session set GPU to the assigned full GPU UUID. Run one stage
at a time. Prepare downloads the pinned public weights and benchmarks
CUDA. Smoke performs a disposable optimizer update and requires training
permission too. Check peak memory and remaining reservation before continuing.

```bash
.venv/bin/python src/workstation.py prepare --gpu "$GPU"
.venv/bin/python src/workstation.py smoke --gpu "$GPU"
.venv/bin/python src/workstation.py resume --gpu "$GPU"
.venv/bin/python src/workstation.py export --gpu "$GPU"
```

Use new in place of resume only with explicit approval to start from zero.
Keep the original batch 4, seed 21, FP32, 50-target chunks and 5,000 total
steps. Each resume stops after one checkpoint at the next multiple of 250.
A step 1500 recovery should reach 1750. Allow time for archive verification.
Detach with Ctrl+B then D. Reconnect with `sh ~/drivearm21/workstation-session.sh`.
A reboot or logout policy killing user processes still requires resume.
Check recovery/training.log and the two latest managed recovery ZIPs.
These copies share a disk. For independent backup, after retrieval approval
run on Fedora between segments.

```bash
umask 077
mkdir -p outputs/gpu-backups
rsync -rt -e 'ssh -a -o StrictHostKeyChecking=yes' --include='resume-*.zip' \
  --include=training.log --exclude='*' "$TARGET:drivearm21/recovery/" outputs/gpu-backups/
rsync -rt -e 'ssh -a -o StrictHostKeyChecking=yes' "$TARGET:drivearm21/DriveArm-policy.zip" outputs/gpu-backups/
```

Compare checksums before relying on backups. Follow TRAINING.md for the
existing paused-physics deployment using the exported policy ZIP.
