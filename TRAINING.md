# First SmolVLA experiment · [Issue 21](https://github.com/dinetekbot/DriveArm/issues/21)

The goal is a first physical steering trial. There are no independent evaluation
episodes. Do not interpret training loss or training-frame predictions as
generalization. No paid service, Cyberwave job or private upload is needed to
build the files. They live in the ignored outputs directory.

## Run on free Colab

1. Open [Colab](https://colab.research.google.com/) and choose File → Upload
   notebook → `outputs/DriveArm-Training.ipynb`. Keep the notebook private.
   Select Runtime → Change runtime type → a **free GPU**. Stop if prompted to pay.
   [Availability and session duration vary](https://research.google.com/colaboratory/faq.html).
2. Run cells in order. At section 3 select **only** `outputs/DriveArm-Dataset.zip`.
   This is the point where you send the private training images and measurements
   to Google. The ZIP SHA-256 must match the notebook. No credentials required.
3. Sections 4–6 verify data, download the [pinned base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6),
   benchmark GPU inference and run one disposable training update. Record GPU
   model, peak memory, median and p95. If the smoke test runs out of memory,
   reduce BATCH from 4 to 2 or 1 and repeat section 6. Start a new runtime
   if necessary. Do not start the main run if these checks fail.
4. Choose recovery in section 7. The default uses ephemeral runtime storage.
   For persistence, set USE_DRIVE to True **only if you authorize mounting
   Google Drive**, approve the Google prompt and choose a dedicated RUN_NAME.
   Section 8 asks you to type TRAIN. The trainer starts from pretrained weights
   again after the disposable update.
5. Section 9 checks the latest complete policy on five training frames,
   then downloads **DriveArm-policy.zip**. Allow the download to finish.
   If browser downloads fail, use the Files pane in /content/drivearm21.
   Disconnect and delete the runtime after preserving the desired files.

## Recovery

An official checkpoint is saved every 500 updates. Save time and Drive transfer
time count against the session. The first 499 steps have no recovery point.
A recovery ZIP includes model weights, both processors, training configuration,
optimizer, scheduler, RNG and step. Budget roughly 2.5 GiB per recovery ZIP
and 1.7 GiB for the policy, plus temporary space. The trainer rotates the
two newest local checkpoints and two Drive archives created in each invocation.
Archives from previous sessions remain. Interrupted copies have a partial suffix.

After a runtime loss repeat sections 1–7 with the same ZIP, batch size and
Drive folder. Set RESUME=True. Section 8 restores the most recent completed
archive and continues toward **5,000 total steps**. If the last archive
already reached 5,000, skip section 8 and run section 9. Recovery restores
training state but cannot guarantee the exact next shuffled batch.

Without Drive, interrupt only after a save has finished and use the optional
manual recovery cell while connected. In a new runtime use the Files pane
to upload your own resume ZIP to /content. Set MANUAL_ZIP to its full path
and RESUME=True in section 7. Sudden runtime loss without an external copy
loses local checkpoints. The smaller policy ZIP is for inference only.

## Training contract

The private ZIP preserves all five v3 files byte for byte at data/ and meta/.
There are 24 accepted human drives, 3,565 frames at 10 Hz and seven layouts.
The manifest, raw traces, rejected episodes, webcam, gestures and vehicle
state stay out. Use a future held-out root only for evaluation. Use training
checkpoint processors unchanged. Never fit normalization on evaluation data.

- RGB 200 × 320 maps from observation.images.road to observation.images.camera1.
  Only that view, measured state and the constant task enter inference.
  The visual processor pads and resizes to 512 × 512. Both state and action
  use training means and standard deviations in joint order _1 through _6.
- Each calibrated action is a six-dimensional absolute position in radians
  held over the next 100 ms. A prediction contains 50 actions over 5 seconds.
  We execute one and then observe again. The model internally pads vectors to
  32 dimensions. Its public output is six. No ALOHA or delta conversion.
- [Official LeRobot trainer](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/scripts/lerobot_train.py)
  owns the optimizer, updates, scheduler and checkpoint state. Our wrapper
  forwards the dataset action_is_pad mask under the actions_id_pad key read by
  [SmolVLA 0.4.4](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/modeling_smolvla.py).
  This zeros padded losses with the official reduction. It also logs throughput,
  ETA and CUDA memory and copies completed checkpoints when authorized.
- FP32, batch 4, seed 21, 5,000 steps, log every 25. AdamW peak learning
  rate 0.0001, 250 warmup steps and cosine decay to 0.0000025. At batch 4
  this is about 5.6 passes over the frame indices. Watch for overfitting.
- The vision and language backbone is frozen. The expert and trainable
  projections account for 99,880,992 of 450,046,176 parameters. FP32 weights,
  trainable gradients and two Adam moments require about 2.79 GiB before
  activations, allocations, workspace and CUDA context. The one-step test
  measures actual PyTorch peak allocation. No GPU capacity or speed is assumed.
  The notebook uses an isolated Python 3.11 environment with
  [PyTorch 2.9.1 CUDA 12.6](https://pytorch.org/get-started/previous-versions/)
  and requirements-colab.txt. Hub publishing and W&B are disabled.

## Local paused evaluation

Use the prepared learning environment and existing Cyberwave arm export
from [the dataset setup](LEARNING.md). Put the downloaded ZIP in outputs.
Use a fresh destination for each policy.

```bash
unzip -n outputs/DriveArm-policy.zip -d outputs/first-policy
MUJOCO_GL=egl outputs/learning-env/bin/python drive_policy.py \
    outputs/first-policy/DriveArm --road left --seed 0 --ticks 10
```

The simulation freezes for each prediction. Ten ticks mean one simulation
second. The console and outputs/policy-trace.json distinguish simulated time,
wall time, inference delays and missed 100 ms deadlines. The model receives
no lane geometry, future frames, finger input, speed or vehicle state.
The selected eval road only sets up the scene. The teacher stays disabled.
Only arm motors receive predictions. Measured handwheel rotation drives
the existing wheel geometry and rear drive uses the original ramp to
0.55 m/s. Invalid targets, loss of grasp or steering limit violations stop
the run. This is simulation only. The trace is a diagnostic, not a lane score.

## Rebuild and test

```bash
export HF_HOME=$PWD/outputs/hf-cache MUJOCO_GL=egl
outputs/learning-env/bin/python package_training.py
outputs/learning-env/bin/python -m unittest -v test_training test_human_dataset
```

Local checks used the pretrained base, never a trained DriveArm policy.
A disposable one-step CPU run at batch 1 produced loss 0.120736 and gradient
norm 3.67. No optimized weights were retained. A portable base checkpoint
test ran two physical ticks in 23.83 s wall time, with 0.20 s simulation time,
zero teaching torque and measured final wheel angle 0.0386 rad. That checks
wiring only. CPU tests covered processor round trips, padding, invalid actions,
checkpoint configuration and recovery of a tiny optimizer fixture. CUDA,
real Drive persistence and full-session recovery still require a Colab run.
