# Training SmolVLA for DriveArm

> Historical commands for retired experiments use [the original checkout](https://github.com/dinetekbot/DriveArm/tree/3ddc38b). For current commands, see the [launcher guide](../RUNNING.md).

## Train on your own demonstrations

Use Linux x86-64, Python 3.11 and one CUDA GPU. Run the commands from the repository root. If you already ran [setup](../RUNNING.md#launcher) with CUDA, use its .venv-fresh environment. To train an existing LeRobot dataset on a separate GPU machine, install the same pinned stack with uv and FFmpeg available. This path needs neither the private V2 checkpoint nor the scene.

```bash
backend=$(python3.11 src/deployment.py cuda) &&
uv venv --python 3.11 .venv-fresh &&
uv pip install --python .venv-fresh/bin/python --torch-backend "$backend" \
  -r requirements/requirements-colab.txt "torch==2.9.1+$backend" "torchvision==0.24.1+$backend" mujoco==4.1.0
```

### Prepare a training split

The Train menu takes an existing LeRobot dataset directory. For circuit drives from the Record menu, use the [circuit validation and V3 training workflow](V3_COLLECTION.md). The single-episode example below uses the separate practice recorder.

If you have a DriveArm LeRobot v3 training split, point `--dataset` at the directory containing `meta/info.json` and `data/`. Otherwise, start with one [webcam demonstration](FINGER.md) on a machine with the scene and the full local setup. Drive continuously for at least 5 seconds (50 frames) with valid tracking and varied steering. Use the default road. Set `episode` to the actual file printed when you save.

```bash
./demo.sh human --record
episode=outputs/finger/drive-REPLACE_WITH_YOUR_TIMESTAMP.npz
.venv-human/bin/python src/drive.py --replay "$episode"
.venv-fresh/bin/python src/human_dataset.py --source "$episode" --output outputs/my-dataset
```

The replay creates direct and corrected motor labels. The exporter validates them against the simulation. Use a new output directory. One episode is enough to check the file format and too little to assess generalization. For a larger collection, see [course collection and splits](COURSES.md) and [the feature contract](LEARNING.md#frame-contract). Keep evaluation routes out of the training split.

### Check, then train

```bash
.venv-fresh/bin/python src/train.py --check --dataset outputs/my-dataset
.venv-fresh/bin/python src/fetch_smolvla.py
sha256sum -c docs/tokenizer.sha256
.venv-fresh/bin/python src/train.py --dataset outputs/my-dataset --output outputs/my-policy
```

The CPU-compatible check validates the 10 Hz training split, camera, task, episode boundaries, six-joint order and normalization statistics. Stop on any failure. The downloader retrieves the pinned public base model and backbone configuration. The trainer verifies the base weight digest and uses a private FP32 configuration copy.

[src/train.py](../../src/train.py) accepts local paths, including absolute paths. Choose a new output directory. It runs the existing [LeRobot training pipeline](../../src/train_colab.py) with batch size four, seed 21 and 5,000 updates. The final checkpoint goes under `outputs/my-policy/run/checkpoints/last/pretrained_model`. Only the final step is saved. No model is uploaded and the demo keeps using frozen V2-7500. The new entry point has not completed an end-to-end GPU training run.

This is a new fine-tuning experiment. To reproduce the original balanced 84-episode V2 protocol, see [the historical GPU layout](../RUNNING.md#original-v2-gpu-layout) and [V2 training protocol](V2_EXPERIMENT.md). The original `bash v2stage.sh new` expects a staged v2src tree, fixed dataset counts, evaluation locks and workstation resource guards.

## First SmolVLA experiment · Issue 21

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
4. In section 7 set `USE_DRIVE=True` only if you authorize Drive access.
   Approve Google's prompt and use a private, dedicated folder. The original
   default was My Drive/drivearm-21. Section 8 requires typing TRAIN.
5. Follow the recovery instructions below. For a saved policy alone, run
   sections 1–4, 7 and 9. Download the ZIP before deleting the runtime.

## Free Kaggle alternative

Use [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) with a signed-in
[phone-verified account](https://www.kaggle.com/product-feedback/268333).
[GPU guidance](https://www.kaggle.com/docs/efficient-gpu-usage) lists a weekly
quota of about 30 GPU hours, sometimes higher. Check the live account quota and
accelerator picker. Capacity, GPU model and remaining personal time are unverified.
Allow up to 12 hours per GPU session and 20 GB of saved output. Budget for a
shorter run. Do not purchase capacity or activate a paid subscription.

1. Import outputs/DriveArm-Kaggle.ipynb into a **private** notebook.
   If you authorize sharing the data with Kaggle, attach the original
   DriveArm-Dataset.zip as a private input. Keep the recovery input private too.
   The loader checks both the ZIP and Kaggle's automatically extracted form.
   If detection is ambiguous, set DATASET to the directory containing data/
   and meta/ under /kaggle/input.
2. Enable Internet for public dependency and weight downloads. Select a free
   GPU such as T4 if available. The notebook uses only device 0 on dual GPUs.
   Enable [Files only persistence](https://www.kaggle.com/discussions/product-feedback/355440)
   before starting. Set FILES_PERSISTENCE_CONFIRMED=True after verifying it.
   This is a manual confirmation. The write probe cannot verify future retention.
3. Run interactively in order. Set CONFIRM to TRAIN only for a session you
   authorize. Do not use Save & Run All for backup because it starts another run.
   Scratch files in /tmp are disposable. Download recovery ZIPs and training.log
   from /kaggle/working/drivearm-21 after each segment. Session persistence can
   fail on abrupt termination. Keep an independent private copy.

## Recover, pause and export early

First look for resume-001500.zip, resume-001000.zip or resume-000500.zip
in the previous Drive folder or downloads. The old notebook defaulted to
ephemeral storage. A printed step alone cannot reconstruct weights. A policy
ZIP supports deployment but lacks training state.

- Both notebooks default to MODE="resume". Use the same batch size and the
  unchanged dataset. Section 7 accepts RESUME_FROM pointing at a trusted ZIP
  or an extracted checkpoint directory with pretrained_model and training_state.
  Otherwise the largest saved step in the run folder wins. Cross-host tokenizer
  paths are fixed in a temporary copy. Only select MODE="new" for an intentional
  restart in an empty run folder with a fresh runtime.
- Section 8 sets SAVE_EVERY=250 for both new and resumed runs. The next
  multiple is the save point. SAVES=1 pauses after one verified save.
  From 1,500 expect 1,750. Check the file and download it before continuing.
  Clear the explicit import path and use resume on subsequent runs. Increase
  SAVES for longer sessions or set 0 for uninterrupted training to 5,000.
  Pausing keeps the full scheduler horizon. Exact shuffled order can change.
- Live output appends to training.log in the authorized folder. A save
  includes weights, processors, optimizer, scheduler, RNG, step and config.
  Partial files are excluded from recovery. Archives pass ZIP integrity checks
  before rotation. The two newest managed saves are retained. Pre-existing
  unmanaged files are preserved. Allow roughly 2.5 GiB per recovery ZIP
  plus temporary space for a third, and 1.7 GiB for a deployment archive.
- Run section 9 after any completed save. Set EXPORT_FROM to choose a specific
  checkpoint or leave blank for the latest. It checks five training observations
  and produces DriveArm-policy.zip. A new training run is unnecessary.
  With the original tokenizer in outputs/smolvlm-config and the dataset on the
  laptop, the same export works without any GPU. From the project root run

```bash
HF_HOME=$PWD/outputs/hf-cache outputs/learning-env/bin/python src/train_colab.py check \
    --cpu --resume "$HOME/Downloads/resume-001500.zip"
```

Keep a separate copy of any earlier DriveArm-policy.zip before exporting again.
Use the existing deployment procedure below.

## Cyberwave feasibility

[Pricing](https://cyberwave.com/pricing) lists training and inference at 0.05
credits per minute. The [SmolVLA guide](https://docs.cyberwave.com/feature-reference/ml-models/smolvla-training)
describes managed training. The December 19 read-only SDK catalog returned
170 entries. Both SmolVLA variants were cloud-compatible and marked
is_trainable=False. The trainable cloud choices were π0, π0.5 and OpenVLA-OFT.
No supported way to run this exact Python trainer and restore its optimizer
archive was verified. Confirm custom execution, pricing and checkpoint import
with Cyberwave before considering a job. No data was sent for training.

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
MUJOCO_GL=egl outputs/learning-env/bin/python src/drive_policy.py \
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
outputs/learning-env/bin/python src/package_training.py
outputs/learning-env/bin/python -m unittest -v tests.test_training tests.test_recovery tests.test_human_dataset
```

Local checks used the pretrained base, never a trained DriveArm policy.
A disposable one-step CPU run at batch 1 produced loss 0.120736 and gradient
norm 3.67. No optimized weights were retained. A portable base checkpoint
test ran two physical ticks in 23.83 s wall time, with 0.20 s simulation time,
zero teaching torque and measured final wheel angle 0.0386 rad. That checks
wiring only. CPU tests covered processor round trips, padding, invalid actions,
checkpoint configuration and recovery of a tiny optimizer fixture. CUDA,
real Drive persistence and full-session recovery still require a Colab run.
