# Human drive to LeRobot v3

Issue 17 uses the PR #16
human recording, not an expert or synthetic substitute. The environment, source,
export, weights and raw predictions stay off GitHub. A fresh clone needs the
original ignored recording and its two replay files in outputs/finger plus
the [SO-101 asset export](../STORY.md#prepare-the-arm-once). Existing
recordings remain untouched. The example is a training-format smoke test.
A single 15 s episode cannot support an independent generalization estimate.

## Reproduce locally

For a fresh setup run from the repository root on Linux x86-64, Python 3.11. Use a separate
environment for the CPU wheels and headless OpenCV. The driving GUI keeps
its own dependencies.

```bash
uv venv --python /usr/bin/python3 outputs/learning-env
source outputs/learning-env/bin/activate
UV_HTTP_TIMEOUT=600 uv pip install --torch-backend cpu -r requirements/requirements-learning.txt
uv pip check
export HF_HUB_OFFLINE=1 HF_HOME=$PWD/outputs/hf-cache
python src/human_dataset.py
python -m unittest -v tests.test_human_dataset
python src/fetch_smolvla.py
python src/benchmark_smolvla.py --threads 4 --count 10
python src/benchmark_smolvla.py --threads 8 --count 10
```

Only installation and the explicit public checkpoint fetch need internet.
The fetch uses HTTPS directly and pins both Hub revisions. The full policy
already includes backbone parameters. We fetch the SmolVLM configuration
and tokenizer without downloading another set of backbone weights.
The benchmark verifies the SHA-256 of the checkpoint and requires a strict
parameter load. No training, controller or simulator runs in the benchmark.

The default export is outputs/lerobot/human15. Reuse the tests to validate
an existing copy. For a fresh export choose an unused directory. To inspect
the alternative labels separately run

```bash
python src/human_dataset.py --labels direct --output outputs/lerobot/human15-direct
```

Never concatenate or split the two representations as independent drives.
Both use identical human observations. Keep the validation JSON alongside
the dataset, outside its root. It contains file hashes and physical replay
errors. Recreate missing replay sidecars with the [PR #16 replay command](FINGER.md)
using the original drive-1797592481328213084.npz recording.

## Frame contract

Each training row i corresponds to physics index j = 50i. The simulation
runs at 500 Hz. Before applying an input, the road camera and measured robot
pose are sampled at j. The target applies over [j, j+50). There are 150
observations at 0.0 through 14.9 s and 7,501 physical states including
15.0 s. The final state supplies the last future label. There is no fabricated
hold action. Each motor command is constant across all 50 steps.

| Feature | Contents |
|---|---|
| observation.images.road | Original RGB uint8 HWC 200 × 320 × 3, lossless image feature, decoded as float32 CHW in [0,1] |
| observation.state | Six measured passive arm angles in radians at j |
| action | Six active position targets in radians for the next 100 ms |
| task | Fixed driving instruction, no upcoming maneuver information |

Joint order is _1 to _6 throughout. A six-dimensional vector preserves the
tested servo interface without claiming all six outputs are necessary. The
writer adds only standard frame, timestamp, episode, task and global indices.
No finger data, wheel angle, speed, vehicle pose, future frame, motor effort
or active replay pose is a policy input. Velocity remains in the raw file.
Raw teaching ctrl would be invalid supervision because every arm servo was off.

**Direct labels** use measured passive q[j+50]. **Corrected labels** use the
commands from an independent active reproduction of that same trajectory.
PR #14 corrects only the shoulder twice using offline wheel tracking error.
The converter checks the stored commands against fresh reconstruction. The
original human view and measured pose remain paired with the corresponding
interval. These labels approximate the command required from the demonstrated
state. They were executed from a slightly different active state. This
distinction matters when interpreting replay as evidence.

Future states and full-episode errors are used only to build targets offline.
Split future collections by whole human drive and road before fitting statistics
or sharing any calibration. Keep related replays in the same split. Use
training-only normalization for evaluation. The observed fifth-joint standard
deviation is about 7.2e-6 rad. Even a small sensor offset can become a large
normalized change. Check this channel again with more drives before training.

## Cyberwave compatibility

Read-only SDK 0.7.6 queries on 2026-12-18 returned 170 visible catalog rows.
Both lerobot/models/smolvla and lerobot/models/smolvla-openarm were marked
cloud compatible but is_trainable=False. The trainable-only query returned
seven entries, including cloud π0, π0.5 and OpenVLA-OFT plus four locomotion
policies. This conflicts with the [SmolVLA training guide](https://docs.cyberwave.com/feature-reference/ml-models/smolvla-training),
which describes a trainable SmolVLA option. Confirm current workspace availability
with Cyberwave before budgeting a run. No cloud training was requested.

The [import guide](https://docs.cyberwave.com/feature-reference/datasets/import)
lists LeRobot v3 (lerobot3) via ZIP or Hugging Face. Preserve meta/ and data/
at archive root. The guide's ZIP example mentions episodes.jsonl while
[official v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) uses
Parquet episode metadata. Validate ingestion and the embedded image channel
in the platform before paying for training. Do not fabricate legacy metadata.
Map road to primary and explicitly select 10 FPS in place of the documented
30 FPS default. Verify six absolute radian targets and the original joint order.
The local [SmolVLA](https://huggingface.co/docs/lerobot/smolvla) mapping uses
camera1. [OpenVLA-OFT](https://docs.cyberwave.com/feature-reference/ml-models/openvla-oft-training)
uses RLDS. The alternative policies have separate contracts and were not
evaluated. A local pipeline pass does not establish cloud acceptance.

## Physical replay results

Both exports passed full readback and active MuJoCo replay. The comparison
below uses the decoded float32 targets and the recorded propulsion schedule.
Lag is the best temporal alignment of the wheel traces.

| Label | Wheel mean absolute error | Lag | Peak XY error | Final XY error | Peak arm torque |
|---|---:|---:|---:|---:|---:|
| Future positions | 0.008676 rad | 68 ms | 44.29 mm | 43.83 mm | 1.92 Nm |
| Calibrated | 0.002512 rad | 4 ms | 3.12 mm | 1.38 mm | 2.40 Nm |

Choose calibrated targets for the first experiment. They reduced wheel
error by 71% and peak drift by 93% on this drive. Check the higher peak
torque on subsequent drives. Both runs had zero joint limit violations,
zero teaching torque and under 0.012 mm maximum grasp separation.

The four dataset tests cover original file identity, malformed input,
frame and normalization checks, physical replay and correct end padding
for 50-action chunks. Use action_is_pad to mask padded steps in a future
loss. The 13 driving, teaching and vehicle regression tests run separately.

```bash
outputs/finger/venv/bin/python -m unittest tests.test_drive tests.test_teaching tests.test_vehicle
MUJOCO_GL=egl outputs/finger/venv/bin/python src/drive.py --speed 0.55 --record
```

Speed is configurable for new drives up to 0.60 m/s. It defaults to
0.45 m/s. Record speed variations separately because the policy inputs
omit speed and the original episode covers only one cruise setting.

## SmolVLA CPU feasibility

Fedora, Intel Core i7-1255U, PyTorch 2.9.1+cpu, FP32, batch one, one
interop thread. Each process loads the pinned pretrained base checkpoint,
runs one cold prediction, then ten fresh predictions evenly spaced over
the drive. Each call uses one road view, normalized measured state and
tokenized fixed task. Timing includes preprocessing, ten flow steps and
action denormalization. Frames are already decoded. Disk access, simulation
and rendering are excluded. Each result must be finite with shape (1,50,6).
No predicted commands are sent to the car. The process peak includes model
loading and all runtime libraries. Raw samples and memory readings are
saved in outputs/smolvla-{4,8}cpu.json.

| Threads | Cold | Median | Sample p95 | Peak RSS | Missed 100 ms |
|---|---:|---:|---:|---:|---:|
| 4 | 5.827 s | 5.626 s | 5.861 s | 2553 MiB | 10/10 |
| 8 | 4.215 s | 4.415 s | 5.030 s | 2595 MiB | 10/10 |

[Measured samples and replay metrics](../../reports/17/) cover one machine and a
small sample. The 450,046,176 parameter policy fits in memory for inference.
The best median is 44 times the 100 ms control period. At 0.45 m/s the car
could travel about 1.99 m before the first response. Queuing 50 actions at
10 Hz covers five seconds of open-loop motion and gives no fresh visual
feedback during that interval. The eight-thread p95 even exceeds that horizon.

**Decision** — Keep SmolVLA for offline evaluation or a simulation that
pauses during inference. Defer a training run aimed at live laptop control.
First measure fresh predictions on the intended accelerated inference host,
including transfer latency if remote. Collect independent human drives for
validation. This experiment establishes neither driving accuracy nor training
memory requirements. No models were trained and no credits were spent.
