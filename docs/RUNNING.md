# Reviewer setup

[Engineering index](README.md) · [Inputs, provenance and SHA-256](artifacts.md)

Run commands from the project root. The reference system used Linux x86-64, Python 3.11 and MuJoCo 4.1.0. Use separate environments for the desktop, SDK and learning stacks. Direct dependencies are pinned, transitive packages and system libraries are not fully locked. Use a fresh directory for each experiment. Do not start by running all scripts or enabling a controller.

## Launcher

After publication, clone with `git clone https://github.com/dinetekbot/DriveArm.git` and `cd DriveArm`. Until then use an authorized checkout. Run `./setup.sh` once, then `./demo.sh`. The default setup installs local live inference, replay, circuit previews and webcam recording. It verifies the scene, model and tokenizer, renders three static views and checks one Easy prediction with physics. A completed check covers 0.1 seconds of simulation. It does not score a lap or activate your webcam. The optional account-connected bridge and GPU training have separate setups.

Use a single mode below for a smaller install. Direct demo commands still prepare missing environments on first use.

**For live inference**, install curl, FFmpeg and EGL (setup installs uv in the isolated environment if missing), leave at least 7 GiB free for restore in addition to the dependencies, and supply both authorized files. See [checksums and availability](artifacts.md).

- `outputs/cw7.zip` contains the SO-101 scene.
- `outputs/cw-policy/backup/drivearm-v2-7500.tar.gz` contains the frozen model.

Distribution is approved. Public links are pending. The [release URL file](release-urls.json) currently has no entries. Once configured, the launcher can download missing files using curl and resume interrupted transfers when you rerun the same command. It checks exact sizes and SHA-256 before installation. No Cyberwave login or private recovery script is used by the public download path.

Without those files, use `./demo.sh replay` or `./demo.sh map easy`. Neither runs inference. CPU lap time is unmeasured. Historical RTX A6000 inference took 109.1 ms per prediction at the median.

| Optional setup | Run | What happens |
|---|---|---|
| `./setup.sh fresh` | `./demo.sh live` or `./demo.sh left`, `right`, `training-s`, `long-weave` | Run a fresh prediction at every decision and write lap.mp4 and result.json under outputs. The original `./demo.sh fresh easy` also works |
| `./setup.sh replay` | `./demo.sh replay` | Verify and open the recorded weave in a browser |
| Same | `./demo.sh map normal` | Bundled static overhead. Use easy, normal or hard |
| `./setup.sh preview` | `./demo.sh preview hard` | Render three synchronized views to `outputs/hard-views.jpg` |
| `./setup.sh human` | `./demo.sh human` or `./demo.sh record` | Desktop and webcam, [practice](guides/FINGER.md) or [circuit recording](guides/V3_COLLECTION.md) |
| `./setup.sh cyberwave` and `./setup.sh worker` | [Paired launch](CYBERWAVE_LOOP.md) | Experimental three-step control bend, using your simulation twin |

Each setup uses its own ignored .venv-MODE. The replay-only setup uses only Python's standard library and GNU coreutils. For fresh runs the desktop window uses the separate GUI OpenCV environment. Set DRIVEARM_HEADLESS=1 to record without opening it or to print paths only for offline media. If the browser does not open, open the printed file manually. Circuit selection applies to map, preview and fresh. The road camera alone supplies pixels to the policy. See [scoring and CUDA instructions](CIRCUITS.md).

For simulation place the exact [reference ZIP](artifacts.md) at `outputs/cw7.zip` first. Start from a clean checkout since the importer reuses extracted assets. Independent authorized exports require manual setup below. Human mode downloads the pinned hand detector with curl. For fresh or worker setup supply the archive at the path in section 3 and install the prerequisites there. Worker needs no scene. Setup verifies the archive and the 11 tokenizer files before restore. If any digest fails, obtain an intact original in a fresh checkout. Never change a pin to match a download. On systems exposing Intel thermal sensors the restore guard pauses at 85°C or on a new package throttling event. It requires six consecutive five-second checks at or below 75°C with a stable counter to resume. If the laptop stays hot for five minutes, recovery stops. Let it cool and rerun setup. For EGL failures check the system graphics driver or try MUJOCO_GL=osmesa with OSMesa installed. No data or training downloads are needed for playback.

## Device selection and memory

**Tested locally** on Fedora 38 x86-64, Python 3.11.8, Intel Core i7-1255U, 16 GB RAM, EGL and CPU PyTorch. The existing environments and authorized local assets passed a live one-action test. No full CPU lap timing is available. Historical RTX A6000 evaluations used a separately provisioned Linux GPU host. The new automated GPU installation, Windows, WSL, macOS, ARM, AMD GPU and Intel GPU inference are unverified. The scripts target Linux x86-64 with Bash, coreutils, curl, FFmpeg, EGL and Python 3.11 with venv. The GUI needs a desktop and OpenCV system libraries. Headless runs save files.

| Command | Effect |
|---|---|
| `./setup.sh` then `./demo.sh easy` | Auto-select at install and runtime |
| `./demo.sh doctor` | Probe driver, wheel, CUDA math, VRAM, file presence and a tiny MuJoCo render. Returns nonzero for incomplete live setup. Works before installation with system Python 3.11 |
| `./demo.sh smoke` | Run the real Easy camera, V2-7500, six motor targets and 50 physics steps. Discard the temporary video. No lap score |
| `./setup.sh --device cuda` then `./demo.sh smoke --device cuda` | Require CUDA. An unavailable driver or failed device check stops the command |
| `./demo.sh normal --device cpu` | Force CPU using the installed environment. To install CPU-only wheels use `./setup.sh --device cpu` |
| `CUDA_VISIBLE_DEVICES=1 ./demo.sh hard --device cuda` | Use the first visible GPU. Use the same visibility setting for setup on heterogeneous hosts |

The setup and launch overrides are independent. Use `export DRIVEARM_DEVICE=cuda` to require CUDA for both. Re-run setup when switching a CPU-only installation to CUDA. The default uses a CUDA kernel test, warns before falling back to CPU and propagates model loading, memory and inference errors. If a GPU fails mid-run, the run stops.

Setup queries [NVIDIA's driver API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VERSION.html) for the supported CUDA version and [compute capability](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html). The conservative selection rule uses cu126 for compute 7.5 through 9.0 with driver API 12.6 or higher, and cu128 for compute 10.0 or 12.0 with driver API 12.8 or higher. Other combinations default to CPU. This is a candidate selection rule, not a hardware certification or an exhaustive list of NVIDIA compatibility modes. The first visible GPU determines the wheel. Install the NVIDIA driver on the host. The [PyTorch 2.9.1 and torchvision 0.24.1 wheels](https://pytorch.org/get-started/previous-versions/) include or resolve their runtime dependencies. No local Toolkit compiler is used. [uv](https://docs.astral.sh/uv/guides/integration/pytorch/) installs the selected wheel pair with the shared [pinned learning stack](../requirements-colab.txt) and MuJoCo 4.1.0.

**Measured memory evidence**

- The frozen safetensors data contains 1,716.79 MiB of FP32 tensor payload. GPU execution also needs temporary buffers, the CUDA context, allocator reserves and potentially graphics memory.
- The original A6000 logs sampled free VRAM 527 times during dev-7500 (44,937–47,279 MiB) and 156 times during final-7500 (44,830–47,271 MiB). The within-run differences were 2,342 and 2,441 MiB. These are whole-device fluctuations. They include other processes, may miss short peaks and cannot establish the model's minimum VRAM. The training allocation and workstation quiet-window limits are unrelated to the inference minimum.
- **Planning estimate** — Try a GPU with at least 6 GiB **free** for the first test to leave room beyond the weights and observed fluctuations. This is an unvalidated starting point. There is no enforced VRAM threshold and no evidence that an A6000 is required. Smaller cards may work.
- On a clean, authorized GPU machine with approved public URLs, run `./verify-demo.sh --device cuda`. Save the doctor output and smoke test's PyTorch peak allocated and reserved MiB. Those counters cover load and one step, excluding non-PyTorch allocations. Sample total device use separately during a full circuit with `nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free --format=csv -l 1`. Capture an idle baseline and use the same GPU throughout. Document the card, driver, wheel, free VRAM, peak, latency and actual outcome before claiming support.

The controller uses the original FP32 checkpoint, highest float32 matmul precision, cuDNN TF32 disabled, seed 21 after loading, original camera and positions, one action from each 50-step chunk, and paused physics. Preprocessing and normalization follow the model device. Postprocessing unnormalizes on that device and returns CPU motor targets for MuJoCo. No training is performed.

## 1. Watch without installing anything

Open [V2 weave](readme/weave.gif), [human teaching](readme/teaching.gif) and [lane departure](readme/lane-exit.jpg) in a browser. The weave replays recorded autonomous targets at 2× simulation speed. The [case table](cases.csv) includes the failed runs. Watching the clips requires neither the original data nor a GPU. It does not execute the model.

## 2. Local simulation and human teaching

A CPU is sufficient. The original laptop had 16 GB RAM. The headless falling-ball test requires no scene. The other commands require the matching Cyberwave export, with root `mujoco_scene.xml` and `assets/*.stl`.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python falling_ball.py
# Supply the authorized ZIP separately at outputs/cw7.zip
.venv/bin/python export_arm.py outputs/cw7.zip
.venv/bin/python vehicle.py
.venv/bin/python -m unittest tests.test_vehicle.RoadsterTests.test_structure
.venv/bin/python vehicle.py --viewer --scenario left --camera cockpit
```

Expect 19 degrees of freedom and 10 actuators in the basic vehicle. The viewer is scripted. The importer reuses an existing XML, so check the scene in a fresh directory when changing assets. The optional SDK export requires your own matching environment and permission. Use section 4 setup, then run `.venv/bin/python export_arm.py` without a ZIP.

For human teaching use the installation block in [FINGER](guides/FINGER.md), including its pinned Hand Landmarker download and checksum. A webcam, desktop OpenGL, EGL and PortAudio are needed. Run `MUJOCO_GL=egl outputs/finger/venv/bin/python drive.py --record`. Point up, press C then Space, tilt and press Q to save. Use the printed episode path with `outputs/finger/venv/bin/python drive.py --replay "$episode"` after setting `episode`. See [courses](guides/COURSES.md) for admission checks. Headless OpenCV cannot display the webcam window. If no device appears, check the privacy switch and OS camera permissions. Stop on thermal warnings.

## 3. Run the frozen policy, conditional on access

The portable release is private. No complete archive is supplied here. Do not use a partial file. The following is the expected Linux CPU path after authorized delivery, not a verified clean-clone rollout. Use a machine with cooling headroom. The historical GPU was a 48 GB RTX A6000. Real-time CPU control is not expected.

Install [uv](https://docs.astral.sh/uv/), Python 3.11, FFmpeg and EGL. Prepare the scene as above. Place the intact archive at `outputs/cw-policy/backup/drivearm-v2-7500.tar.gz`. Leave over 7 GiB free for the restore guard. Download only the pinned public tokenizer files for this mode.

```bash
uv venv --python 3.11 outputs/learning-env
uv pip install --python outputs/learning-env/bin/python --torch-backend cpu -r requirements-learning.txt
source outputs/learning-env/bin/activate
mkdir -p outputs/v2-logs
cp -n docs/v2-verified-007500.json outputs/v2-logs/
python - <<'PY'
from fetch_smolvla import fetch, VLM, BACKBONE
from cw_recover import TOKEN_FILES
for name in TOKEN_FILES:
    fetch(VLM, BACKBONE, name)
PY
python cw_recover.py restore
python cw_recover.py verify
MUJOCO_GL=egl python drive_policy.py outputs/cw-policy/backup/policy --road straight --seed 0 --ticks 1 --threads 1
```

Restore verifies the tarball and tensor hashes and prepares the FP32 tokenizer configuration. Keep the safety guard. A single tick checks the interface only. The default report is `outputs/policy-trace.json`. The native GPU benchmark needs separate files described below.

## 4. Monitor your own simulation through Cyberwave

Use only an idle, authorized SO-101 simulation twin with joints `_1` through `_6`, no assigned controller and the `color_camera` sensor. The IDs for the environment, workspace, asset and twin must agree. Copy [the template](drivearm.env.example) once, fill in your UUIDs, then supply your own key privately. Never commit a populated template.

```bash
.venv/bin/python -m pip install -r requirements-cyberwave.txt
cp -n docs/drivearm.env.example .env.drivearm
# Edit .env.drivearm before proceeding. In Bash, enter the key at the hidden prompt.
read -rs -p 'Cyberwave key: ' CYBERWAVE_API_KEY
export CYBERWAVE_API_KEY
.venv/bin/python cw_link.py
.venv/bin/python cw_sensor.py
```

Stop on any identity, sensor, permission or competing-controller error. Do not enable hosted physics. After section 2 setup, `bash cw_demo.sh teach` sends simulated road RGB and measured joints to your workspace and opens the independent receiver. Only run it with permission to transmit those data. Alternatively, `bash cw_demo.sh replay` needs the private `outputs/cw-integration/control.ndjson` and GUI environment. It is different from section 1. Unset the key afterward with `unset CYBERWAVE_API_KEY`. [Transport results and remote setup](guides/CYBERWAVE_INTEGRATION.md) cover the original workspace. Studio camera display remains unconfirmed.

## 5. Hosted execution remains blocked

The private upload was verified, but registration returned HTTP 403. There is no registered model, controller binding or demonstrated hosted inference. Local adapter tests use mocks or archived samples. See [the exact handoff and safeguards](guides/CYBERWAVE_POLICY.md). A reviewer cannot use the original workspace's attachment or journal. Do not upload another checkpoint or launch a workload as a setup check.

## 6. Rebuild data, train or evaluate

The following are historical reproduction instructions, not a runnable public dataset. Use the CPU learning environment from section 3 for data preparation. For a new small dataset follow [courses](guides/COURSES.md) and [LeRobot export](guides/LEARNING.md). For the original 84-drive release, restore the [allowlisted inputs and sidecars](artifacts.md) to their exact relative paths under `outputs/`. The V1 manifest is `lerobot/right-v2-01/manifest.json`, the reserved layouts use `stress/plan.json` and `autonomy/trials.csv`. The V2 curriculum and progress filenames are `v2-curriculum.json` and `v2-progress.json`. Run in a fresh tree with the scene prepared.

```bash
python consolidate.py
python export84.py
python export84.py --verify-only
```

For an existing combined release use only the verification step with its source inputs. Read the [dataset audit](guides/COMBINED84.md) and [final training protocol](guides/V2_EXPERIMENT.md). The [V1 notebook process](guides/TRAINING.md) is separate.

### Original V2 GPU layout

Use a dedicated clean Linux GPU copy with CUDA 12.6-compatible drivers, EGL, FFmpeg, Bash, flock, nvidia-smi and sufficient storage. The historical guards require over 30,000 MiB free VRAM before training and enforce a 39 GiB project cutoff. Budget separately for source data and backups. Do not disable the guards. Place the validated release at `combined84/outputs/lerobot/combined-84`, the two locks at root as `v1-benchmark-lock.json` and `v2-final-lock.json`, and prepare the scene. Set `CUDA_VISIBLE_DEVICES` to the assigned single GPU. Use a fresh .venv here, separate from the SDK environment.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --torch-backend cu126 -r requirements-colab.txt torch==2.9.1+cu126 torchvision==0.24.1+cu126 mujoco==4.1.0
mkdir -p logs tmp v2src
cp v2_train.py v2_eval.py v2_score.py v2src/
.venv/bin/python fetch_smolvla.py
.venv/bin/python - <<'PY'
from pathlib import Path
from cw_recover import TOKEN_FILES, tokenizer_bytes
out = Path("outputs/smolvlm-fp32")
out.mkdir()
for name in TOKEN_FILES:
    (out/name).write_bytes(tokenizer_bytes(name))
PY
```

Only on an authorized compute host, `bash v2stage.sh new` trains the first segment and `bash v2stage.sh resume` continues from verified state. Each command can run for thousands of steps. Preserve logs and optimizer checkpoints. The sampler draws one start per episode per round, seed 21, batch four, FP32. A fresh training run is not guaranteed to reproduce the original digest.

For **evaluation only**, skip training. Supply the original native `outputs/v2-run/checkpoints/007500/pretrained_model` including train config and processors, copy the [manifest](v2-verified-007500.json) into `logs/` and restore `outputs/v2-selection.json`. The portable archive alone cannot satisfy native checkpoint checks. Use an empty results directory. The evaluator reuses existing trial files.

```bash
bash v2stage.sh dev-7500
.venv/bin/python v2_score.py dev-7500
# Historical replication only, never use these cases for model selection
bash v2stage.sh final-7500
.venv/bin/python v2_score.py final-7500
```

Individual case files go under `outputs/v2-results/`. Comparing other milestones requires their own verified native snapshots. Read [the historical results](guides/V2_RESULTS.md) without running inference. Future model selection needs a new independent suite.

## Submission rehearsal, December 27

A local Git snapshot included the pending source and documentation changes. A separate clone with an empty home, no credentials, no package caches and system Python 3.11 passed offline setup, replay selection, the three maps, menu selection and missing-input checks. FFmpeg decoded the weave. This headless check did not exercise the desktop browser. The proposed public GitHub URL returned 404 anonymously. Verify the published commit and executable bits before submitting.

The existing development environment rendered all three static views with EGL and passed 22 checks with the following command.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest tests.test_cw_loop tests.test_cw_integration tests.test_circuits tests.test_vehicle.RoadsterTests.test_structure tests.test_cw_recover tests.test_release_assets
```

The SDK serialization check used the installed 0.7.6 implementation with mocked transport. No credentials were used. Public hand detector and tokenizer downloads matched the repository hashes. Local Markdown paths and anchors resolved. Automated requests for the uv and MuJoCo documentation returned 403. Historical issue numbers are retained as text.

Still open are optional package resolution from scratch, webcam capture, a live broker echo, Studio display, actual lap results and redistribution clearance. The launcher does not publish anything. Public media and source still need owner review.


The complete private archive was recovered and matched its SHA-256. A local run of `./setup.sh` reused the existing isolated CPU and webcam environments with package downloads disabled. All three camera composites rendered. On Easy the frozen model produced one action and the arm applied it for 0.1 simulated seconds. No lap score was recorded. A clean checkout without the private files stopped at the public URL check, as expected while distribution is pending.

### Public release check

After rights review and owner approval, add permanent public HTTPS links keyed by `cw7.zip` and `drivearm-v2-7500.tar.gz` in docs/release-urls.json. Use immutable, byte-preserving downloads with HTTP Range support. Never commit signed URLs. Recheck the pins against the authorized originals.

Run `./verify-demo.sh` from a clean clone in a fresh Linux account with no credentials or package caches. An empty release configuration must fail the test. A pass covers offline media, both real downloads, automatic device setup, the three static scenes and a single predicted action on Easy. Rehearse the exact jury command `./demo.sh easy` afterward and inspect the resulting video and JSON. Record runtime and failures. Do not infer a completed circuit from the short check.
