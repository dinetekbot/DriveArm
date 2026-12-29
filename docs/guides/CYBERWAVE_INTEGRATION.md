# DriveArm submission integration

> Historical commands for retired experiments use [the original checkout](https://github.com/dinetekbot/DriveArm/tree/3ddc38b). For current commands, see the [launcher guide](../RUNNING.md).

Use Cyberwave as a second observer of the actual simulation. MuJoCo owns the physics and V2-7500 runs on the existing GPU workstation. Cyberwave carries the six measured joint states over MQTT and provides WebRTC signaling for the road camera. A separate SDK client receives both streams. The desktop viewer displays the returned video and returned positions. The simulator never reads the return stream.

For a new installation, follow the [one-command monitoring guide](../RUNNING.md#4-monitor-your-own-simulation-through-cyberwave). The commands below document the original experiments.

## Local CPU verification

[Watch both windows at 4× wall-clock speed](../cyberwave/monitor-4x.mp4) · [Receiver report](../cyberwave/telemetry.json)

On December 29, 2026, I ran a bounded V2-7500 evaluation on Left turn using the local CPU. MuJoCo and the policy ran locally. A second SDK client received the simulated road feed and six joint measurements. The video shows both windows as captured. Its elapsed counter measures real time, while the simulation pauses between predictions.

| Measurement | Result |
| --- | --- |
| Joint samples matched | 20 of 20 |
| Camera frames paired with joint measurements | 18 of 20 |
| Disconnects and competing publishers | 0 |
| Captured time | 188 seconds compressed to 47 seconds |

This two-second simulation clip tests the telemetry path. It does not establish a completed turn, movement in Studio or hosted control. The four earlier runs below are a separate experiment.

## Run on the prepared Fedora installation

Keep DriveArm in Cyberwave idle. Leave Start Simulation, recording, robot controls and workflows off. Run one command at a time from the project root with internet access.

```bash
# Read-only identity, sensor, simulation and credit checks
.venv/bin/python src/cw_link.py

# Play the saved V2 observation sequence through Cyberwave, no GPU required
bash scripts/cw_demo.sh replay

# Alternatively, run a fresh autonomous right turn over the existing SSH session
bash scripts/cw_demo.sh auto

# Or drive locally with the existing MediaPipe interface for up to 30 simulation seconds
bash scripts/cw_demo.sh teach
```

In teaching mode point up, press C to calibrate and Space to start, tilt the index finger, then quit with Q. Only simulated road imagery leaves the machine. Wait for the connection handshake before expecting a window. Look for the moving road, increasing sample number, simulation time and six values in radians. Replay is labeled. The viewer closes automatically. Inspect the printed RETURN counts and per-run JSON in outputs/cw-integration. Successful transport requires all joint states and at least three paired frames. Report actual visual coverage separately. Never judge driving by the monitor's wall-clock speed.

For a local return recording use the following command with ffmpeg and libx264 installed.

```bash
OPENBLAS_NUM_THREADS=1 timeout 360 .venv/bin/python src/cw_monitor.py --file outputs/cw-integration/control.ndjson --record-return
```

This is an overlay for the existing private DriveArm installations. The git branch alone does not contain the full V2 workspace, datasets, checkpoint, saved observation stream or access settings. Use Python 3.11, the project's existing .venv with cyberwave[camera]==0.7.6, NumPy and OpenCV, and CYBERWAVE_API_KEY from the local environment or ignored .env. An initial display attempt failed with headless OpenCV. The viewer and teacher now run separately in outputs/finger/venv/bin/python with GUI OpenCV, MuJoCo and MediaPipe. Override with DRIVEARM_GUI_PYTHON. The SDK version is pinned because the recording opt-out uses a private streamer attribute.

The private outputs/cw-integration/connection.env exports DRIVEARM_HOST, DRIVEARM_ROOT and DRIVEARM_SOCKET for an authenticated SSH control session. Keep it local and mode 0600. scripts/cw_run.sh checks the socket and remote path. The SDK key stays on Fedora. cw_drive.sh uses the existing GPU guards and environment, a bounded run, free-space checks and a 39 GiB project cutoff. The workstation already has cw_drive.sh at the project root and src/cw_source.py under cwsrc. To reproduce the observer on a fresh copy of the approved workstation workspace, copy v2src/stress_run.py into a new cwsrc directory and apply the patch there only.

```bash
# Expected original SHA256 56958bee2cf53a1f50aeda9519167ed3b97f6c9558430a556976a9abd8d213c3
sha256sum cwsrc/stress_run.py
(cd cwsrc && patch -p1 < ../reports/cw_observer.patch)
```

## Evidence and limits

[Sanitized measurements](../../reports/cw_results.json) retain the source and receiver summaries. Each autonomous run used the development control layout. No held-out evaluation or new training occurred.

| Experiment | Exact joint packets | Distinct paired video frames | Distinct viewer updates | MQTT median / p95 ms |
|---|---:|---:|---:|---:|
| Saved feed | 145/145 | 141 | uncounted | 183 / 289 |
| Fresh GPU, GUI | 145/145 | 140 | 140 | 174 / 255 |
| Fresh GPU, local MP4 | 145/145 | 136 | 109 | 461 / 893 |
| Fresh GPU, optional metrics | 145/145 | 141 | 0 | 320 / 651 |

Each returned packet matched six positions and velocities exactly by publication timestamp and session. These delays measure publisher-to-subscriber wall time on Fedora, excluding inference and SSH. The camera copy gets a 40-pixel sample-ID footer for transport only. The receiver decodes the ID, compares the top 320 × 200 RGB region to the original and pairs it with validated telemetry. Mean absolute channel error was about 1.76 on a 0–255 scale for matched frames, with an admission cutoff below 18. Compression, dropped frames and display skipping are real. The MP4 repeats returned views across gaps to show simulation time at 10 Hz. It is a local viewer capture, not evidence of cloud recording or real-time control.

In the 14.5 s development drive the observed trace matched the archived run exactly across time, progress, lateral deviation, wheel rotation and six commands. The pre-action camera and measured arm pose went to the original FP32 policy at 10 Hz simulation time with horizon one. The SO-101 drove the passive wheel, with steering derived from the measured wheel angle. Teaching torque was zero. Maximum grasp separation was 0.0110 mm, minimum tire clearance 0.2145 m, mean absolute lateral deviation 0.1745 m and lane compliance 100%. No joint violations, numerical warnings, competing packets or broker disconnections were observed. This comparison covers one layout only.

The launcher verifies the pretrained_model files against the existing manifest and checks model.safetensors SHA256 against 213b4c4475310c2bb908a514539834ca138c5e7faafdf0e5c3a80a3c36235e7e. No duplicate checkpoint was exported. Workstation observations included 25.56 GiB project usage, about 193 GiB partition space free, peak GPU temperature 56.53 °C and at least 45,041 MiB GPU memory free in sampled readings. Credit readings were unchanged. No hosted simulation, model job or hardware session was started.

For teaching the observer wraps the existing Episode.tick in the child process. It requires the arm group disabled and checks zero arm force after each tick. Replaying 150 recorded human inputs through the hook reproduced all six positions and velocities within 1e-7 absolute tolerance, with zero arm force. A live human webcam session through the new bridge remains unverified.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest tests.test_cw_integration
OPENBLAS_NUM_THREADS=1 outputs/finger/venv/bin/python src/cw_teaching_check.py
```

## Native integration review

- [Simulation](https://docs.cyberwave.com/overview/features/simulation) describes Playground, hosted simulation and export. The [Python SDK](https://github.com/cyberwave-os/cyberwave-python) generated DefaultApi method src_app_api_environments_imports_import_environment_mujoco_scene accepts XML or a ZIP rooted at mujoco_scene.xml. Its documented import contract reconstructs registry twins from extensions.cyberwave.twins and reports created or skipped twins and pose warnings. That does not establish round-trip execution of our free chassis, equality grasp, tire dynamics, actuator groups, camera processing or per-step Python steering logic. We did not import over DriveArm or start a paid session. The [mirroring example](https://docs.cyberwave.com/tutorials/train-rl-policy) supports the external simulation approach.
- [Custom models](https://docs.cyberwave.com/feature-reference/ml-models/uploading-your-model) describes an API and Call Model workflow, with hosted options under early access. A registered endpoint would still need the exact image mapping, preprocessing and motor semantics. [SmolVLA training](https://docs.cyberwave.com/feature-reference/ml-models/smolvla-training) uses camera roles. Our road image maps to camera1, with six absolute targets in radians ordered _1 through _6, chunk 50 and execution horizon one. No public endpoint, controller binding, upload or native inference was tested.
- [Dataset import](https://docs.cyberwave.com/feature-reference/datasets/import) describes LeRobot v3 ZIP and Hugging Face inputs. Keep the validated local dataset and split. [Recording and replay](https://docs.cyberwave.com/overview/features/replay-and-historical-data) covers platform runs and Edge. The workflow [Recorder](https://docs.cyberwave.com/feature-reference/workflows/recorder) targets Edge. Our recordings query returned HTTP 403. The saved-feed demo republishes a checksum-verified stream through the SDK.
- [RoboticChef](https://github.com/siddharth270/Cyberwave-RoboticChef), the [sandwich example](https://docs.cyberwave.com/tutorials/sandwich-robot-smolvla) and [cloth folding](https://docs.cyberwave.com/tutorials/cloth-folding-so101) illustrate external inference and physical camera arrangements. A separate physical camera twin would misrepresent the simulated camera here. We reuse the SO-101 twin and an explicit sensor ID.

## Studio handoff

The prior feature/11-cyberwave-runtime probe delivered 1,200 shoulder updates and the owner saw shoulder motion. Its private stream worked with an explicit instance but automatic video discovery failed. The twin exposed no camera. Following the [schema reference](https://docs.cyberwave.com/feature-reference/edit-universal-schema), we used twins.add_sensor on the existing twin after generic updates returned HTTP 400. The new base-relative color_camera is discoverable through list_camera_sensor_ids. An initial strict array comparison failed. Checking by name and content verified seven links, six joints and six actuators against the catalog. src/cw_sensor.py defaults to inspection. No repeat write is needed.

The [WebRTC consumer](https://docs.cyberwave.com/overview/tools/custom-webrtc-consumer) now receives simulation video with no private instance ID. This tests SDK routing. Studio discovery is still unverified. For the browser check, refresh DriveArm, select SO-101, inspect its sensor schema if available, then open Simulate without starting physics. Dismiss the Start prompt. Run the replay command and look in the selected twin sidebar for a moving road image and in the viewport for matching arm movement. Compare against the local receiver. The [editor](https://docs.cyberwave.com/feature-reference/environment-editor) can differ by version. No Monitor menu was visible in the supplied screenshots. A camera icon or generic scene preview alone does not confirm reception.

The bridge checks twin identity, controller assignment, running workflows and hosted simulations before publishing. It uses simulation state with as_targets=False and disables the streamer command listener. A foreign joint session or target trips the monitor. These checks do not lock other clients out. Keep the environment idle. The optional --metrics probe returned success locally for 15 publications but immediate and delayed history reads returned zero rows. The latest endpoint reported live mode. Leave this option off for demos.

### Question for Cyberwave support

Can Studio attach to an external MuJoCo simulation using SDK 0.7.6 SimCameraStreamer with stream_source=simulation, sensor color_camera on the SO-101 and no stream_instance_id or hosted run? IncomingVideoStream receives 140 distinct paired frames out of 145 and all joint packets arrive with source_type=sim. Which editor mode, panel, session registration and permissions are required for the same stream and simulation metric history? Is there a supported external-session identity without an Edge device or paid physics? Separately, does any supported native runner preserve arbitrary MJCF equality constraints, custom actuator groups and a Python callback each physics step?
