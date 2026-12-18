# External SO-101 runtime • [Issue 11](https://github.com/dinetekbot/DriveArm/issues/11)

## Decision

Keep MuJoCo authoritative. Use Cyberwave for authenticated asset discovery, supervised
setpoints, live telemetry and remote viewing. The two-client exchange worked. A
continuous road-camera control loop through the cloud remains unproven.

## Reproduce on Fedora with Python 3.11

Use the repository root. Set CYBERWAVE_API_KEY in the shell or in an ignored
.env following .env.example. Preserve any existing file.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-bridge.txt
python -m pip check
python export_arm.py
export MUJOCO_GL=egl
python -m unittest test_bridge test_vehicle
python bridge.py inspect
python bridge.py recordings
```

The exporter reuses outputs/cw7/mujoco_scene.xml. An existing isolated scene
ZIP can be supplied as its argument. The bridge adds a camera in memory.
The final two commands are read-only. A denied recording query is independent
of the live tests. Use an available desktop OpenGL context if EGL is unavailable.

Only run the following publishing probes with the simulation twin reserved,
no hardware attached, no hosted simulation, controls idle and workflows stopped.
Each starts fresh local physics. The video offer requests recording.

```bash
python bridge.py telemetry
python bridge.py loop
python bridge.py video
python replay_bridge.py outputs/bridge-*.npz
```

## Evidence from December 18, 2026

Tested Cyberwave 0.7.6 with camera extras, MuJoCo 4.1.0 and NumPy 2.4.6.
The clients share a machine and credentials but have separate MQTT connections.
All numbers below are from bounded probes. The final code adds stricter
result checks after capture. These checks were not rerun against the cloud.

| Test | Result | Evidence |
|---|---|---|
| T01 | Passed | Authenticated workspace listing and environment read matched the pinned UUIDs. |
| T02 | Passed | Resolved the existing SO-101 and checked the six hinge ranges against its asset schema. |
| T03 | Passed live | Initial 6 s sweep reached 0.07781 rad. Overlapping subscriptions doubled callbacks. Using the exact SDK topic in T06 gave 120 unique matches and 120 twin callbacks. REST joint state remained empty. |
| T04 | Partial | SimCameraStreamer connected with the SO-101 UUID and color_camera. IncomingVideoStream decoded 65 different frame counters. Studio display unverified. |
| T05 | Passed for SDK peer | Received two sim_tele targets through the broker. Send to local application took 300.2 and 198.4 ms including polling. No manual or workflow origin tested. |
| T06 | Passed | Target +0.080 rad on _1 produced 0.07800 rad measured. After feedback the peer requested zero. Final measurement 0.00200 rad was within 0.01 rad. |
| T07 | Blocked in cloud | Recording requested during 20 s stream. Filtered recordings.list including unready items returned HTTP 403 Forbidden. Native storage, replay, action labels, synchronization and training episode conversion remain unknown. |
| T08 | Short runs only | Measurements below. No long-duration, loaded vehicle or concurrent remote-command plus video benchmark. |

### Identity and joint mapping

Workspace `fe8ebb75-9a59-457d-8c66-18ef37ef396d`, DriveArm environment
`4b319b6f-864a-4af6-92ab-4b425f5dc0b0`, twin
`4e911c81-12a7-4cd1-860d-5ba34e0b6c51`, catalog asset
`the-robot-studio/so101` (`89696429-d5d7-4243-85be-ac0d3c148044`).

The asset schema returned reverse order. SDK joint list and MJCF actuator order
were _1 through _6. Map by name. The ranges in radians in local order are
[-1.91986, 1.91986], [-1.74533, 1.74533], [-1.74533, 1.5708],
[-1.65806, 1.65806], [-2.79253, 2.79253], [-0.174533, 1.74533].
The command schema advertised topics, commands, example payloads, recommended
SDK methods and joint_control. The driver reported no supported commands.
Twin capabilities and asset schema listed zero sensors. The camera ID list
was empty. A working stream route does not establish sensor registration.

### Control and timing

Cyberwave(mode="simulation") connects to the hosted API and TLS broker.
The peer calls mqtt.update_joints_state with as_targets=True. The runtime
subscribes using JOINT_UPDATE_TOPIC_SLUG and accepts only the pending peer
session, timestamp, single expected value and simulation command source within
500 ms. It aborts on conflicting traffic, disconnection or missed deadlines.
These checks limit accidents. They provide neither an exclusive cloud lease
nor cryptographic sender authentication. Never use this probe on hardware.

A position actuator takes a target in ctrl. Each mj_step integrates forces
and constraints at 2 ms. The resulting qpos and qvel go back as sim measurements
with an epoch timestamp. The peer checks _1 through both the MQTT payload and
arm.joints.on_update. No state is assigned to simulate movement.

| Probe | Measured states | Delivery p50 / p95 | CPU, one core | Peak RSS | MQTT disconnects |
|---|---:|---:|---:|---:|---:|
| 6 s command loop | 120/120 at 20 Hz | 212 / 290 ms | 11.4% | 533 MiB | 0 |
| 20 s video sweep | 200/200 at 10 Hz | 194 / 333 ms | 22.4% | 664 MiB | 0 |

CPU is approximate process time including drain and shutdown divided by sampling
duration. RSS includes both SDK clients. The renderer produced 200 RGB frames
at 320×240. All entered the SDK buffer at 10 Hz. The viewer started negotiation
7 s into the run. Its 65 unique counters give 3.25 frames/s over the whole
probe including startup. Steady-state delivered FPS was not isolated.
Median render-start to viewer poll was 346 ms using an 8-bit corner marker
on the transmitted copy only. This measures the SDK route on one host.
The clean frames in the local archive have no marker.

### Recording boundary and next experiment

The SDK telemetry lifecycle and simulation WebRTC offer with recording enabled
were exercised. No hosted simulation ID was available for StartRecording.
The [official example](https://github.com/cyberwave-os/cyberwave-python/blob/main/examples/so101_mujoco_demo/so101_mujoco_demo.py)
also illustrates an edge-oriented camera path. We used its underlying simulated
camera mechanism with explicit simulation routing, avoiding an edge identity,
additional twin or file reference inaccessible to the service.

Ask the workspace administrator to verify recording read access. Repeat the
inventory on the capture day (the CLI defaults to current UTC day). Inspect
recording readiness and playback for both channels, compare timestamps and
check for actual target events before considering EpisodeCreateSchema.
A 403 cannot establish whether a recording exists. No episode was created.

Local NPZ samples contain publish epoch seconds, simulation seconds, six measured
positions and six actuator targets applied over the interval ending at that
sample. Commands contain send time, application time and value. Observed rows
contain receipt time, source time and _1. Video uses a local sweep with 200
same-step RGB/state/action rows. No simulation step separates observation and
render. Wall intervals p50/p95 were 99.76/104.74 ms for video and 50.03/52.03 ms
for the command run. Offline control replay reproduced all 440 states across
three runs with zero maximum absolute joint error. This checks dynamics and
row alignment. It does not validate remote replay or pixel equivalence.

For a future [LeRobot v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
writer, use a fixed 10 Hz simulation clock, observation.images.road (RGB),
observation.state (six measured radians), and action (six commanded radians).
Pair observation i with the control held over the **next** interval, dropping
the last observation without a successor. Keep event times and command provenance
in a sidecar. Use LeRobotDataset.create, add_frame, save_episode and finalize.
This is a proposal only.

Keep road perception and actuator updates local given the measured delays.
Mirror telemetry asynchronously. Preserve camera → controller → SO-101 →
passive wheel → measured steering → vehicle. Validate frame age, dropped
samples and fail-safe behavior on longer tests before enabling remote supervision.

### Official references

- [SDK source](https://github.com/cyberwave-os/cyberwave-python) and [MuJoCo quickstart](https://github.com/cyberwave-os/mujoco-quickstart)
- [Cyberwave skill](https://cyberwave.com/skill) and [compatible drivers](https://docs.cyberwave.com/feature-reference/edge/drivers/writing-compatible-drivers)
- [Telemetry event time](https://docs.cyberwave.com/feature-reference/telemetry-event-time) and [replay](https://docs.cyberwave.com/overview/features/replay-and-historical-data)

For version-specific behavior inspect the installed cyberwave package under
manifest/driver_config.py, sensor/camera_sim.py, sensor/base_video.py,
sensor/manager.py, consumers/video.py and managers/recordings.py.

## Studio visibility follow-up

The original short probes worked independently for the operator, who saw
neither motion nor a video tile in Studio. To repeat a more visible test,
use the installation above and run the following from the repository root.

```bash
python studio_probe.py
MUJOCO_GL=egl python -u studio_probe.py --publish
```

The first command only checks local motion. Before the second, open DriveArm
in the [environment editor](https://docs.cyberwave.com/feature-reference/environment-editor).
Select **Simulate → Monitor**, expand **Scene tree**, select **SO-101** and keep
the 3D viewport and right **Inspector** visible. On a narrow window use
**Panels**. Look in the right sidebar for a **color_camera** tile. Leave Start,
Playground physics, Control and recording off. Dismiss setup if prompted.
This is a diagnostic location. Studio does not document an attach button
for this external process. A missing tile is a meaningful result.

Wait for WATCH NOW after authentication and subscription checks. Watch four
14-second sweeps with two seconds of neutral at each end. The preview has a
LOCAL clock and measured degrees. A generic Playground preview cannot establish
receipt. Report motion, tile presence, changing label and Simulate status dot
separately. No green dot is expected without a platform simulation.

The probe checks all 30,000 local steps for contacts and checks joint bounds
every 50 ms before connecting. Only _1 receives nonzero local targets. No targets
are sent over MQTT. Preview frames are ephemeral. The probe turns off the SDK
recording offer via the pinned version's _should_record field because the
SimCameraStreamer constructor omits the base record option. No start-video
commands are subscribed. The original video mode retains its recording behavior.

### Observed transport and remaining uncertainty

The first attempt stopped at MQTT readiness before publication. The retry
waited up to 15 s for both broker acknowledgements before the 2 s quiet check.
The 06:45:38–06:46:38 UTC run lasted 60.0001 s. The independent SDK peer matched
1,200/1,200 measured _1 values by timestamp at 20 Hz with 1,200 twin callbacks,
zero disconnects, ±44.86° travel and −0.115° final angle. REST still returned
zero stored joints. Median/p95 delivery was 905/5,774 ms. Delivery was complete
but sometimes very late. The 4 Hz source submitted 240 unique images. The
instance-aware viewer decoded 165 distinct markers with 1,286 ms median
capture-to-poll latency including transport. It starts negotiation after 7 s.

A concurrent IncomingVideoStream request with the same twin, color_camera
and simulation source but no stream_instance_id returned
NoOngoingVideoStreamAvailable while the explicitly scoped viewer was receiving.
This isolates a routing difference for this producer. It does not reveal
which requests Studio made.

Evidence from the [official SDK](https://github.com/cyberwave-os/cyberwave-python)
installed at 0.7.6 and [simulation guide](https://docs.cyberwave.com/overview/features/simulation):

- twin/base.py list_camera_sensor_ids reads the schema used by the editor.
  This arm returned no cameras and no declared sensors. Adding a local MJCF
  camera creates no Studio sensor. A missing tile is plausible. Registration
  alone has not been shown sufficient.
- twin/sensors/camera.py selects the active simulation ID in the standard
  simulation consumer. The external process used its own UUID. No platform
  simulation was listed. The SDK viewer with an explicit route can bypass
  discovery. Neither browser Playground nor a hosted run was started.
- mqtt/__init__.py update_joints_state describes stream_instance_id as optional
  producer discrimination. The probe preserved measured sim positions,
  velocities and session_id without a joint stream_instance_id. The SDK
  observer receives these. No public Studio subscription rule was established
  for externally generated sim measurements. Do not infer that an empty
  REST snapshot means the broker dropped data.
- Live is the paired hardware path. No edge pairing was required for these
  SDK exchanges. Publishing as edge, sending target commands or saving Edit
  poses would change the experiment. None was attempted.

Before provisioning anything, ask Cyberwave whether Monitor supports attaching
an external simulation UUID and how a camera must be declared for that route.
A subsequent controlled test could compare the optional joint stream_instance_id
with the existing session-only payload. Six offline tests passed with
`MUJOCO_GL=egl python -m unittest test_studio_probe test_bridge test_vehicle`.
