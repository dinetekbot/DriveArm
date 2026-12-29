# DriveArm engineering guide

[Project story](../README.md) · [Installation and execution modes](RUNNING.md) · [Artifacts and distribution](artifacts.md) · [Per-drive results](cases.csv)
[Create and preview a custom circuit](CIRCUITS.md) · [Record V3 circuit laps](guides/V3_COLLECTION.md)

DriveArm is a simulation-only steering experiment. Start with the recorded [autonomous weave](readme/weave.gif) and [human demonstration](readme/teaching.gif). Both play offline in a browser. No account, model or Python installation is needed.

| Question | Engineering notes |
|---|---|
| What physically turns the car? | [Control loop and vehicle equations](#what-turns-the-car), [teaching fixture and calibration](guides/TEACHING.md) |
| How do I drive? | [Webcam setup and controls](guides/FINGER.md), [two-lane roads](guides/COURSES.md), [V2 collection plan](guides/V2_COLLECTION.md) |
| How are actions measured and checked? | [Replay timing experiment](guides/REPLAY_RESULTS.md), [observation and action format](guides/LEARNING.md), [84-drive audit](guides/COMBINED84.md) |
| How did the policy learn? | [First training and recovery](guides/TRAINING.md), [GPU workstation](guides/WORKSTATION.md), [V2 sampling and training](guides/V2_EXPERIMENT.md) |
| How well did it drive? | [V1 screen](guides/V1_SCREEN.md), [V2 comparison and independent test](guides/V2_RESULTS.md) |
| What ran through Cyberwave? | [Measured SDK transport](guides/CYBERWAVE_INTEGRATION.md), [experimental execution and registration blocker](guides/CYBERWAVE_POLICY.md) |

The guides include historical experiments. Commands assume the repository root. References to `outputs/` describe local files. Follow [the reviewer instructions](RUNNING.md) first. The final V2 protocol supersedes the proposal in the dataset audit.

## What turns the car?

```mermaid
flowchart TD
  F["Finger tilt during teaching"] --> T["Teaching motor"]
  T --> W["Steering wheel"]
  W -->|Teaching only| A["SO-101 joints"]
  A -->|Active only| W
  W -->|Measured rotation| S["Front servos and rear drive split"]
  S --> V["Tire contacts and free chassis"]
  V -->|Road RGB| P["External SmolVLA"]
  A -->|Measured positions| P
  P -->|Autonomy only| A
```

[MuJoCo](https://mujoco.readthedocs.io/) integrates the vehicle at 500 Hz. A `connect` equality constraint holds two points together at the gripper and peg. It permits relative rotation. There is no learned grasp or full mechanical steering rack. Teaching disables all six arm motors. Active replay and autonomy disable the wheel motor. The two directions in the diagram are mutually exclusive.

In [vehicle.drive](../src/vehicle.py), let L be wheelbase, W track width, R tire radius, v forward speed and θ the measured wheel angle in radians. For side s = +1 on the left and −1 on the right, the simplified Ackermann geometry uses

```text
curvature k = tan(clip(θ, −0.36, 0.36)) / L
side ratio r = 1 − s W k / 2
front angle = atan(L k / r)
rear angular speed = v r / R
```

The inside tire follows a smaller circle. The ±0.36 rad clamp bounds the steering calculation. The separate handwheel travel limit is ±0.70 rad. The chassis and tire contacts determine motion. Propulsion follows a prescribed profile.

## From demonstrations to evaluation

At physics step 50i, record a road image and measured arm positions before the next command. The label covers the following 50 steps. Offline calibration uses later measurements to estimate that label. The [replay experiment](guides/REPLAY_RESULTS.md) explains why timing matters. Camera inputs never include future frames, hand landmarks or lane geometry. Inference applies only row zero of each 50 × 6 prediction, then observes again.

A clean drive must finish without a tire crossing the assigned boundary. Inspect [the 246 case rows](cases.csv) by run and outcome. Development totals for V1 and the four V2 candidates were 30, 6, 43, 42 and 39 out of 46. Four straight probes share a training centerline and 37 cases reuse one right bend. Selection favored clean finishes over average center error. The separate 16/16 result used new centerlines after selection, one seed and milder mixed conditions. Three severe development cases still failed. Physics paused for inference, so these are simulation-time results.

[Experimental external worker over Cyberwave MQTT](CYBERWAVE_LOOP.md) · Broker handshake verified. Paired replay and autonomous evaluation pending.
