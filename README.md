# DriveArm

What if I could give my family a personal driver and keep the car we already own?

I wondered whether I could teach a robot to drive a conventional car using the same physical controls I use. If it could turn the steering wheel with its own arm, it wouldn't need access to the car's electronic steering system. Could it learn how far to turn just by watching the road and feeling where its joints are?

For the **Cyberwave Builders Program, Cohort 3**, I built a small roadster in MuJoCo to try that idea. I taught a simulated SO-101 arm to steer with my index finger. Here's how it handled a winding road it had never seen during training.

![DriveArm taking a series of bends, with close-ups of the SO-101 at the wheel and the road camera](docs/readme/weave.gif)

*V2-7500 on a held-out 15 m weave. This is a replay of the motor targets recorded during an autonomous drive, shown at twice simulation speed. The upper-right view shows the arm working the wheel. The lower-right view shows what the policy could see.*

SmolVLA sees one road image and six joint angles. It tells the six arm motors where to move. The gripper turns the wheel, and the car steers according to how far the wheel actually turns.

## Quick Start

### 1. Install and launch

> [!CAUTION]
> **Public installation is pending.** Live driving requires the [scene and checkpoint](docs/RUNNING.md#launcher). You can watch the recordings above without installing anything.
>
> **Use Linux x86-64 with Python 3.11. I recommend a CUDA-compatible NVIDIA GPU for live driving. CPU inference can be much slower than real time.**

```bash
git clone https://github.com/dinetekbot/DriveArm.git
cd DriveArm
./setup.sh
./demo.sh
```

Setup detects your hardware and installs the dependencies. If you’ve already run setup, just launch `./demo.sh`.

| Choose | What happens |
|---|---|
| **1 · Live inference** | Choose a road and watch the robot steer. |
| **2 · Record** | Teach the robot with your webcam and index finger. |
| **3 · Train** | Fine-tune SmolVLA on a prepared dataset using a CUDA GPU. |

### 2. Let the robot drive

**For a quick first drive, choose 1, then 1 for Left turn.** For the longest demonstration, choose 1, then 4 for Long Weave. You can also launch any road directly.

```bash
./demo.sh left         # Left turn · 8 m
./demo.sh right        # Right turn · 8 m
./demo.sh training-s   # Training S · 15 m
./demo.sh long-weave   # Long Weave · 30 m
```

| Training S | Long Weave |
|---|---|
| ![Training S](docs/circuits/v2-easy.jpg) | ![Long Weave](docs/circuits/v2-normal.jpg) |

Each run uses **live SmolVLA inference**. Watch the arm turn the steering wheel, follow the car from above and see the road through the policy camera. After the drive, the terminal prints the paths to **lap.mp4** and **result.json** under `outputs/`.

I used Training S during training. V2-7500 stayed in lane throughout the recorded Training S and Long Weave runs on Kaggle. It did not complete the closed Orchard Square circuit. [Explore the other circuits or create your own](docs/CIRCUITS.md#make-a-circuit).

### 3. Record a demonstration

```bash
./demo.sh record
```

Choose a road, click the driving window and hold your index finger upright. Press **C** to calibrate, **Space** to start or pause, **R** to retry and **Q** to discard an unfinished drive. Tilt your finger to steer.

A clean finish saves the training data and a road-camera MP4 together under `outputs/v3/`. The terminal prints the video path. Your webcam image stays private. [Teaching and recording guide](docs/guides/V3_COLLECTION.md).

### 4. Train your own policy

For recordings from option 2, follow the [circuit training workflow](docs/guides/V3_COLLECTION.md). Option 3 uses a [prepared LeRobot dataset and base model](docs/guides/TRAINING.md#train-on-your-own-demonstrations). Choose **3** and enter the dataset directory and a new output directory, or run

```bash
./demo.sh train --dataset outputs/my-dataset --output outputs/my-policy
```

## Experimental results

I taught the arm with **84 human demonstrations** containing **16,444 observations**. I counted a finish as clean only if every tire stayed in the lane for the entire drive.

| Policy | Clean finishes on 46 development drives | Average tire compliance |
|---|---:|---:|
| V1 · 5,000 steps | 30/46 | 85.97% |
| **V2 · 7,500 steps** | **43/46** | **96.44%** |

I chose V2-7500 using those development drives, then tested it on **16 new routes**. It finished **16/16** cleanly, with a mean absolute distance from the lane center of **14.53 cm**. That was a small test. Its toughest combinations were milder than the ones that caused the [three development failures](docs/guides/V2_RESULTS.md).

## Cyberwave integration

I imported Cyberwave’s SO-101 into MuJoCo and used the Python SDK to monitor the arm and road camera. Across four runs, a second SDK client received **580/580 joint packets** and matched **558/580 camera frames** to joint measurements.

I originally wanted to train and run SmolVLA on Cyberwave. I could upload the checkpoint, but [model registration returned HTTP 403](docs/guides/CYBERWAVE_POLICY.md). I trained the policy externally and run inference locally. The [experimental command bridge](docs/CYBERWAVE_LOOP.md) is available for further testing. It’s separate from monitoring.

![MuJoCo on the left and the independent Cyberwave SDK receiver on the right, at four times wall-clock speed](docs/cyberwave/monitor-4x.gif)

[Watch the 47-second screencast at 4× speed](docs/cyberwave/monitor-4x.mp4) · [Check the telemetry report](docs/cyberwave/telemetry.json)

In this separate CPU test, the receiver matched **20/20 joint samples** and **18/20 camera frames**. The arm was running live inference. The recording covers two simulated seconds of a left turn.

### Watch telemetry during a drive

1. Run `./setup.sh` once. It installs the SDK and creates a private `.env.drivearm` file. Monitoring is off by default.
2. In that file, enter your Cyberwave API key and the four IDs for your [idle SO-101 simulation twin](docs/RUNNING.md#4-monitor-your-own-simulation-through-cyberwave). Set `DRIVEARM_TELEMETRY=true`.
3. Start any live drive, for example

```bash
./demo.sh left
```

The new launcher opens a second window when the receiver matches simulated road video with joint measurements. Set `DRIVEARM_TELEMETRY=false` for local driving only.

## Explore the experiment

- [Why did I build DriveArm?](docs/STORY.md)
- [How does the arm physically steer the vehicle?](docs/README.md#what-turns-the-car)
- [Why did I teach a robot using my index finger?](docs/STORY.md#teaching-the-arm-with-one-finger)
- [How did I collect and validate demonstrations?](docs/guides/V2_COLLECTION.md)
- [How did I train SmolVLA?](docs/guides/V2_EXPERIMENT.md)
- [How well does DriveArm perform on unseen roads?](docs/guides/V2_RESULTS.md)
- [Where does Cyberwave fit into the architecture?](docs/guides/CYBERWAVE_INTEGRATION.md)
- [How can you create your own driving circuit?](docs/CIRCUITS.md)
- [How can you reproduce the experiment?](docs/RUNNING.md)
- [What comes next for DriveArm?](docs/STORY.md#what-id-try-next)

## Contributing

The two entry points are `setup.sh` and `demo.sh`. See the [source guide](src/README.md) for the control loop, tests and repository layout.
