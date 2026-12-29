# DriveArm

> Historical commands for retired experiments use [the original checkout](https://github.com/dinetekbot/DriveArm/tree/3ddc38b). For current commands, see the [launcher guide](RUNNING.md).

What if I could give my family a personal driver and keep the car we already own?

I wondered whether I could teach a robot to drive a conventional car using the same physical controls I use. If it could turn the steering wheel with its own arm, it wouldn't need access to the car's electronic steering system. Could it learn how far to turn just by watching the road and feeling where its joints are?

For the **Cyberwave Builders Program, Cohort 3**, I built a small roadster in MuJoCo to try that idea. I taught a simulated SO-101 arm to steer with my index finger. Here's how it handled a winding road it had never seen during training.

![DriveArm taking a series of bends, with close-ups of the SO-101 at the wheel and the road camera](readme/weave.gif)

*V2-7500 on a held-out 15 m weave. This is a replay of the motor targets recorded during an autonomous drive, shown at twice simulation speed. The upper-right view shows the arm working the wheel. The lower-right view shows what the policy could see.*

| Human demonstrations | Observations | Development | Independent evaluation |
|:---:|:---:|:---:|:---:|
| **84** | **16,444** | **43/46** | **16/16** |

*Both scores count clean finishes by V2-7500. I used the development drives to choose the model and saved the independent routes until after that choice.*

[How I taught it](#teaching-the-arm-with-one-finger) · [Driving results](#which-model-would-i-put-behind-the-wheel) · [Cyberwave integration](#where-cyberwave-fits) · [Quick start](#quick-start) · [Engineering guides](README.md)
For the next challenge I built [three closed circuits](CIRCUITS.md). You can preview them or design your own. The autonomous lap tests are still ahead.

## Building a car around an arm

I chose the SO-101 because I wanted to learn how to teach a robot a physical skill, and Cyberwave had a model I could work with even though I didn't own the hardware. Steering gave me one continuous task I could isolate. I could set a steady propulsion speed and see exactly what happened when the arm turned the wheel a little too early or too far.

I started with a [steering fixture](../src/steering.py), then built the [roadster](../src/vehicle.py) around the arm's reach. The chassis moves freely and the tires roll against the road. A MuJoCo constraint keeps the gripper attached to a peg on the wheel. That gave me a secure grip for the experiment, so the robot could concentrate on steering.

The front wheels have steering servos. Their angles come from the **measured rotation of the steering wheel**, with the inside tire turning more sharply than the outside tire. If the arm misses its target, the car has to live with the turn the arm actually made.

## Teaching the arm with one finger

I didn't have a second arm to use as a leader. With a keyboard I'd have to tap left and right to describe a gentle bend. What I wanted was a way to hold an angle and ease out of it. I already had a webcam.

I point my index finger up to set neutral. MediaPipe measures the tilt, so I can move my hand across the image without steering. A small dead zone and some smoothing take the shake out of the signal.

![A measured finger tilt drives the wheel on the left. On the right the powered arm reproduces the same turn with the wheel motor off.](readme/teaching.gif)

*Six seconds from my first 15-second human recording. I reconstructed the yellow pointer from the recorded finger angle relative to neutral. The right side is a mechanical replay test, before any learning.*

The trick was to **reverse which motor does the work**. During teaching, my finger controls a motor on the steering wheel. All six SO-101 motors are disabled. As I drive, the wheel physically moves the arm through the poses I want it to learn.

For replay and autonomous driving, I switch the wheel motor off and power the arm. Now the arm has to turn the same wheel. You can see the change in torque under each view.

## What should the robot learn from a recording?

My first idea was to ask the motors to reach the positions I'd measured a tenth of a second later. The arm followed fairly closely, yet on longer roads the car drifted away from my demonstration. A small steering error changes the heading, and the car keeps travelling in that slightly different direction.

On one 15 m left turn, the replay drifted **94.02 mm** from my path. Sending commands more often didn't solve it. The motors took time to respond, so I needed to look a little later to see the effect of each command. I used that delayed measurement to refine the shoulder targets offline. At the original 10 Hz, the peak error fell to **2.41 mm**, well inside the same 50 mm limit. I wrote up the [timing tests and calibration results](guides/REPLAY_RESULTS.md#attempt-4).

```mermaid
flowchart TD
    A["Human drive with the arm passive"] --> B["Road image and six measured joint angles"]
    A --> C["Active replay and offline calibration"]
    C --> D["Six motor targets for the next 100 ms"]
    B --> E["Pair observations and actions in LeRobot v3"]
    D --> E
    E --> F["Fine-tune SmolVLA"]
```

I checked the drives for tracking interruptions, grip separation, joint limits, torque and replay error. On the two-lane courses I also checked that the entire footprint of every tire stayed in the right lane during teaching and replay. For V2 I recalibrated all 24 original drives with the same method I used for the new ones.

I chose [SmolVLA](../src/drivearm_policy.py), a compact vision-language-action model, because I could start with a pretrained robot policy and teach it from my own drives. At every decision it gets one 320 × 200 road image, six measured joint angles and the instruction *“Steer the vehicle along the road.”* The webcam, lane coordinates and vehicle pose stay out of the model. It predicts 50 moves ahead, each with a target angle for all six motors. I apply only the first move for a tenth of a second, then give it a fresh view of the road. There's no steering correction during autonomous driving.

## Which model would I put behind the wheel?

V1 learned from **24 human drives** with 3,565 observations across seven layouts. It could take a bend, but starting it off-center or changing the road's appearance exposed weaknesses. That gave me a reason to get back in front of the webcam. I recorded 60 more accepted drives covering longer roads, tighter curves, awkward starts, changes in appearance, speed and vehicle dynamics, and combinations of those challenges.

For V2 I went back to the pretrained SmolVLA weights and fine-tuned on **84 drives, 16,444 observations**. I sampled each episode once per round so a long drive wouldn't get more turns in training simply because it contained more frames.

I put each candidate through the same 46 development drives. A clean finish means reaching the end without any tire crossing a lane boundary. Even one brief exit counts.

| Model | Clean finishes out of 46 | Average tire compliance | Mean distance from lane center |
|---|:---|---:|---:|
| V1 · 5,000 steps | `███████████████` 30/46 | 85.97% | 21.41 cm |
| V2 · 5,000 steps | `███` 6/46 | 69.37% | 29.83 cm |
| **V2 · 7,500 steps** | `█████████████████████▌` **43/46** | **96.44%** | 17.55 cm |
| V2 · 8,750 steps | `█████████████████████` 42/46 | 95.28% | 16.11 cm |
| V2 · 10,000 steps | `███████████████████▌` 39/46 | 93.56% | 15.34 cm |

*Each full block represents two clean finishes. Compliance measures the fraction of sampled states with all tires inside the lane, averaged equally across drives. A car can spend most of a drive near the center and still cross a line.*

At 10,000 steps, training loss was lower and the car stayed closer to the center on average. It also left the lane on four more drives than at 7,500. I chose **V2-7500**. It kept every clean finish from V1 and improved from 6 to 12 clean finishes on the 12 isolated recovery tests.

The three remaining failures all involved combined challenges. Two started with both a 30 cm displacement and a 15° heading error. Here's the third.

![The front-left tire leaves the lane on a weave with altered grip, mass, steering, speed, appearance and starting pose](readme/lane-exit.jpg)

*The front-left tire crossed the line 11.486 seconds into this drive. Several conditions changed together, so this run alone can't tell me which one caused the failure.*

### A separate test after choosing the model

The development set helped me plan the demonstrations and pick the checkpoint. It also leans heavily on one right bend, used in 37 cases. Four straight tests share a centerline with training.

After freezing V2-7500, I ran it once on each of **16 new routes**. None shared a centerline with training or development. It finished **16/16** with all tires in lane, a mean absolute lateral error of **14.53 cm**, no joint-limit violations and zero teaching motor torque. The smallest clearance was just 2.61 cm. This was a small test, and its two mixed challenges were milder than the hardest development cases.

I paused physics while waiting for each prediction. Median prediction time was 109.1 ms on an RTX A6000. Those 254.4 seconds of simulated driving took 293.4 seconds across the trials. The control rate of 10 Hz refers to simulation time.

## Where Cyberwave fits

My original plan was to run the custom physics locally and use Cyberwave for datasets, training, inference and orchestration. I started with Cyberwave's SO-101 export. I kept the assembled scene in MuJoCo because I couldn't verify an import path that preserved the grip constraint, motor switching and Python steering logic together.

The team confirmed support for LeRobot v3 and SmolVLA fine-tuning, but the training option was unavailable in my workspace. After a free Colab session ended mid-run, I completed training externally on a shared GPU workstation.

```mermaid
flowchart TB
    subgraph now["Working during the driving tests"]
        M["Local MuJoCo roadster"] -->|Road image and joint angles| P["External SmolVLA V2-7500"]
        P -->|Six motor targets| M
        M -->|Measured joints via MQTT| C["Cyberwave SO-101 twin"]
        M -->|Road video via WebRTC| R["SDK receiver"]
        C -->|Joint telemetry| R
    end
    subgraph plan["Original plan · pending on Cyberwave"]
        T["Dataset and fine-tuning"] -.-> H["Hosted policy execution"]
        O["Session orchestration"] -.-> H
    end
    M -.->|Observations| H
    H -.->|Motor targets| M
```

*Solid arrows show the tested connections. Dashed arrows show the planned hosted path. Only the external policy sent motor targets during these drives.*

**What worked end to end was the digital twin connection.** My Python bridge publishes measured joint positions and velocities over MQTT and streams the road camera through WebRTC using the SO-101's registered `color_camera`. A second Cyberwave SDK client receives and displays both. That let me watch the road and the arm from another client without giving it control of the motors.

<img src="readme/receiver.jpg" width="560" alt="Cyberwave SDK receiver showing the road at 7.1 seconds and six returned joint measurements in radians">

*Actual receiver output during a right turn. This is the independent SDK viewer. I haven't verified camera playback in Studio.*

Across one saved replay and three fresh runs of that turn, the receiver matched **580/580 joint packets** and paired video with **558/580 samples**. The monitored autonomous drive matched the baseline trajectory on that layout. I saw no competing commands.

**Hosted execution is still pending.** The portable checkpoint matched all 1,500 predicted values in a five-observation local comparison. Cyberwave received the private archive and I verified its checksum. Registration through `POST /api/v1/mlmodels/import-policy` returned HTTP 403. I couldn't find an import action in my catalog, and the cause remains unresolved. The driving results above used external inference.

[SDK integration tests](guides/CYBERWAVE_INTEGRATION.md) · [Policy compatibility and registration](guides/CYBERWAVE_POLICY.md)

## Quick start

See [reviewer setup](RUNNING.md) for the six execution modes and [artifact inventory](artifacts.md) for access requirements.

From the repository root, you can check MuJoCo on a CPU with Python 3.11. The falling-ball test needs no account or robot assets.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python falling_ball.py
```

### Prepare the arm once

The roadster needs the DriveArm SO-101 scene export. If you have the trusted Cyberwave ZIP, replace the path below. Skip the import if `outputs/cw7/mujoco_scene.xml` and its meshes are already present.

```bash
python src/export_arm.py /path/to/mujoco_scene.zip
python src/vehicle.py
python src/vehicle.py --viewer --scenario left --camera cockpit
```

With authorized DriveArm workspace access, you can alternatively install `cyberwave==0.7.6`, set `CYBERWAVE_API_KEY` and `CYBERWAVE_ENVIRONMENT_UUID` privately and run `python src/export_arm.py` without the ZIP. The viewer needs a graphical desktop and shows a scripted steering check. The scene export, human datasets and trained weights aren't bundled with this repository.

For a closer look, start with [teaching and replay](guides/TEACHING.md), [finger controls](guides/FINGER.md) and [road generation](guides/COURSES.md). The [dataset notes](guides/LEARNING.md) and [first training experiment](guides/TRAINING.md) cover the original learning pipeline.

For V2, see the [collection plan](guides/V2_COLLECTION.md), [dataset audit](guides/COMBINED84.md), [training protocol](guides/V2_EXPERIMENT.md) and [results](guides/V2_RESULTS.md). Run commands from the repository root. Tests live in `tests/` and use the environment specified in each guide.

### Local configuration

The optional Cyberwave bridge reads `CYBERWAVE_WORKSPACE_UUID`, `CYBERWAVE_ENVIRONMENT_UUID`, `CYBERWAVE_TWIN_UUID` and `CYBERWAVE_ASSET_UUID` from environment variables or an ignored `.env.drivearm` file with one unquoted `NAME=value` per line. Keep the API key in the environment or private `.env`. Use only an authorized simulation workspace.

For dedicated GPU runs, set `CUDA_VISIBLE_DEVICES` to the assigned GPU index or UUID before using the GPU scripts. See the [workstation guide](guides/WORKSTATION.md) for prerequisites. The historical reports reference local artifacts under `outputs/` that are excluded from Git.

## What I'd try next

I'd go back to the three failed drives and vary one condition at a time. Then I'd like to give the arm a choice at an intersection. Could I drive up to the same junction twice, ask for a left turn one time and a right turn the next, and get both?

A driver for my family would also need to know when to slow down, stop and move off again. I'd start by adding acceleration and braking in simulation. That would let me test whether the robot could wait at a light, yield to a pedestrian or leave room for another car.

The part of the original question I keep coming back to is *keeping the car we already own*. I'd like to move the same robot between simulated vehicles with different seating positions, steering forces and wheel sizes. How much would it have to learn again? Before trying a physical car, I'd also need to find out whether the arm could reach, grip and turn a full-size wheel safely.
