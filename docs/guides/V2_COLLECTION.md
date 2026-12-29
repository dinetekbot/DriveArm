# DriveArm V2 | Human collection

The target is 60 new admissions plus the preserved 24 baseline drives. No collection, training or evaluation runs are part of preparation. Wait until the Fedora thermal issue is resolved before opening the live interface. Monday's GPU pilot comes first.

Complete CSV (`outputs/v2-curriculum.csv`) · Machine-readable plan (`outputs/v2-curriculum.json`) · Progress (`outputs/v2-progress.json`) · [Editable recipe](../../docs/v2_plan.csv)

## Order and operator workflow

| IDs | Skill | Intent |
|---|---|---|
| 001–002 | Long | 15 m left and right with straight exits |
| 003–006 | Complex | Low-curvature weaves and S sequences |
| 007–016 | Visual | Nine isolated appearance changes with a second dim road |
| 017–022 | Dynamics | Four 10% mechanical changes and two speed changes |
| 023–036 | Recovery | Both signs of lateral and yaw error, small first |
| 037–044 | Complex | Late turns, slaloms and sharper weaves |
| 045–046 | Dynamics | 20% mass and friction changes individually |
| 047–050 | Long | Three 30 m courses and one 50 m late turn |
| 051–060 | Combined | Paired challenges before multi-factor bends |

Each row has one primary skill. The level labels indicate overall difficulty, not separate test splits. Blank override cells in the recipe inherit the named preset. The generated files give the resolved values. Length and lateral offsets use metres, heading uses degrees, positive means left, speed uses m/s, and dynamics are multipliers. Peak curvature and transition apply to custom longer curves. Eight-metre road shapes come from the seeded generator.

From the repository root, preview the next outstanding ID and refresh the progress report without opening the webcam.

```bash
python3 -BS src/curriculum.py --next
```

Recording automatically launches outputs/finger/venv with desktop OpenCV and defaults to EGL for MuJoCo. The SDK environment can stay activated.

Once approved for collection, use one of these commands. The second selects a particular ID.

```bash
python3 src/curriculum.py --record next
python3 src/curriculum.py --record V2-023
```

The plan pins the split, pose and conditions. C calibrates, Space starts or pauses, R saves a partial attempt and retries, Q saves and exits. The seed key is disabled. An accepted finish closes this session. Rejected attempts remain under outputs/courses-v2 with their quality reports. Use --next again to see the remaining work. A missing quality report is pending, never an admission. The first valid unique trajectory per ID counts. Consult the raw quality report for torque, replay errors and tire margins. An interrupted or manually copied session requires review. Keep outputs/courses and the original LeRobot root separate.

## Admission and evidence

Each plan has an exact command, behavior target and objective gates. The same observed road RGB and six measured arm joints feed the future policy. The six absolute motor labels still come from calibrated active reproduction. IDs, tire measurements, scene properties, finger data and scoring stay out of the policy features. The wheel drives the disabled arm in teaching. Active replay disables the teacher. There is no steering correction for the operator.

The existing center checks remain. V2 records all four tire positions and axes at 500 Hz and checks all four corners of each projected tire rectangle against the right lane in teaching and calibrated replay. A distance bound skips states proven unable to affect the minimum or cause an exit. The envelope is an approximation for upright tires. For human recovery, both teaching and replay must independently hold the displayed limits for one continuous second. Default limits are 15 cm and 8 degrees. For the disturbed axis use half its initial magnitude, bounded to 8–15 cm or 4–8 degrees respectively. The original 8 cm and 4 degree precision benchmark remains optional for demonstrations and unchanged for autonomous evaluation. The dashboard reports direction of error relative to the right lane. The green completion bar stays full after success. Finish in lane and keep tracking uninterrupted. A centered endpoint alone cannot qualify. Other gates include valid uninterrupted tracking, grasp under 1 mm, no joint violations, finish progress, replay wheel MAE at most 0.01 rad and peak position discrepancy at most 50 mm. Inspect poor oscillatory drives individually even if admitted.

Preparation computes geometry only. The initial projected clearance, maximum kinematic turn and rear-wheel rate estimates are in the plan. Geometry checks cannot guarantee contact-free model initialization, driver recovery, tire grip, or successful reproduction. The actual scene loader checks contact, grasp and lane at reset. At collection validate one short single-factor attempt and one recovery through replay and export before gathering large batches. A failed long replay needs diagnosis before collecting more. Do not relax gates.

## Leakage and changes after the pilot

The generator reconstructs the frozen evaluation plan and prior unseen layouts, checks recorded hashes, compares full lane geometry and independent width-free centerline hashes, and compares each configuration without its name or level. Training layouts are unique and exclude the original seven. The longer straight presets use a gentle turn or late turn to avoid sharing a complete center path with evaluation. This still allows similar local road segments. Freeze a new test family before claiming transfer to new geometry. Never use pilot frames or trajectories in training.

If Monday shows a weakness, change pending rows in docs/v2_plan.csv, keep attempted IDs intact, then rebuild and review the count and hash changes. The ordered CSV is the queue. More examples of a weak skill can replace unstarted slots. Move rows earlier for priority. New configurations must still pass checks. Keep the evaluation bank unchanged.

```bash
.venv/bin/python src/curriculum.py --prepare
.venv/bin/python -m unittest tests.test_curriculum tests.test_v2
```

First compare each pilot case to control. Prefer paired signs for recovery and left/right pairs for curves. If one condition fails, move two to four unstarted combined slots to that isolated skill and reserve at least one matching control. If the common control fails, troubleshoot first. Avoid increasing difficulty based on one successful seed.

## Training balance

Projected counts assume the existing acceleration ramp, nominal speed and no stops. Actual counts come from recorded frames. The progress file reports targets, admissions, rejected or excluded attempts, duration, coverage and frame shares. It also generates up to 64 uniformly spread **start indices per episode**, including the original 24, for full 50-action chunks. Each index is episode-local. Preserve all intervening observations and labels. The anchors are for loss sampling only. Never concatenate isolated frames as a new episode.

With 84 eligible drives this gives 5,376 equally allocated anchors. At the next training milestone, map accepted source files to exported episodes by manifest and check sampled counts before authorizing a run. The current trainer does not consume these indices automatically. Using ordinary uniform frame sampling would overweight long drives. Keep complete data for replay and normalization and review the sensitivity of normalization to long drives. Never feed an unfiltered folder of attempts to the next training run.
