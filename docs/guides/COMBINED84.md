# DriveArm V2 | Validated 84-episode release

> Historical commands for retired experiments use [the original checkout](https://github.com/dinetekbot/DriveArm/tree/3ddc38b). For current commands, see the [launcher guide](../RUNNING.md).

## Selection and calibration

The frozen allowlist (`outputs/lerobot/combined-84/allowlist.json`) takes the 24 V1 IDs in original export order and one counted file for each V2 plan ID. Never glob a recording directory for this release. The 23 rejected attempts, duplicate assignment and unverified file are excluded. Re-running with a changed selection fails. Use a distinct output directory for any later revision.

Recalibrate V1 for the new release only. All 24 V1 episodes improved on both wheel MAE and peak position discrepancy with the same six absolute motor labels and five delay-aware shoulder corrections used by V2. Median peak discrepancy fell from 16.81 to 3.04 mm, worst from 39.24 to 7.11 mm. Median wheel MAE fell from 0.003988 to 0.000602 rad. Median measured delay fell from 10 to 0 ms at 2 ms measurement resolution. Median peak arm torque fell from 2.057 to 1.936 Nm. Four drives had higher peak torque after recalibration. The largest new peak was 2.711 Nm. These are paired in-simulator replay results. They do not establish learned driving quality.

The original V1 labels and trained checkpoints remain the historical reference. The new release is a data plus calibration change. For attribution, compare a future V1-only recalibrated run against the historical model before assigning all gains to new demonstrations.

## Balance

| Skill | Episodes | Frames | Episode share | Frame share |
|---|---:|---:|---:|---:|
| Original |24|3565|28.6%|21.7%|
| Long |6|3110|7.1%|18.9%|
| Complex |12|3285|14.3%|20.0%|
| Recovery |14|2071|16.7%|12.6%|
| Visual |10|1476|11.9%|9.0%|
| Dynamics |8|1194|9.5%|7.3%|
| Combined |10|1743|11.9%|10.6%|

The 60 additions include 17 left and 17 right, 13 S, six weave, four slalom and three late curves. Lengths are 40 at 8 m, 16 at 15 m, three at 30 m and one at 50 m. Only four additions have nonstandard speed, two each at 0.45 and 0.65 m/s. Treat speed and long-range transfer as weakly covered. The 84 episodes have 67 distinct full layout hashes.

## Frozen V1 benchmark

Run `python3 -BS baseline84.py` to verify the benchmark lock (`outputs/v1-benchmark-lock.json`) against the original verified 5,000-step checkpoint manifest, evaluation plan and selected training layouts. On the GPU workstation verify the native pretrained_model/model.safetensors digest against checkpoint_sha256 in that lock. Set `DRIVEARM_V1_VERIFY` to the verified V1 manifest path and `DRIVEARM_VOLUME` to the approved filesystem source for `combined84.sh`. Run only after resource checks pass. Require 46 complete matching result files before `python3 -BS baseline84.py --score`. Report every failure. Use the same seeds, initial conditions, 10 Hz paused physics, FP32, first action only, six arm targets, passive wheel, unchanged observations and task.

No full evaluation layout hash matches the training list. The 8 m straight control can share the same width-independent center path as original V1 drives. Report all four straight scenarios separately as controls and duration probes. The remaining 42 conditions repeat some layouts and are not 42 independent geometries. Use the per-case footprint completion, clearance, heading and lateral errors, recovery, oscillation, torque, grasp, warnings and latency metrics from stress_report.py. The evaluation set informed the curriculum, so reserve new untouched roads for a final generalization claim. Keep expansions separate from the frozen comparison.

## Reproduction procedure and training proposal

These instructions are for rebuilding in a clean working copy only. Use the existing single-thread learning environment with independent thermal supervision on a stable machine. From the repository root, `outputs/learning-env/bin/python consolidate.py` resumes completed label caches and runs physics only for missing entries. Then `outputs/learning-env/bin/python export84.py` creates a fresh official LeRobot v3 train directory. The second command refuses an existing train directory. Use `--verify-only` after a completed export. Never train from an intermediate folder. Require a passing validation, hashes, per-episode boundaries and a complete V1 benchmark first.

Inputs are road RGB at 200 × 320, six measured angles at the start of each 100 ms interval and the original instruction. Each target is a calibrated absolute position vector for that interval. Use only train statistics. Preserve complete episodes. Sample episodes uniformly, then sample a valid chunk start inside that episode. The balanced-starts file proposes 64 full 50-frame chunks per episode, 5,376 starts total. Shuffle with seed 21. This requires an explicit sampler before training. Uniform frame sampling would overweight long roads. Full-chunk sampling underrepresents the final 49 positions as first actions, so check terminal behavior separately.

First controlled run proposal: fresh pinned SmolVLA base, original frozen components, batch 4, FP32, seed 21, chunk 50, execution horizon 1, 10 Hz, 5,000 steps, 250 warm-up steps, same scheduler and optimizer, 500-step verified saves. This matches prior compute but gives only 20,000 sampled starts across a much larger dataset. Review intermediate checkpoints on development roads and choose by physical performance. Use a separate approved storage allocation and run directory. Do not resume the baseline optimizer, overwrite existing checkpoints, or launch before review.

## Completed release and V2 decision

Dataset root (`outputs/lerobot/combined-84/train`) · Manifest (`outputs/lerobot/combined-84/manifest.json`) · Statistics (`outputs/lerobot/combined-84/quality.json`) · Integrity digests (`outputs/lerobot/combined-84/checksums.json`) · [Benchmark results](V1_SCREEN.md)

**Release passed.** The writer and independent LeRobot reader validated 84 episodes and 16,444 frames (27 min 24.4 s). The 60 V2 recordings reproduced their stored peak position error, wheel MAE and peak torque. All 84 active replays met the unchanged mechanical gates. Median and maximum wheel MAE were 0.000442 and 0.000816 rad. Median and worst peak position discrepancies were 2.46 and 33.36 mm. Peak torque was 2.711 Nm, maximum grasp separation 0.01134 mm and joint-limit violations zero. No duplicate physical trajectory was admitted.

These checks cover replay and label consistency. A separate lane recheck (`outputs/v1-lane-recheck.json`) replayed all 24 recalibrated V1 drives and conservatively bounded each projected tire by its enclosing radius at 500 Hz. Minimum clearance was at least 16.09 cm during teaching and 16.23 cm on replay. The V2 cohort retains its existing teaching and active footprint reports. All 178 tracked files matched SHA-256 after transfer back to Fedora.

Every decoded RGB frame, six-angle state, six-action vector, time index, task and episode ID matched the selected sources and reconstructed actions. Source time indices use 50 physics samples per row. Action coordinates 2–6 match the following measured endpoints at float32 precision. The calibrated shoulder uses only offline steering residuals. The reader checked padding and label order for 252 sampled chunks spanning every episode's beginning, middle and final observation, with no cross-episode actions. Train-only state and action statistics were independently checked against decoded values, including normalization and inversion. RGB means were finite and the standard deviations were positive. The LeRobot writer estimates image statistics by sampling.

| Joint | Target mean rad | Target SD rad |
|---|---:|---:|
| 1 | −0.002962 | 0.036595 |
| 2 | 0.001740 | 0.002895 |
| 3 | 0.007621 | 0.006878 |
| 4 | −0.014015 | 0.013485 |
| 5 | 0.00002152 | 0.00002236 |
| 6 | −0.0004946 | 0.0005125 |

Shoulder p1, median and p99 are −0.08453, −0.000285 and +0.08645 rad. The maximum absolute target is 0.10355 rad for this joint, below the 0.11 rad clip. Its p99 absolute within-episode step is 0.02765 rad. Shoulder SD shifted from 0.03926 in V1 to 0.03581 in V2. Joints 3–6 vary more in the new cohort. Joint 5 remains especially sensitive to tiny offsets after normalization. Retain all six outputs and inspect per-joint denormalized errors.

**Split audit.** The 67 full road hashes have no overlap with the 17 reserved evaluation layout hashes. All V2 configurations and width-independent centerlines passed independent checks. The five V1 straight drives share the same center path with an evaluation control. Keep them to preserve the requested cohort. Report the four straight probes separately. Never describe the entire 46-case suite as unseen geometry.

**Training priority.** V1 failed all four combined cases and six isolated recovery cases. Start with episode-balanced sampling and report recovery by sign, the three problematic renderings and sharp transitions as separate slices. In V2 there are only two examples of the dim preset and single examples of several other isolated renderings. Avoid oversampling individual failures until matched examples on additional training roads exist. Use a paired benchmark and report regressions on the original short roads and all four speed variants. With no velocity or dynamics input, avoid claiming speed adaptation from a single-frame policy. Compare clean completion and recovery before considering lower loss or smoothness. Require zero mechanical violations.

**Storage.** The measured project footprint after verification was about 39.04 GiB of 40. Ten full saves at the prior size need 24.21 GiB. The existing launch guard budgets 25.5 GiB plus 1 GiB reserve before new data, temporary artifacts or exports. A separate 35–40 GiB allocation, preferably 40 GiB, provides room for smoke tests, caches and policy export. Keep the original checkpoints and use separate output paths. No V2 training was started.
