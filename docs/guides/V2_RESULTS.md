# DriveArm V2 closed-loop results

> Historical commands for retired experiments use [the original checkout](https://github.com/dinetekbot/DriveArm/tree/3ddc38b). For current commands, see the [launcher guide](../RUNNING.md).

**Select step 7,500.** It finished 43 of the 46 development drives without a tire crossing. V1 finished 30. All 30 prior successes stayed clean. This improvement is specific to the frozen screen. Of the 46 conditions, 37 use one right bend. The other nine include four straight probes with a centerline shared with training. The screen helped determine both the collection curriculum and the winning checkpoint.

The selected native model was stored on the training workstation under `outputs/v2-run/checkpoints/007500/pretrained_model`. Use `drivearm_policy.load` with the existing `outputs/smolvlm-fp32` tokenizer directory. The `last` symlink points to step 10,000 for recovery. The selection record (`outputs/v2-selection.json`) pins the winning weights to SHA-256 `213b4c4475310c2bb908a514539834ca138c5e7faafdf0e5c3a80a3c36235e7e`.

## Development comparison

| Policy | Clean | Mean tire compliance | Mean absolute center error | Wheel RMS speed | Precision recoveries |
|---|---:|---:|---:|---:|---:|
| V1 5,000 | 30/46 | 85.97% | 21.41 cm | 0.200 rad/s | 3 |
| V2 5,000 | 6/46 | 69.37% | 29.83 cm | 0.216 rad/s | 3 |
| **V2 7,500** | **43/46** | **96.44%** | 17.55 cm | 0.149 rad/s | 4 |
| V2 8,750 | 42/46 | 95.28% | 16.11 cm | 0.149 rad/s | 4 |
| V2 10,000 | 39/46 | 93.56% | 15.34 cm | 0.115 rad/s | 2 |

Compliance is the fraction of sampled physics states with the full tire envelope inside the lane, averaged equally over cases. A single exit disqualifies an otherwise complete drive. Early terminations can affect averages. The later models reduced average center error but crossed boundaries more often. Steering reversals fell from 2.95/s for V1 to 1.97/s for the winner.

| Development group | V1 | V2 7,500 |
|---|---:|---:|
| Straight and nominal bend | 5/5 | 5/5 |
| Complex curves | 2/4 | 4/4 |
| Isolated recovery | 6/12 | 12/12 |
| Appearance | 6/9 | 9/9 |
| Speed | 4/4 | 4/4 |
| Mechanical variants | 7/8 | 8/8 |
| Combined | 0/4 | 1/4 |

The largest early regression was correlated across trials. At 5,000 all 37 right-bend conditions failed, 36 with a right tire first. At 2.1 seconds the nominal wheel angle was −0.127 rad versus −0.051 for V1. That earlier turn is consistent with cutting inside the curve. Simultaneously, clean slalom distance rose from 4.31 to 12.34 m. These observations cannot isolate a training cause. Three additional checkpoints were screened on the unchanged control, −10 cm offset, warm asphalt, slalom and combined cases. Step 3,750 passed only the slalom. Steps 7,500 and 8,750 passed four each and advanced to all 46 cases. The partial 3,750 trial records (`outputs/v2-results/dev-3750/`) are excluded from full rankings.

The winner completed all isolated disturbances, but only +5°, +10°, +15° and −30 cm reached the precision criterion of one continuous second within 8 cm and 4°. The −30 cm case took 6.75 m to begin that hold. Sharp weave and 0.35 m/s passed with only 3.24 cm and 3.46 cm minimum clearance.

Both simultaneous ±30 cm and same-sign ±15° starts exited very early, at 0.258 and 0.306 m respectively. Check their physically achievable recovery envelope before requesting human attempts. The combined weave first exited at 7.21 m, up from 1.62 m on V1. It changes steering, friction, mass, speed, initial pose and appearance together. No single factor can be blamed. Dusk was the only clean combined case.

## Training and operations

[Experiment protocol](V2_EXPERIMENT.md) · Case CSV (`outputs/v2-analysis/cases.csv`) · Aggregate JSON (`outputs/v2-analysis/summary.json`) · Logs and verification manifests (`outputs/v2-logs/`)

Training used the original pretrained weights and the combined 84-episode release, with 99,880,992 trainable parameters out of 450,046,176. All 40,000 draws were checked against the deterministic sequence. Training took 24m38s and 25m16s for the two halves including saves, about 3.34 updates/s overall. The time excludes evaluation and waiting. During an SSH outage the 5,000-step evaluation finished, then the queue stopped on a missing import path in the scorer. After fixing it, native recovery verified the snapshot and resumed from the next batch with LR 0.0000512. The 250-step mean of rounded 25-step loss logs declined from 0.0971 initially to 0.0359 at 5,000, 0.0293 at 7,500 and 0.0271 at 10,000. Closed-loop performance declined over the last two checkpoints. The cosine schedule reached its floor. I stopped there instead of starting a new optimizer schedule for 15,000 or 20,000.

The winner used 8,495 predictions for 849.5 simulated seconds in 997.0 trial seconds on the development screen. Median prediction latency was 110.4 ms, with 8,135 predictions above 100 ms. The measured 10 Hz is simulation time with paused inference. GPU sharing differed between sessions. No teacher torque, joint violations or numerical warnings occurred. Peak actuator torque was 3.389 Nm with no saturation, and peak grasp separation was 0.0114 mm.

## One-time independent evaluation

After the model digest was fixed, the winner completed **16/16** on the frozen independent suite (`outputs/v2-final-lock.json`). All 16 centerlines are distinct and disjoint from the training and development centerlines. The suite includes three nominal routes, two longer complex curves, four disturbances, three appearance changes, speed and wheelbase variants and two mixed runs. No final case was used to choose the checkpoint. The two mixed runs were milder than the extreme combined starts in development. One seed and 16 runs cannot establish a population success rate or prove robustness to those extremes.

Mean absolute offset was 14.53 cm with 100% measured footprint compliance. The smallest clearance was 2.61 cm on mixed-left. Both yaw perturbations reached the precision hold. Neither isolated lateral shift did. Peak torque was 2.625 Nm and peak separation was 0.0095 mm. There were zero warnings, joint violations or teacher torque. Wheel RMS speed averaged 0.161 rad/s. The 254.4 simulation seconds took 293.4 summed trial seconds with a median 109.1 ms per prediction. See individual traces (`outputs/v2-results/final-7500/`). Reserve a new independent set for future model selection cycles.

## Resources and retention

Peak sampled GPU temperature across V2 was 83.28°C, below the 88°C stop, with at least 41,922 MiB free VRAM. Peak PyTorch training allocation was 3.25 GiB. The queue paused on a busy GPU before completing step 7,500 evaluation. A subsequent graphics-aware preflight measured 0% compute and 23% graphics over its window. The evaluation ran sequentially with the existing temperature and free-memory stops. The peak sampled V2 training and evaluation footprint was 36.63 GiB after initial V1 cleanup. The initial pre-cleanup footprint was 39.03 GiB.

After verifying retained files, the [retention script](https://github.com/dinetekbot/DriveArm/blob/3ddc38b/v2_retention.py) kept full 7,500 and 10,000 checkpoints of about 2.42 GiB each and inference weights and processors at 5,000 and 8,750 of about 1.68 GiB each. The other four saves retain metadata only. The retirement log (`outputs/v2-logs/v2-retired.json`) lists the removed files. Final usage was 25.45 GiB with 193 GiB free on the partition. The final V1 policy, recovery files, archived scores, human recordings and datasets remain intact. Training and evaluation have stopped.

## Recommended next data

Prioritize a small matched human pilot on fresh training layouts. First check physical feasibility of combined starts with the existing footprint test. Try ±10 cm with same-sign ±5°, then ±20 cm with ±10° in both directions. Increase only after a clean active replay and adequate initial clearance. Collect mirrored left and right approaches. For the weave, use a distinct 15 m training path with peak curvature near 0.28 per metre and a 0.6 m transition. Compare nominal and 0.65 m/s runs with the same path before adding the steering and friction variations, then add the initial disturbance. Keep development and final centerlines excluded. The evidence supports testing these combinations before extending training. It does not yet show whether either extreme start is achievable with the fixed propulsion ramp.

## Recompute on Fedora

Run `python3 -m unittest tests.test_v2_protocol` and `python3 v2_report.py dev-5000 dev-7500 dev-8750 dev-10000 final-7500`. The local comparison was checked against all four stored scores and the locked digest. No model loading is required. For workstation reproduction use the [protocol](V2_EXPERIMENT.md), including the project root in PYTHONPATH when invoking the scorer, and the [probe](https://github.com/dinetekbot/DriveArm/blob/3ddc38b/v2_probe.sh) and [comparison](https://github.com/dinetekbot/DriveArm/blob/3ddc38b/v2_compare.sh) scripts. The actual selection used `PYTHONPATH="$PWD" python v2src/v2_score.py dev-5000 dev-7500 dev-8750 dev-10000 --select` once, followed by `bash v2stage.sh final-7500`. Do not rerun selection on the closed experiment.
