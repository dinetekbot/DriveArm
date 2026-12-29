# DriveArm V1 | Frozen robustness benchmark

> Historical commands for retired experiments use [the original checkout](https://github.com/dinetekbot/DriveArm/tree/3ddc38b). For current commands, see the [launcher guide](../RUNNING.md).

46 trial measurements (`outputs/stress/results84.csv`) · Aggregates (`outputs/stress/score84.json`) · Evaluation lock (`outputs/v1-benchmark-lock.json`)

The original step-5,000 weights matched the verified SHA-256 digest. The native policy ran on the GPU workstation in FP32 with seed 21, horizon one and paused 10 Hz simulation-time control. The inputs were the road image, six measured joint positions and unchanged task. The baseline trace check passed. The arm operated the passive handwheel throughout. The screen retained traces and results only to keep storage bounded.

| Group | Clean / runs | Clean rate | Mean absolute offset | Mean footprint compliance |
|---|---:|---:|---:|---:|
| Controls | 2/2 | 100% | 7.3 cm | 100% |
| Moderate | 17/21 | 81.0% | 15.9 cm | 93.9% |
| Challenging | 11/19 | 57.9% | 23.0 cm | 85.8% |
| Combined | 0/4 | 0% | 50.1 cm | 37.9% |

A clean run reached the finish without any tire-envelope crossing or mechanical stop. Of 38 finishes, eight crossed a lane boundary. All 16 failures were lane exits, 12 first detected on the front left and four on the front right. Each case receives equal weight. Compliance describes the observed portion of the drive, including travel after first exit until termination.

Four straight controls all passed, including 50 m with 13.1 cm minimum margin. The 42 nonstraight conditions passed 26 times (61.9%). The entire suite uses ten distinct geometry hashes. It measures sensitivity under matched perturbations and cannot estimate population-level generalization. The 46 conditions informed the V2 demonstration curriculum. Treat them as a development benchmark and freeze another test suite before selecting a production policy.

## Failure evidence

* **Appearance.** The same right curve passed six of nine single visual changes. Warm asphalt, hedge and shade first exited after 5.43, 5.27 and 4.80 m. At 9.1 s the handwheel was −0.234 rad on control, versus −0.112, −0.126 and −0.094 rad. The vehicle turned less to the right and drifted toward the divider. This isolates sensitivity to the changed renderings. It cannot identify the internal visual feature responsible.
* **Recovery.** Six of twelve isolated starting errors stayed in lane. Only three satisfied the precision hold before departure, +10 cm, +5° and +10°. All three negative lateral offsets failed, while all positive offsets finished cleanly. Both 15° headings failed. With the −10 cm offset the front left crossed after 5.86 m. Failures were asymmetric on this particular right turn. Verify on mirrored left turns. The two combined displacement and heading cases left within 0.28 m.
* **Geometry.** Bends passed with just 3.9 cm margin and the late turn passed. Slalom and sharp weave exited at 4.31 and 4.13 m on the front right. Longer straight duration alone was less problematic than successive changes of curvature.
* **Dynamics.** All four speed variants and seven of eight mechanical variants passed. A 10% longer wheelbase passed, 20% failed at 5.33 m. Axle spacing changed while the original steering mapping remained fixed. This is sensitivity to altered geometry. A safe limit between those settings has not been established.
* **Combined conditions.** In addition to the two initial disturbances, dusk and the combined weave failed after 4.47 and 1.62 m. Several factors change simultaneously. The experiment does not separate their contributions.

## Execution and safety

The 8,336 predictions covered 833.6 simulated seconds in 880.9 summed trial seconds. Median inference was 99.04 ms and p95 was 103.96 ms. 2,479 predictions exceeded the 100 ms budget. Timing excludes some non-inference overhead. Keep paused physics for comparisons.

There were zero MuJoCo warnings and zero joint-limit violations, zero teacher torque and at most 0.0238 mm grasp separation. Six cases reached 3.5 Nm, including five successes. Torque saturation alone does not explain the failures. Peak sampled GPU temperature was 81.03°C. No training occurred.

Recompute from the archived JSON files with `python3 -BS baseline84.py --score` and `python3 -BS summarize84.py`. Execution used `DRIVEARM_METRICS_ONLY=1 bash phase2.sh screen` inside the dedicated workstation directory with the lock present. Preserve these files in place and use a fresh results root for a future policy.
