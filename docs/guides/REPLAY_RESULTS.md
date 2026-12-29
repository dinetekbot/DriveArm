# V2 mechanical replay pilot

The recording path still samples RGB and six measured positions at 10 Hz. A V2 demonstration now uses five offline shoulder corrections. Each evaluates the preceding pass's steering residual over a 100 ms window starting 50 ms after the command. The final window extends the terminal residual. All other joint targets retain their measured future positions. The final replay executes fixed 10 Hz targets at 500 Hz physics with no trajectory feedback. Existing unplanned data keeps the original two-pass alignment.

## Attempt 4

| Execution | Passes after direct | Peak XY mm | Wheel MAE rad | Lag ms |
|---|---:|---:|---:|---:|
| Original 10 Hz hold | 2 | 94.02 | .002457 | 8 |
| Linear 10 Hz | 2 | 92.48 | .003808 | 14 |
| Hold 50 Hz | 2 | 109.23 | .003504 | 10 |
| Hold 500 Hz | 2 | 109.10 | .003731 | 10 |
| Original 10 Hz hold | 5 | 30.36 | .001668 | −2 |
| Shifted 10 Hz hold | 2 | 26.43 | .001300 | 6 |
| Shifted 10 Hz hold | 5 | 2.41 | .000556 | 0 |

Increasing rate also shortens endpoint preview. These comparisons do not isolate sampling from preview. The 10 Hz controls isolate window timing and pass count. The original two-pass run accumulated a heading discrepancy of about −0.61 degrees by 20 s. Final heading error changed from −0.463 degrees to approximately zero. The evidence supports poorly timed residual corrections and incomplete convergence as important contributors. It does not identify a unique actuator transfer function. No servo gains were changed.

Attempt 5 improved from 59.95 to 5.83 mm. A separate original S-curve comparison improved from 17.35 to 3.68 mm. Results cover limited conditions. No claim about learned driving or 30–50 m generalization follows.

## Verification

The isolated export (`outputs/v2-pilot-check/manifest.json`) passed admission, including full projected tire corners on both passes, RGB and label round trip, episode boundaries and normalization for 554 frames. Both files are V2-001. The curriculum counts attempt 4 once and preserves attempt 5 as a separate verified alternate. Original quality reports remain unchanged. Use the progress report (`outputs/v2-progress.json`) for training selection.

The one-off comparison scripts and raw replay inputs are archived locally.

The laptop reached a sampled 87°C during the S-curve run. A subsequent increase in thermal throttling blocked additional capture regression tests. Live webcam acquisition was not exercised. Check cooling before further local workloads.
