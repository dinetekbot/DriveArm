# Record human laps for the V3 pilot

Start with one lap on Orchard Park. Use a Linux desktop with a webcam and the existing human simulation setup. The launcher calls the human setup if needed.

```bash
./scripts/record_v3.sh easy
```

Click the driving window. Hold your full hand in view, point your index finger up and press **C** to center it. Press **Space** to start. Tilt your finger to steer. Small movements help. Return upright as the road straightens.

- **Space** pauses and resumes. If tracking disappears, show your hand again and press Space.
- **R** discards this take and returns to the start. **Q** exits and discards the unfinished lap.
- A tire crossing, simulation warning or timeout resets the attempt. A clean finish saves one raw lap and closes the window. Wait for the saved path before leaving.
- A clean finish prints the path to a road-camera MP4 next to the raw NPZ under `outputs/v3/`. The mirrored webcam feed stays in memory.

Run the quality check before spending time on more laps.

```bash
./scripts/record_v3.sh --prepare easy
./scripts/record_v3.sh --status
```

The check applies the existing five-pass motor calibration offline. It requires continuous valid tracking, clean tire footprints on the teaching lap and on arm-only reproduction, and the existing replay tolerances including 50 mm peak position difference. The active arm must reach within 5 cm of the finish. A human finish can still fail these checks. Inspect the rejection reason in `outputs/v3/easy/*.rejected.json` before collecting more. Retain the raw files. Calibration can take several minutes.

## Continue collection

Run `./demo.sh record` or `./scripts/record_v3.sh` for the same menu. Left turn, Right turn, Training S and Long Weave appear first. The remaining circuits are listed by name. Custom road reads `circuits/custom.json` with a centered start and a maximum teaching speed of 0.60 m/s. Keep the file unchanged through calibration and packaging. Complete one accepted pilot per layout first. The provisional targets are four per original circuit and three per alternative. Restarting the launcher preserves saved laps. It never restores a partial drive.

| Original | Alternative |
|---|---|
| `./scripts/record_v3.sh easy` | `./scripts/record_v3.sh demo-easy` |
| `./scripts/record_v3.sh normal` | `./scripts/record_v3.sh demo-normal` |
| `./scripts/record_v3.sh hard` | `./scripts/record_v3.sh demo-hard` |

## Prepare a private Kaggle or Tekbot training run

```bash
./scripts/record_v3.sh --prepare
./scripts/record_v3.sh --package
```

Packaging requires the local combined-84 release, the matching Colab input pair and at least one accepted lap. Check circuit coverage with `--status` first. The package includes all accepted laps and all 84 prior episodes. Keep both inputs and checkpoints private.

Import `outputs/kaggle/DriveArm-V3.ipynb` and attach the matching `DriveArm-v3.bin` plus the existing `DriveArm-inputs.bin` as private datasets. Enable Internet for installation and select a compatible GPU. Run through the disposable update. Check memory and loss before setting START to True in the last cell. Each run starts from frozen V2-7500. The experimental 300-step pilot uses AdamW at 1e-5 and pairs one original episode sample with one circuit sample per step. Each example uses 50 consecutive targets. The notebook saves candidate model folders every 100 steps under Kaggle working storage. Download them before closing the session. These are inference candidates without optimizer state.

On an authorized GPU workstation with the same dependencies and verified V2 policy, extract the training supplement to a new folder and run the matching repository script from the project root. Omit the steps and output options for a disposable update.

```bash
python3.11 -m zipfile -e outputs/kaggle/DriveArm-v3.bin outputs/v3-input
.venv-fresh/bin/python src/train_v3.py --data outputs/v3-input --policy outputs/cw-policy/backup/policy --steps 300 --output outputs/v3-pilot
```

GPU training and complete human laps remain unverified. The jury launcher stays on V2. Evaluate candidates separately before considering deployment. Any layout used for training becomes a demonstration route for that candidate. Reserve fresh roads for generalization tests.
