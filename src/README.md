# Working on DriveArm

Run commands from the repository root. The launchers select the appropriate Python environment. To run a module directly, use a path such as `.venv-human/bin/python src/record_v3.py --status`.

| Area | Start here |
| --- | --- |
| Scene and mechanics | `vehicle.py`, `steering.py`, `bodywork.py`, `teaching.py` |
| Roads and lap scoring | `roads.py`, `circuits.py`, `stress.py`, `challenge.py` |
| Live policy | `challenge.py` → `drivearm_policy.py` → `teaching.py` |
| Webcam and datasets | `finger.py`, `drive.py`, `record_v3.py`, `human_dataset.py` |
| Training and notebook packaging | `train.py`, `train_colab.py`, `package_circuits.py`, `package_v2_routes.py`, `package_v3.py` |
| Cyberwave | `cw_config.py`, `cw_monitor.py`, `cw_loop.py` and the [integration guide](../docs/CYBERWAVE_LOOP.md) |
| Installation and checks | `deployment.py`, `release_assets.py`, `export_arm.py` |

The policy commands the six arm motors. Keep measured wheel rotation as the steering input and keep route geometry out of the policy observations.

## Checks

After human setup, run the following local checks without starting a webcam or training job.

```bash
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl .venv-human/bin/python -m unittest tests.test_v2_routes tests.test_record_v3 tests.test_deployment
```

For interactive imports use `PYTHONPATH=src`. Notebook packagers intentionally preserve the flat filenames inside private archives.

## Other directories

- `circuits/` contains route configurations and checksums.
- `scripts/` holds auxiliary launchers, including batch recording and release checks.
- `requirements/` contains dependencies for optional environments. The base installation uses `requirements.txt`.
- `docs/` and `reports/` contain guides, evaluation data and supporting evidence.
- `video/` contains the submission editor. Running DriveArm does not require it.
- `outputs/` is local and ignored. Keep recordings, model files and credentials out of commits.

The [original experiment snapshot](https://github.com/dinetekbot/DriveArm/tree/3ddc38b) preserves retired workstation and benchmark scripts.
