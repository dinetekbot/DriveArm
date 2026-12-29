# DriveArm V2-7500 execution handoff

## Current state

Cyberwave holds a verified checkpoint archive in the authorized workspace. The private catalog import returned HTTP 403. A fresh list returned zero matching models. No model UUID, joint binding, controller assignment, workload, autonomous Cyberwave drive or Hub upload exists from this attempt. No credit change was observed across these operations. Environment owner permissions were confirmed. The denied capability is model import, and its exact permission or feature gate remains unknown.

The existing [monitoring demonstration](CYBERWAVE_INTEGRATION.md) remains usable independently. Do not run it concurrently with the execution adapter, which expects an idle twin.

## What was verified

- All seven original pretrained_model hashes matched the frozen step-7500 manifest, including model.safetensors SHA-256 `213b4c4475310c2bb908a514539834ca138c5e7faafdf0e5c3a80a3c36235e7e`. No weights changed. Both normalization tensor files were independently reproduced byte-for-byte from 80 float32 entries in the 84-episode, 16,444-frame training statistics. Their SHA-256 is `f3d65df4c36614304d036296a077bab0b8014349cc63760364e2f8ee35d493d1`.
- LeRobot 0.4.4 SmolVLA, FP32, no AMP or PEFT. Input is one RGB road image, 320 × 200, mapped from observation.images.road to observation.images.camera1. The preprocessor batches, adds the SmolVLA newline, tokenizes the task up to 48 tokens, moves to device and applies mean/std to state. Visual normalization is identity after conversion to [0,1]. The exact task is “Steer the vehicle along the road.”
- Observation state and absolute actions both use six radians ordered _1, _2, _3, _4, _5, _6. No ALOHA conversion, delta targets, extra gripper field or dimensional truncation. The action postprocessor undoes normalization once. The model predicts 50 × 6. Apply row zero and request fresh observations after 50 physics steps of 2 ms each. The public base catalog's 32/32 and OpenARM's 24/8 dimensions are both unsuitable.
- Private release held under outputs/cw-policy on the original workstation. src/cw_release.py replaces two local model and tokenizer references with the SmolVLM2-500M-Video-Instruct repository ID and clears pretrained_path on a copy. The original nested text configuration overrides bfloat16 to float32. src/cw_parity.py uses the existing local FP32 tokenizer/config for both loads, so remote backbone resolution, precision and worker preprocessing remain unproven.
- Original and staged copies produced identical 5 × 50 × 6 predictions on real development frames 0, 36, 72, 108, 144. Both matched the archived first actions exactly. We seeded CUDA with 21 and advanced unused noise draws. Original call durations in milliseconds were 373.22, 108.19, 110.03, 109.72, 110.90. Staged durations were 117.95, 111.41, 111.25, 113.13, 111.79. These include preprocessing and action decoding on the workstation. This small sample already exceeds the 100 ms real-time budget. Keep physics paused. Peak sampled GPU temperature was 44.12 °C with at least 45,300 MiB free.
- The local actuator test passed 145 archived first actions through simulated SDK responses, then through the existing teaching.run active branch. The 14.5 s control trace matched the archived progress, lateral position, wheel angle and time within 1e-7. Maximum absolute joint deviation was 1.30e-14 rad or less. Teaching torque was zero. Clearance at each control boundary stayed positive. This is a replay test, not a new policy rollout or continuous footprint audit.
- No cloud inference or command latency has been measured. The previous monitoring round trip is a different path. The execution client times submission through result, including queue and polling. Separate network from worker inference only with confirmed worker timestamps.

## Private archive and recovery

src/cw_archive.py packages eight root files in metadata-first order. They are config.json, policy_preprocessor.json, policy_postprocessor.json, their two processor tensor files, drivearm.json, README.md and model.safetensors. No train_config, optimizer, recordings, workstation paths or credentials are included. Upload occurred directly from the workstation via a signed storage PUT. The SDK key stayed on Fedora. The attachment is 1,100,136,462 bytes with SHA-256 `fcb05c518a5e4bcce4fd2c10ec3623aa55d6229064be4e7e845965564491f32c`. Storage was about 28 GiB after staging, plus 1.03 GiB for the archive. The partition had 193 GiB available before staging.

Keep the ignored local files outputs/cw-policy/archive.json and private-import.json. The latter identifies the completed attachment. Never paste a signed URL or credentials into a ticket. Only after Cyberwave enables the missing access, resume from the project root.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python src/cw_import.py --private-import
OPENBLAS_NUM_THREADS=1 .venv/bin/python src/cw_binding.py
```

At the current journal stage no SSH connection or new upload is needed. The importer checks for a duplicate, validates attachment ownership, size and hash, requests visibility private, reads back the entry and checks the weights digest. Do not repeat a denied request without changed access. If the entry exists independently, reconcile it before continuing.

The [official playground](https://docs.cyberwave.com/feature-reference/ml-models/playground) also describes policy_repo_id plus immutable policy_revision. Stored weights take priority. For a future independently authorized Hub deployment, the same eight files would sit at the model repository root. Use the [Hub upload guide](https://huggingface.co/docs/huggingface_hub/main/guides/upload) with a newly created private repository, upload_folder restricted to these files, verify the commit and digests and confirm private worker access. No such upload is authorized for this run.

## Controlled execution plan

1. Read the catalog entry and manual joint draft. Require six state and action values, camera1, absolute output and identity scale 1 and offset 0 in SI units for all six joints. Check any unresolved assumptions and the model and asset fingerprints before saving a separate workspace binding. The public [playground setup](https://docs.cyberwave.com/feature-reference/ml-models/playground) describes conversion and hardware compatibility. Do not use a generic base policy or blindly trust an inferred mapping.
2. Use the [model run API](https://docs.cyberwave.com/api-reference/models/playground) for observation-synchronous inference, supplying an explicit PNG and measured state instead of a cached twin state. The adapter uses the asset and reviewed policy_joint_binding_uuid. It deliberately leaves the twin controller unassigned during this path. A second controller could issue asynchronous commands while physics is paused. There is no command receiver in the plant. The only consumed action must be the correlated response to the outstanding call.
3. After approval for credits and contract verification, run one diagnostic. Set MODEL and BINDING to the reviewed UUIDs and LIMIT to an approved positive credit threshold. The stop checks compare reported balances between requests. Delayed billing and already submitted jobs can exceed that threshold. This is not a provider-side spending cap.

```bash
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python src/cw_execution.py \
  --model "$MODEL" --binding "$BINDING" --credit-stop "$LIMIT" \
  --authorize-inference --single-probe
```

4. Remove --single-probe to compare all five stored observations without moving. The adapter requires a completed matching model UUID, a fresh execution ID, 10 Hz motion episode, exact joint names and finite 50 × 6 actions. It rejects unrecognized response formats and any first-action difference above 1e-5 rad. Remote sampling must support matching noise for a meaningful numerical comparison. Failure under independent noise is inconclusive. Resolve that with Cyberwave before driving. After parity, adding --steps 3 performs a short paused-physics test following the same five probes. Report credit and latency separately. Do not run a full course until costs and the worker response have been reviewed.
5. The adapter refuses active workflows, an assigned controller, hosted simulation, foreign joint traffic, stale or repeated results and unexpected archive versions. Create outputs/cw-policy/STOP to prevent the next application. Wait for the client to exit and inspect any pending cloud workload. A local stop does not cancel a submitted cloud job. A new invocation builds a fresh scene. Do not reuse pending actions across runs.
6. A separate native controller option exists in Studio under Workbench → Controllers. The SO-101 catalog returned 11 compatible policy records including mlmodel and vla types. Once the imported model is available, inspect the supported controller service, configure the reviewed model and binding, map color_camera to camera1, and verify the per-twin setup. The [Online Controller Lifecycle node](https://docs.cyberwave.com/feature-reference/workflows/online-controller-lifecycle) supports start, stop and a bounded duration using the workflow's Simulation target. It does not establish control of an externally stepped simulator or a reset protocol. Keep this path disabled until a worker can synchronize each observation and action and cancel its queue on reset. Never run both paths.

## Tests and support request

```bash
OPENBLAS_NUM_THREADS=1 outputs/learning-env/bin/python src/cw_release.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest tests.test_cw_execution tests.test_cw_integration
```

**For Cyberwave support**

Our SDK 0.7.6 workspace token successfully created and completed a large attachment. A subsequent read confirmed both length and SHA-256. POST /api/v1/mlmodels/import-policy with workspace_uuid, attachment_uuid, name and visibility private returned HTTP 403. The environment reports owner access and a subsequent catalog list shows no new entry. Which workspace entitlement or token scope permits importing an existing private LeRobot SmolVLA archive? Can your worker use a single PNG with explicit six-joint state, the saved processors, FP32 nested SmolVLM text config, a reproducible seed or supplied noise, and return the denormalized chunk with execution ID and worker timing? What is the credit cost per request, and is a persistent, externally stepped simulation policy session supported?
