# External worker through Cyberwave MQTT (experimental)

**Just want to see joint angles and road video?** [Enable monitoring](RUNNING.md#4-monitor-your-own-simulation-through-cyberwave) and run `./demo.sh left`. No worker or session key is needed.

[Watch the verified SDK monitoring run at 4×](cyberwave/monitor-4x.mp4) or [inspect its measurements](cyberwave/telemetry.json).

The command bridge below is a separate experiment. Never run both on the same twin at once. It needs no hosted simulation or Cyberwave model registration. Use two independent processes. Both authenticate to Cyberwave, each with permission for the same isolated simulation twin. A fresh shared random key authenticates one session. No key, checkpoint or image belongs in Git.

The runtime sends a single signed MQTT request per step containing lossless road PNG, six measured positions, step and simulation time. The worker decodes the original camera image. Only RGB and positions go to the frozen predictor with its existing instruction. The reply binds six absolute radian targets to the request digest, nonce, worker and step. Both topics are under `cyberwave/twin/<twin>/drivearm/<session>/`. They are application topics, never hardware commands. There is no socket, file or local fallback carrying live data between processes. HMAC authenticates the messages but anyone granted topic read access could see simulated images and joint data. Use a private workspace.

The runtime starts the existing control bend with the teaching motor disabled. Only a validated response permits 50 steps of 2 ms. It checks for another joint publisher, assigned policy, running workflows, hosted simulation, broker disconnect, invalid targets, changed state or a 30 s action deadline. On failure it stops the run with physics held, without automatic resume. Begin again with a new session. Only one worker and runtime may use a given key. The workflow checks are snapshots, not a platform-wide lock.

## Launch

Use a sufficiently cooled host. Follow [SDK setup](RUNNING.md#4-monitor-your-own-simulation-through-cyberwave) in each checkout. Use the same resource UUIDs with your own credentials. Leave simulation, Studio controls and other publishers idle. Run the following once in a parent shell on a trusted host. Two machines can instead receive the same fresh 32-byte hex key via a private secret manager. Never post the key.

```bash
export DRIVEARM_SESSION="$(.venv/bin/python -c 'import secrets;print(secrets.token_hex(32))')"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python src/cw_loop.py worker probe &
.venv/bin/python src/cw_loop.py runtime probe
wait
unset DRIVEARM_SESSION
```

For reliable startup use two terminals with the same key, wait for the worker to print Subscribed, then launch the runtime within 90 s. Probe sends random handshake messages only. If startup races, stop both processes and use a new key. Do not run during thermal throttling.

For the five-tick recorded transport test, use a new key. The worker needs the checksummed original trace at `outputs/v2-results/dev-7500/control.json`. The runtime also needs that historical trace for validation, the matching `outputs/cw-integration/control.ndjson` and the exported SO-101 scene. These private fixtures are not included. The worker replies from historical actions only in replay mode. The runtime compares the received targets to the trace and never substitutes the expected values.

```bash
.venv/bin/python src/cw_loop.py worker replay --ticks 5
# Second terminal
.venv/bin/python src/cw_loop.py runtime replay --ticks 5
```

For a three-tick autonomous trial after checking the simulation workspace, install the SDK and camera extra at 0.7.6 in the separate [learning environment](RUNNING.md#3-run-the-frozen-policy-conditional-on-access) and verify dependency compatibility. This combined worker environment is untested. The inference worker needs the complete portable policy. The runtime needs the scene and EGL. Neither process needs the historical trace for policy mode.

```bash
outputs/learning-env/bin/python src/cw_loop.py worker policy --policy outputs/cw-policy/backup/policy --device cpu --ticks 3
# Second terminal, same fresh session
MUJOCO_GL=egl .venv/bin/python src/cw_loop.py runtime policy --ticks 3
```

Compare `outputs/cw-loop/<session>.jsonl` to the same prefix of the standalone control trace. Each row records progress, lateral offset, wheel angle, grip gap, teacher torque, clearance and number of compliant physics steps out of 50. Transport estimate is request round-trip minus worker processing, excluding the subsequent controller safety queries. Wall time includes those queries. An unanswered exchange cannot identify which direction dropped a packet. No automatic retry. Run offline protocol tests with `.venv/bin/python -m unittest tests.test_cw_loop`.

## Evidence so far

Two independent clients completed a signed broker handshake after an earlier disconnect stopped the first probe. Three local recorded control intervals passed all motor and tire checks, with 150/150 compliant steps, minimum clearance 0.4929 m and zero teacher torque. This was standalone replay. The paired replay was stopped during startup due to laptop overheating. No measured observation/action round trip, mediated trajectory or autonomous result is available yet.

## Launcher and action evidence

The [historical monitor](guides/CYBERWAVE_INTEGRATION.md) uses WebRTC and joint feedback. In the experimental policy loop the lossless camera request and prediction travel through the SDK broker. After each local step, the runtime uses SDK 0.7.6 `update_joints_state` with `as_targets=False`. It sends six measured angles and separately reports the six predictions applied by MuJoCo as `applied_position_targets`. This is simulation telemetry. No second servo controller is started. An exact session, timestamp, measurement and target echo is required within five seconds. Echoes never supply motor inputs. This checks broker delivery only. It cannot establish Studio rendering or persistent storage.

Use `./setup.sh cyberwave` for the runtime and `./setup.sh worker` for inference. Configure the key and IDs in `.env.drivearm` using [section 4](RUNNING.md#4-monitor-your-own-simulation-through-cyberwave). Use .venv-cyberwave/bin/python in place of .venv/bin/python for the preflight probes above. After verifying access, use a trusted shell with both environments installed. The worker needs sufficient memory and cooling. Wait for Subscribed before pressing Enter.

```bash
export DRIVEARM_SESSION="$(python3.11 -c 'import secrets;print(secrets.token_hex(32))')"
./demo.sh worker &
worker_pid=$!
read -r -p "Wait for worker subscription, then press Enter " </dev/tty
./demo.sh cyberwave
wait "$worker_pid"
unset DRIVEARM_SESSION CYBERWAVE_API_KEY
```

Review the newest outputs/cw-loop/*.jsonl. Require three applied rows, matching target echoes and zero unanswered requests before describing success. Check actual lane and grip metrics. Keep topic IDs and workspace identifiers out of public recordings. The combined learning and SDK installation and broker return remain unverified. Stop on any error. A private historical replay fixture is only needed for the separate recorded transport comparison.
