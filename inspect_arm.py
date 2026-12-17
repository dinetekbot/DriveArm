"""Read the existing DriveArm SO-101 without creating or moving a twin."""

import logging
import math
import os
import time
from pathlib import Path

from cyberwave import Cyberwave
from cyberwave.data.state_representation.space.joint import parse_joint_mqtt_payload

ASSET = "the-robot-studio/so101"


def api_key():
    key = os.getenv("CYBERWAVE_API_KEY")
    if not key and Path(".env").is_file():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("CYBERWAVE_API_KEY="):
                key = line.partition("=")[2].strip().strip("'\"")
                break
    if not key:
        raise SystemExit("Set CYBERWAVE_API_KEY locally before discovery.")
    return key


def check_mode(client):
    if (client.config.runtime_mode, client.config.source_type) != ("simulation", "sim"):
        raise SystemExit("Expected simulation mode and sim state source.")


def normalized(name):
    return "".join(c for c in name.casefold() if c.isalnum())


def is_test_scene(name):
    key = normalized(name)
    return key in {"drivearmtest", "drivearmtestenvironment", "drivearmtestscene"}


def discover(client, environment_id):
    workspaces = client.workspaces.list()
    if len(workspaces) != 1:
        raise SystemExit("Use a key scoped to one workspace.")
    envs = [e for e in client.environments.list()
            if e.workspace_uuid == workspaces[0].uuid]
    if environment_id:
        envs = [e for e in envs if e.uuid == environment_id]
    else:
        envs = [e for e in envs if normalized(e.name) == "drivearm" or is_test_scene(e.name)]
    for env in envs:
        print("Candidate environment", env.name, env.uuid)
    if len(envs) != 1:
        raise SystemExit("Select the DriveArm test scene with CYBERWAVE_ENVIRONMENT_ID.")
    env = envs[0]
    matches = []
    for twin in client.twins.list(environment_id=env.uuid):
        if twin.environment_uuid != env.uuid:
            raise SystemExit("Unexpected environment in twin list.")
        asset = client.assets.get(twin.asset_uuid)
        if asset.registry_id == ASSET or asset.registry_id_alias == ASSET:
            matches.append((twin, asset))
    if len(matches) != 1:
        raise SystemExit(f"Expected one {ASSET} twin, found {len(matches)}.")
    twin, asset = matches[0]
    print("Twin", twin.name, twin.uuid, ASSET)
    arm = client.twin(twin_id=twin.uuid)
    if arm.environment_id != env.uuid or arm.uuid != twin.uuid:
        raise SystemExit("Twin identity changed.")
    schema = asset.universal_schema or client.assets.get_universal_schema(asset.uuid)
    limits = {j["name"]: j.get("limits") or {} for j in schema["joints"]}
    return arm, {name: limits[name] for name in arm.joints.list()}


def measured(payload, names, start):
    if payload.get("source_type") != "sim":
        return {}
    stamp = payload.get("timestamp")
    if not isinstance(stamp, (int, float)) or not start <= stamp <= time.time():
        return {}
    batch = parse_joint_mqtt_payload(payload, controllable_names=set(names))
    return {k: v for k, v in batch.positions.items() if math.isfinite(v)}


def inspect(client):
    check_mode(client)
    print("SDK mode simulation, source sim")
    arm, limits = discover(client, os.getenv("CYBERWAVE_ENVIRONMENT_ID"))
    if not limits:
        raise SystemExit("No controllable joints in schema.")
    for name, bounds in limits.items():
        print(name, "limits (rad)", bounds.get("lower"), bounds.get("upper"))
    positions = {}
    start = time.time()
    arm.subscribe_joints(lambda payload: positions.update(measured(payload, limits, start)))
    time.sleep(5)
    for name in limits:
        print(name, "position (rad)", positions.get(name, "unverified"))
    if positions.keys() != limits.keys():
        raise SystemExit("Incomplete timestamped sim feedback during the five-second sample.")


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        cw = Cyberwave(api_key=api_key(), mode="simulation")
        try:
            inspect(cw)
        finally:
            cw.disconnect()
    except Exception as exc:
        # SDK errors can include request details. Keep credentials out of logs.
        raise SystemExit(f"Inspection failed ({type(exc).__name__})") from None
