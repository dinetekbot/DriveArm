"""Bounded, simulation-only SDK probe for the existing DriveArm SO-101."""

import logging
import os
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from cw_config import setting

from cyberwave import Cyberwave
from cyberwave.manifest.driver_config import (
    JOINT_UPDATE_TOPIC_SLUG as JOINT_UPDATE_TOPIC_SLUG,
)

WORKSPACE = setting("CYBERWAVE_WORKSPACE_UUID")
ENV = setting("CYBERWAVE_ENVIRONMENT_UUID")
TWIN = setting("CYBERWAVE_TWIN_UUID")
ASSET = setting("CYBERWAVE_ASSET_UUID")
NAMES = tuple(f"_{i}" for i in range(1, 7))


def require(ok, reason):
    if not ok:
        raise SystemExit(reason)


def client():
    require(all((WORKSPACE, ENV, TWIN, ASSET)), "Configure Cyberwave UUIDs as described in README.md")
    require(version("cyberwave") == "0.7.6", "Use validated Cyberwave SDK 0.7.6")
    if not os.getenv("CYBERWAVE_API_KEY") and Path(".env").is_file():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("CYBERWAVE_API_KEY="):
                os.environ["CYBERWAVE_API_KEY"] = (
                    line.partition("=")[2].strip().strip("'\"")
                )
                break
    key = os.getenv("CYBERWAVE_API_KEY")
    require(key, "Missing CYBERWAVE_API_KEY")
    c = Cyberwave(
        api_key=key, mode="simulation", environment_id=ENV, workspace_id=WORKSPACE
    )
    cfg = c.config
    require(
        cfg.runtime_mode == "simulation"
        and cfg.source_type == "sim"
        and cfg.base_url == "https://api.cyberwave.com"
        and cfg.verify_ssl
        and cfg.mqtt_use_tls
        and cfg.mqtt_host == "mqtt.cyberwave.com"
        and not cfg.topic_prefix,
        "Unexpected SDK endpoint or source",
    )
    return c


def quiet(c):
    require(
        not c.environments.simulations.list(ENV),
        "Hosted simulation present. No publishing.",
    )


def recordings(c):
    day = datetime.now(UTC).date()
    items = c.environments.recordings.list(
        ENV, start=day, end=day, twin_uuids=[TWIN], include_unready=True, limit=20
    )
    return {
        item.uuid: (
            item.processing_status,
            [x.value for x in item.types],
            (item.readiness or {}).get("state"),
        )
        for item in items
    }


def credits(c):
    try:
        org = next(w.organization for w in c.workspaces.list() if w.uuid == WORKSPACE)
        return c.api.src_app_api_credits_get_organization_credits(
            org, _request_timeout=10
        ).balance_credits
    except Exception as exc:
        return type(exc).__name__


def inspect(c):
    env = c.environments.get(ENV)
    require(env.uuid == ENV and env.workspace_uuid == WORKSPACE, "Environment mismatch")
    arm = c.twins.get_raw(TWIN)
    require(
        arm.environment_uuid == ENV and arm.asset_uuid == ASSET and arm.uuid == TWIN,
        "Twin mismatch",
    )
    require(not arm.controller_policy_uuid, "Controller assigned")
    quiet(c)
    twin = c.twin(twin_id=TWIN)
    require(tuple(twin.joints.list()) == NAMES, "Joint order changed")
    print(
        "Verified",
        env.name,
        arm.name,
        "cameras",
        twin.list_camera_sensor_ids(),
        flush=True,
    )
    return twin


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        with client() as c:
            arm = inspect(c)
            print("credits", credits(c))
            print(
                "twins",
                [
                    (x.name, x.asset_uuid == ASSET)
                    for x in c.environments.get_twins(ENV)
                ],
            )
            print("sensors", arm.list_camera_sensor_ids())

    except Exception as exc:
        print(type(exc).__name__, getattr(exc, "status", None))
        raise SystemExit(1) from None
