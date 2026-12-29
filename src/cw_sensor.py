"""Declare the external simulated road-camera route only on the DriveArm twin."""

import argparse
import json
import logging
from pathlib import Path

import cw_link as cw

SENSOR = dict(
    type="camera",
    name="color_camera",
    update_rate=10,
    parameters=dict(id="color_camera", width=320, height=200, fovy=64),
)


def structure(schema):
    return {
        k: {v["name"]: v for v in schema[k]} for k in ("links", "joints", "actuators")
    }


def provision(c, apply=False):
    twin = cw.inspect(c)
    old = twin.get_schema()
    if "color_camera" in twin.list_camera_sensor_ids():
        stored = next(x for x in old["sensors"] if x["name"] == "color_camera")
        cw.require(
            stored["parameters"] == SENSOR["parameters"]
            and stored["parent_link"] == "base",
            "Review existing camera",
        )
        print("Existing camera route. No change.")
        return
    cw.require(old.get("sensors") == [], "Existing sensors, refusing ambiguous change")
    print("Twin only, append", SENSOR)
    if not apply:
        return
    backup = Path("outputs/cw-integration/before-sensors.json")
    backup.parent.mkdir(exist_ok=True, parents=True)
    if not backup.exists():
        backup.write_text(json.dumps(old["sensors"]))
    cw.quiet(c)
    cw.require(twin.get_schema() == old, "Schema changed")
    # Camera relative to the fixed arm base, in MJCF camera axes.
    import math

    a = math.atan2(1, -0.21) / 2
    c.twins.add_sensor(
        cw.TWIN,
        SENSOR["name"],
        SENSOR["type"],
        parent_link="base",
        position=[0.0206153, -0.53, 0.28],
        orientation=[0, math.sin(a), math.cos(a), 0],
        update_rate=10,
        parameters=SENSOR["parameters"],
    )
    after = twin.get_schema()
    cw.require(structure(after) == structure(old), "Unexpected schema change")
    cw.require(
        "color_camera" in twin.list_camera_sensor_ids(), "Sensor not discoverable"
    )
    print("Camera discoverable, robot structure unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        with cw.client() as c:
            provision(c, args.apply)
    except Exception as exc:
        print(
            type(exc).__name__,
            getattr(exc, "status_code", None),
            getattr(exc.__cause__, "status", None),
        )
        raise SystemExit(1) from None
