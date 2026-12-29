"""Bounded simulation-only Cyberwave inference. No MQTT commands or controller binding writes."""

import argparse
import json
import logging
import shutil
import tempfile
import threading
import time
from contextlib import chdir
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import numpy as np
from cyberwave.rest.api.cloud_node_workloads_api import CloudNodeWorkloadsApi
from cyberwave.rest.api.policy_joint_bindings_api import PolicyJointBindingsApi
from cyberwave.rest.models.ml_model_run_result_schema import MLModelRunResultSchema
from cyberwave.rest.models.ml_model_run_schema import MLModelRunSchema

import cw_link as cw
from cw_monitor import decode
from cw_release import JOINTS, ROOT, SHA, TASK, check, digest
from cw_source import PREFIX, packet

FEED = Path("outputs/cw-integration/control.ndjson")
BASE = Path("outputs/v2-results/dev-7500/control.json")
PROBES = (0, 36, 72, 108, 144)


def reference():
    check(
        digest(FEED)
        == "62c3a43b148fc9e897a608374244980309b529fad1bcd99e397da2b379c8d28e",
        "Unverified observation stream",
    )
    check(
        digest(BASE)
        == "48d8ade2ee060b3381774b3cfa4178e023cd87d666c5b87c921e530b4ba23864",
        "Unverified development trace",
    )
    baseline = json.loads(BASE.read_text())
    samples = [
        json.loads(line[len(PREFIX) :])
        for line in FEED.read_text().splitlines()
        if line.startswith(PREFIX)
    ]
    check(samples.pop()["sha"] == baseline["v2_sha256"] == SHA, "Wrong weights")
    check(len(samples) == len(baseline["trace"]) == 145, "Incomplete reference")
    for i, (s, row) in enumerate(zip(samples, baseline["trace"], strict=True)):
        check(
            s["step"] == i and abs(s["sim"] + 0.1 - row[0]) < 1e-7,
            "Wrong control interval",
        )
    return samples, np.asarray(baseline["trace"])[:, 4:]


def request(s, binding):
    decode(s)
    check(s["mode"] == "V2-7500", "No teaching packets")
    # Use the unmodified RGB PNG, never the marked monitor stream or latest twin pose.
    return MLModelRunSchema(
        prompt=TASK,
        image_base64=s["rgb"],
        robot_state=dict(
            joint_names=JOINTS,
            joint_positions=np.asarray(s["q"], np.float32).tolist(),
            timestamp_ms=100 * s["step"],
        ),
        robot_context=dict(asset_uuid=cw.ASSET, policy_joint_binding_uuid=binding),
    )


def validate_binding(b, model):
    check(
        str(b["model_uuid"]) == model
        and str(b["workspace_uuid"]) == cw.WORKSPACE
        and str(b["asset_uuid"]) == cw.ASSET
        and b["joint_order"] == JOINTS
        and not b["unresolved"],
        "Unreviewed joint binding",
    )
    transforms = b["joint_value_transforms"]
    check(
        set(transforms) == set(JOINTS)
        and all(t["scale"] == 1 and t["offset"] == 0 for t in transforms.values()),
        "Expected identity SI binding",
    )


def extract(result, model):
    check(
        result.status == "completed"
        and result.model_uuid == model
        and result.actions is not None,
        "Unverified or missing motion episode",
    )
    ep = result.actions
    check(
        ep.joint_names == JOINTS and ep.fps == 10, "Wrong joint names or control rate"
    )
    a = np.asarray(ep.action, dtype=float)
    check(
        a.shape == (50, 6) and np.isfinite(a).all(),
        "Expected 50 by 6 denormalized chunk",
    )
    return a[0].copy()


class Cloud:
    def __init__(self, c, args):
        self.c, self.args = c, args
        self.used = set()
        self.times = []
        self.before = self.balance()
        self.check_source()

    def balance(self):
        value = Decimal(str(cw.credits(self.c)))
        check(value.is_finite() and value >= 0, "No credit reading")
        return value

    def check_source(self):
        args = self.args
        m = self.c.api.src_app_api_mlmodels_get_mlmodel(args.model, _request_timeout=15)
        check(
            m.workspace_uuid == cw.WORKSPACE
            and m.uuid == args.model
            and m.visibility == "private"
            and m.model_provider_name == "lerobot"
            and m.output_format == "action"
            and not m.inference_issue
            and m.is_cloud_compatible,
            "Unexpected deployment",
        )
        release = json.loads((ROOT / "private-import.json").read_text())
        check(
            release["stage"] == "verified"
            and release["model"] == args.model
            and release["updated_at"] == m.updated_at
            and release["sha"]
            == json.loads((ROOT / "archive.json").read_text())["sha256"],
            "Unverified or changed private archive",
        )
        check(
            m.metadata.get("state_dim") == 6
            and m.metadata.get("action_dim") == 6
            and m.metadata.get("camera_slots") == ["camera1"]
            and m.metadata.get("output_space") == "absolute",
            "Unexpected private model metadata",
        )
        b = PolicyJointBindingsApi(
            self.c.api.api_client
        ).src_app_api_policy_joint_bindings_get_binding(
            args.binding, _request_timeout=15
        )
        validate_binding(b, args.model)
        return m.updated_at

    def call(self, s):
        args = self.args
        start = time.monotonic()
        result = self.c.api.src_app_api_mlmodels_run_mlmodel(
            args.model, request(s, args.binding), _request_timeout=30
        )
        if result.status == "queued":
            uid = result.workload_uuid
            check(uid not in self.used, "Repeated workload")
            self.used.add(uid)
            api = CloudNodeWorkloadsApi(self.c.api.api_client)
            while time.monotonic() - start < 60:
                w = api.src_app_api_cloud_node_workloads_get_workload(
                    uid, _request_timeout=10
                )
                check(
                    str(w.uuid) == uid and str(w.mlmodel_uuid) == args.model,
                    "Workload mismatch",
                )
                if w.status == "completed":
                    result = MLModelRunResultSchema.model_validate(
                        w.command_params["result"]
                    )
                    break
                check(
                    w.status in ("queued", "pending", "running", "starting"),
                    "Worker stopped",
                )
                time.sleep(1)
        elapsed = time.monotonic() - start
        check(
            elapsed < 60
            and result.execution_uuid
            and result.execution_uuid not in self.used,
            "Expired or uncorrelated output",
        )
        self.used.add(result.execution_uuid)
        self.times.append(round(1000 * elapsed, 2))
        return extract(result, args.model)


def compare(infer):
    samples, expected = reference()
    errors = []
    for i in PROBES:
        delta = np.abs(infer(samples[i]) - expected[i])
        check(delta.shape == (6,) and np.isfinite(delta).all(), "Invalid probe")
        errors.append(delta)
    maxima = np.max(errors, axis=0)
    print(
        "Maximum absolute first-action error per joint (rad)",
        maxima.tolist(),
        flush=True,
    )
    check(
        np.all(maxima <= 1e-5),
        "Prediction parity not demonstrated. Check sampling noise, camera, dtype and action mapping before driving.",
    )
    return maxima


def new_scene():
    from stress import scene
    from stress_suite import suite

    case = next(v for v in suite() if v.name == "control")
    root = Path("outputs/cw7").resolve()
    with tempfile.TemporaryDirectory(dir="outputs") as tmp, chdir(tmp):
        p = Path("outputs/cw7")
        p.mkdir(parents=True)
        shutil.copy(root / "mujoco_scene.xml", p)
        (p / "assets").symlink_to(root / "assets", target_is_directory=True)
        return (case, *scene(case))


def step(case, road, m, d, target, *, audit=False):
    from stress import clearance, t

    check(m.opt.disableactuator == 1 << t.TEACHER, "Teaching actuator enabled")
    ramp = np.minimum(case.speed, 0.9 * (d.time + t.DT * np.arange(1, t.HOLD + 1)))
    r = t.run(m, arm=target[None, :], speed=ramp, data=d, max_speed=case.speed, capture_tires=audit)
    gap = float(r["gap"].max())
    check(
        gap < 0.001 and not d.warning.number.any() and np.max(abs(r["angle"])) < 0.7,
        "Mechanical stop",
    )
    progress, lateral = road.locate(d.qpos[:2])
    margin = float(clearance(road, m, d)[1].min())
    extra = {}
    if audit:
        check(np.all(r["ctrl"][:, :6] == target), "Motor application mismatch")
        pose = r["tire_pose"][1:]
        axis = pose[:, :, 2:]
        corners = np.stack([pose[:, :, :2] + a*.038*axis + b*t.vehicle.TIRE*axis[:, :, ::-1]*[1,-1]
                            for a in (-1,1) for b in (-1,1)])
        lateral_tires = road.lateral(corners.reshape(-1,2)).reshape(4,t.HOLD,4)
        margins = road.width - abs(lateral_tires).max(axis=(0,2))
        margin = float(margins.min())
        extra["inside_steps"] = int((margins > 0).sum())
    return dict(
        seconds=d.time,
        progress=float(progress),
        lateral=float(lateral),
        gap_mm=gap * 1000,
        clearance_m=margin,
        **extra,
        teacher_Nm=float(abs(r["force"][:, -1]).max()),
    )


def drive(infer, guard, limit):
    import drive as human
    from stress import camera, mj

    case, road, m, d = new_scene()
    with mj.Renderer(m, height=200, width=320, max_geom=10000) as renderer:
        for i in range(limit):
            guard()
            s = packet(camera(human.observation(renderer, d), case), d, "V2-7500")
            start = time.monotonic()
            target = infer(s)
            guard()
            check(
                time.monotonic() - start < 60
                and s["step"] == i
                and s["sim"] == d.time
                and np.array_equal(d.qpos[7:13], s["q"]),
                "Stale response",
            )
            row = step(case, road, m, d, target)
            print(json.dumps(row), flush=True)
            if row["clearance_m"] <= 0 or row["progress"] >= case.length:
                break


def main():
    p = argparse.ArgumentParser()
    for k in ("model", "binding"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--authorize-inference", action="store_true")
    p.add_argument(
        "--single-probe", action="store_true", help="One prediction only, no driving"
    )
    p.add_argument(
        "--steps", type=int, choices=range(0, 151), default=0, metavar="0..150"
    )
    p.add_argument("--credit-stop", type=Decimal, required=True)
    args = p.parse_args()
    check(
        args.authorize_inference
        and args.credit_stop.is_finite()
        and args.credit_stop > 0,
        "Explicit credit authorization required",
    )
    check(not (args.single_probe and args.steps), "Single probe cannot drive")
    UUID(args.model)
    UUID(args.binding)
    logging.disable(logging.CRITICAL)
    with cw.client() as c:
        cw.inspect(c)
        cloud = Cloud(c, args)
        revision = cloud.check_source()
        topic = cw.JOINT_UPDATE_TOPIC_SLUG.format(twin_uuid=cw.TWIN)
        conflict = threading.Event()
        # This client never publishes. Any joint traffic is another source.
        c.mqtt.connect()
        c.mqtt.subscribe(
            topic, lambda _: conflict.set(), subscriber_key="drivearm-exclusive"
        )
        deadline = time.monotonic() + 20
        while not c.mqtt.is_subscribed(topic):
            check(time.monotonic() < deadline, "No joint guard subscription")
            time.sleep(0.1)
        time.sleep(2)

        def exclusive():
            check(
                c.mqtt.connected
                and c.mqtt.is_subscribed(topic)
                and not c.mqtt.disconnect_count
                and not conflict.is_set(),
                "Foreign joint source or disconnected guard",
            )

        def guard():
            exclusive()
            check(not (ROOT / "STOP").exists(), "Stop requested")
            cw.quiet(c)
            check(
                not c.twins.get_raw(cw.TWIN).controller_policy_uuid,
                "Controller assigned",
            )
            check(
                not any(
                    w.workspace_uuid == cw.WORKSPACE and w.is_active and w.is_running()
                    for w in c.workflows.list()
                ),
                "Workflow running",
            )
            check(cloud.check_source() == revision, "Model revision changed")
            remaining = cloud.balance()
            check(
                remaining > 0 and cloud.before - remaining < args.credit_stop,
                "Credit stop",
            )
            exclusive()

        def probe(s):
            guard()
            return cloud.call(s)

        try:
            if args.single_probe:
                samples, expected = reference()
                delta = abs(probe(samples[0]) - expected[0])
                print("First target absolute error in radians", delta.tolist())
                guard()
                return
            compare(probe)
            guard()
            if args.steps:
                drive(cloud.call, guard, args.steps)
        finally:
            print("Round trip ms including queue", cloud.times, flush=True)
            print("Credit balance change", cloud.before - cloud.balance(), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Stopped", type(e).__name__, getattr(e, "status", None))
        raise SystemExit(1) from None
