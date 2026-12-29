"""Bounded, simulation-only SDK probe for the existing DriveArm SO-101."""

import argparse
from datetime import datetime, timezone
import queue
import resource
import uuid
import logging
import os
from pathlib import Path
import time
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from cyberwave import Cyberwave
from cyberwave.manifest.driver_config import JOINT_UPDATE_TOPIC_SLUG

WORKSPACE = "fe8ebb75-9a59-457d-8c66-18ef37ef396d"
ENV = "4b319b6f-864a-4af6-92ab-4b425f5dc0b0"
TWIN = "4e911c81-12a7-4cd1-860d-5ba34e0b6c51"
ASSET = "89696429-d5d7-4243-85be-ac0d3c148044"
NAMES = tuple(f"_{i}" for i in range(1, 7))
SOURCE = Path("outputs/cw7/mujoco_scene.xml")
CAM = TWIN.replace("-", "") + "__color_camera"


def require(ok, reason):
    if not ok:
        raise SystemExit(reason)


def client():
    if not os.getenv("CYBERWAVE_API_KEY") and Path(".env").is_file():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("CYBERWAVE_API_KEY="):
                os.environ["CYBERWAVE_API_KEY"] = line.partition("=")[2].strip().strip("'\"")
                break
    key = os.getenv("CYBERWAVE_API_KEY")
    require(key, "Missing CYBERWAVE_API_KEY")
    c = Cyberwave(api_key=key, mode="simulation", environment_id=ENV, workspace_id=WORKSPACE)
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


def load():
    root = ET.parse(SOURCE).getroot()
    root.find("compiler").set("assetdir", str(SOURCE.parent.resolve() / "assets"))
    ET.SubElement(
        root.find("worldbody"),
        "camera",
        name=CAM,
        pos=".57 -.59 .46",
        xyaxes=".59 .8 0 -.36 .27 1",
        fovy="47",
    )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    require(m.nq == m.nv == m.nu == 6 and m.ncam == 1, "Expected isolated arm")
    for i, n in enumerate(NAMES):
        require(
            m.joint(i).name == TWIN.replace("-", "") + "__" + n
            and m.actuator_trnid[i, 0] == i
            and m.jnt_limited[i]
            and m.jnt_type[i] == mj.mjtJoint.mjJNT_HINGE,
            "Arm mapping mismatch",
        )
    return m


def inspect(c, m):
    ws = [w for w in c.workspaces.list() if w.uuid == WORKSPACE]
    env = c.environments.get(ENV)
    require(
        len(ws) == 1 and env.uuid == ENV and env.workspace_uuid == WORKSPACE, "Wrong workspace"
    )
    print("T01", ws[0].name, env.name, env.uuid)
    t = c.twins.get_raw(TWIN)
    require(t.uuid == TWIN and t.environment_uuid == ENV and t.asset_uuid == ASSET, "Wrong twin")
    a = c.assets.get(ASSET)
    require(a.registry_id == "the-robot-studio/so101", "Wrong catalog asset")
    schema = a.universal_schema or c.assets.get_universal_schema(ASSET)
    limits = {j["name"]: j["limits"] for j in schema["joints"] if j["name"] in NAMES}
    require(
        np.allclose(m.jnt_range, [[limits[n]["lower"], limits[n]["upper"]] for n in NAMES]),
        "Limits differ",
    )
    print(
        "T02",
        t.name,
        t.uuid,
        "schema order",
        list(limits),
        "local",
        NAMES,
        "rad",
        m.jnt_range.tolist(),
    )
    print(
        "sensors",
        len(t.capabilities.get("sensors") or []),
        len(schema.get("sensors") or []),
        "commands",
        list(t.mqtt_command_schema or {}),
        "controller",
        bool(t.controller_policy_uuid),
    )
    arm = c.twin(twin_id=TWIN)
    print(
        "sdk",
        arm.joints.list(),
        "supported",
        arm.driver.get_supported_commands()[:30],
        "stored joints",
        len(t.joint_states or {}),
    )
    print("simulation status", [s.status for s in c.environments.simulations.list(ENV)])

    print(
        "joint_control",
        {
            k: v
            for k, v in (t.mqtt_command_schema or {}).get("joint_control", {}).items()
            if isinstance(v, (bool, int, float)) or k in ("units", "mode", "topic")
        },
    )
    print("camera ids", arm.list_camera_sensor_ids())
    return t


def quiet(c):
    require(not c.environments.simulations.list(ENV), "Hosted simulation present. No publishing.")


def recordings(c):
    day = datetime.now(timezone.utc).date()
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


def accept(p, expected, now):
    """Only consume an outstanding target from the designated SDK peer."""
    require(expected is not None and p.get("source_type") == "sim_tele", "Unexpected publisher")
    stamp, value, session = expected
    require(
        p.get("session_id") == session and p.get("timestamp") == stamp and 0 <= now - stamp <= 0.5,
        "Stale or foreign command",
    )
    require(
        p.get("target_positions") == {"_1": value}
        and abs(value) <= 0.1
        and not any(k.startswith("target") and k != "target_positions" for k in p),
        "Unexpected target",
    )
    return p["target_positions"]["_1"]


class Link:
    def __init__(self, c, peer):
        self.tx = c.mqtt
        self.rx = peer.mqtt
        self.inbox = queue.Queue()
        self.received = []
        self.state = []
        self.pending = None
        self.commands = []
        self.sent = {}
        self.session = str(uuid.uuid4())
        topic = JOINT_UPDATE_TOPIC_SLUG.format(twin_uuid=TWIN)
        for mqtt, cb in [
            (self.tx, lambda payload: self.inbox.put(payload)),
            (self.rx, self.observe),
        ]:
            mqtt.connect()
            mqtt.subscribe(topic, cb, subscriber_key="drivearm-test")
        self.topic = topic
        self.arm = peer.twin(twin_id=TWIN)
        require(tuple(self.arm.joints.list()) == NAMES, "Joint list changed")
        self.sub = self.arm.joints.on_update(self.state.append)
        deadline = time.monotonic() + 15
        while not all(m.connected and m.is_subscribed(topic) for m in (self.tx, self.rx)):
            if time.monotonic() >= deadline or self.tx.disconnect_count or self.rx.disconnect_count:
                self.ready()
            time.sleep(.1)
        time.sleep(2)
        self.ready()
        require(self.inbox.empty() and not self.state, "Competing joint traffic")

    def ready(self):
        for mqtt in (self.tx, self.rx):
            require(
                mqtt.connected and not mqtt.disconnect_count and mqtt.is_subscribed(self.topic),
                f"MQTT connected={mqtt.connected} disconnects={mqtt.disconnect_count} "
                f"subscribed={mqtt.is_subscribed(self.topic)}",
            )

    def observe(self, p):
        if p.get("source_type") == "sim" and p.get("session_id") == self.session:
            self.received.append((time.time(), p["timestamp"], p["positions"]["_1"]))

    def request(self, value):
        self.ready()
        require(self.pending is None, "Outstanding target")
        stamp = time.time()
        self.pending = (stamp, value, self.rx.client_id)
        self.rx.update_joints_state(
            TWIN, {"_1": value}, source_type="sim_tele", timestamp=stamp, as_targets=True
        )

    def receive(self, d):
        self.ready()
        while not self.inbox.empty():
            p = self.inbox.get_nowait()
            require(isinstance(p, dict), "Non-object MQTT payload")
            if p.get("source_type") == "sim" and p.get("session_id") == self.session:
                continue
            now = time.time()
            value = accept(p, self.pending, now)
            self.pending = None
            self.commands.append((p["timestamp"], now, value))
            d.ctrl[0] = value
            print("T05 accepted", value, "rad", round(1000 * (now - p["timestamp"]), 1), "ms")
        if self.pending:
            require(time.time() - self.pending[0] < 0.5, "Command timeout")

    def publish(self, d):
        stamp = time.time()
        self.sent[stamp] = float(d.qpos[0])
        self.tx.update_joints_state(
            TWIN,
            dict(zip(NAMES, d.qpos.tolist())),
            velocities=dict(zip(NAMES, d.qvel.tolist())),
            source_type="sim",
            timestamp=stamp,
            session_id=self.session,
        )
        return stamp

    def report(self):
        self.ready()
        unique = {}
        for r, t, x in self.received:
            if self.sent.get(t) == x:
                unique.setdefault(t, (r - t) * 1000)
        matches = list(unique.values())
        print(
            "T03 sent, matched, twin callbacks, disconnects",
            len(self.sent),
            len(matches),
            len(self.state),
            self.tx.disconnect_count,
            self.rx.disconnect_count,
        )
        if matches:
            print("independent delivery p50/p95 ms", np.percentile(matches, [50, 95]))
        if self.state:
            values = [s["_1"] for s in self.state]
            print("peer twin range and final", min(values), max(values), values[-1])
        return len(matches)


def run(c, peer, m, mode):
    quiet(c)
    link = Link(c, peer)
    quiet(c)
    d = mj.MjData(m)
    camera = None
    if mode == "video":
        from camera_probe import Camera

        camera = Camera(m, link, TWIN, CAM)
    period = 0.1 if camera else 0.05
    steps = round(period / m.opt.timestep)
    before = resource.getrusage(resource.RUSAGE_SELF)
    start = time.monotonic()
    rows = []
    try:
        for i in range(200 if camera else 120):
            link.receive(d)
            if mode in ("telemetry", "video"):
                d.ctrl[0] = 0.08 * np.sin(np.pi * min(i, 90) / 90) ** 2
            elif i == 20:
                require(
                    len(link.received) > 5 and time.time() - link.received[-1][1] < 0.5,
                    "No independent baseline",
                )
                link.request(0.08)
            elif i == 70:
                require(
                    link.received
                    and time.time() - link.received[-1][1] < 0.5
                    and abs(link.received[-1][2] - 0.08) < 0.01,
                    "Motion unconfirmed",
                )
                link.request(0.0)
            mj.mj_step(m, d, nstep=steps)
            require(
                np.isfinite(d.qpos).all()
                and np.all(d.qpos >= m.jnt_range[:, 0])
                and np.all(d.qpos <= m.jnt_range[:, 1]),
                "Invalid joint state",
            )
            if camera:
                mj.mj_forward(m, d)
            stamp = link.publish(d)
            if camera:
                camera.capture(d)
            rows.append([stamp, d.time, *d.qpos, *d.ctrl])
            time.sleep(max(0, start + period * (i + 1) - time.monotonic()))
        elapsed = time.monotonic() - start
        time.sleep(0.4)
        link.receive(d)
    finally:
        try:
            link.tx.publish_telemetry_end(TWIN)
        finally:
            if camera:
                camera.close()
    matched = link.report()
    after = resource.getrusage(resource.RUSAGE_SELF)
    print(
        "T08 Hz, CPU % one core, peak MiB",
        len(rows) / elapsed,
        (after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime) * 100 / elapsed,
        after.ru_maxrss / 1024,
    )
    path = Path("outputs") / f"bridge-{mode}-{int(rows[0][0])}.npz"
    np.savez_compressed(
        path,
        samples=rows,
        commands=link.commands,
        observed=link.received,
        rgb=camera.frames if camera else [],
    )
    print(path, "_1 peak/final", max(r[2] for r in rows), d.qpos[0])
    require(
        matched == len(rows)
        and len(link.state) > 0
        and max(s["_1"] for s in link.state) > 0.07
        and abs(link.state[-1]["_1"]) < 0.01,
        "Peer verification missing",
    )
    if camera:
        require(len(camera.delays) > 1, "No independently verified camera stream")
    if mode == "loop":
        require(len(link.commands) == 2 and abs(link.received[-1][2]) < 0.01, "Return unverified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["inspect", "telemetry", "loop", "recordings", "video"],
        nargs="?",
        default="inspect",
    )
    mode = parser.parse_args().mode
    with client() as c:
        if mode == "recordings":
            print("T07", recordings(c))
            return
        m = load()
        if mode == "inspect":
            inspect(c, m)
            return
        t = c.twins.get_raw(TWIN)
        require(
            t.uuid == TWIN
            and t.environment_uuid == ENV
            and t.asset_uuid == ASSET
            and c.environments.get(ENV).workspace_uuid == WORKSPACE,
            "Unexpected target",
        )
        require(not t.controller_policy_uuid, "Controller assigned")
        with client() as peer:
            run(c, peer, m, mode)
        print("stored joints after", len(c.twins.get_raw(TWIN).joint_states or {}))


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Exception as exc:
        import traceback

        print(
            "Causes",
            [type(e).__name__ for e in (exc.__cause__, exc.__context__)],
            [
                s
                for s in (
                    "timeout",
                    "timed out",
                    "SSL",
                    "connection",
                    "403",
                    "401",
                    "422",
                    "DNS",
                    "resolve",
                    "proxy",
                    "certificate",
                )
                if s.lower() in str(exc).lower()
            ],
        )
        print(
            "Probe failed",
            type(exc).__name__,
            getattr(exc, "status_code", None),
            [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == __file__],
        )
        raise SystemExit(1) from None
