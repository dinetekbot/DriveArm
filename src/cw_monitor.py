"""Cyberwave return monitor. Accept only DriveArm road RGB and measured arm telemetry."""

import argparse
import base64
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from cyberwave.consumers.video import IncomingVideoStream
from cyberwave.sensor.camera_sim import SimCameraStreamer, ThreadSafeFrameBuffer
from cyberwave.sensor.manager import run_streamer_in_background

import cw_link as cw
from cw_source import PREFIX, SHA

SENSOR = "color_camera"
GUI = Path("outputs/finger/venv/bin/python")
GUI_PYTHON = os.getenv(
    "DRIVEARM_GUI_PYTHON", str(GUI) if GUI.is_file() else sys.executable
)
cv2.setNumThreads(1)


def decode(sample):
    if sample["mode"] not in ("V2-7500", "human"):
        raise ValueError("Invalid mode")
    values = np.array([sample["q"], sample["v"]], dtype=float)
    if (
        values.shape != (2, 6)
        or not np.isfinite(values).all()
        or not np.isfinite([sample["sim"], sample["wheel"]]).all()
    ):
        raise ValueError("Invalid measurements")
    if (
        not 0 <= sample["step"] < 4096
        or abs(sample["sim"] * 10 - sample["step"]) > 1e-5
    ):
        raise ValueError("Invalid clock")
    data = base64.b64decode(sample["rgb"], validate=True)
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (200, 320, 3):
        raise ValueError("Wrong camera dimensions")
    return bgr[:, :, ::-1].copy()


def mark(rgb, i):
    # The RGB observation remains intact. A separate footer identifies the returned frame.
    bits = np.array([(i >> j) & 1 for j in range(16)], np.uint8)
    out = np.zeros((240, 320, 3), np.uint8)
    out[:200] = rgb
    out[208:232] = np.repeat(bits * 255, 20)[None, :, None]
    return out


def number(frame):
    return sum(
        1 << j
        for j in range(16)
        if frame[212:228, 20 * j + 4 : 20 * j + 16].mean() > 127
    )


def own(p, sid):
    return (
        p.get("source_type") == "sim"
        and p.get("session_id") == sid
        and not any(k.startswith("target_") for k in p)
    )


class Receiver:
    def __init__(self, tx, rx, scoped):
        self.tx, self.rx = tx, rx
        self.sid = str(uuid.uuid4())
        self.samples = {}
        self.timestamps = {}
        self.matches = {}
        self.images = {}
        self.fault = threading.Event()
        self.stop = threading.Event()
        self.topic = cw.JOINT_UPDATE_TOPIC_SLUG.format(twin_uuid=cw.TWIN)
        self.buffer = ThreadSafeFrameBuffer(fps=30)
        self.stream = SimCameraStreamer(
            tx,
            self.buffer,
            width=320,
            height=240,
            fps=10,
            twin_uuid=cw.TWIN,
            camera_name=SENSOR,
            enable_health_check=False,
        )
        cw.require(
            hasattr(self.stream, "_should_record"), "SDK recording contract changed"
        )
        self.stream._should_record = False
        self.stream.stream_source = "simulation"
        instance = self.sid if scoped else None
        self.stream.stream_instance_id = instance
        self.reader = IncomingVideoStream(
            rx,
            cw.TWIN,
            sensor_id=SENSOR,
            stream_source="simulation",
            stream_instance_id=instance,
            timeout=15,
        )
        self.worker = None
        self.pending_images = {}
        self.viewer = None
        self.video = None
        self.metrics = {}
        self.report_metrics = False
        self.record = False
        self.replay = False
        self.displayed = 0
        self.views = 0

    def check(self):
        cw.require(
            not self.fault.is_set(),
            "Competing joint source or invalid feedback, stopped",
        )
        cw.require(
            all(
                m.connected and not m.disconnect_count and m.is_subscribed(self.topic)
                for m in (self.tx, self.rx)
            ),
            "Broker disconnected",
        )

    def setup(self):
        for mqtt, cb in ((self.tx, self.guard), (self.rx, self.receive)):
            mqtt.connect()
            mqtt.subscribe(self.topic, cb, subscriber_key="drivearm-monitor")
        deadline = time.monotonic() + 30
        while not all(
            m.connected and m.is_subscribed(self.topic) for m in (self.tx, self.rx)
        ):
            cw.require(time.monotonic() < deadline, "MQTT subscription timeout")
            time.sleep(0.1)
        time.sleep(2)
        self.check()
        self.worker = run_streamer_in_background(
            self.stream, self.stop, subscribe_to_commands=False
        )
        time.sleep(8)
        self.reader.start()
        self.check()
        print("Cyberwave peer connected", flush=True)

    def guard(self, p):
        if not own(p, self.sid):
            self.fault.set()

    def receive(self, p):
        try:
            self.guard(p)
            i = self.timestamps[p["timestamp"]]
            x, _ = self.samples[i]
            for field, k in [("positions", "q"), ("velocities", "v")]:
                if p[field] != dict(zip(cw.NAMES, x[k], strict=True)):
                    raise ValueError(field)
            self.matches[i] = (
                time.time() - p["timestamp"],
                [p["positions"][j] for j in cw.NAMES],
            )
        except Exception:
            self.fault.set()

    def publish(self, x):
        self.check()
        i = len(self.samples) + 1
        if x["mode"] == "V2-7500":
            cw.require(x["step"] == i - 1, "Out-of-sequence policy frame")
        if self.samples:
            cw.require(x["mode"] == self.samples[1][0]["mode"], "Mixed modes")
        rgb = decode(x)
        stamp = time.time()
        self.samples[i] = (x, rgb)
        self.timestamps[stamp] = i
        self.tx.update_joints_state(
            cw.TWIN,
            dict(zip(cw.NAMES, x["q"], strict=True)),
            velocities=dict(zip(cw.NAMES, x["v"], strict=True)),
            source_type="sim",
            timestamp=stamp,
            session_id=self.sid,
            as_targets=False,
        )
        cw.require(self.buffer.add_frame(mark(rgb, i)), "Frame buffer overrun")
        if getattr(self, "report_metrics", False) and (i - 1) % 10 == 0:
            bag = {
                "drivearm.run": self.sid,
                "drivearm.tick": i,
                "drivearm.sim_s": x["sim"],
                "drivearm.wheel_rad": x["wheel"],
                "drivearm.mode": x["mode"],
            }
            cw.require(
                self.tx.publish_metrics(
                    cw.TWIN, bag, timestamp=stamp, source_type="sim"
                ),
                "Metrics rejected",
            )
            self.metrics[i] = bag

    def poll(self, show):
        self.check()
        frame = self.reader.get_frame()
        if frame is None or frame.shape != (240, 320, 3):
            return
        i = number(frame)
        if i in self.samples and i not in self.images:
            x, rgb = self.samples[i]
            mae = float(np.abs(frame[:200, :, ::-1].astype(float) - rgb).mean())
            if mae < 18:
                self.images[i] = mae
                self.pending_images[i] = frame[:200].copy()
                if len(self.pending_images) > 50:
                    del self.pending_images[min(self.pending_images)]
        paired = self.pending_images.keys() & self.matches.keys()
        if (show or self.record) and paired:
            i = max(paired)
            img = self.pending_images[i]
            if i <= self.displayed:
                return
            x = self.samples[i][0]
            display = np.zeros((570, 800, 3), np.uint8)
            display[:500] = cv2.resize(img, (800, 500))
            cv2.putText(
                display,
                f"Cyberwave RX  |  {x['mode']} {'REPLAY' if self.replay else ''}  |  sim {x['sim']:.1f}s  |  #{i}",
                (12, 526),
                0,
                0.67,
                (122, 240, 184),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "rad    " + "    ".join(f"{a:+.4f}" for a in self.matches[i][1]),
                (12, 556),
                0,
                0.61,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
            if self.record:
                if self.video is None:
                    self.video = subprocess.Popen(
                        [
                            "ffmpeg",
                            "-nostdin",
                            "-n",
                            "-v",
                            "error",
                            "-f",
                            "rawvideo",
                            "-s",
                            "800x570",
                            "-pix_fmt",
                            "bgr24",
                            "-r",
                            "10",
                            "-i",
                            "-",
                            "-an",
                            "-c:v",
                            "libx264",
                            "-preset",
                            "ultrafast",
                            "-threads",
                            "1",
                            "-pix_fmt",
                            "yuv420p",
                            "-movflags",
                            "+faststart",
                            f"outputs/cw-integration/{self.sid}.mp4",
                        ],
                        stdin=subprocess.PIPE,
                    )
                for _ in range(i - self.displayed):
                    self.video.stdin.write(display.tobytes())
            self.displayed = i
            self.views += 1
            if not show:
                return
            if self.viewer is None:
                env = os.environ.copy()
                env.pop("CYBERWAVE_API_KEY", None)
                self.viewer = subprocess.Popen(
                    [GUI_PYTHON, "src/cw_view.py"], stdin=subprocess.PIPE, env=env
                )
            self.viewer.stdin.write(display.tobytes())
            self.viewer.stdin.flush()

    def close(self):
        self.stop.set()
        if self.samples:
            self.tx.publish_telemetry_end(cw.TWIN)
        if self.worker:
            self.reader.stop()
            self.worker.join(10)
        for proc in (self.video, self.viewer):
            if proc:
                proc.stdin.close()
                cw.require(proc.wait(timeout=10) == 0, "Return output stopped")

    def stats(self):
        delays = [v[0] * 1000 for v in self.matches.values()]
        return dict(
            view_frames=self.views,
            sent=len(self.samples),
            matched=len(self.matches),
            decoded=len(self.images),
            paired=len(self.images.keys() & self.matches.keys()),
            rgb_mae=float(np.mean(list(self.images.values()))) if self.images else None,
            latency_ms=np.percentile(delays, [50, 95]).tolist() if delays else None,
            conflict=self.fault.is_set(),
            disconnects=self.rx.disconnect_count + self.tx.disconnect_count,
        )


def monitor(source, link, show, live=False):
    inbox = queue.Queue(maxsize=128)

    def read():
        try:
            for line in source:
                if line.startswith(PREFIX):
                    inbox.put(json.loads(line[len(PREFIX) :]))
        except (ValueError, OSError):
            link.fault.set()
        finally:
            inbox.put(None)

    threading.Thread(target=read, daemon=True).start()
    start = due = time.monotonic()
    done = None
    # Live inference can be slower than real time. Bound idle time and sample count.
    last = start
    while time.monotonic() - (last if live else start) < 210 and len(link.samples) <= 1200:
        link.poll(show)
        if time.monotonic() < due:
            time.sleep(0.015)
            continue
        try:
            x = inbox.get(timeout=0.03)
        except queue.Empty:
            continue
        if x is None or x.get("done"):
            done = x
            break
        if len(link.samples) >= 1200:
            break
        link.publish(x)
        last = time.monotonic()
        due = time.monotonic() + 0.1
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        link.poll(show)
        if len(link.matches) == len(link.samples) and time.monotonic() > deadline - 10:
            break
        time.sleep(0.03)
    return done


@contextmanager
def source_for(args):
    if args.remote or args.teach:
        cmd = (
            ["bash", "scripts/cw_run.sh"]
            if args.remote
            else [
                GUI_PYTHON,
                "-u",
                "src/cw_source.py",
                "human",
                "--road",
                "right",
                "--seconds",
                "30",
            ]
        )
        env = os.environ.copy()
        env.pop("CYBERWAVE_API_KEY", None)
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=env) as proc:
            try:
                yield proc.stdout
                cw.require(proc.wait(timeout=15) == 0, "Source failed")
            finally:
                if proc.poll() is None:
                    proc.terminate()
    elif args.file:
        with args.file.open() as stream:
            yield stream
    else:
        yield sys.stdin


def check_history(c, link):
    if not link.metrics:
        return None
    try:
        rows = c.api.src_app_api_twins_get_twin_metrics(
            cw.TWIN, limit=100, _request_timeout=15
        )
        matches = set()
        for row in rows:
            bag = row.metrics
            i = bag.get("drivearm.tick")
            if i in link.metrics and all(
                bag.get(k) == v for k, v in link.metrics[i].items()
            ):
                matches.add(i)
        return dict(published=len(link.metrics), rest_verified=len(matches))
    except Exception as exc:
        return dict(
            published=len(link.metrics),
            error=type(exc).__name__,
            status=getattr(exc, "status_code", None),
        )


def main():
    parser = argparse.ArgumentParser()
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--live", action="store_true", help="Observe local DriveArm inference on stdin")
    origin.add_argument("--remote", action="store_true")
    origin.add_argument("--teach", action="store_true")
    origin.add_argument("--file", type=Path, help="Replay a saved simulation feed")
    parser.add_argument(
        "--record-return",
        action="store_true",
        help="Save only matched return video and joint measurements locally",
    )
    parser.add_argument(
        "--metrics",
        action="store_true",
        help="Publish 1 Hz simulation metrics for history verification",
    )
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--scoped", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    with cw.client() as c, cw.client() as peer:
        arm = cw.inspect(c)
        cw.require(SENSOR in arm.list_camera_sensor_ids(), "Missing camera sensor")
        for w in c.workflows.list():
            if w.workspace_uuid == cw.WORKSPACE and w.is_active:
                cw.require(not w.is_running(), "Active workspace workflow")
                if args.metrics:
                    detail = c.workflows.get(w.uuid)._data
                    cw.require(
                        "metrics" not in detail.model_dump_json().lower(),
                        "Review metrics workflow first",
                    )
        before = cw.credits(c)
        print("Credits before", before, flush=True)
        link = Receiver(c.mqtt, peer.mqtt, args.scoped)
        link.report_metrics = args.metrics
        link.record = args.record_return
        link.replay = bool(args.file)
        Path("outputs/cw-integration").mkdir(exist_ok=True, parents=True)
        done = None
        try:
            link.setup()
            cw.quiet(c)
            print("Starting source", flush=True)
            with source_for(args) as f:
                done = monitor(f, link, args.show, live=args.live)
        finally:
            link.close()
            stats = link.stats()
            print("RETURN", json.dumps(stats), flush=True)
        after = cw.credits(c)
        history = check_history(c, link)
        print("Metric history", history, flush=True)
        result = dict(
            history=history,
            stats=stats,
            source=done,
            origin="local-inference" if args.live else "remote"
            if args.remote
            else "teach"
            if args.teach
            else "file"
            if args.file
            else "stdin",
            credits=[before, after],
            replay=bool(args.file),
            scoped=args.scoped,
        )
        folder = Path("outputs/cw-integration")
        folder.mkdir(exist_ok=True, parents=True)
        (folder / (link.sid + ".json")).write_text(json.dumps(result, indent=2))
        print("Evidence", link.sid, "credits after", after, flush=True)
        cw.require(
            stats["sent"] == stats["matched"] and stats["paired"] >= 3,
            "Incomplete return",
        )
        cw.require(
            not stats["conflict"] and not stats["disconnects"], "Invalid session"
        )
        if args.live:
            cw.require(done and done.get("sha") == SHA and done.get("frames") == stats["sent"]
                       and not done.get("truncated") and link.samples[1][0]["mode"] == "V2-7500",
                       "Incomplete local stream")
            print(f"Cyberwave received {stats['matched']}/{stats['sent']} joint samples. "
                  f"Video matched {stats['paired']}/{stats['sent']}. Report: {folder / (link.sid + '.json')}")
        elif link.samples[1][0]["mode"] == "V2-7500":
            cw.require(
                done and done["sha"] == SHA and done["frames"] == stats["sent"],
                "Missing baseline proof",
            )
            print("Baseline verified", done["case"], done["outcome"], done["max_error"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            "Monitor stopped",
            type(exc).__name__,
            getattr(exc, "status_code", None),
            flush=True,
        )
        raise SystemExit(1) from None
