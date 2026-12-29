"""Bounded RGB probe using the Cyberwave SDK's simulated camera track."""

import threading
import time

import mujoco as mj
import numpy as np
from cyberwave.sensor.camera_sim import SimCameraStreamer, ThreadSafeFrameBuffer
from cyberwave.sensor.manager import run_streamer_in_background
from cyberwave.consumers.video import IncomingVideoStream


def mark(rgb, number):
    wire = rgb.copy()
    for i in range(8):
        wire[:16, i * 16 : i * 16 + 16] = 255 * ((number >> i) & 1)
    return wire


def decode(frame):
    return sum(1 << i for i in range(8) if frame[4:12, i * 16 + 4 : i * 16 + 12].mean() > 127)


class Camera:
    def __init__(self, m, link, twin, name, *, preview=False):
        self.preview = preview
        self.count = 0
        m.vis.quality.offsamples = 0
        self.renderer = mj.Renderer(m, height=240, width=320)
        self.name = name
        self.frames = []
        self.buffer = ThreadSafeFrameBuffer(fps=20)
        self.stream = SimCameraStreamer(
            link.tx,
            self.buffer,
            fps=10,
            twin_uuid=twin,
            camera_name="color_camera",
            enable_health_check=False,
        )
        if preview:
            # SDK 0.7.6 SimCameraStreamer omits the BaseVideoStreamer record argument.
            if not hasattr(self.stream, "_should_record"):
                raise RuntimeError("Check the SDK recording flag before preview")
            self.stream._should_record = False
        self.stream.stream_source = "simulation"
        self.stream.stream_instance_id = link.session
        self.reader = IncomingVideoStream(
            link.rx,
            twin,
            sensor_id="color_camera",
            stream_source="simulation",
            stream_instance_id=link.session,
            timeout=7,
        )
        self.stop = threading.Event()
        self.times = {}
        self.delays = {}
        self.states = set()
        self.thread = run_streamer_in_background(
            self.stream, self.stop, subscribe_to_commands=False
        )
        self.consumer = threading.Thread(target=self.read, daemon=True)
        self.consumer.start()

    def read(self):
        if self.stop.wait(7):
            return
        try:
            self.reader.start()
            while not self.stop.wait(0.02):
                frame = self.reader.get_frame()
                if frame is not None:
                    n = decode(frame)
                    if n in self.times:
                        self.delays.setdefault(n, time.monotonic() - self.times[n])
        except Exception as exc:
            print("Camera reader", type(exc).__name__)
        finally:
            self.reader.stop()

    def capture(self, d):
        start = time.monotonic()
        self.renderer.update_scene(d, camera=self.name)
        rgb = self.renderer.render()
        self.count += 1
        n = self.count
        if self.preview:
            import cv2

            label = f"LOCAL {d.time:04.1f}s   {np.degrees(d.qpos[0]):+.1f} deg"
            cv2.putText(rgb, label, (6, 226), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 190, 0), 2)
        else:
            self.frames.append(rgb)
        if self.buffer.add_frame(mark(rgb, n)):
            self.times[n] = start
        self.states.add(getattr(getattr(self.stream, "pc", None), "connectionState", "absent"))

    def close(self):
        self.stop.set()
        self.thread.join(10)
        self.consumer.join(10)
        self.renderer.close()
        print(
            "T04 rendered, buffered, received, WebRTC states",
            self.count,
            len(self.times),
            len(self.delays),
            self.states,
            "threads alive",
            self.thread.is_alive(),
            self.consumer.is_alive(),
        )
        if self.delays:
            print("capture to decode median ms", 1000 * np.median(list(self.delays.values())))
