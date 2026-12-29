"""Index orientation on a mirrored webcam. Angles are radians, positive left."""

from dataclasses import dataclass
import math
from pathlib import Path
import threading
import time

import cv2
import numpy as np


def inclination(points):
    """Pixel coordinates avoid aspect ratio bias. MCP to tip measures direction only."""
    if points is None:
        return None
    dx, dy = points[8] - points[5]
    if not np.isfinite([dx, dy]).all() or math.hypot(dx, dy) < 18 or dy >= 0:
        return None
    return math.atan2(-dx, -dy)


@dataclass
class Steering:
    gain: float = 0.55
    dead: float = math.radians(3)
    tau: float = 0.08
    timeout: float = 0.65
    neutral: float = 0.0
    target: float = 0.0
    last_seen: float = -math.inf
    stopped: bool = True

    def __post_init__(self):
        if not (
            0 < self.gain <= 3
            and 0 <= self.dead < 1
            and 0 <= self.tau <= 1
            and 0.3 <= self.timeout <= 3
        ):
            raise ValueError("Invalid sensitivity, dead zone, smoothing or timeout")

    def calibrate(self, angle):
        if angle is None or abs(angle) > math.radians(35):
            return False
        self.neutral = angle
        self.target = 0.0
        return True

    def update(self, angle, now, dt):
        if angle is not None and math.isfinite(angle):
            self.last_seen = now
            delta = angle - self.neutral
            value = math.copysign(max(0, abs(delta) - self.dead), delta) * self.gain
            desired = max(-0.30, min(0.30, value))
        else:
            age = now - self.last_seen
            if age >= self.timeout:
                self.stopped = True
            if age < 0.15:
                return self.target
            desired = 0.0
        alpha = 1 - math.exp(-dt / self.tau) if self.tau else 1.0
        self.target += max(-dt, min(dt, (desired - self.target) * alpha))
        return self.target


MODEL = Path("outputs/finger/hand_landmarker.task")


class Tracker:
    def __init__(self):
        import mediapipe as mp

        self.mp = mp
        v = mp.tasks.vision
        self.landmarker = v.HandLandmarker.create_from_options(
            v.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
                running_mode=v.RunningMode.VIDEO,
                num_hands=1,
            )
        )
        self.stamp = -1

    def detect(self, frame, now):
        self.stamp = max(self.stamp + 1, int(now * 1000))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, self.stamp)
        if result.hand_landmarks:
            h, w = frame.shape[:2]
            return np.array([(p.x * w, p.y * h) for p in result.hand_landmarks[0]])

    def close(self):
        self.landmarker.close()


class Camera:
    """Capture and inference never block physics. Discard old samples on a stall."""

    def __init__(self, index, *, min_interval=0.0):
        self.min_interval = min_interval
        self.latest = None
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.read, args=(index,), daemon=True)
        self.thread.start()

    def read(self, index):
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        tracker = None
        try:
            if not cap.isOpened():
                raise RuntimeError(
                    f"Cannot open /dev/video{index}. Check privacy switch and camera permissions."
                )
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            tracker = Tracker()
            next_detection = 0.0
            while not self.stop.is_set():
                ok, image = cap.read()
                now = time.monotonic()
                if not ok:
                    raise RuntimeError("Camera disconnected")
                # Drain the camera continuously so tracking uses fresh frames.
                if now < next_detection:
                    continue
                next_detection = now + self.min_interval
                frame = cv2.flip(cv2.resize(image, (480, 360)), 1)
                points = tracker.detect(frame, now)
                self.latest = (now, frame, points)
        except Exception as exc:
            self.error = exc
        finally:
            cap.release()
            if tracker is not None:
                tracker.close()

    def close(self):
        self.stop.set()
        self.thread.join(2)
