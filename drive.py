"""Local finger driving, optional road-only capture and active replay."""

import argparse
import json
import math
from pathlib import Path
import time

import cv2
import mujoco as mj
import numpy as np

import finger
import roads
import collect
import teaching as t

TITLE = "DriveArm | Finger drive"
PERIOD = t.HOLD * t.DT
OUT = Path("outputs/finger")
LINKS = [(i, i + 1) for i in range(20) if i % 4 != 0] + [
    (0, 1),
    (0, 5),
    (5, 9),
    (9, 13),
    (13, 17),
    (17, 0),
]


def observation(renderer, d):
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    renderer.update_scene(d, camera="road", scene_option=opt)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    return renderer.render()


def dashboard(road, frame, points, angle, control, d, status, record, course=None):
    img = np.full((576, 1120, 3), (37, 26, 18), np.uint8)

    def text(x, y, msg, color=(245, 241, 228), size=0.6):
        cv2.putText(img, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    green = (151, 224, 67)
    warn = (73, 184, 255)
    img[50:530, :768] = cv2.resize(road[:, :, ::-1], (768, 480))
    if frame is not None:
        overlay = frame.copy()
        if points is not None:
            p = points.astype(int)
            for a, b in LINKS:
                cv2.line(overlay, tuple(p[a]), tuple(p[b]), green, 2)
            for xy in p:
                cv2.circle(overlay, tuple(xy), 4, (255, 255, 255), -1)
            cv2.arrowedLine(overlay, tuple(p[5]), tuple(p[8]), warn, 4)
        img[50:290, 784:1104] = cv2.resize(overlay, (320, 240))
    if status == "PAUSED":
        cv2.rectangle(img, (65, 416), (704, 500), (37, 26, 18), -1)
        text(88, 449, "Point your index finger up. Press C to center.", green)
        hint = "Press SPACE to drive" if angle is not None else "Show your whole hand to the webcam"
        text(88, 480, hint, warn)
    text(16, 32, course or "DRIVEARM   /   ROAD", green)
    text(310, 32, status, green if status == "DRIVING" else warn)
    text(607, 32, f"{d.time:6.1f} s")
    text(790, 32, "INDEX   /   MIRRORED")
    text(
        792,
        321,
        "TRACKING" if angle is not None else "NO UPRIGHT INDEX",
        green if angle is not None else warn,
    )

    def degrees(a):
        return "--" if a is None else f"{np.degrees(a):+5.1f} deg"

    text(792, 360, "Finger      " + degrees(None if angle is None else angle - control.neutral))
    text(792, 395, "Request    " + degrees(control.target))
    text(792, 430, "Wheel       " + degrees(d.sensor("angle").data[0]))
    text(792, 468, f"Speed       {np.linalg.norm(d.qvel[:2]):.2f} m/s")
    text(
        792,
        511,
        ("REC READY" if status == "PAUSED" else "REC  /  road + data") if record else "REC OFF",
        warn if record else green,
    )
    text(
        16,
        561,
        (
            "C Center   SPACE Pause/drive   R Retry   N Next seed   1-4 Road   Q Save/exit   Auto-save at finish"
            if course
            else "C   Center finger       SPACE   Start / pause       R   Reset       Q   Save & exit       + Left    - Right"
        ),
        size=0.56,
    )
    return img


class Episode:
    def __init__(self, m, record, speed=0.45, road=None):
        self.road = road
        if not 0 < speed <= t.MAX_SPEED:
            raise ValueError("Speed outside the supported range")
        self.speed = speed
        self.m = m
        self.d = mj.MjData(m)
        m.opt.disableactuator = 1 << t.ARM
        mj.mj_forward(m, self.d)
        self.record = record
        self.rows = []
        self.parts = []
        self.last_ref = 0.0
        self.last_speed = 0.0

    def tick(self, road, angle, control, now, age):
        # Hold each input sample for 50 steps, interpolating the motor reference.
        ref = np.linspace(self.last_ref, control.target, t.HOLD)
        self.last_ref = control.target
        if control.stopped:
            speed = np.zeros(t.HOLD)
        else:
            speed = np.minimum(self.speed, self.last_speed + np.arange(1, t.HOLD + 1) * t.DT * 0.9)
        self.last_speed = speed[-1]
        part = t.run(self.m, wheel=ref, speed=speed, data=self.d)
        if self.record:
            part["reference"] = ref
            self.parts.append(part)
            self.rows.append(
                dict(
                    rgb=road.copy(),
                    finger_rad=np.nan if angle is None else angle,
                    valid=angle is not None,
                    neutral=control.neutral,
                    requested=control.target,
                    input_age=age,
                    wall=now,
                    stopped=control.stopped,
                )
            )
        if part["gap"].max() > 0.001 or np.max(abs(part["angle"])) > 0.7:
            raise RuntimeError("Grasp or wheel limit exceeded")

    def save(self, folder=OUT):
        if not self.parts:
            return
        data = {}
        for key in self.parts[0]:
            seq = [p[key] for p in self.parts]
            if len(seq[0]) == t.HOLD + 1:
                seq = [a[:-1] for a in seq] + [seq[-1][-1:]]
            data[key] = np.concatenate(seq)
        for key in self.rows[0]:
            data[key] = np.stack([row[key] for row in self.rows])
        data["wall"] -= data["wall"][0]
        data["obs_index"] = np.arange(len(self.rows)) * t.HOLD
        data["speed"] = np.linalg.norm(data["qvel"][:, :2], axis=1)
        if self.road:
            data.update(self.road.metadata())
            if folder == OUT:
                folder = Path("outputs/courses")
        folder.mkdir(parents=True, exist_ok=True)
        if len(self.rows) > 1:
            intervals = np.diff(data["wall"])
            print(
                "Wall tick p50/p95 ms",
                np.percentile(intervals, [50, 95]) * 1000,
                "camera age p50/p95 ms",
                np.percentile(data["input_age"], [50, 95]) * 1000,
            )
        path = folder / f"drive-{time.time_ns()}.npz"
        np.savez_compressed(path, **data)
        print(
            "Saved",
            path,
            "frames",
            len(self.rows),
            "valid",
            data["valid"].mean(),
            "peak gap mm",
            data["gap"].max() * 1000,
            "peak arm torque",
            abs(data["force"][:, :6]).max(),
            flush=True,
        )
        if self.road:
            report, _ = collect.assess(path, self.m)
            collect.save_report(path, report)
            print("Accepted" if report["accepted"] else "Rejected", report, flush=True)
        self.parts.clear()
        self.rows.clear()
        return path


def replay(m, path):
    with np.load(path, allow_pickle=False) as src:
        base = {k: src[k] for k in ("qpos", "angle", "gap", "force", "arm_q", "propulsion")}
    runs, stats = t.reproduce(m, base)
    for name in ("direct", "corrected"):
        np.savez_compressed(path.with_suffix(f".{name}.npz"), **runs[name])
    report = json.dumps(stats, indent=2, allow_nan=False)
    path.with_suffix(".json").write_text(report + "\n")
    print(report)


def closed():
    try:
        return cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error as exc:
        # Qt releases the GUI receiver immediately on a title-bar close.
        if exc.code == -27:
            return True
        raise


def live(m, args, renderer, course):
    label = f"RHT {course.split} / {course.kind} / {course.seed}" if course else None
    ctrl = finger.Steering(args.gain, math.radians(args.dead), args.smooth, args.timeout)
    cam = finger.Camera(args.camera)
    episode = Episode(m, args.record, args.speed, course)
    running = False
    start = time.monotonic()
    last = start
    ticks = 0
    tracked = 0
    polls = 0
    result = ""
    try:
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TITLE, 1120, 576)
        print("C to calibrate upright, Space to drive, Q to finish", flush=True)
        deadline = time.monotonic()
        while True:
            if cam.error:
                raise cam.error
            road = observation(renderer, episode.d)
            now = time.monotonic()
            stamp, frame, points = cam.latest or (-math.inf, None, None)
            age = now - stamp
            angle = finger.inclination(points) if age < 0.25 else None
            polls += 1
            tracked += int(angle is not None)
            ctrl.update(angle, now, min(now - last, 0.1))
            last = now
            if running and ctrl.stopped:
                status = "LOST   /   SPACE TO RESUME"
            else:
                status = "DRIVING" if running else "PAUSED"
            preview = dashboard(
                road, frame, points, angle, ctrl, episode.d, status, args.record, label
            )
            if result and not running:
                cv2.putText(
                    preview,
                    result,
                    (24, 87),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (20, 20, 20),
                    4,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    preview,
                    result,
                    (24, 87),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imshow(TITLE, preview)
            key = cv2.waitKey(1) & 255
            if 65 <= key <= 90:
                key += 32
            if key in (27, ord("q")) or closed():
                break
            if course and key in map(ord, "1234n"):
                if key == ord("n"):
                    args.seed = (args.seed + 1) % 100
                else:
                    args.road = roads.KINDS[key - ord("1")]
                return True
            if key == ord("r"):
                result = ""
                episode.save()
                episode = Episode(m, args.record, args.speed, course)
                running = False
                ctrl.stopped = True
                ctrl.target = 0
                continue
            if key == ord("c") and not running:
                print(
                    "Neutral calibrated" if ctrl.calibrate(angle) else "Point upright first",
                    flush=True,
                )
            if key == 32:
                if running and not ctrl.stopped:
                    running = False
                elif angle is not None:
                    result = ""
                    running = True
                    ctrl.stopped = False
            if running:
                episode.tick(road, angle, ctrl, now, age)
                ticks += 1
                if ctrl.stopped and np.linalg.norm(episode.d.qvel[:2]) < 0.015:
                    running = False
                if course and course.locate(episode.d.qpos[:2])[0] >= roads.FINISH:
                    result = "Finished practice"
                    if args.record:
                        cv2.putText(
                            preview,
                            "Checking active replay...",
                            (24, 125),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (20, 20, 20),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.imshow(TITLE, preview)
                        cv2.waitKey(10)
                        path = episode.save()
                        quality = json.loads(path.with_suffix(".quality.json").read_text())
                        result = (
                            "Accepted and saved"
                            if quality["accepted"]
                            else "Rejected - see terminal"
                        )
                    episode = Episode(m, args.record, args.speed, course)
                    running = False
                    ctrl.stopped = True
                    ctrl.target = 0
                    print("Finished. Space to repeat, N for next seed, 1-4 to change road.")
                    continue
                if episode.d.time >= args.seconds - 1e-6:
                    break
            deadline = max(deadline + PERIOD, time.monotonic() - 0.05)
            time.sleep(max(0, deadline - time.monotonic()))
    finally:
        cam.close()
        cv2.destroyAllWindows()
        print("Tracked preview ticks", tracked, "of", polls)
        episode.save()
        print(
            "Simulated seconds",
            round(ticks * PERIOD, 2),
            "session wall seconds",
            round(time.monotonic() - start, 2),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--road", choices=roads.KINDS)
    p.add_argument("--split", choices=roads.SPLITS, default="train")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--gain", type=float, default=0.55)
    p.add_argument("--dead", type=float, default=3)
    p.add_argument("--smooth", type=float, default=0.08)
    p.add_argument("--timeout", type=float, default=0.65)
    p.add_argument("--speed", type=float, default=0.45, help="Cruise speed in m/s, up to 0.60")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--record", action="store_true")
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    if not 0 < args.speed <= t.MAX_SPEED:
        p.error("Choose a positive speed up to 0.60 m/s")
    if not 0.1 <= args.seconds <= 180:
        p.error("Choose 0.1 to 180 simulated seconds")
    if not args.replay and not finger.MODEL.is_file():
        p.error(f"Missing {finger.MODEL}. Follow FINGER.md to download the hand model.")
    cv2.setNumThreads(1)
    if not 0 <= args.seed < 100:
        p.error("Seed must be in 0..99")
    if args.replay:
        with np.load(args.replay) as data:
            course = roads.Road.restore(data) if "layout" in data else None
        replay(t.build(course), args.replay)
        return
    while True:
        course = roads.Road(args.road, args.split, args.seed) if args.road else None
        m = t.build(course)
        m.vis.quality.offsamples = 0
        with mj.Renderer(m, height=200, width=320, max_geom=max(10000, m.ngeom)) as renderer:
            if not live(m, args, renderer, course):
                break


if __name__ == "__main__":
    main()
