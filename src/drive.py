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
            if course and not course.startswith(("L", "V2-"))
            else "C Center   SPACE Pause/drive   R Retry   Q Save/exit   Auto-save at finish"
            if course
            else "C   Center finger       SPACE   Start / pause       R   Reset       Q   Save & exit       + Left    - Right"
        ),
        size=0.56,
    )
    return img


def recovery_panel(image, recovery, tracking_ok):
    panel = np.full((108, image.shape[1], 3), (37, 26, 18), np.uint8)
    def line(x, y, message, ok):
        cv2.putText(panel, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .57,
                    (151, 224, 67) if ok else (73, 184, 255), 1, cv2.LINE_AA)
    r = recovery
    for x, name, value, limit, unit in [
        (16, "Position", r.position*100, r.position_limit*100, "cm"),
        (385, "Heading", r.heading, r.angle_limit, "deg"),
    ]:
        side = "left" if value > 0 else "right" if value < 0 else "center"
        line(x, 24, f"{name} {abs(value):.1f} {unit} {side} / {limit:g}", abs(value)<=limit)
    line(760, 24, "Tracking OK" if tracking_ok else "Tracking lost earlier - R retry", tracking_ok)
    done = r.start[0] is not None
    line(16, 58, "Recovery complete - stay in lane to finish" if done else
         f"Hold both limits together   {r.seconds(0):.2f} / 1.00 s", done)
    cv2.rectangle(panel, (16,76), (526,91), (80,80,80), -1)
    cv2.rectangle(panel, (16,76), (16+int(510*(1 if done else r.seconds(0))),91), (151,224,67), -1)
    line(590, 58, "Optional precision   8 cm / 4 deg", True)
    line(590, 90, "Achieved" if r.start[1] is not None else f"Best hold {r.seconds(1,True):.2f} s", True)
    return np.vstack((image, panel))


class Episode:
    def __init__(self, m, record, speed=0.45, road=None):
        self.road = road
        if not 0 < speed <= collect.speed_limit(road):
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
        self.recovery = None
        self.tracking_ok = True
        if getattr(road, "recovery_task", False):
            from recovery_feedback import Recovery
            self.recovery = Recovery(road)
            self.recovery.update(self.d.qpos[None, :])

    def tick(self, road, angle, control, now, age, *, capture_tires=False):
        # Hold each input sample for 50 steps, interpolating the motor reference.
        ref = np.linspace(self.last_ref, control.target, t.HOLD)
        self.last_ref = control.target
        if control.stopped:
            speed = np.zeros(t.HOLD)
        else:
            speed = np.minimum(self.speed, self.last_speed + np.arange(1, t.HOLD + 1) * t.DT * 0.9)
        self.last_speed = speed[-1]
        part = t.run(self.m, wheel=ref, speed=speed, data=self.d, max_speed=collect.speed_limit(self.road),
                     capture_tires=capture_tires or (hasattr(self.road, "demo_id") and self.record))
        if self.recovery:
            self.recovery.update(part["qpos"][1:])
            self.tracking_ok &= angle is not None and not control.stopped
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

    def save(self, folder=OUT, preview=None, *, circuit_sha=None):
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
        if circuit_sha is not None:
            data["circuit_sha256"] = circuit_sha
        data["obs_index"] = np.arange(len(self.rows)) * t.HOLD
        data["speed"] = np.linalg.norm(data["qvel"][:, :2], axis=1)
        if self.road:
            data.update(self.road.metadata())
            if hasattr(self.road, "demo_id"):
                data["demo_id"] = self.road.demo_id
                folder = Path("outputs/courses-v2")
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
            report, _ = collect.assess(path, self.m, preview=preview)
            collect.save_report(path, report)
            print("Accepted" if report["accepted"] else "Rejected", report, flush=True)
        self.parts.clear()
        self.rows.clear()
        return path


def replay(m, path, course=None):
    with np.load(path, allow_pickle=False) as src:
        base = {k: src[k] for k in ("qpos", "angle", "gap", "force", "arm_q", "propulsion")}
        planned = "demo_id" in src
    runs, stats = t.reproduce(m, base, max_speed=collect.speed_limit(course), delayed=planned)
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


class ReplayView:
    """Render the final scored motor replay on a separate display state."""
    def __init__(self, model, renderer, course):
        self.model = model
        self.display = mj.MjData(model)
        self.renderer = renderer
        self.course = course
        self.skip = self.quit = False
        self.last = None

    def __call__(self, i, pose, angle, data):
        if self.skip:
            return
        try:
            self.draw(i, pose, angle, data)
        except (cv2.error, RuntimeError, ValueError) as exc:
            print("Replay preview unavailable, continuing validation", exc)
            self.skip = True

    def draw(self, i, pose, angle, data):
        if closed():
            self.skip = self.quit = True
            return
        d = self.display
        d.qpos[:] = pose
        d.time = i * t.DT
        mj.mj_forward(self.model, d)
        road = observation(self.renderer, d).copy()
        if hasattr(self.course, "case"):
            import stress
            road = stress.camera(road, self.course.case)
        self.renderer.update_scene(d, camera="cockpit")
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        arm = self.renderer.render()
        canvas = np.full((576, 1120, 3), (37, 26, 18), np.uint8)
        canvas[52:512,:736] = cv2.resize(road[:,:,::-1], (736,460))
        canvas[52:272,756:1108] = cv2.resize(arm[:,:,::-1], (352,220))
        frame = min(i // t.HOLD, len(data["rgb"])-1)
        canvas[306:526,756:1108] = cv2.resize(data["rgb"][frame,:,:,::-1], (352,220))
        delta = 1000*np.linalg.norm(pose[:2]-data["qpos"][i,:2])
        def label(x, y, text):
            cv2.putText(canvas, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX, .59,
                        (170,240,170), 1, cv2.LINE_AA)
        label(14,32,f"ACTIVE REPLAY   /   Road       {d.time:.1f} / {data['time'][-1]:.1f} sim s")
        label(760,32,"SO-101   /   Passive wheel")
        label(760,297,f"Your drive   /   {frame*PERIOD:.1f} s")
        label(14,540,f"Position difference {delta:.1f} mm     Wheel  robot {np.degrees(angle):+.1f} deg"
              f"   human {np.degrees(data['angle'][i]):+.1f} deg")
        label(14,566,"S  Skip video     Q  Exit after validation" if i+1<len(data["time"]) else
              "Replay finished. Checking lane and mechanical limits...")
        cv2.imshow(TITLE, canvas)
        wait = PERIOD if self.last is None else PERIOD - (time.monotonic()-self.last)
        key = cv2.waitKey(max(1,round(wait*1000))) & 255
        self.last = time.monotonic()
        self.quit = key in (27,ord("q"),ord("Q")) or closed()
        self.skip = self.quit or key in (ord("s"),ord("S"))


def live(m, args, renderer, course):
    label = f"RHT {course.split} / {course.kind} / {course.seed}" if course else None
    if hasattr(course, "case"):
        import stress
        label = f"L{course.case.level} {course.case.name} {course.split} {course.seed}"
    planned = hasattr(course, "demo_id")
    if planned:
        label = f"{course.demo_id} L{course.case.level} {course.kind}"
    ctrl = finger.Steering(args.gain, math.radians(args.dead), args.smooth, args.timeout)
    episode = Episode(m, args.record, args.speed, course)
    running = False
    start = time.monotonic()
    last = start
    ticks = 0
    tracked = 0
    polls = 0
    result = ""
    cam = None
    window_open = False
    try:
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        window_open = True
        cv2.resizeWindow(TITLE, 1120, 684 if episode.recovery else 576)
        cam = finger.Camera(args.camera)
        print("C to calibrate upright, Space to drive, Q to finish", flush=True)
        deadline = time.monotonic()
        while True:
            if cam.error:
                raise cam.error
            road = observation(renderer, episode.d)
            if hasattr(course, "case"):
                road = stress.camera(road, course.case)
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
            if episode.recovery:
                preview = recovery_panel(preview, episode.recovery, episode.tracking_ok)
            cv2.imshow(TITLE, preview)
            key = cv2.waitKey(1) & 255
            if 65 <= key <= 90:
                key += 32
            if key in (27, ord("q")) or closed():
                break
            if course and not planned and key in map(ord, "1234n") and (not args.scenario or key == ord("n")):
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
                if course and course.locate(episode.d.qpos[:2])[0] >= getattr(course, "finish", roads.FINISH):
                    result = "Finished practice"
                    if args.record:
                        cv2.putText(
                            preview,
                            "Saving and calibrating. Active replay follows...",
                            (24, 125),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (20, 20, 20),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.imshow(TITLE, preview)
                        cv2.waitKey(10)
                        cam.close()
                        cam = None
                        view = ReplayView(m, renderer, course)
                        path = episode.save(preview=view)
                        quality = json.loads(path.with_suffix(".quality.json").read_text())
                        if view.quit or closed():
                            return False
                        if planned and quality["accepted"]:
                            print("Accepted", course.demo_id, path)
                            return False
                        cam = finger.Camera(args.camera)
                        result = (
                            "Accepted and saved"
                            if quality["accepted"]
                            else "Retry - " + quality.get("reason", "see terminal")[:60]
                        )
                    episode = Episode(m, args.record, args.speed, course)
                    running = False
                    ctrl.stopped = True
                    ctrl.target = 0
                    print("Finished. Space to repeat.")
                    continue
                if episode.d.time >= args.seconds - 1e-6:
                    break
            deadline = max(deadline + PERIOD, time.monotonic() - 0.05)
            time.sleep(max(0, deadline - time.monotonic()))
    finally:
        if cam is not None:
            cam.close()
        if window_open:
            try:
                cv2.destroyAllWindows()
            except cv2.error as exc:
                print("OpenCV window cleanup failed", exc)
        print("Tracked preview ticks", tracked, "of", polls)
        episode.save()
        print(
            "Simulated seconds",
            round(ticks * PERIOD, 2),
            "session wall seconds",
            round(time.monotonic() - start, 2),
        )


def main(planned=None):
    p = argparse.ArgumentParser(description=__doc__)
    import curriculum
    curriculum.options(p)
    p.add_argument("--road", choices=(*roads.KINDS, "weave", "late", "slalom"))
    p.add_argument("--split", choices=roads.SPLITS, default="train")
    p.add_argument("--seed", type=int)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--gain", type=float, default=0.55)
    p.add_argument("--dead", type=float, default=3)
    p.add_argument("--smooth", type=float, default=0.08)
    p.add_argument("--timeout", type=float, default=0.65)
    p.add_argument("--speed", type=float, help="Cruise m/s, up to 0.60 ordinary or 0.75 scenario")
    p.add_argument("--seconds", type=float)
    p.add_argument("--record", action="store_true")
    p.add_argument("--replay", type=Path)
    args = p.parse_args([] if planned else None)
    if planned:
        demo_id, selected = planned
        args.scenario, args.record = selected.name, True
    if args.scenario:
        if args.replay:
            p.error("Replay restores its own saved scenario")
        case = selected if planned else curriculum.select(args)
        args.seed, args.speed = case.seed, case.speed
    else:
        if (args.road and args.road not in roads.KINDS) or any(
            getattr(args, k) is not None for k in ("level", "visual", "offset", "heading",
            "mass", "friction", "steering", "wheelbase")
        ):
            p.error("Select --scenario for stress options")
        args.seed = 0 if args.seed is None else args.seed
        args.speed = 0.45 if args.speed is None else args.speed
        if not 0 < args.speed <= t.MAX_SPEED:
            p.error("Choose a positive speed up to 0.60 m/s")
    if args.seconds is None:
        args.seconds = 180 if args.scenario else 60
    if not 0.1 <= args.seconds <= 180:
        p.error("Choose 0.1 to 180 simulated seconds")
    if not args.replay and not finger.MODEL.is_file():
        p.error(f"Missing {finger.MODEL}. Follow docs/guides/FINGER.md to download the hand model.")
    if not args.replay and not cv2.currentUIFramework():
        p.error("OpenCV has no GUI. Use MUJOCO_GL=egl outputs/finger/venv/bin/python src/drive.py with the same arguments.")
    cv2.setNumThreads(1)
    if not 0 <= args.seed < 100:
        p.error("Seed must be in 0..99")
    if args.replay:
        with np.load(args.replay) as data:
            course, m = collect.restore(data) if "layout" in data else (None, t.build())
        replay(m, args.replay, course)
        return
    while True:
        if args.scenario:
            course, m = collect.human_scene(selected if planned else curriculum.select(args), args.split)
            if planned:
                course.demo_id = demo_id
                import v2
                course.recovery_task = json.loads(v2.TARGET.read_text())["demonstrations"][demo_id]["skill"] == "recovery"
            print(course.metadata(), flush=True)
        else:
            course = roads.Road(args.road, args.split, args.seed) if args.road else None
            m = t.build(course)
        m.vis.quality.offsamples = 0
        with mj.Renderer(m, height=200, width=320, max_geom=max(10000, m.ngeom)) as renderer:
            if not live(m, args, renderer, course):
                break


if __name__ == "__main__":
    main()
