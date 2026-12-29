"""Collect human circuit laps. Validate arm-only replay separately before export."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import time

import cv2
import mujoco as mj
import numpy as np

import challenge as ch
import collect
import drive
import finger
import human_dataset as hd
import teaching as t

ROOT = Path("outputs/v3")
LEVELS = ("easy", "normal", "hard", "demo-easy", "demo-normal", "demo-hard",
          "v2-easy", "v2-normal", "v2-hard", "left", "right", "custom")
ROADS = ("left", "right", "v2-easy", "v2-normal", *LEVELS[:6], "v2-hard", "custom")
ALIASES = {"training-s": "v2-easy", "long-weave": "v2-normal"}


def circuit(level):
    path = Path("circuits") / (level + ".json")
    r = ch.route(path)
    if level != "custom":
        ch.check(r.digest == path.with_suffix(".sha256").read_text().strip(), "Circuit changed")
    ch.check(0 < r.speed <= t.MAX_SPEED, "Teaching speed must be at most 0.60 m/s")
    ch.check(r.config["offset_m"] == r.config["heading_deg"] == 0, "Expected centered start")
    return r


def advance(lap, data, i, end):
    first = i + int(i > 0)
    lap.update(data["qpos"][first:end+1], data["tire_pose"][first:end+1], first)


def clean_lap(r, data, tolerance=0):
    lap = ch.Lap(r)
    for i in range(0, len(data["propulsion"]), t.HOLD):
        advance(lap, data, i, i+t.HOLD)
    ch.check(lap.exit is None and lap.s >= r.length-tolerance, "Lane exit or incomplete lap")


def calibrate(m, data):
    hd.check_source(data)
    runs, _ = t.reproduce(m, data, delayed=True)
    target = hd.labels(data, runs["corrected"], "corrected", m)
    played = t.run(m, arm=target, speed=data["propulsion"], capture_tires=True)
    hd.verify_replay(played, runs["corrected"])
    stats = t.metrics(m, data, played)
    collect.gate(stats)
    return target, played, stats


def prepare(level):
    folder = ROOT / level
    if not folder.exists():
        return
    with (folder/".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare_locked(level)


def prepare_locked(level):
    if not any((ROOT/level).glob("drive-*[0-9].npz")):
        return
    r = circuit(level)
    m = None
    for raw in sorted((ROOT/level).glob("drive-*[0-9].npz")):
        dest = raw.with_suffix(".accepted.npz")
        if dest.exists() or raw.with_suffix(".rejected.json").exists():
            continue
        print("Checking", raw)
        data = hd.load(raw)
        try:
            ch.check(str(data["circuit_sha256"]) == r.digest, "Wrong circuit")
            clean_lap(r, data)
            if m is None:
                m, _ = ch.scene(r)
            target, played, stats = calibrate(m, data)
            clean_lap(r, played, .05)
        except (AssertionError, ValueError, RuntimeError) as error:
            print("Rejected", error)
            raw.with_suffix(".rejected.json").write_text(json.dumps(str(error)))
            continue
        raw.with_suffix(".quality.json").write_text(json.dumps(stats, allow_nan=False, indent=2))
        temp = dest.with_suffix(".partial")
        with temp.open("wb") as stream:
            np.savez_compressed(stream, rgb=data["rgb"], state=data["arm_q"][data["obs_index"]].astype("f"),
                                action=target, circuit_sha256=r.digest)
        temp.replace(dest)
        print("Accepted", dest)
        del data, played


def panel(base, background, lap, trace):
    r = lap.r
    view = background.copy()
    xy = np.rint(320+(np.asarray(trace)-r.origin)*[640,-640]/r.span).astype(np.int32)
    cv2.polylines(view, [xy], False, (0, 220, 255), 3)
    cv2.circle(view, tuple(xy[-1]), 8, (0, 220, 255), -1)
    side = np.full((576, 400, 3), (37,26,18), np.uint8)
    side[50:450] = cv2.resize(view, (400,400))
    ch.text(side, r.config["name"], (12,32), .7)
    ch.text(side, f"Progress  {100*lap.s/r.length:.1f}%    {lap.s:.1f}/{r.length:.1f} m", (12,482))
    compliance = lap.inside/lap.samples if lap.samples else 1.
    ch.text(side, f"In lane  {100*compliance:.2f}%", (12,516))
    ch.text(side, "R discards take    Q exits", (12,555))
    base[532:] = (37,26,18)
    ch.text(base, "C Center    SPACE Drive / pause    Auto-save clean finish    Tracking loss pauses physics", (16,561))
    return np.hstack((base,side))


def check_memory(min_mib):
    info = Path("/proc/meminfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) // 1024
                if available < min_mib:
                    raise SystemExit(f"Recorder stopped with {available} MiB RAM available. "
                                     "Close unused apps and retry with 3 GiB available. "
                                     "Unfinished takes are not saved.")
                break


def save_preview(raw):
    """Export the recorded RGB observations only. Never include webcam frames."""
    dest = raw.with_suffix(".mp4")
    with np.load(raw) as data:
        images = data["rgb"]
    h, w = images.shape[1:3]
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), 1/drive.PERIOD, (w,h))
    try:
        if not writer.isOpened():
            raise OSError("MP4 encoder unavailable")
        for image in images:
            writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return dest


def take(m, r, renderer, background, camera, control, level):
    ep = drive.Episode(m, True, r.speed)
    lap = ch.Lap(r)
    trace = [[0.,0.]]
    running = False
    control.target, control.stopped = 0., True
    last = time.monotonic()
    road = None
    next_check = last
    while True:
        if camera.error:
            raise camera.error
        if time.monotonic() >= next_check:
            check_memory(1024)
            next_check = time.monotonic() + 1
        # Physics is stationary while paused. Keep the webcam UI live.
        if road is None:
            road = drive.observation(renderer, ep.d)
        now = time.monotonic()
        stamp, frame, points = camera.latest or (-np.inf, None, None)
        age = now-stamp
        angle = finger.inclination(points) if age < .25 else None
        if angle is None:
            running = False
        control.update(angle, now, min(now-last, .1))
        last = now
        base = drive.dashboard(road, frame, points, angle, control, ep.d,
                               "DRIVING" if running else "PAUSED", True, "Live teaching")
        cv2.imshow(drive.TITLE, panel(base, background, lap, trace))
        key = cv2.waitKey(1) & 255
        if key in (27,81,113) or drive.closed():
            return "quit"
        if key in (82,114):
            return "retry"
        if key in (67,99) and not running:
            control.calibrate(angle)
        if key == 32 and angle is not None:
            running = not running
            control.stopped = False
        if running:
            ep.tick(road, angle, control, now, age, capture_tires=True)
            road = None
            part = ep.parts[-1]
            start = (len(ep.parts)-1)*t.HOLD
            first = int(start > 0)
            lap.update(part["qpos"][first:], part["tire_pose"][first:], start+first)
            trace.append(ep.d.qpos[:2].copy())
            if lap.exit is not None or sum(ep.d.warning.number) or ep.d.time >= r.config["timeout_s"]:
                print("Attempt discarded. Lane exit, simulation warning or timeout.", lap.exit)
                return "retry"
            if lap.s >= r.length:
                print("Clean finish. Saving raw drive for calibration...")
                raw = ep.save(ROOT/level, circuit_sha=r.digest)
                try:
                    print("Road camera video preview:", save_preview(raw).resolve())
                except (OSError, cv2.error, MemoryError) as exc:
                    print(f"Preview unavailable ({exc}). Recording saved at {raw.resolve()}")
                return "saved"
        time.sleep(max(0, now + drive.PERIOD - time.monotonic()))


def record(level, index):
    check_memory(3072)
    cv2.setNumThreads(1)
    if shutil.disk_usage(".").free < 2**30:
        raise SystemExit("Keep at least 1 GiB free before recording.")
    r = circuit(level)
    m, d = ch.scene(r)
    with mj.Renderer(m, height=640, width=640, max_geom=m.ngeom+100) as top:
        background = ch.overhead(top, d, r, [])[56:696,:,::-1].copy()
    control = finger.Steering()
    camera = finger.Camera(index, min_interval=1/15)
    try:
        cv2.namedWindow(drive.TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(drive.TITLE, 1216, 461)
        with mj.Renderer(m, height=200, width=320, max_geom=m.ngeom+100) as renderer:
            while take(m, r, renderer, background, camera, control, level) == "retry":
                print("Reset. Press Space for a new take.")
    finally:
        camera.close()
        cv2.destroyAllWindows()


def menu(details=False):
    for i, level in enumerate(ROADS, 1):
        if i == 5:
            print("More circuits")
        try:
            name = json.loads(Path(f"circuits/{level}.json").read_text())["name"]
        except (OSError, ValueError, KeyError, TypeError):
            name = "Check circuit file"
        if level == "custom":
            name = f"Custom road ({name})"
        print(f"  {i:2}  {name}", end="")
        if details:
            folder = ROOT/level
            accepted = len(list(folder.glob("*.accepted.npz")))
            rejected = len(list(folder.glob("*.rejected.json")))
            pending = len(list(folder.glob("drive-*[0-9].npz"))) - accepted - rejected
            goal = "/4" if level in LEVELS[:3] else "/3" if level in LEVELS[3:6] else ""
            print(f"   {accepted}{goal} accepted   {pending} pending   {rejected} rejected", end="")
        print()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("level", nargs="?", choices=(*LEVELS, *ALIASES))
    p.add_argument("--camera", type=int, default=0)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    args.level = ALIASES.get(args.level, args.level)
    if args.prepare:
        for level in ([args.level] if args.level else LEVELS):
            prepare(level)
        menu(details=True)
    elif args.status:
        menu(details=True)
    else:
        level = args.level
        if not level:
            print("Choose a road to record")
            menu()
            choice = input(f"Choose a circuit (1–{len(ROADS)}) or Q to quit: ").strip()
            if choice not in [str(i) for i in range(1,len(ROADS)+1)]:
                raise SystemExit()
            level = ROADS[int(choice)-1]
        print("C centers the upright finger. Space drives or pauses. R retries. Q discards and exits.")
        record(level, args.camera)
