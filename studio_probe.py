"""60 s external simulation visibility test. Offline unless --publish is given."""

import argparse
import logging
import time
import threading

import mujoco as mj
import numpy as np

import bridge as b


def motion(m):
    d = mj.MjData(m)
    steps = round(0.05 / m.opt.timestep)
    b.require(abs(steps * m.opt.timestep - 0.05) < 1e-9, "Unexpected timestep")
    for i in range(1200):
        # Four 14-second sweeps between two neutral holds.
        t = np.clip(i * 0.05 - 2, 0, 56)
        d.ctrl[0] = np.pi / 4 * np.sin(2 * np.pi * t / 14)
        b.require(m.jnt_range[0, 0] <= d.ctrl[0] <= m.jnt_range[0, 1], "Invalid target")
        for _ in range(steps):
            mj.mj_step(m, d)
            b.require(d.ncon == 0, "Contact detected")
        mj.mj_forward(m, d)
        b.require(
            np.all((m.jnt_range[:, 0] <= d.qpos) & (d.qpos <= m.jnt_range[:, 1])), "Invalid pose"
        )
        yield i, d


def check(m):
    q = np.array([d.qpos[0] for _, d in motion(m)])
    print("Offline min/max/final degrees", np.degrees([min(q), max(q), q[-1]]), flush=True)
    b.require(min(q) < -0.75 and max(q) > 0.75 and abs(q[-1]) < 0.01, "Sweep failed")


def check_route(link, stop):
    """Try the same simulation source and sensor without the private instance."""
    from cyberwave.consumers.video import IncomingVideoStream
    from camera_probe import decode

    if stop.wait(25):
        return
    reader = IncomingVideoStream(
        link.rx, b.TWIN, sensor_id="color_camera", stream_source="simulation", timeout=8
    )
    try:
        reader.start()
        seen = set()
        for _ in range(80):
            if stop.wait(0.05):
                break
            frame = reader.get_frame()
            if frame is not None:
                seen.add(decode(frame))
        print("Unscoped simulation reader distinct markers", len(seen))
    except Exception as exc:
        print("Unscoped simulation reader", type(exc).__name__)
    finally:
        reader.stop()


def publish(m):
    from camera_probe import Camera

    with b.client() as c, b.client() as peer:
        twin = b.inspect(c, m)
        b.require(not twin.controller_policy_uuid, "Controller assigned")
        b.quiet(c)
        link = b.Link(c, peer)
        b.quiet(c)
        cam = Camera(m, link, b.TWIN, b.CAM, preview=True)
        test = threading.Thread(target=check_route, args=(link, cam.stop), daemon=True)
        test.start()
        try:
            print("WATCH NOW UTC", time.strftime("%H:%M:%S", time.gmtime()), flush=True)
            start = time.monotonic()
            for i, d in motion(m):
                link.receive(d)
                b.require(time.monotonic() - start - i * 0.05 < 1, "Probe fell behind")
                link.publish(d)
                if i % 5 == 0:
                    cam.capture(d)
                if i % 200 == 0:
                    print(
                        "seconds, degrees, unique video markers",
                        i // 20,
                        round(np.degrees(d.qpos[0]), 1),
                        len(cam.delays),
                        flush=True,
                    )
                time.sleep(max(0, start + (i + 1) * 0.05 - time.monotonic()))
            print("Sweep duration", time.monotonic() - start)
            time.sleep(0.7)
            link.receive(d)
        finally:
            try:
                link.tx.publish_telemetry_end(b.TWIN)
            finally:
                cam.close()
                test.join(10)
        matched = link.report()
        print("Stored joint count", len(c.twins.get_raw(b.TWIN).joint_states or {}))
        b.require(matched == 1200 and len(cam.delays) > 1, "Incomplete SDK delivery")
        b.require(
            min(s["_1"] for s in link.state) < -0.75
            and max(s["_1"] for s in link.state) > 0.75
            and abs(link.state[-1]["_1"]) < 0.01,
            "Peer sweep unconfirmed",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    m = b.load()
    check(m)
    if args.publish:
        publish(m)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Exception as exc:
        raise SystemExit(type(exc).__name__) from None
