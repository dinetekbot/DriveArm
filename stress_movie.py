"""Encode measured three-view excerpts. Policy inset uses the original input frames."""

import json
import subprocess
import sys

import cv2
import numpy as np
from stress import OUT, Case, mj, scene


def excerpt(proc, name):
    row = json.loads((OUT / f"{name}.json").read_text())
    c = Case(**row["config"])
    road, m, d = scene(c)
    m.vis.global_.offwidth = 800
    m.vis.global_.offheight = 600
    m.vis.quality.offsamples = 2
    cam = mj.MjvCamera()
    cam.distance = 2.04
    cam.elevation = -27
    with np.load(OUT / f"{name}.npz") as data:
        q = data["q"]
        raw = np.split(data["png"], data["ends"][:-1])
    end = len(q) - 1
    exit_s = row["footprint"]["exit_s"]
    recovered = row["recovery"]
    # Long successes are time-compressed. Failures show the approach to the first exit.
    begin = 0
    if exit_s is not None:
        begin = max(0, int(20 * exit_s) - 140)
        end = min(end, int(20 * exit_s) + 40)
    elif c.offset or c.heading:
        end = min(end, max(160, int(20 * recovered["time_s"]) + 40) if recovered else end)
    stride = max(1, int(np.ceil((end - begin) / 220)))
    indices = [*range(begin, end, stride), end]
    success = row["outcome"] == "completed"
    color = (79, 226, 194) if success else (255, 140, 95)
    print(name, begin / 20, end / 20, stride, row["outcome"], flush=True)
    with mj.Renderer(m, height=560, width=792, max_geom=10000) as main, mj.Renderer(
        m, height=276, width=448, max_geom=10000
    ) as arm:
        for i in indices:
            d.qpos[:] = q[i]
            mj.mj_forward(m, d)
            s, lateral = road.locate(d.qpos[:2])
            w, x, y, z = d.qpos[3:7]
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            cam.azimuth = -60 + np.degrees(yaw)
            cam.lookat[:] = [*(d.qpos[:2] + 0.14 * np.array([np.sin(yaw), -np.cos(yaw)])), 0.18]
            canvas = np.full((720, 1280, 3), (10, 21, 33), np.uint8)

            def text(msg, x, y, k=0.56, col=(240, 246, 255), bold=1):
                cv2.putText(
                    canvas, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, k, col, bold, cv2.LINE_AA
                )

            main.update_scene(d, camera=cam)
            arm.update_scene(d, camera="cockpit")
            canvas[78:638, 16:808] = main.render()
            canvas[78:354, 816:1264] = arm.render()
            rgb = cv2.imdecode(raw[min(i // 2, len(raw) - 1)], cv2.IMREAD_COLOR)[:, :, ::-1]
            canvas[362:638, 816:1264] = cv2.resize(rgb, (448, 276))
            for y0, title in [(78, "SO-101  /  HANDWHEEL"), (362, "POLICY INPUT  /  10 Hz")]:
                cv2.rectangle(canvas, (816, y0), (1036, y0 + 29), (10, 21, 33), -1)
                text(title, 826, y0 + 20, 0.46, (79, 226, 194))
            text("DriveArm", 18, 47, 1.0, bold=2)
            text("SmolVLA  /  5000", 202, 45, 0.62, (79, 226, 194), 2)
            text(
                f"L{c.level}   {name.upper()}   /   {c.kind.upper()}   {c.speed:.2f} m/s",
                450,
                45,
                0.60,
            )
            text(row["outcome"].upper(), 1050, 45, 0.65, color, 2)
            text(
                f"SIM  {i/20:.2f} s     {s:.2f} / {c.length} m     OFFSET {lateral:+.2f} m",
                18,
                674,
                0.58,
            )
            text(f"WHEEL {np.degrees(d.sensor('angle').data[0]):+.1f} deg", 640, 674, 0.56, color)
            text(f"FULL RUN WALL   {row['wall_s']:.1f} s", 960, 674, 0.55)
            text(
                f"{stride}x SIMULATION TIME    /    PHYSICS PAUSES DURING INFERENCE",
                18,
                704,
                0.49,
                (164, 182, 202),
            )
            if exit_s is not None:
                text(
                    f"First tire exit   {row['footprint']['tire'].upper()}   {exit_s:.3f} s",
                    835,
                    704,
                    0.52,
                    color,
                )
            elif c.offset or c.heading:
                text(f"Start    {c.offset:+.2f} m   {c.heading:+.0f} deg", 835, 704, 0.52, color)
            cv2.rectangle(
                canvas, (16, 642), (16 + int(np.clip(s / c.length, 0, 1) * 1248), 646), color, -1
            )
            proc.stdin.write(canvas.tobytes())
        for _ in range(12):
            proc.stdin.write(canvas.tobytes())


def make(names, dest):
    assert names and not dest.exists()
    cv2.setNumThreads(1)
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-r",
            "20",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for name in names:
            excerpt(proc, name)
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    names = sys.argv[1:] or json.loads((OUT / "selection.json").read_text())
    make(names, OUT / "DriveArm-stress.mp4")
