"""Offline inspection reel. Archived Level 0 and explicitly static preflight shots."""

import subprocess
import cv2
import numpy as np
import drive
from stress import OUT, scene, camera, mj
from stress_suite import suite


def label(img, text, x, y, size=0.62, color=(225, 238, 244), weight=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


def card(c):
    road, m, d = scene(c)
    img = np.full((720, 1280, 3), (11, 24, 38), np.uint8)
    mint = (77, 227, 199)
    label(
        img,
        "DriveArm    /    L" + str(c.level) + "    /    " + c.name.upper(),
        30,
        49,
        0.87,
        mint,
        2,
    )
    label(img, "STATIC SCENE CHECK   /   NO POLICY RUN", 710, 47, 0.68, (251, 192, 113), 2)

    def project(points):
        limits = np.vstack(
            [road.center - road.width * road.left, road.center + 3 * road.width * road.left]
        )
        lo, hi = limits.min(axis=0), limits.max(axis=0)
        return np.rint(
            (points - (lo + hi) / 2) * min(405 / (hi[0] - lo[0] + 1), 435 / (hi[1] - lo[1] + 1))
            + [289, 336]
        ).astype(np.int32)

    for side in (-1, 0, 1, 3):
        pts = project(road.center + side * road.width * road.left)
        cv2.polylines(
            img,
            [pts],
            False,
            mint if side == 0 else (138, 158, 185),
            3 if side == 0 else 1,
            cv2.LINE_AA,
        )
    for i, title in [(20, "Start"), (20 + c.length * 10, "Finish")]:
        xy = project(road.center[i])
        cv2.circle(img, xy, 5, mint, -1)
        label(img, title, xy[0] + 10, xy[1], 0.48)
    m.vis.global_.offwidth = 680
    m.vis.global_.offheight = 420
    with mj.Renderer(m, height=200, width=320, max_geom=10000) as r:
        frame = camera(drive.observation(r, d), c)
        img[117:517, 600:1240] = cv2.resize(frame, (640, 400))
    label(img, "ROAD CAMERA AT RESET", 600, 103, 0.51, mint)
    label(
        img,
        f"{c.kind.upper()}   /   {c.length} m     {c.speed:.2f} m/s     Seed {c.seed}",
        600,
        568,
        0.72,
    )
    label(
        img,
        f"Initial offset {c.offset:+.2f} m    |    Heading {c.heading:+.0f} deg",
        600,
        609,
        0.61,
    )
    label(img, "Right-lane center", 175, 623, 0.61, mint)
    label(
        img,
        "Phase 2 preflight    /    Geometry and appearance only    /    Checkpoint 5000 evaluation pending",
        30,
        690,
        0.63,
    )
    return img


if __name__ == "__main__":
    dest = OUT / "phase2-preview.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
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
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        stdin=subprocess.PIPE,
    )
    capture = cv2.VideoCapture("outputs/autonomy/5000-eval-straight-0.mp4")
    for i in range(160):
        ok, bgr = capture.read()
        assert ok
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cv2.rectangle(img, (16, 78), (562, 115), (11, 24, 38), -1)
        label(
            img, "L0   /   ARCHIVED BASELINE   /   1x SIMULATION", 27, 103, 0.6, (77, 227, 199), 2
        )
        proc.stdin.write(img.tobytes())
    capture.release()
    for case in (
        "long50",
        "bends",
        "late",
        "slalom",
        "drift-right",
        "grain",
        "yellow",
        "shadows",
        "dusk",
        "combined",
    ):
        tile = card(next(c for c in suite() if c.name == case))
        for _ in range(50):
            proc.stdin.write(tile.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
