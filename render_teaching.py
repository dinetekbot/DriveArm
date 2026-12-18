"""Render recorded states only. No controls or physics stepping during playback."""

import argparse
from pathlib import Path
import subprocess

import cv2
import mujoco as mj
import numpy as np

import teaching

INK = (15, 24, 39)
WHITE = (235, 243, 254)
MUTED = (160, 181, 206)
GOLD = (255, 193, 84)
CYAN = (72, 221, 205)
PINK = (246, 123, 142)


def label(img, x, y, text, color=WHITE, size=0.53):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def draw(img, runs, i):
    n = len(runs["teach"]["force"])
    duration = n * teaching.DT
    label(img, 24, 34, "DRIVEARM    /    SO-101   +   PASSIVE STEERING", WHITE, 0.64)
    label(img, 700, 34, f"{i*teaching.DT:05.2f} s   /   {duration:g} s", MUTED)
    for x, mode, title, color in [
        (24, "teach", "01   WHEEL DRIVES ARM", GOLD),
        (490, "corrected", "02   ARM DRIVES WHEEL", CYAN),
    ]:
        r = runs[mode]
        label(img, x, 70, title, color, 0.6)
        label(img, x + 304, 70, f"{np.degrees(r['angle'][i]):+5.1f} deg", WHITE, 0.57)
        torque = r["force"][i]
        label(
            img,
            x,
            398,
            f"Wheel motor  {torque[-1]:+.3f} Nm    |    Shoulder  {torque[0]:+.3f} Nm",
            MUTED,
            0.49,
        )
    label(img, 24, 442, "HANDWHEEL   /   degrees", WHITE, 0.5)
    label(img, 392, 442, "Teaching", GOLD)
    label(img, 534, 442, "Direct replay", PINK)
    label(img, 718, 442, "Corrected replay", CYAN)
    for y, num in [(469, "+18"), (539, "0"), (609, "-18")]:
        label(img, 24, y + 5, num, MUTED, 0.44)
        cv2.line(img, (70, y), (932, y), (46, 63, 82))
    for mode, color, width in [("teach", GOLD, 5), ("direct", PINK, 2), ("corrected", CYAN, 1)]:
        pts = np.column_stack(
            [np.linspace(70, 932, n + 1), 539 - np.degrees(runs[mode]["angle"]) * 70 / 18]
        ).astype("int32")
        cv2.polylines(img, [pts[::5].copy()], False, color, width, cv2.LINE_AA)
        cv2.circle(img, tuple(pts[i]), 5, color, -1, cv2.LINE_AA)
    cv2.line(img, (pts[i, 0], 455), (pts[i, 0], 615), WHITE, 1)
    for tick in range(7):
        label(img, 54 + round(862 * tick / 6), 636, f"{duration * tick / 6:.1f}s", MUTED, 0.43)
    label(img, 24, 677, "PATH OFFSET   /   mm", WHITE, 0.52)
    for x, mode, color in [(300, "direct", PINK), (598, "corrected", CYAN)]:
        error = np.linalg.norm(runs[mode]["qpos"][i, :2] - runs["teach"]["qpos"][i, :2])
        label(img, x, 677, f"{mode.upper()}    {error*1000:5.1f}", color, 0.57)


def render(folder, profile, output, episode=None):
    runs = {}
    for mode in ("teach", "direct", "corrected"):
        path = folder / f"{profile}-{mode}.npz"
        if episode:
            path = episode if mode == "teach" else episode.with_suffix(f".{mode}.npz")
        with np.load(path, allow_pickle=False) as src:
            runs[mode] = {k: src[k] for k in ("qpos", "angle", "force")}
    m = teaching.build()
    m.vis.quality.offsamples = 0
    d = mj.MjData(m)
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    output.parent.mkdir(exist_ok=True, parents=True)
    args = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "960x700",
        "-r",
        "10",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with mj.Renderer(m, height=294, width=446) as renderer, subprocess.Popen(
        args, stdin=subprocess.PIPE
    ) as proc:
        for i in range(0, len(runs["teach"]["force"]), teaching.HOLD):
            img = np.full((700, 960, 3), INK, dtype=np.uint8)
            for x, mode in [(24, "teach"), (490, "corrected")]:
                d.qpos[:] = runs[mode]["qpos"][i]
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera="cockpit", scene_option=opt)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                img[84:378, x : x + 446] = renderer.render()
            draw(img, runs, i)
            if i == 1500:
                cv2.imwrite(str(output.with_suffix(".jpg")), img[:, :, ::-1])
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("outputs/teaching"))
    parser.add_argument("--profile", choices=teaching.PROFILES, default="sweep")
    parser.add_argument("--output", type=Path, default=Path("outputs/teaching/replay.mp4"))
    parser.add_argument("--episode", type=Path, help="Original drive NPZ after --replay")
    args = parser.parse_args()
    render(args.folder, args.profile, args.output, args.episode)
