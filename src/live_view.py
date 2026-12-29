"""Desktop viewer for the latest spectator frame. No model or simulation imports."""
from pathlib import Path
import os
import sys
import time


def run(folder, title, parent):
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    window = f"DriveArm | {title}"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, 864, 700)
    image = np.full((738, 960, 3), (37, 24, 13), np.uint8)
    cv2.putText(image, "Preparing the SO-101 and cameras...", (75, 365),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    last = None
    changed = time.monotonic()
    try:
        while os.getppid() == parent and not (folder / "done").exists():
            path = folder / "view.jpg"
            if path.exists():
                stamp = path.stat().st_mtime_ns
                if stamp != last:
                    frame = cv2.imread(str(path))
                    if frame is not None:
                        image, last, changed = frame, stamp, time.monotonic()
            live = folder / "live"
            label = f"Live {live.read_text()} inference" if live.exists() else "Loading V2-7500"
            panel = cv2.copyMakeBorder(image, 0, 40, 0, 0, cv2.BORDER_CONSTANT, value=(37, 24, 13))
            cv2.putText(panel, f"{label}  |  {time.monotonic()-changed:.1f}s since last frame  |  Q or Esc to stop",
                        (15, 765), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(window, panel)
            if cv2.waitKey(80) in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
