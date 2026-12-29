"""Read decoded Cyberwave frames from the local parent over stdin."""

import sys

import cv2
import numpy as np

if __name__ == "__main__":
    cv2.setNumThreads(1)
    size = 800 * 570 * 3
    while True:
        data = sys.stdin.buffer.read(size)
        if len(data) != size:
            break
        cv2.imshow(
            "DriveArm | Cyberwave return",
            np.frombuffer(data, np.uint8).reshape(570, 800, 3),
        )
        cv2.waitKey(1)
    cv2.destroyAllWindows()
