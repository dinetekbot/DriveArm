from contextlib import ExitStack
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from challenge import LiveView


class LiveViewTests(TestCase):
    @patch("challenge.subprocess.Popen")
    def test_frames_and_window_close(self, popen):
        child = popen.return_value
        child.poll.return_value = None
        with ExitStack() as stack:
            viewer = LiveView(stack, "python", "Easy")
            self.assertFalse(viewer.closed())
            for level in (0, 255):
                frame = np.full((738, 960, 3), level, np.uint8)
                viewer.show(frame)
                saved = cv2.imread(str(viewer.folder / "view.jpg"))
                np.testing.assert_array_equal(saved, frame)
                self.assertFalse((viewer.folder / "next.jpg").exists())
            child.poll.return_value = 0
            self.assertTrue(viewer.closed())
            child.poll.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "viewer failed"):
                viewer.closed()
        child.wait.assert_called_once()
        self.assertFalse(viewer.folder.exists())
