"""Check the replay layout without a camera, OpenGL context or physics run."""
import unittest
from unittest.mock import patch, MagicMock
from types import SimpleNamespace
import numpy as np
import drive


class ReplayTest(unittest.TestCase):
    def test_terminal_sample_and_skip(self):
        frame = np.zeros((200,320,3), dtype=np.uint8)
        display = SimpleNamespace(qpos=np.zeros(7))
        renderer = MagicMock()
        renderer.render.return_value = frame
        data = dict(time=np.arange(51)*.002, rgb=frame[None], qpos=np.zeros((51,7)),
                    angle=np.zeros(51))
        with patch.object(drive.mj, "MjData", return_value=display), \
             patch.object(drive.mj, "mj_forward"), patch.object(drive, "closed", return_value=False), \
             patch.object(drive, "observation", return_value=frame), \
             patch.object(drive.cv2, "imshow") as show, \
             patch.object(drive.cv2, "waitKey", side_effect=[-1,ord("s")]):
            view = drive.ReplayView(None, renderer, None)
            view(0, np.zeros(7), 0, data)
            view(50, np.ones(7), .1, data)
            self.assertEqual(display.time, .1)
            self.assertTrue(view.skip)
            self.assertFalse(view.quit)
            view(50, np.ones(7), .1, data)
            self.assertEqual(show.call_count, 2)
            self.assertEqual(show.call_args.args[1].shape, (576,1120,3))
            self.assertFalse(data["qpos"].any())
