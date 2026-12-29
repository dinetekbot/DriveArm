from pathlib import Path
import tempfile
import unittest

import numpy as np
import record_v3 as v


class RecorderTests(unittest.TestCase):
    def test_recording_routes(self):
        for level in v.LEVELS:
            road = v.circuit(level)
            self.assertLessEqual(road.speed, v.t.MAX_SPEED)
            self.assertGreater(road.length, 50 if level in v.LEVELS[:6] else 0)

    def test_partial_drive_and_calibration(self):
        r = v.circuit("easy")
        m, _ = v.ch.scene(r)
        episode = v.drive.Episode(m, True, r.speed)
        ctrl = v.finger.Steering(stopped=False)
        rgb = np.zeros((200,320,3), dtype=np.uint8)
        for i in range(8):
            episode.tick(rgb,0.,ctrl,i/10,0.,capture_tires=True)
        with tempfile.TemporaryDirectory() as tmp:
            raw = episode.save(Path(tmp), circuit_sha=r.digest)
            video = v.cv2.VideoCapture(str(v.save_preview(raw)))
            try:
                self.assertTrue(video.isOpened())
                self.assertEqual(video.get(v.cv2.CAP_PROP_FRAME_COUNT), 8)
                self.assertEqual(video.get(v.cv2.CAP_PROP_FPS), 10)
                self.assertTrue(video.read()[0])
            finally:
                video.release()
            data = v.hd.load(raw)
            self.assertEqual(str(data["circuit_sha256"]),r.digest)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                v.clean_lap(r,data)
            target, played, stats = v.calibrate(m,data)
            self.assertEqual(target.shape,(8,6))
            self.assertEqual(stats["peak_teacher_Nm"],0)
            self.assertEqual(len(played["tire_pose"]),401)
