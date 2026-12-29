"""Exercise recovery guards with tiny local fixtures, never with a live URL."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cw_recover as r


class RecoveryTest(unittest.TestCase):
    def test_chunked_download_resume_and_hash(self):
        data = b"\x1f\x8bprivate example"
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            r, SIZE=len(data), FROZEN=hashlib.sha256(data).hexdigest()
        ):
            part = Path(tmp) / "part"
            guard = Mock()
            reply = Mock(status=200, length=None)
            reply.read.side_effect = [data[:5], b""]
            r.receive(reply, part, 0, guard)
            with self.assertRaises(ValueError):
                r.verify_archive(part, guard)
            with self.assertRaises(ValueError):
                r.receive(reply, part, 5, guard)
            reply.status = 206
            reply.getheader.return_value = "bytes 0-1/2"
            with self.assertRaises(ValueError):
                r.receive(reply, part, 5, guard)
            self.assertEqual(part.read_bytes(), data[:5])
            reply.getheader.return_value = f"bytes 5-{len(data)-1}/{len(data)}"
            reply.read.side_effect = [data[5:], b""]
            r.receive(reply, part, 5, guard)
            r.verify_archive(part, guard)
            part.write_bytes(b"x" * len(data))
            with self.assertRaises(ValueError):
                r.verify_archive(part, guard)

    def test_decompression_guard(self):
        guard = Mock()
        guard.tick.side_effect = ValueError("thermal stop")
        out = io.BytesIO()
        with self.assertRaises(ValueError):
            r.copy_hash(io.BytesIO(b"stop"), guard, out)
        self.assertEqual(out.getvalue(), b"")

    @patch.object(r.time, "sleep")
    def test_pause_until_temperature_and_counter_stabilize(self, sleep):
        guard = object.__new__(r.Guard)
        guard.last, guard.start = -1, 1
        guard.sample = Mock(side_effect=[(86000, 2), (76000, 2), (70000, 3)] + [(70000, 3)] * 6)
        with patch.object(r.shutil, "disk_usage", return_value=Mock(free=10**10)):
            guard.tick()
        self.assertEqual(guard.start, 3)
        self.assertEqual(sleep.call_count, 8)

    @patch.object(r.time, "sleep")
    def test_persistent_heat_stops(self, sleep):
        guard = object.__new__(r.Guard)
        guard.last, guard.start = -1, 1
        guard.sample = Mock(return_value=(88000, 2))
        with self.assertRaisesRegex(ValueError, "Cooling timeout"):
            guard.tick()
