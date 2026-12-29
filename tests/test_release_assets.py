import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import release_assets as release


class PublicReleaseTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "policy.tar.gz"
        self.data = b"fixture payload"
        self.asset = release.Asset(path, len(self.data), hashlib.sha256(self.data).hexdigest())
        self.url = "https://example.org/policy.tar.gz"

    def test_clean_download_and_existing_export(self):
        original = release.Asset(self.asset.path, 3, hashlib.sha256(b"old").hexdigest())
        with patch.object(release, "ORIGINAL_SCENE", original), patch.object(release, "PUBLIC_SCENE", self.asset):
            self.assertEqual(release.scene_asset(), self.asset)
            self.asset.path.write_bytes(b"old")
            release.scene_asset().obtain(None)
            self.asset.path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                release.scene_asset().obtain(None)
            self.asset.path.write_bytes(self.data)
            release.scene_asset().obtain(None)

    def test_resume_then_offline_reuse(self):
        def transfer(args):
            part = Path(args[args.index("--output") + 1])
            self.assertEqual(args[args.index("--continue-at") + 1], "-")
            self.assertFalse(self.asset.path.exists())
            if not part.stat().st_size:
                part.write_bytes(self.data[:4])
                return Mock(returncode=18)
            self.assertEqual(part.read_bytes(), self.data[:4])
            with part.open("ab") as f:
                f.write(self.data[4:])
            return Mock(returncode=0)

        with patch("release_assets.subprocess.run", side_effect=transfer) as fetch:
            self.asset.obtain(self.url)
            self.asset.obtain(None)
            self.assertEqual(fetch.call_count, 2)
        self.assertEqual(self.asset.path.read_bytes(), self.data)

    def test_bad_checksum_never_installed(self):
        part = self.asset.path.with_name(self.asset.path.name + ".public.part")
        part.write_bytes(b"x" * len(self.data))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.asset.obtain(self.url)
        self.assertFalse(self.asset.path.exists())

    def test_preflight_before_download(self):
        with patch.object(release, "POLICY", self.asset), patch.object(release.Asset, "obtain") as fetch:
            for url in ("", "http://example.org/file", self.url + "?token=test"):
                with self.assertRaisesRegex(ValueError, "No public release"):
                    release.prepare("fresh", {"cw7.zip": self.url, self.asset.path.name: url})
            fetch.assert_not_called()
            release.prepare("preview", {"cw7.zip": self.url})
            fetch.assert_called_once()
