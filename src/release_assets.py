"""Fetch only owner-approved public demo files. No account or SDK access."""
from dataclasses import dataclass
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Asset:
    path: Path
    size: int
    sha: str

    def verify(self, path):
        if path.is_symlink() or not path.is_file() or path.stat().st_size != self.size:
            raise ValueError(f"Wrong size or type for {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.sha:
                raise ValueError(f"SHA-256 mismatch for {path}. Keep it aside and retry with a clean copy.")

    def _assemble(self, stream, url, manifest, chunk_size=32 * 1024**2):
        # Recheck completed chunks and discard only an interrupted or corrupt tail.
        for index, line in enumerate(manifest.splitlines()):
            digest, name = line.split()
            if name != f"{self.path.name}.part-{index:03d}":
                raise ValueError("Unexpected release part")
            start = index * chunk_size
            size = min(chunk_size, self.size - start)
            stream.seek(start)
            if hashlib.sha256(stream.read(size)).hexdigest() == digest:
                continue
            for attempt in range(3):
                stream.truncate(start)
                stream.seek(start)
                print(f"Downloading {name}", flush=True)
                result = subprocess.run([
                    "curl", "-q", "-fsSL", "--proto", "=https", "--connect-timeout", "20",
                    "--speed-time", "90", "--speed-limit", "1024", "--max-filesize", str(size),
                    url.rsplit("/", 1)[0] + "/" + name
                ], stdout=stream)
                stream.seek(start)
                if result.returncode == 0 and hashlib.sha256(stream.read(size)).hexdigest() == digest:
                    break
            else:
                raise ValueError(f"Could not verify {name}. Rerun setup to resume.")

    def obtain(self, url):
        path = self.path
        if path.exists():
            self.verify(path)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keep public transfers separate from private SDK recovery.
        part = path.with_name(path.name + ".public.part")
        if path.is_symlink() or part.is_symlink():
            raise ValueError("Unexpected symbolic link")
        with part.open("a+b", buffering=0) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if url and url.endswith(".part-000"):
                if shutil.disk_usage(path.parent).free < self.size - part.stat().st_size + 512 * 1024**2:
                    raise ValueError("Insufficient download space")
                self._assemble(lock, url, Path("docs/V2-parts.sha256").read_text())
            elif part.stat().st_size < self.size:
                if shutil.disk_usage(path.parent).free < self.size - part.stat().st_size + 512 * 1024**2:
                    raise ValueError("Insufficient download space")
                print(f"Downloading {path.name} from byte {part.stat().st_size} of {self.size}", flush=True)
                for attempt in range(3):
                    result = subprocess.run([
                        "curl", "-q", "--fail", "--location", "--proto", "=https",
                        "--connect-timeout", "20", "--speed-time", "90", "--speed-limit", "1024",
                        "--max-filesize", str(self.size), "--continue-at", "-", "--output", str(part), url
                    ])
                    if result.returncode == 0:
                        break
                    if result.returncode not in (6, 7, 18, 28, 52, 55, 56, 92) or attempt == 2:
                        raise ValueError(f"Transfer stopped. Rerun the same command to resume {part}.")
            self.verify(part)
            part.replace(path)


ORIGINAL_SCENE = Asset(Path("outputs/cw7.zip"), 6360652,
              "1ea8652bcd24fee2ee5a0db49842c79ec20aabd83ac36980cdc7090d2a6745d3")
PUBLIC_SCENE = Asset(ORIGINAL_SCENE.path, 5954177,
                     "8e5b96dfb621d9fe761158aea6568ce27ad69949a596a95e36c86a24bc374b44")


def scene_asset():
    # Reuse an original owner export only if already installed. Both pins are verified by obtain().
    path = ORIGINAL_SCENE.path
    if path.is_file() and path.stat().st_size == ORIGINAL_SCENE.size:
        return ORIGINAL_SCENE
    return PUBLIC_SCENE


SCENE = scene_asset()
POLICY = Asset(Path("outputs/cw-policy/backup/drivearm-v2-7500.tar.gz"), 1100136462,
               "fcb05c518a5e4bcce4fd2c10ec3623aa55d6229064be4e7e845965564491f32c")


def prepare(mode, urls, check_only=False):
    assets = [] if mode == "worker" else [SCENE]
    if mode in ("fresh", "worker"):
        assets.append(POLICY)
    missing = []
    for asset in assets:
        if not asset.path.is_file():
            url = urlsplit(urls.get(asset.path.name, ""))
            if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
                missing.append(str(asset.path))
    if missing:
        raise ValueError("No public release configured for " + ", ".join(missing)
                         + ". See docs/RUNNING.md. Watch the offline recording with ./demo.sh replay.")
    if not check_only:
        for asset in assets:
            asset.obtain(urls.get(asset.path.name))


if __name__ == "__main__":
    try:
        prepare(sys.argv[1], json.loads(Path("docs/release-urls.json").read_text()), "--check" in sys.argv)
    except (ValueError, OSError) as error:
        sys.exit(str(error))
