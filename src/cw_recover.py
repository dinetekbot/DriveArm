"""Recover the private V2-7500 inference release. Never uploads or invokes a model."""

import argparse
import fcntl
import hashlib
import http.client
import json
import logging
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from cw_archive import FILES
from cw_release import CONTRACT, ROOT, check, hashes, portable

BACKUP = ROOT / "backup"
ARCHIVE = BACKUP / "drivearm-v2-7500.tar.gz"
FROZEN = "fcb05c518a5e4bcce4fd2c10ec3623aa55d6229064be4e7e845965564491f32c"
SIZE = 1_100_136_462
MODEL = BACKUP / "policy"
TOKENIZER = Path("outputs/smolvlm-config")
TOKEN_FILES = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "processor_config.json", "preprocessor_config.json",
    "chat_template.json", "generation_config.json", "merges.txt", "vocab.json",
)
THROTTLE = Path("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count")
MIB = 1024**2


class Guard:
    """Keep the recovery sequential. Stop on heat, new throttling or low disk."""

    def __init__(self):
        self.temp = next(
            (p.parent / "temp1_input" for p in Path("/sys/class/hwmon").glob("*/name")
             if p.read_text().strip() == "coretemp"), None
        )
        self.start = int(THROTTLE.read_text()) if THROTTLE.exists() else None
        self.last = self.peak = 0
        self.tick()

    def tick(self):
        if time.monotonic() - self.last < 0.5:
            return
        self.last = time.monotonic()
        temp, count = self.sample()
        if temp >= 85000 or count != self.start:
            print("Recovery paused for cooling. Waiting for 30 stable seconds at or below 75°C.", flush=True)
            stable = 0
            for _ in range(60):
                time.sleep(5)
                temp, current = self.sample()
                stable = stable + 5 if temp <= 75000 and current == count else 0
                count = current
                if stable >= 30:
                    self.start = count
                    print("Cooled. Resuming recovery.", flush=True)
                    break
            else:
                check(False, "Cooling timeout. Let the laptop cool before retrying.")
        check(shutil.disk_usage(BACKUP).free > 5 * 1024**3, "Low disk reserve")

    def sample(self):
        temp = int(self.temp.read_text()) if self.temp else 0
        self.peak = max(temp, self.peak)
        count = int(THROTTLE.read_text()) if self.start is not None else None
        return temp, count


def copy_hash(f, guard, out=None):
    h = hashlib.sha256()
    for i, b in enumerate(iter(lambda: f.read(MIB), b"")):
        guard.tick()
        h.update(b)
        if out is not None:
            out.write(b)
        if i % 4 == 0:
            time.sleep(0.08 if out is not None else 0.025)
    return h.hexdigest()


def download_url():
    import cw_link as cw

    state = json.loads((ROOT / "private-import.json").read_text())
    check(state["sha"] == FROZEN, "Wrong attachment")
    with cw.client() as c:
        uid = state["attachment"]
        a = c.api.src_app_api_attachments_get_attachment(uid, _request_timeout=30)
        org = next(w.organization for w in c.workspaces.list() if w.uuid == cw.WORKSPACE)
        check(
            a.organization_uuid == org and a.sha256 == FROZEN and a.size_bytes == SIZE,
            "Attachment mismatch",
        )
        url = urlsplit(c.api.src_app_api_attachments_download_attachment_url(
            uid, _request_timeout=30
        ).url)
    check(
        url.scheme == "https" and url.netloc == "storage.googleapis.com"
        and url.query and not url.fragment,
        "Unexpected signed storage origin",
    )
    return url


def receive(response, part, offset, guard):
    print("Storage HTTP", response.status, "resume offset", offset, flush=True)
    check(
        response.status == (206 if offset else 200) and response.length in (None, SIZE - offset),
        "Download response mismatch",
    )
    if offset:
        check(
            response.getheader("Content-Range") == f"bytes {offset}-{SIZE-1}/{SIZE}",
            "Resume range mismatch",
        )
    with part.open("ab" if offset else "xb") as output:
        for i, block in enumerate(iter(lambda: response.read(MIB // 2), b"")):
            guard.tick()
            if not offset and not i:
                check(block.startswith(b"\x1f\x8b"), "Storage did not return gzip bytes")
            check(output.tell() + len(block) <= SIZE, "Overlong response")
            output.write(block)
            if i % 256 == 0:
                print("Received MiB", output.tell() // MIB, flush=True)
            time.sleep(0.008)
        output.flush()
        os.fsync(output.fileno())


def fetch(guard):
    part = ARCHIVE.with_name(ARCHIVE.name + ".partial")
    check(not part.is_symlink(), "Unexpected partial")
    offset = part.stat().st_size if part.exists() else 0
    check(
        0 <= offset <= SIZE and shutil.disk_usage(BACKUP).free > SIZE - offset + 5 * 1024**3,
        "Space or partial size",
    )
    if offset < SIZE:
        url = download_url()
        conn = http.client.HTTPSConnection(url.hostname, timeout=90)
        try:
            headers = {"Accept-Encoding": "gzip"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            conn.request("GET", url.path + "?" + url.query, headers=headers)
            response = conn.getresponse()
            print("Content length",response.length,"gzip",response.getheader("Content-Encoding")=="gzip",flush=True)
            receive(response, part, offset, guard)
        finally:
            conn.close()
    verify_archive(part, guard)
    part.rename(ARCHIVE)


def verify_archive(path, guard):
    check(not path.is_symlink() and path.stat().st_size == SIZE, "Wrong archive size")
    with path.open("rb") as f:
        check(copy_hash(f, guard) == FROZEN, "Archive checksum mismatch")
    print("Verified private archive", SIZE, flush=True)


def tokenizer_bytes(name):
    data = (TOKENIZER / name).read_bytes()
    if name == "config.json":
        # Match fp32_run.py on the original inference host.
        cfg = json.loads(data)
        cfg["text_config"]["torch_dtype"] = "float32"
        data = json.dumps(cfg).encode()
    return data


def contract(folder):
    check(json.loads((folder / "drivearm.json").read_text()) == CONTRACT, "Wrong action contract")
    portable(*(json.loads((folder / k).read_text()) for k in FILES[:3]))


def restore(guard):
    expected = hashes()
    check(shutil.disk_usage(BACKUP).free > 7 * 1024**3, "Insufficient restore space")
    with tempfile.TemporaryDirectory(dir=BACKUP) as temp:
        out = Path(temp) / "policy"
        out.mkdir()
        with tarfile.open(ARCHIVE, mode="r|gz", bufsize=256 * 1024) as tar:
            for name, entry in zip(FILES, tar, strict=True):
                check(
                    entry.name == name and entry.isfile() and entry.size < 2_000_000_000,
                    "Unexpected archive member",
                )
                with tar.extractfile(entry) as source, (out / name).open("xb") as dest:
                    sha = copy_hash(source, guard, dest)
                if name.endswith(".safetensors"):
                    check(sha == expected[name], "Wrong tensors")
        contract(out)
        token = out / "tokenizer"
        token.mkdir()
        for name in TOKEN_FILES:
            (token / name).write_bytes(tokenizer_bytes(name))
        out.rename(MODEL)
    print("Restored offline policy and FP32 backbone configuration", flush=True)


def verify(guard):
    expected = hashes()
    for name in FILES:
        p = MODEL / name
        check(not p.is_symlink() and p.is_file(), "Missing policy file")
        if name.endswith(".safetensors"):
            with p.open("rb") as f:
                check(copy_hash(f, guard) == expected[name], "Tensor hash mismatch")
    contract(MODEL)
    for name in TOKEN_FILES:
        check(tokenizer_bytes(name) == (MODEL / "tokenizer" / name).read_bytes(), "Tokenizer mismatch")
    print("Verified offline policy, processors and tokenizer")


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fetch", "restore", "verify"))
    args = parser.parse_args()
    BACKUP.mkdir(exist_ok=True, mode=0o700)
    try:
        lock = (BACKUP / ".recovery.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another recovery is in progress.")
        guard = Guard()
        if args.mode == "fetch" and not ARCHIVE.exists():
            fetch(guard)
        else:
            verify_archive(ARCHIVE, guard)
        if args.mode == "restore" and not MODEL.exists():
            restore(guard)
        elif args.mode in ("restore", "verify"):
            verify(guard)
        print("Sampled peak °C", guard.peak / 1000 if guard.temp else "unavailable")
    except Exception as exc:
        # A network exception can contain a signed URL. Only emit our own check messages.
        import traceback

        frames = traceback.extract_tb(exc.__traceback__)
        reason = str(exc) if frames[-1].name == "check" and frames[-1].filename.endswith("cw_release.py") else ""
        print("Stopped", type(exc).__name__, getattr(exc, "status", None), reason)
        raise SystemExit(1) from None
