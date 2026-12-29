"""GPU host helper. Create only the verified release tarball and PUT it to Cyberwave storage."""

import hashlib
import http.client
import json
import os
import sys
import tarfile
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path("outputs/cw-policy")
ARCHIVE = ROOT / "drivearm-v2-7500.tar.gz"
FILES = (
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    "drivearm.json",
    "README.md",
    "model.safetensors",
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def build():
    folder = ROOT / "hub"
    if set(p.name for p in folder.iterdir()) != set(FILES):
        raise ValueError("Unexpected contents")
    manifest = json.loads(Path("logs/v2-verified-007500.json").read_text())["sha256"]
    if (
        manifest["pretrained_model/model.safetensors"]
        != "213b4c4475310c2bb908a514539834ca138c5e7faafdf0e5c3a80a3c36235e7e"
    ):
        raise ValueError("Model provenance")

    def clean(info):
        info.uid = info.gid = info.mtime = 0
        info.uname = info.gname = ""
        info.mode = 0o644
        return info

    os.umask(0o077)
    with tarfile.open(
        ARCHIVE, "x:gz", compresslevel=1, format=tarfile.USTAR_FORMAT
    ) as tar:
        for name in FILES:
            path = folder / name
            if path.is_symlink() or not path.is_file():
                raise ValueError("Invalid file")
            if (
                name.endswith(".safetensors")
                and digest(path) != manifest["pretrained_model/" + name]
            ):
                raise ValueError("Unexpected tensors")
            tar.add(path, arcname=name, recursive=False, filter=clean)
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        if tar.getnames() != list(FILES):
            raise ValueError("Invalid archive layout")
    print(json.dumps(dict(sha256=digest(ARCHIVE), size=ARCHIVE.stat().st_size)))


def send():
    # Never accept a general destination, credentials in argv, redirects or signed GETs.
    spec = json.loads(sys.stdin.readline())
    url = urlsplit(spec["url"])
    if (
        url.scheme != "https"
        or url.hostname != "storage.googleapis.com"
        or url.port
        or url.username
        or not url.query
        or url.fragment
        or digest(ARCHIVE) != spec["sha256"]
    ):
        raise ValueError("Unverified destination or archive")
    con = http.client.HTTPSConnection(url.hostname, timeout=180)
    with ARCHIVE.open("rb") as body:
        con.request(
            "PUT",
            url.path + "?" + url.query,
            body=body,
            headers={
                "Content-Type": "application/gzip",
                "Content-Length": str(ARCHIVE.stat().st_size),
            },
        )
        response = con.getresponse()
        print(response.status)
        con.close()


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["build"]:
            build()
        elif sys.argv[1:] == ["put"]:
            send()
        else:
            raise ValueError("Expected build or put")
    except Exception as e:
        print(type(e).__name__, file=sys.stderr)
        raise SystemExit(1) from None
