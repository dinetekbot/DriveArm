"""Download only the public policy weights and text/vision processor files."""

import hashlib
from pathlib import Path
import shutil
from urllib.request import Request, urlopen

POLICY = "lerobot/smolvla_base/resolve/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
BACKBONE = (
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct/resolve/4cde9d208e19519c36917aa170fffc7e381aa0ad"
)
HASH = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
BASE = Path("outputs/smolvla_base")
VLM = Path("outputs/smolvlm-config")


def fetch(folder, repo, name):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if not path.exists():
        print("Downloading", name, flush=True)
        part = folder / (name + ".part")
        offset = part.stat().st_size if name == "model.safetensors" and part.exists() else 0
        request = Request(f"https://huggingface.co/{repo}/{name}")
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        with urlopen(request, timeout=180) as src:
            if src.status == 206 and not src.headers["Content-Range"].startswith(
                f"bytes {offset}-"
            ):
                raise ValueError("Unexpected checkpoint range")
            with part.open("ab" if src.status == 206 else "wb") as dst:
                shutil.copyfileobj(src, dst)
        if name == "model.safetensors":
            with part.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != HASH:
                    raise ValueError("Checkpoint hash mismatch")
        part.replace(path)


if __name__ == "__main__":
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "processor_config.json",
        "preprocessor_config.json",
        "chat_template.json",
        "generation_config.json",
        "merges.txt",
        "vocab.json",
    ):
        fetch(VLM, BACKBONE, name)
    for name in ("config.json", "model.safetensors"):
        fetch(BASE, POLICY, name)
