"""Local resource IDs only. Environment variables take precedence."""
import os
from pathlib import Path


def setting(name):
    if name in os.environ:
        return os.environ[name]
    path = Path(__file__).resolve().parents[1] / ".env.drivearm"
    if path.is_file():
        for line in path.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name:
                return value.strip()
    return ""
