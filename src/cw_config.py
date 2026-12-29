"""Read local Cyberwave settings as data, never as shell commands."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS = ("WORKSPACE", "ENVIRONMENT", "TWIN", "ASSET")


def setting(name):
    if name in os.environ:
        return os.environ[name]
    files = [ROOT / ".env.drivearm"]
    if name == "CYBERWAVE_API_KEY":
        files.append(ROOT / ".env")  # Earlier installations used this separate file.
    for path in files:
        if path.is_file():
            for line in path.read_text().splitlines():
                key, _, value = line.partition("=")
                if key.strip() == name and value.strip():
                    return value.strip().strip("'\"")
    return ""


def telemetry_enabled():
    flag = setting("DRIVEARM_TELEMETRY").lower()
    if flag in ("", "false"):
        return False
    if flag != "true":
        raise SystemExit("Set DRIVEARM_TELEMETRY to true or false in .env.drivearm.")
    fields = ["CYBERWAVE_API_KEY", *(f"CYBERWAVE_{k}_UUID" for k in IDS)]
    missing = [name for name in fields if not setting(name)]
    if missing:
        raise SystemExit("Complete .env.drivearm or set DRIVEARM_TELEMETRY=false. Missing: "
                         + ", ".join(missing))
    return True


if __name__ == "__main__":
    print("on" if telemetry_enabled() else "off")
