"""One-time read-only export or offline import of the existing DriveArm scene."""

import argparse
from io import BytesIO
import logging
import os
from pathlib import Path
from cw_config import setting
from zipfile import ZipFile

from steering import SOURCE

ENVIRONMENT = setting("CYBERWAVE_ENVIRONMENT_UUID")


def download():
    if not ENVIRONMENT:
        raise SystemExit("Set CYBERWAVE_ENVIRONMENT_UUID for remote export")
    from cyberwave import Cyberwave

    key = os.environ.get("CYBERWAVE_API_KEY")
    if not key and Path(".env").is_file():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("CYBERWAVE_API_KEY="):
                key = line.partition("=")[2].strip().strip("'\"")
                break
    if not key:
        raise SystemExit("Set CYBERWAVE_API_KEY locally or supply an existing ZIP.")
    logging.disable(logging.CRITICAL)
    try:
        with Cyberwave(api_key=key, mode="simulation") as client:
            if client.config.base_url != "https://api.cyberwave.com" or not client.config.verify_ssl:
                raise SystemExit("Expected the hosted Cyberwave API with TLS verification.")
            return BytesIO(client.environments.export_mujoco_scene(ENVIRONMENT))
    except Exception as error:
        raise SystemExit(f"Export failed ({type(error).__name__}). Check account access.") from None


def prepare(archive):
    if SOURCE.exists():
        print("Reusing", SOURCE)
        return
    with ZipFile(archive or download()) as scene:
        # Only extract the arm export, keeping the original relative mesh paths.
        xml = scene.read("mujoco_scene.xml")
        mesh_files = [f for f in scene.namelist() if f.startswith("assets/")
                      and f.endswith(".stl") and len(f.split("/")) == 2]
        if not mesh_files:
            raise SystemExit("Expected SO-101 STL meshes in assets/")
        for mesh in mesh_files:
            scene.extract(mesh, SOURCE.parent)
        SOURCE.write_bytes(xml)
    print("Prepared", SOURCE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="trusted Cyberwave scene ZIP")
    prepare(parser.parse_args().archive)
