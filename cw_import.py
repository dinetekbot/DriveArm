"""Private Cyberwave archive import, with a local journal and no Hub credentials."""

import argparse
import json
import logging
import os
import re
import subprocess
from urllib.parse import urlsplit
from uuid import UUID

from cyberwave.rest.models.attachment_create_schema import AttachmentCreateSchema
from cyberwave.rest.models.complete_large_upload_schema import CompleteLargeUploadSchema
from cyberwave.rest.models.initiate_large_upload_schema import InitiateLargeUploadSchema
from cyberwave.rest.models.ml_model_policy_import_schema import (
    MLModelPolicyImportSchema,
)

import cw_link as cw
from cw_release import ROOT, check

NAME = "DriveArm V2-7500"
FILE = "drivearm-v2-7500.tar.gz"
JOURNAL = ROOT / "private-import.json"


def save(state):
    temp = JOURNAL.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2))
    temp.replace(JOURNAL)
    print("Stage", state["stage"], flush=True)


def upload(url, sha):
    parsed = urlsplit(url)
    check(
        parsed.scheme == "https"
        and parsed.netloc == "storage.googleapis.com"
        and parsed.query,
        "Unrecognized storage backend",
    )
    root, host, sock = (os.environ["DRIVEARM_" + k] for k in ("ROOT", "HOST", "SOCKET"))
    check(
        re.fullmatch("/[A-Za-z0-9_./-]+/DriveArm", root)
        and ".." not in root
        and not host.startswith("-"),
        "Unexpected destination",
    )
    cmd = [
        "ssh",
        "-S",
        sock,
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "BatchMode=yes",
        host,
        "cd '" + root + "' && python3 outputs/cw-policy/cw_archive.py put",
    ]
    env = os.environ.copy()
    env.pop("CYBERWAVE_API_KEY", None)
    out = subprocess.run(
        cmd,
        input=json.dumps({"url": url, "sha256": sha}) + "\n",
        text=True,
        capture_output=True,
        timeout=900,
        env=env,
    )
    check(
        out.returncode == 0 and out.stdout.strip() in {"200", "201", "204"},
        "Private upload not confirmed",
    )


def run(c, apply, *, resume_only=False):
    cw.inspect(c)
    api = c.api
    expected = json.loads((ROOT / "archive.json").read_text())
    sha = expected["sha256"]
    check(
        re.fullmatch("[0-9a-f]{64}", sha)
        and 1_000_000_000 < expected["size"] < 1_900_000_000,
        "Invalid release manifest",
    )
    state = (
        json.loads(JOURNAL.read_text())
        if JOURNAL.exists()
        else dict(stage="new", sha=sha)
    )
    check(state["sha"] == sha, "Archive changed")
    if resume_only:
        check(
            state["stage"] in ("completed", "imported", "verified")
            and state.get("attachment"),
            "No completed attachment. Resume will never upload or use SSH.",
        )
    models = api.src_app_api_mlmodels_list_mlmodels(limit=1000, _request_timeout=30)
    matches = [m for m in models if m.name == NAME and m.workspace_uuid == cw.WORKSPACE]
    check(len(models) < 1000 and len(matches) <= 1, "Review catalog manually")
    if matches:
        m = matches[0]
        check(
            m.visibility == "private" and m.uuid == state.get("model"),
            "Review existing model, no duplicate import",
        )
    print(
        "Existing private model count",
        len(matches),
        "stage",
        state["stage"],
        flush=True,
    )
    if not apply:
        return
    org = next(w.organization for w in c.workspaces.list() if w.uuid == cw.WORKSPACE)
    if state["stage"] == "new":
        a = api.src_app_api_attachments_create_attachment(
            AttachmentCreateSchema(
                workspace_uuid=cw.WORKSPACE, metadata={"original_filename": FILE}
            ),
            _request_timeout=30,
        )
        state.update(attachment=a.uuid, stage="created")
        save(state)
    uid = state["attachment"]
    a = api.src_app_api_attachments_get_attachment(uid, _request_timeout=30)
    check(
        str(a.organization_uuid) == str(org) and not a.asset_uuid and not a.twin_uuid,
        "Attachment ownership",
    )
    if state["stage"] == "created":
        check(not a.file_url, "Unexpected existing file")
        ticket = api.src_app_api_attachments_initiate_large_attachment_upload(
            uid,
            InitiateLargeUploadSchema(
                filename=FILE,
                file_size=expected["size"],
                content_type="application/gzip",
            ),
            _request_timeout=30,
        )
        print("Starting private upload", flush=True)
        upload(ticket.upload_url, sha)
        state.update(stage="uploaded", storage_key=ticket.storage_key)
        save(state)
    if state["stage"] == "uploaded":
        api.src_app_api_attachments_complete_large_attachment_upload(
            uid,
            CompleteLargeUploadSchema(storage_key=state["storage_key"]),
            _request_timeout=240,
        )
        state.pop("storage_key")
        state.update(stage="completed")
        save(state)
    a = api.src_app_api_attachments_get_attachment(uid, _request_timeout=30)
    print(
        "Size verified",
        a.size_bytes == expected["size"],
        "digest verified",
        a.sha256 == sha,
        flush=True,
    )
    check(a.size_bytes == expected["size"] and a.sha256 == sha, "Unverified attachment")
    if state["stage"] == "completed":
        m = api.src_app_api_mlmodels_import_policy(
            MLModelPolicyImportSchema(
                name=NAME,
                workspace_uuid=UUID(cw.WORKSPACE),
                attachment_uuid=UUID(uid),
                visibility="private",
            ),
            _request_timeout=180,
        )
        state.update(stage="imported", model=m.uuid)
        save(state)
    m = api.src_app_api_mlmodels_get_mlmodel(state["model"], _request_timeout=30)
    check(
        m.workspace_uuid == cw.WORKSPACE and m.visibility == "private",
        "Model ownership",
    )
    print(
        "Private catalog",
        m.name,
        m.model_provider_name,
        m.output_format,
        m.is_cloud_compatible,
        {
            k: m.metadata.get(k)
            for k in [
                "state_dim",
                "action_dim",
                "camera_slots",
                "output_space",
                "playground_kind",
                "control_rate_hz",
            ]
        },
        flush=True,
    )
    source = api.src_app_api_mlmodels_get_mlmodel_weights(m.uuid, _request_timeout=30)
    check(source.get("sha256") == sha, "Missing or wrong deployed archive digest")
    state.update(stage="verified", updated_at=m.updated_at)
    save(state)


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--private-import", action="store_true")
    mode.add_argument(
        "--resume-only",
        action="store_true",
        help="Register the existing verified attachment only. Never upload or use SSH.",
    )
    args = p.parse_args()
    try:
        with cw.client() as c:
            run(c, args.private_import or args.resume_only, resume_only=args.resume_only)
    except Exception as e:
        print("Stopped", type(e).__name__, getattr(e, "status", None))
        if getattr(e, "status", None) == 403:
            print(
                "Access denied. Review permission for the current journal stage before retrying."
            )
        raise SystemExit(1) from None
