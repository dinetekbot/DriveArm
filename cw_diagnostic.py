"""Read-only Cyberwave evidence. Never log credentials, full resource objects or signed URLs."""

import json
import logging
import os
from datetime import UTC, datetime
from importlib.metadata import version

import cw_link as cw
from cw_import import JOURNAL, NAME
from cw_release import ROOT, check


def inspect():
    state = json.loads(JOURNAL.read_text())
    expected = json.loads((ROOT / "archive.json").read_text())
    check(state["sha"] == expected["sha256"], "Archive mismatch")
    print("UTC", datetime.now(UTC).isoformat())
    print("Cyberwave SDK", version("cyberwave"))
    print("Prior import journal stage", state["stage"])
    print(
        "Journal mtime UTC (not request time)",
        datetime.fromtimestamp(JOURNAL.stat().st_mtime, UTC).isoformat(),
    )
    with cw.client() as c:
        a = c.api.src_app_api_attachments_get_attachment(
            state["attachment"], _request_timeout=30
        )
        print("Attachment created UTC", a.created_at.astimezone(UTC).isoformat())
        print("Attachment updated UTC", a.updated_at.astimezone(UTC).isoformat())
        print("Size bytes", a.size_bytes, "verified", a.size_bytes == expected["size"])
        print("SHA256 matches archive", a.sha256 == expected["sha256"])
        print(
            "No asset or twin bound to attachment", not a.asset_uuid and not a.twin_uuid
        )
        ws = next(w for w in c.workspaces.list() if w.uuid == cw.WORKSPACE)
        print("Organization matches workspace", a.organization_uuid == ws.organization)
        env = c.api.src_app_api_environments_get_my_environment_permissions(
            cw.ENV, _request_timeout=20
        )
        print(
            "Environment permissions only",
            env.role,
            "write",
            env.can_write,
            "admin",
            env.can_admin,
        )
        entries = c.api.src_app_api_mlmodels_list_mlmodels(
            limit=1000, _request_timeout=30
        )
        print(
            "Matching model names visible in target workspace",
            sum(m.workspace_uuid == cw.WORKSPACE and m.name == NAME for m in entries),
        )
        print("Catalog page complete", len(entries) < 1000)
        print(
            "Controller assigned", bool(c.twins.get_raw(cw.TWIN).controller_policy_uuid)
        )
    print("Read-only inspection finished UTC", datetime.now(UTC).isoformat())


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    try:
        inspect()
    except Exception as exc:
        print(
            "Read-only inspection stopped",
            type(exc).__name__,
            getattr(exc, "status", None),
        )
        raise SystemExit(1) from None
