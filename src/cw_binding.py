"""Read the model's own binding draft. Never dispatch the controller."""

import json
import logging
from uuid import UUID

from cyberwave.rest.api.policy_joint_bindings_api import PolicyJointBindingsApi

import cw_link as cw
from cw_release import ROOT, check


def inspect(c):
    state = json.loads((ROOT / "private-import.json").read_text())
    uid = state["model"]
    m = c.api.src_app_api_mlmodels_get_mlmodel(uid, _request_timeout=30)
    check(
        m.visibility == "private" and m.workspace_uuid == cw.WORKSPACE,
        "Unexpected model",
    )
    print(
        "Catalog fields",
        sorted(m.metadata),
        m.playground_kind,
        m.output_format,
        m.deployment,
        m.is_cloud_compatible,
        bool(m.inference_issue),
        flush=True,
    )
    print(
        {
            k: m.metadata.get(k)
            for k in (
                "state_dim",
                "action_dim",
                "camera_slots",
                "output_space",
                "joint_order",
                "control_rate_hz",
                "cloud_profile_slug",
                "model_type",
                "action_type",
            )
        }
    )
    api = PolicyJointBindingsApi(c.api.api_client)
    draft = api.src_app_api_policy_joint_bindings_manual_draft(
        uid, UUID(cw.ASSET), _request_timeout=30
    )
    print("Draft keys", list(draft))
    print(
        {
            k: draft.get(k)
            for k in ("joint_order", "joint_value_transforms", "unresolved")
        }
    )
    return draft


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        with cw.client() as c:
            inspect(c)
    except Exception as e:
        print(type(e).__name__, getattr(e, "status", None))
        raise SystemExit(1) from None
