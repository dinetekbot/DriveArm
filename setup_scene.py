"""Preview or create missing DriveArm resources in an owner-selected workspace."""

import argparse
import logging

from cyberwave import Cyberwave

from inspect_arm import ASSET, api_key, check_mode, is_test_scene, normalized

PROJECT = "DriveArm"
SCENE = "DriveArm Test"


def resolve(label, lookup, create, apply):
    matches = lookup()
    if len(matches) > 1:
        raise SystemExit(f"Ambiguous {label}. Review in Studio.")
    if matches:
        item = matches[0]
        print("Reuse", label, item.name, item.uuid)
        return item
    if not apply:
        print("Would create", label)
        return None
    item = create()
    print("Created", label, item.uuid)
    confirmed = lookup()
    if len(confirmed) != 1 or confirmed[0].uuid != item.uuid:
        raise SystemExit(f"Cannot confirm {label}. Check Studio before retrying.")
    return confirmed[0]


def setup(cw, workspace_id, apply=False):
    check_mode(cw)
    workspaces = [w for w in cw.workspaces.list() if w.uuid == workspace_id]
    if len(workspaces) != 1:
        raise SystemExit("Select one accessible workspace UUID.")
    print("Workspace", workspaces[0].name, workspace_id)

    def projects():
        return [p for p in cw.projects.list() if p.workspace_uuid == workspace_id]

    def scenes():
        found = [e for e in cw.environments.list()
                if e.workspace_uuid == workspace_id
                and "drivearm" in normalized(e.name)]

        if any(normalized(e.name) != "drivearm" and not is_test_scene(e.name) for e in found):
            raise SystemExit("Similar scene name. Review in Studio.")
        return found

    # A Studio scene may already live under a differently named project.
    candidates = scenes()
    if len(candidates) > 1:
        raise SystemExit("Multiple DriveArm test scenes. Review in Studio.")
    if candidates and candidates[0].project_uuid is None:
        print("Workspace-level scene, no project")
        return reuse_arm(cw, candidates[0], False)
    if candidates:
        parents = [p for p in projects() if p.uuid == candidates[0].project_uuid]
        if len(parents) != 1:
            raise SystemExit("Cannot verify existing scene's workspace and project.")
        project = parents[0]
        print("Existing parent", project.name, project.uuid)
    else:
        def find_project():
            found = [p for p in projects() if "drivearm" in normalized(p.name)]
            if any(normalized(p.name) != normalized(PROJECT) for p in found):
                raise SystemExit("Similar project found. Review in Studio.")
            return found

        project = resolve("project", find_project,
                          lambda: cw.projects.create(name=PROJECT, workspace_id=workspace_id),
                          apply)
        if not project:
            return

    def find_scene():
        found = scenes()
        if any(e.project_uuid != project.uuid for e in found):
            raise SystemExit("Scene parent changed.")
        if not found and cw.environments.list(project_id=project.uuid):
            raise SystemExit("Existing scenes in project. Check names before creating.")
        return found

    scene = resolve("scene", find_scene,
                    lambda: cw.environments.create(name=SCENE, project_id=project.uuid),
                    apply)
    if not scene:
        return

    return reuse_arm(cw, scene, apply and normalized(project.name) == normalized(PROJECT))


def reuse_arm(cw, scene, apply):
    print("Environment", scene.name, scene.uuid)

    def arms():
        matches = []
        for twin in cw.twins.list(environment_id=scene.uuid):
            if twin.environment_uuid != scene.uuid:
                raise SystemExit("Unexpected twin parent.")
            asset = cw.assets.get(twin.asset_uuid)
            if ASSET in (asset.registry_id, asset.registry_id_alias):
                matches.append(twin)
            elif "so101" in normalized(twin.name + asset.name):
                raise SystemExit("Possible SO-101 with different asset. Review in Studio.")
        return matches

    def create_arm():
        assets = cw.assets.list_by_registry_id(ASSET)
        if len(assets) != 1:
            raise SystemExit("Expected one SO-101 catalog asset.")
        return cw.twins.create(asset_id=assets[0].uuid, environment_id=scene.uuid,
                               name="SO-101")

    if not apply and not arms():
        raise SystemExit("No SO-101 found. Review scene before creation.")
    arm = resolve("SO-101", arms, create_arm, apply)
    if arm:
        return scene.uuid, arm.uuid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace_uuid")
    parser.add_argument("--apply", action="store_true", help="create missing resources")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        with Cyberwave(api_key=api_key(), mode="simulation") as client:
            setup(client, args.workspace_uuid, args.apply)
    except Exception as exc:
        raise SystemExit(f"Setup stopped ({type(exc).__name__}). Check Studio.") from None
