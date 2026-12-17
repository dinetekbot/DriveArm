"""Offline checks. No account, broker or robot required."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from inspect_arm import ASSET, check_mode, discover, measured


class InspectionTests(unittest.TestCase):
    def test_sdk_simulation_config(self):
        from cyberwave import Cyberwave

        client = Cyberwave(api_key="offline-test", mode="simulation")
        try:
            check_mode(client)
            client.config.runtime_mode = "live"
            with self.assertRaises(SystemExit):
                check_mode(client)
        finally:
            client.disconnect()

    def test_feedback_only(self):
        start = time.time()
        msg = dict(timestamp=start, source_type="sim", positions={"elbow": 0.1})
        self.assertEqual(measured(msg, ["elbow"], start), {"elbow": 0.1})
        for change in [dict(source_type="edge"), dict(source_type="sim_tele"),
                       dict(timestamp=start - 1), dict(timestamp=None),
                       dict(positions={}, target_positions={"elbow": 0.2})]:
            self.assertEqual(measured(msg | change, ["elbow"], start), {})

    def test_discovery(self):
        client = Mock()
        client.workspaces.list.return_value = [SimpleNamespace(uuid="w")]
        env = SimpleNamespace(name="DriveArm", uuid="scene", workspace_uuid="w")
        client.environments.list.return_value = [env]
        twin = SimpleNamespace(uuid="arm", environment_uuid="scene",
                               name="SO-101", asset_uuid="asset")
        client.twins.list.return_value = [twin]
        asset = client.assets.get.return_value
        asset.registry_id = ASSET
        asset.universal_schema = {"joints": [{"name": "elbow", "limits": {"upper": 1}}]}
        arm = client.twin.return_value
        arm.uuid, arm.environment_id = "arm", "scene"
        arm.joints.list.return_value = ["elbow"]
        self.assertEqual(discover(client, None), (arm, {"elbow": {"upper": 1}}))
        client.twin.assert_called_once_with(twin_id="arm")
        client.twins.list.return_value = [twin, twin]
        with self.assertRaises(SystemExit):
            discover(client, None)
        client.environments.list.return_value = [env, env]
        with self.assertRaises(SystemExit):
            discover(client, None)
        self.assertEqual(client.twin.call_count, 1)
