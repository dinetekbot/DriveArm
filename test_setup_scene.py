"""Stateful offline SDK fixtures for repeated setup runs."""

import unittest
from types import SimpleNamespace as Row
from unittest.mock import Mock

from setup_scene import ASSET, setup


class SetupTests(unittest.TestCase):
    def setUp(self):
        cw = self.cw = Mock()
        cw.config.runtime_mode = "simulation"
        cw.config.source_type = "sim"
        cw.workspaces.list.return_value = [Row(uuid="w", name="Workspace")]
        cw.assets.get.return_value = Row(uuid="asset", registry_id=ASSET,
                                         registry_id_alias=None)
        cw.assets.list_by_registry_id.return_value = [cw.assets.get.return_value]
        for manager in (cw.projects, cw.environments, cw.twins):
            manager.list.return_value = []
            manager.create.side_effect = self.creator(manager.list.return_value)

    @staticmethod
    def creator(rows):
        def create(name, **kwargs):
            fields = {k.replace("_id", "_uuid"): v for k, v in kwargs.items()}
            item = Row(name=name, uuid=name, workspace_uuid="w")
            vars(item).update(fields)
            rows.append(item)
            return item
        return create

    def test_preview_create_and_repeat(self):
        cw = self.cw
        cw.projects.list.return_value.append(Row(name="DriveArm", workspace_uuid="other"))
        setup(cw, "w")
        cw.projects.create.assert_not_called()
        expected = ("DriveArm Test", "SO-101")
        self.assertEqual(setup(cw, "w", True), expected)
        cw.twins.list.return_value[0].name = "Studio arm"
        self.assertEqual(setup(cw, "w", True), expected)
        cw.projects.create.assert_called_once_with(name="DriveArm", workspace_id="w")
        cw.environments.create.assert_called_once_with(name="DriveArm Test",
                                                       project_id="DriveArm")
        cw.twins.create.assert_called_once_with(name="SO-101", asset_id="asset",
                                                environment_id="DriveArm Test")

    def test_wrong_workspace_and_ambiguous_scenes(self):
        with self.assertRaises(SystemExit):
            setup(self.cw, "unknown", True)
        self.cw.environments.list.return_value = [
            Row(name=name, workspace_uuid="w") for name in ("DriveArm Test", "Drive Arm-test")
        ]
        with self.assertRaises(SystemExit):
            setup(self.cw, "w", True)
        for manager in (self.cw.projects, self.cw.environments, self.cw.twins):
            manager.create.assert_not_called()

    def test_partial_setup_and_ambiguous_arms(self):
        cw = self.cw
        cw.assets.list_by_registry_id.return_value = []
        with self.assertRaises(SystemExit):
            setup(cw, "w", True)
        cw.assets.list_by_registry_id.return_value = [cw.assets.get.return_value]
        setup(cw, "w", True)
        cw.twins.list.return_value *= 2
        with self.assertRaises(SystemExit):
            setup(cw, "w", True)
        for manager in (cw.projects, cw.environments, cw.twins):
            manager.create.assert_called_once()

    def test_workspace_level_drivearm(self):
        cw = self.cw
        cw.environments.list.return_value = [
            Row(name="DriveArm", workspace_uuid=w, project_uuid=None, uuid=w + "-scene")
            for w in ("other", "w")
        ]
        cw.twins.list.return_value = [Row(name="SO-101", uuid="arm",
                                          asset_uuid="asset", environment_uuid="w-scene")]
        for apply in (False, True):
            self.assertEqual(setup(cw, "w", apply), ("w-scene", "arm"))
        for manager in (cw.projects, cw.environments, cw.twins):
            manager.create.assert_not_called()
