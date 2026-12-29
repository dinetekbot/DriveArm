"""No network, external controller, camera or policy invocation."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import cw_execution as e
import cw_release as r

MODEL = "00000000-0000-0000-0000-000000000001"
BINDING = "00000000-0000-0000-0000-000000000002"


def response(a, uid="exec1"):
    return e.MLModelRunResultSchema.model_validate(
        dict(
            model_uuid=MODEL,
            execution_uuid=uid,
            status="completed",
            output_format="action",
            output=None,
            actions=dict(
                fps=10, joint_names=e.JOINTS, observation_state=[[0.0] * 6], action=a
            ),
        )
    )


class ExecutionTest(unittest.TestCase):
    def test_binding(self):
        b = dict(
            model_uuid=MODEL,
            workspace_uuid=e.cw.WORKSPACE,
            asset_uuid=e.cw.ASSET,
            unresolved=[],
            joint_order=e.JOINTS,
            joint_value_transforms={j: dict(scale=1, offset=0) for j in e.JOINTS},
        )
        e.validate_binding(b, MODEL)
        b["joint_value_transforms"]["_4"]["scale"] = 180 / np.pi
        with self.assertRaises(ValueError):
            e.validate_binding(b, MODEL)

    def test_extract(self):
        a = np.arange(300).reshape(50, 6).tolist()
        result = response(a)
        np.testing.assert_array_equal(e.extract(result, MODEL), a[0])
        for bad in (a[:1], [[np.nan] * 6] * 50, [[0.0] * 32] * 50):
            with self.assertRaises(ValueError):
                e.extract(response(bad), MODEL)
        result.actions.joint_names = e.JOINTS[::-1]
        with self.assertRaises(ValueError):
            e.extract(result, MODEL)

    def test_metadata(self):
        with self.assertRaises(ValueError):
            r.catalog("name/policy", "main")
        self.assertEqual(r.catalog("name/policy", "b" * 40)["state_dim"], 6)


@unittest.skipUnless(
    e.FEED.exists() and e.BASE.exists(), "Private archived observations absent"
)
class LocalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, cls.y = e.reference()

    def test_request(self):
        s = self.s[72]
        msg = e.request(s, BINDING).to_dict()
        self.assertEqual(msg["image_base64"], s["rgb"])
        self.assertEqual(
            set(msg), {"image_base64", "prompt", "robot_state", "robot_context"}
        )
        self.assertEqual(msg["prompt"], e.TASK)
        np.testing.assert_array_equal(
            msg["robot_state"]["joint_positions"], np.array(s["q"], np.float32)
        )
        self.assertNotIn("twin_uuid", msg)
        with self.assertRaises(ValueError):
            e.request({**s, "mode": "human"}, BINDING)

    def test_queue_and_replay(self):
        cloud = e.Cloud.__new__(e.Cloud)
        cloud.args = SimpleNamespace(model=MODEL, binding=BINDING)
        cloud.c = Mock()
        cloud.used = set()
        cloud.times = []
        run = cloud.c.api.src_app_api_mlmodels_run_mlmodel
        run.return_value = SimpleNamespace(status="queued", workload_uuid="w")
        result = response([self.y[0].tolist()] * 50)
        with patch.object(e, "CloudNodeWorkloadsApi") as api:
            get = api.return_value.src_app_api_cloud_node_workloads_get_workload
            get.return_value = SimpleNamespace(
                uuid="w",
                mlmodel_uuid=MODEL,
                status="completed",
                command_params={"result": result.model_dump()},
            )
            np.testing.assert_array_equal(cloud.call(self.s[0]), self.y[0])
            with self.assertRaises(ValueError):
                cloud.call(self.s[1])
        run.return_value = result
        with self.assertRaises(ValueError):
            cloud.call(self.s[1])
        with patch.object(e.time, "monotonic", side_effect=[0, 61]):
            run.return_value = response([self.y[0].tolist()] * 50, "exec2")
            with self.assertRaises(ValueError):
                cloud.call(self.s[1])

    def test_comparison(self):
        e.compare(lambda s: self.y[s["step"]])
        with self.assertRaises(ValueError):
            e.compare(lambda s: self.y[s["step"]] + 0.001)

    def test_physics(self):
        case, road, m, d = e.new_scene()
        ref = json.loads(e.BASE.read_text())["trace"]
        worst = 0.0
        for i, s in enumerate(self.s):
            worst = max(worst, float(np.max(np.abs(d.qpos[7:13] - s["q"]))))
            target = e.extract(response([self.y[i].tolist()] * 50), MODEL)
            row = e.step(case, road, m, d, target)
            np.testing.assert_allclose(
                [
                    row["seconds"],
                    row["progress"],
                    row["lateral"],
                    float(d.sensor("angle").data[0]),
                ],
                ref[i][:4],
                rtol=0,
                atol=1e-7,
            )
            self.assertEqual(row["teacher_Nm"], 0)
            self.assertGreater(row["clearance_m"], 0)
        print("Maximum replay joint difference", worst)
        self.assertLess(worst, 1e-7)
        with self.assertRaises(ValueError):
            e.step(case, road, m, d, np.ones(6) * 1e3)


class ImportTest(unittest.TestCase):
    def test_resume_only_blocks_incomplete_or_missing_journal(self):
        import tempfile
        from pathlib import Path

        import cw_import as imp

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            journal = root / "private-import.json"
            release = dict(sha256="d" * 64, size=1100136462)
            (root / "archive.json").write_text(json.dumps(release))
            c = Mock()
            with (
                patch.multiple(imp, ROOT=root, JOURNAL=journal),
                patch.object(e.cw, "inspect"),
                patch.object(imp, "upload") as put,
            ):
                for stage in (None, "created", "uploaded"):
                    if stage:
                        journal.write_text(json.dumps(dict(
                            attachment=BINDING, stage=stage, sha=release["sha256"]
                        )))
                    with self.assertRaises(ValueError):
                        imp.run(c, True, resume_only=True)
                self.assertEqual(c.api.mock_calls, [])
                put.assert_not_called()

    @patch.object(e.cw, "WORKSPACE", "00000000-0000-0000-0000-000000000003")
    def test_resume_without_second_upload(self):
        import tempfile
        from pathlib import Path

        import cw_import as imp

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            journal = root / "private-import.json"
            sha = "d" * 64
            (root / "archive.json").write_text(
                json.dumps(dict(sha256=sha, size=1100136462))
            )
            journal.write_text(
                json.dumps(dict(attachment=BINDING, stage="completed", sha=sha))
            )
            c = Mock()
            c.workspaces.list.return_value = [
                SimpleNamespace(uuid=e.cw.WORKSPACE, organization="org")
            ]
            api = c.api
            api.src_app_api_mlmodels_list_mlmodels.return_value = []
            a = SimpleNamespace(
                organization_uuid="org",
                asset_uuid=None,
                twin_uuid=None,
                size_bytes=1100136462,
                sha256=sha,
            )
            api.src_app_api_attachments_get_attachment.return_value = a
            model = SimpleNamespace(
                name=imp.NAME,
                uuid=MODEL,
                visibility="private",
                workspace_uuid=e.cw.WORKSPACE,
                model_provider_name="lerobot",
                output_format="action",
                is_cloud_compatible=True,
                updated_at="v1",
                metadata={},
            )
            register = api.src_app_api_mlmodels_import_policy
            register.return_value = model
            api.src_app_api_mlmodels_get_mlmodel.return_value = model
            api.src_app_api_mlmodels_get_mlmodel_weights.return_value = {"sha256": sha}
            with (
                patch.multiple(imp, ROOT=root, JOURNAL=journal),
                patch.object(e.cw, "inspect"),
                patch.object(imp, "upload") as put,
            ):
                a.sha256 = "0" * 64
                with self.assertRaises(ValueError):
                    imp.run(c, True)
                register.assert_not_called()
                a.sha256 = sha
                imp.run(c, True, resume_only=True)
                api.src_app_api_mlmodels_list_mlmodels.return_value = [model]
                imp.run(c, True, resume_only=True)
                register.assert_called_once()
                self.assertEqual(register.call_args.args[0].visibility, "private")
                self.assertEqual(json.loads(journal.read_text())["stage"], "verified")
                api.src_app_api_attachments_create_attachment.assert_not_called()
                put.assert_not_called()
