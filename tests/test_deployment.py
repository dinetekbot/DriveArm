"""Check device selection without a GPU, model download or network."""
from unittest import TestCase
from unittest.mock import Mock, patch
import subprocess
import deployment as d


class SelectionTests(TestCase):
    def test_wheels(self):
        self.assertEqual(d.wheel(12060, 86), "cu126")
        self.assertEqual(d.wheel(13000, 89), "cu126")
        self.assertEqual(d.wheel(12080, 120), "cu128")
        for pair in [(12050, 86), (12060, 120), (13000, 61), (13000, 999)]:
            self.assertEqual(d.wheel(*pair), "cpu")

    @patch("deployment.driver")
    def test_setup_overrides(self, probe):
        probe.return_value = (12080, [("test", 86)], "")
        self.assertEqual(d.backend("cpu"), "cpu")
        probe.assert_not_called()
        self.assertEqual(d.backend("auto"), "cu126")
        probe.return_value = (0, [], "not installed")
        self.assertEqual(d.backend("auto"), "cpu")
        with self.assertRaises(SystemExit):
            d.backend("cuda")

    def test_execution_overrides(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.ones.side_effect = RuntimeError("unsupported kernel")
        self.assertEqual(d.select_device(torch, "cpu"), "cpu")
        torch.ones.assert_not_called()
        with self.assertRaisesRegex(SystemExit, "unsupported kernel"):
            d.select_device(torch, "cuda")
        self.assertEqual(d.select_device(torch, "auto"), "cpu")
        with patch("deployment.cuda_probe", return_value=""):
            self.assertEqual(d.select_device(torch, "auto"), "cuda")

    def test_shell_device_option(self):
        for args in ("--device cuda easy", "easy --device=cuda"):
            cmd = f'set -- {args}; source ./scripts/device.sh; echo "$device $*"'
            self.assertEqual(subprocess.check_output(["bash", "-c", cmd], text=True), "cuda easy\n")
        for script in ("./setup.sh", "./demo.sh"):
            self.assertEqual(subprocess.run([script, "--device", "invalid"], capture_output=True).returncode, 2)
