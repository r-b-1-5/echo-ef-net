import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.config import config_from_args


@unittest.skipUnless(importlib.util.find_spec("yaml"), "PyYAML is not installed")
class YamlConfigTests(unittest.TestCase):
    def test_yaml_selection_and_cli_override(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run.yaml"
            path.write_text('architecture: unet_plus_plus\nepochs: 3\nvalidation_only: true\n', encoding="utf-8")
            config = config_from_args(["--config", str(path), "--architecture", "nnunet_2d", "--no-validation-only"])
            self.assertEqual(config.architecture, "nnunet_2d")
            self.assertEqual(config.epochs, 3)
            self.assertFalse(config.validation_only)

    def test_unknown_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run.yml"
            path.write_text('bad_setting: 1\n', encoding="utf-8")
            with self.assertRaises(SystemExit):
                config_from_args(["--config", str(path)])
