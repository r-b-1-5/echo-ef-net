"""Configuration and redirected progress behavior."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from src.config import config_from_args
from src.progress import progress


class ProgressConfigTests(unittest.TestCase):
    def test_cli_can_disable_boolean_from_config(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "settings.json"
            config_file.write_text('{"validation_only": true}', encoding="utf-8")
            self.assertTrue(config_from_args(["--config", str(config_file)]).validation_only)
            self.assertFalse(config_from_args(["--config", str(config_file), "--no-validation-only"]).validation_only)

    def test_progress_and_plot_cli_override_json(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "settings.json"
            config_file.write_text('{"progress":"on", "plots":"on", "max_plot_examples":4}', encoding="utf-8")
            config = config_from_args(["--config", str(config_file), "--progress", "off", "--plots", "off", "--max-plot-examples", "2"])
            self.assertEqual((config.progress, config.plots, config.max_plot_examples), ("off", "off", 2))

    def test_progress_modes_on_redirected_stderr(self):
        for mode, expected in (("auto", False), ("off", False), ("on", True)):
            with self.subTest(mode=mode):
                output = io.StringIO()
                with redirect_stderr(output):
                    self.assertEqual(list(progress(range(2), mode, desc="Preparing")), [0, 1])
                self.assertEqual("Preparing" in output.getvalue(), expected)
