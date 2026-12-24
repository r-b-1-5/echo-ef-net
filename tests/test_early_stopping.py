"""Early stopping configuration and training-loop regression coverage."""

import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.config import RunConfig, config_from_args
from src.training.engine import train_model
from src.training.single_frame import run_single_frame


class EarlyStoppingTests(unittest.TestCase):
    def test_defaults_validation_and_cli_overrides(self):
        config = config_from_args([])
        self.assertFalse(config.early_stopping)
        self.assertEqual(config.early_stopping_patience, 10)
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "settings.json"
            settings.write_text('{"early_stopping": true, "early_stopping_patience": 4}', encoding="utf-8")
            config = config_from_args(["--config", str(settings)])
            self.assertTrue(config.early_stopping)
            self.assertEqual(config.early_stopping_patience, 4)
            config = config_from_args(["--config", str(settings), "--no-early-stopping", "--early-stopping-patience", "2"])
            self.assertFalse(config.early_stopping)
            self.assertEqual(config.early_stopping_patience, 2)
        with self.assertRaises(ValueError):
            config_from_args(["--early-stopping", "--early-stopping-patience", "0"])

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "PyYAML is not installed")
    def test_yaml_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "settings.yaml"
            settings.write_text("early_stopping: true\nearly_stopping_patience: 10\n", encoding="utf-8")
            config = config_from_args(["--config", str(settings), "--early-stopping-patience", "3"])
            self.assertTrue(config.early_stopping)
            self.assertEqual(config.early_stopping_patience, 3)

    def test_paired_models_stop_after_consecutive_non_improvements(self):
        # A tie counts as no improvement; a subsequent lower loss resets the count.
        losses = [3.0, 3.0, 2.0, 2.0, 2.0, 1.0]
        metrics = lambda value: {"total": value, "ce": value, "dice_loss": value,
                                 "dice": 0.5, "ef_mae_pct": 10.0}
        for architecture in ("local_unet", "unet_plus_plus", "deeplabv3_plus", "nnunet_2d"):
            for enabled in (False, True):
                with self.subTest(architecture=architecture, enabled=enabled), tempfile.TemporaryDirectory() as tmp:
                    config = RunConfig(output_dir=tmp, architecture=architecture, epochs=6, use_amp=False,
                                       early_stopping=enabled, early_stopping_patience=2)
                    values = iter(losses)
                    def fake_epoch(*args, training=True, **kwargs):
                        return metrics(1.0 if training else next(values)), None, None
                    loader = torch.utils.data.DataLoader([0])
                    model = torch.nn.Linear(1, 1)
                    with patch("src.training.engine.run_one_epoch", side_effect=fake_epoch), redirect_stdout(io.StringIO()):
                        history, best, path = train_model(model, loader, loader, torch.device("cpu"), config, {})
                    self.assertEqual(len(history["val_total"]), 5 if enabled else 6)
                    self.assertEqual(best, 2.0 if enabled else 1.0)
                    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                    self.assertEqual(checkpoint["epoch"], 3 if enabled else 6)

    def test_single_frame_stops_and_restores_best_checkpoint(self):
        losses = [3.0, 3.0, 2.0, 2.0, 2.0, 1.0]
        meta = pd.DataFrame([{"FileName": "a.avi", "key": "a", "split": "train", "ED_frame": 0, "ES_frame": 1}])
        sample = {"images": np.zeros((1, 2, 16, 16), dtype=np.uint8),
                  "masks": np.zeros((1, 2, 16, 16), dtype=np.uint8), "ef": np.array([55.]), "meta": meta}
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as tmp:
                config = RunConfig(output_dir=tmp, training_mode="single_frame", validation_only=True,
                                   epochs=6, use_amp=False, plots="off", progress="off",
                                   early_stopping=enabled, early_stopping_patience=2)
                values = iter(losses)
                def fake_epoch(model, loader, device, config, optimizer=None, scaler=None):
                    value = 1.0 if optimizer is not None else next(values)
                    return np.array([value, value, 0.5])
                provenance = {"architecture": "test"}
                with patch("src.training.single_frame.build_single_frame_model", return_value=(torch.nn.Linear(1, 1), provenance)), \
                     patch("src.training.single_frame.prepare_splits", return_value={"train": sample, "val": sample}), \
                     patch("src.training.single_frame._epoch", side_effect=fake_epoch), \
                     patch("src.training.single_frame._evaluate", return_value={}), \
                     patch("src.training.single_frame._plots") as plots, redirect_stdout(io.StringIO()):
                    run_single_frame(config)
                history = plots.call_args.args[3]
                self.assertEqual(len(history["val_loss"]), 5 if enabled else 6)
                checkpoint = torch.load(Path(tmp) / "best_single_frame_local_unet_echonet.pth", map_location="cpu", weights_only=False)
                self.assertEqual(checkpoint["epoch"], 3 if enabled else 6)
                self.assertEqual(checkpoint["best_val_total"], 2.0 if enabled else 1.0)


if __name__ == "__main__":
    unittest.main()
