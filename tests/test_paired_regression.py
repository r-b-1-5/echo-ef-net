"""Regression targets, joint supervision and restored annotated-pair predictions."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.config import RunConfig
from src.models.paired_regression import build_regression_model
from src.training.engine import paired_objective
from src.training.objectives import combined_objective
from src.training.paired_regression import RegressionPairs, direct_metrics, run_regression


def _split(name):
    return {
        "images": np.zeros((2, 2, 32, 32), dtype=np.uint8),
        "masks": np.zeros((2, 2, 32, 32), dtype=np.uint8),
        "ef": np.array([50., 60.], dtype=np.float32),
        "meta": pd.DataFrame({
            "key": [name + "_a", name + "_b"], "EDV_clinical": [120., 100.],
            "ESV_clinical": [60., 40.],
        }),
    }


class _TinyPair(torch.nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.head = torch.nn.Parameter(torch.tensor([40., 110., 50.]))

    def forward(self, images):
        logits = torch.zeros((len(images), 4, *images.shape[-2:])) if self.method == "both" else None
        return logits, self.head.expand(len(images), -1)


class PairedRegressionTests(unittest.TestCase):
    def test_target_order_and_nonfinite_labels(self):
        data = _split("train")
        dataset = RegressionPairs(data, augment=True)
        torch.testing.assert_close(dataset[1][2], torch.tensor([60., 100., 40.]))
        data["meta"].loc[0, "EDV_clinical"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            RegressionPairs(data)

    def test_real_network_and_both_losses(self):
        torch.set_num_threads(1)
        for method in ("direct", "both"):
            with self.subTest(method=method):
                config = RunConfig(training_mode="two_stage", ef_method=method, direct_loss_weight=2)
                model, provenance = build_regression_model(torch.device("cpu"), method)
                self.assertEqual(provenance["ef_method"], method)
                images = torch.rand(2, 2, 32, 32)
                targets = torch.tensor([[50., 120., 60.], [60., 100., 40.]])
                masks = torch.zeros_like(images, dtype=torch.long)
                logits, direct = model(images)
                self.assertEqual(tuple(direct.shape), (2, 3))
                self.assertTrue((direct[:, 1:] > 0).all())
                expected = (direct - targets).abs().mean() / 100
                if method == "direct":
                    self.assertIsNone(logits)
                else:
                    self.assertEqual(tuple(logits.shape), (2, 4, 32, 32))
                    expected = 2 * expected + combined_objective(logits, masks, targets[:, 0])["total"]
                losses, _, _ = paired_objective((logits, direct), masks, targets, config)
                torch.testing.assert_close(losses["total"], expected)
                losses["total"].backward()
                grads = model.outc.conv.weight.grad
                self.assertTrue(torch.isfinite(grads).all())
                self.assertTrue((grads.abs().flatten(1).sum(dim=1) > 0).all())

    def test_metrics_retain_inversions_and_count_incomplete_triples(self):
        actual = [[50, 120, 60], [60, 100, 40]]
        metrics = direct_metrics(actual, [[-5, 70, 80], [60, np.nan, 40]])
        self.assertEqual(metrics["valid"], 1)
        self.assertEqual(metrics["ef_mae_pp"], 55)
        self.assertEqual(metrics["edv_mae"], 50)
        self.assertEqual(metrics["esv_mae"], 20)
        self.assertEqual(metrics["volume_diagnostics"]["esv_ge_edv"], 1)
        self.assertIsNone(direct_metrics(actual, np.full((2, 3), np.nan))["ef_mae_pp"])

    def test_restored_predictions_use_selected_split_and_distinct_units(self):
        data = {name: _split(name) for name in ("train", "val", "test")}
        for method, validation_only in (("direct", True), ("both", False)):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                config = RunConfig(output_dir=tmp, training_mode="two_stage", ef_method=method,
                                   validation_only=validation_only, use_amp=False, epochs=1,
                                   plots="off", progress="off", image_size=32)
                source = {"ef_method": method, "contract": "paired_regression"}
                with patch("src.training.paired_regression.build_regression_model",
                           return_value=(_TinyPair(method), source)), redirect_stdout(io.StringIO()):
                    model, metrics = run_regression(config, data, torch.device("cpu"))
                self.assertFalse(model.training)
                summary = json.loads((Path(tmp) / "run_summary.txt").read_text(encoding="utf-8"))
                self.assertEqual(metrics, summary["metrics"])
                checkpoint = torch.load(summary["checkpoint"], map_location="cpu", weights_only=True)
                self.assertEqual(checkpoint["initialization"], "scratch")
                self.assertEqual(checkpoint["model_provenance"], source)
                split = "validation" if validation_only else "test"
                table = pd.read_csv(Path(tmp) / f"{split}_predictions.csv")
                self.assertEqual(table["key"].tolist(), data["val" if validation_only else "test"]["meta"]["key"].tolist())
                np.testing.assert_allclose(table[["EF_direct_pct", "EDV_direct", "ESV_direct"]].values,
                                           checkpoint["model_state_dict"]["head"].expand(2, -1).numpy())
                self.assertEqual("EDV_hard_pixel3" in table, method == "both")
                self.assertEqual("simpson" in metrics, method == "both")


if __name__ == "__main__":
    unittest.main()
