"""Regression checks for paired EF volume diagnostics and reporting."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.evaluation.prediction import predict_split
from src.evaluation.reporting import evaluate_test_split, save_run_summary


class _Model(torch.nn.Module):
    def forward(self, images):
        return torch.zeros(len(images), 4, *images.shape[-2:])


class VolumeDiagnosticTests(unittest.TestCase):
    def test_prediction_keeps_raw_soft_volumes_and_nonpositive_hard_ef(self):
        model = _Model()
        dataset = SimpleNamespace(meta=pd.DataFrame({"key": ["a", "b", "c"]}))
        loader = [
            (torch.zeros(2, 2, 4, 4), torch.zeros(2, 2, 4, 4), torch.tensor([50., 50.])),
            (torch.zeros(1, 2, 4, 4), torch.zeros(1, 2, 4, 4), torch.tensor([50.])),
        ]
        soft_volumes = [torch.tensor([10., 10.]), torch.tensor([10., 15.]),
                        torch.tensor([10.]), torch.tensor([5.])]
        hard_volumes = [10., 10., 10., 15., 10., 5.]

        def hard_volume(mask, n_discs):
            return hard_volumes.pop(0), 1., np.ones(n_discs)

        with patch("src.training.objectives.soft_simpson_volume", side_effect=soft_volumes), patch(
            "src.evaluation.prediction.simpson_volume_from_binary_mask", side_effect=hard_volume
        ):
            predictions = predict_split(model, loader, dataset, torch.device("cpu"), progress_mode="off")

        np.testing.assert_array_equal(predictions["soft_edv_px3"], [10, 10, 10])
        np.testing.assert_array_equal(predictions["soft_esv_px3"], [10, 15, 5])
        np.testing.assert_allclose(predictions["hard_ef"], [0, -50, 50])

    def test_evaluation_counts_and_summary_preserve_ef_metrics(self):
        # Include equality, inversion, normal ordering, and an unavailable pair.
        # Soft and hard availability differ to ensure their denominators are independent.
        results = {
            "images": np.zeros((4, 2, 2, 2)),
            "masks_true": np.ones((4, 2, 2, 2)),
            "masks_pred": np.ones((4, 2, 2, 2)),
            "probs": np.ones((4, 2, 2, 2)),
            "clinical_ef": np.array([50., 40., 60., 55.]),
            "soft_ef": np.array([0., -50., 25., 50.]),
            "soft_edv_px3": np.array([10., 10., np.nan, 10.]),
            "soft_esv_px3": np.array([10., 15., 5., 5.]),
            "hard_edv_px3": np.array([10., 10., 10., np.inf]),
            "hard_esv_px3": np.array([5., 10., 15., 5.]),
            "hard_ef": np.array([50., 0., -50., np.nan]),
            "meta": pd.DataFrame({"key": ["a", "b", "c", "d"]}),
        }
        expected = {"esv_ge_edv": 2, "comparable": 3, "unavailable": 1}
        for validation_only, label, split, nonfinite_soft in [
            (False, "Test", "test", False), (True, "Validation", "val", True)
        ]:
            with self.subTest(split=split), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                case_results = dict(results)
                if nonfinite_soft:
                    case_results["soft_ef"] = np.array([0., -50., np.nan, 50.])
                config = SimpleNamespace(
                    resolved_output_dir=output, validation_only=validation_only,
                    simpson_discs=20, progress="off", task_ef_threshold=50.,
                    plots="off", max_plot_examples=0, architecture="local_unet",
                )
                dataset = [None] * 4
                with contextlib.redirect_stdout(io.StringIO()) as captured, patch(
                    "src.evaluation.reporting.predict_split", return_value=case_results
                ):
                    metrics = evaluate_test_split(_Model(), None, dataset, torch.device("cpu"), config)
                    prepared = {"train": {"ef": [1]}, "val": {"ef": [1] * 4}, "test": {"ef": [1] * 4}}
                    summary_path = save_run_summary(_Model(), "test", prepared, 1., metrics, "cpu", config)

                self.assertEqual(metrics["volume_diagnostics"], {"soft": expected, "hard": expected})
                np.testing.assert_array_equal(metrics["valid_hard"], [True, True, True, False])
                self.assertAlmostEqual(metrics["hard_ef_mae"], 50.)
                if nonfinite_soft:
                    self.assertTrue(np.isnan(metrics["soft_ef_mae"]))
                else:
                    self.assertAlmostEqual(metrics["soft_ef_mae"], 32.5)
                table = pd.read_csv(output / f"{label.lower()}_predictions.csv")
                np.testing.assert_allclose(table["EDV_soft_pixel3"], results["soft_edv_px3"], equal_nan=True)
                np.testing.assert_allclose(table["ESV_soft_pixel3"], results["soft_esv_px3"], equal_nan=True)
                summary = summary_path.read_text(encoding="utf-8")
                for mask in ("soft", "hard"):
                    line = f"{label} {mask}-mask ESV >= EDV: 2/3 comparable; unavailable: 1"
                    self.assertIn(line, summary)
                    self.assertIn(line, captured.getvalue())


if __name__ == "__main__":
    unittest.main()
