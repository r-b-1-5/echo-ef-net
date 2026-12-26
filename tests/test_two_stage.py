"""Two-stage regression tests on synthetic video beats and official split aliases."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch

from src.config import config_from_args
from src.data import get_ef_label, prepare_splits
from src.evaluation.two_stage import evaluate_videos
from src.train import main


def make_videos(root, counts=(2, 1, 1)):
    (root / "Videos").mkdir(parents=True)
    rows, traces = [], []
    for split, count in zip(("TRAIN", "VAL", "TEST"), counts):
        for i in range(count):
            name = f"{split}_{i}.avi"
            rows.append([name, split, 60, 100 + i, 40 + 0.4 * i])
            writer = cv2.VideoWriter(str(root / "Videos" / name), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
            assert writer.isOpened()
            for j, radius in enumerate((12, 15, 18, 15, 12, 9, 7, 9, 12, 15, 18, 15, 12, 9, 7, 9, 12)):
                frame = np.zeros((64, 64, 3), np.uint8)
                x = 31 + i % 3
                cv2.ellipse(frame, (x, 32), (radius, radius + 5), 0, 0, 360, (255, 255, 255), -1)
                writer.write(frame)
                # Annotate the second beat. The first accepted beat must still be used.
                if j in (10, 14):
                    height = radius + 5
                    traces.append([name, j, x, 32 - height, x, 32 + height])
                    for y in range(-height, height + 1):
                        dx = round(radius * np.sqrt(1 - (y / height) ** 2))
                        traces.append([name, j, x - dx, 32 + y, x + dx, 32 + y])
            writer.release()
    for name, header, data in (
        ("FileList.csv", ["FileName", "Split", "EF", "EDV", "ESV"], rows),
        ("VolumeTracings.csv", ["FileName", "Frame", "X1", "Y1", "X2", "Y2"], traces),
    ):
        with (root / name).open("w", newline="") as stream:
            csv.writer(stream).writerows([header, *data])


class Selector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return self.scale * torch.cat([1 - x, x], dim=1)


class Paired(torch.nn.Module):
    def __init__(self, method="both"):
        super().__init__()
        self.method = method
        self.head = torch.nn.Parameter(torch.tensor([[58., 99., 42.]]))

    def forward(self, x):
        ed, es = x.unbind(1)
        masks = torch.stack([1 - ed, ed, 1 - es, es], dim=1)
        if self.method == "simpson":
            return masks
        return (masks if self.method == "both" else None), self.head.expand(len(x), -1)


class TwoStageTests(unittest.TestCase):
    def test_entrypoint_shares_cohort_and_restores_both_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_videos(root)
            output = root / "out"
            capture = cv2.VideoCapture
            with patch("src.train.prepare_splits", wraps=prepare_splits) as prepare, \
                 patch("src.training.single_frame.build_single_frame_model", return_value=(Selector(), {})), \
                 patch("src.training.paired_regression.build_regression_model", return_value=(Paired(), {})), \
                 patch("src.utils.torch.cuda.is_available", return_value=False), \
                 patch("cv2.VideoCapture", wraps=capture) as opened:
                main(["--config", "configs/two_stage_kaggle_smoke.json", "--data-root", tmp,
                      "--output-dir", str(output), "--image-size", "32", "--plots", "off"])
            prepare.assert_called_once()
            self.assertFalse(any("TEST_" in call.args[0] for call in opened.call_args_list))
            result = json.loads((output / "run_summary.txt").read_text())
            self.assertEqual(result["usable_studies"], {"train": 2, "val": 1})
            self.assertEqual(result["video"]["with_predicted_pair"], 1)
            self.assertEqual(len(result["checkpoints"]), 2)
            for path in result["checkpoints"]:
                checkpoint = torch.load(output / path, map_location="cpu", weights_only=True)
                self.assertEqual(checkpoint["initialization"], "scratch")
            self.assertEqual(len(pd.read_csv(output / "all_beats.csv")), 2)
            self.assertEqual(pd.read_csv(output / "validation_predictions.csv").key.tolist(), ["VAL_0"])

    def test_timing_supervision_entrypoint_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_videos(root)
            output = root / "out"
            capture = cv2.VideoCapture
            with patch("src.training.single_frame.build_single_frame_model", return_value=(Selector(), {})), \
                 patch("src.training.paired_regression.build_regression_model", return_value=(Paired(), {})), \
                 patch("src.utils.torch.cuda.is_available", return_value=False), \
                 patch("cv2.VideoCapture", wraps=capture) as opened:
                main(["--config", "configs/two_stage_kaggle_smoke.json", "--data-root", tmp,
                      "--output-dir", str(output), "--image-size", "32", "--plots", "off",
                      "--timing-supervision", "--timing-window-frames", "3"])
            self.assertFalse(any("TEST_" in str(call.args[0]) for call in opened.call_args_list))
            summary = json.loads((output / "single_frame" / "run_summary.txt").read_text())
            self.assertTrue(summary["config"]["timing_supervision"])
            self.assertGreater(summary["timing_history"]["train_timing_coverage"][0]["usable"], 0)
            self.assertGreater(summary["timing_history"]["val_timing_coverage"][0]["unavailable_or_decode"], 0)
            self.assertEqual(len(summary["timing_history"]["val_timing"]), 1)
            self.assertTrue((output / "single_frame" / "best_single_frame_local_unet_echonet.pth").exists())
            self.assertTrue((output / "paired" / "best_local_unet_echonet.pth").exists())

    def test_timing_loss_favors_expected_extrema_and_has_gradients(self):
        from src.training.single_frame import timing_extremum_loss
        centers = torch.zeros((2, 2, 2, 2), requires_grad=True)
        neighbors = torch.zeros((2, 2, 2, 2), requires_grad=True)
        status = torch.tensor([[0, 1], [0, 1]])
        phase = torch.tensor([0, 1])
        loss = timing_extremum_loss(centers, neighbors, status, phase)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertLess(centers.grad[0, 1].mean().item(), 0)
        self.assertGreater(centers.grad[1, 1].mean().item(), 0)
        self.assertGreater(neighbors.grad[0, 1].mean().item(), 0)
        self.assertLess(neighbors.grad[1, 1].mean().item(), 0)

    def test_presets_and_scratch_only(self):
        config = config_from_args(["--config", "configs/two_stage_kaggle_smoke.json"])
        self.assertTrue(config.validation_only)
        self.assertEqual((config.training_mode, config.ef_method), ("two_stage", "both"))
        full = config_from_args(["--config", "configs/two_stage_full.json", "--ef-method", "direct"])
        self.assertFalse(full.validation_only)
        self.assertIsNone(full.max_video_frames)
        self.assertEqual(full.ef_method, "direct")
        for override in (["--paired-init-checkpoint", "old.pth"], ["--architecture", "unet_plus_plus"],
                         ["--max-video-frames", "0"], ["--min-ed-es-seconds", "2"], ["--direct-loss-weight", "0"]):
            with self.assertRaises(ValueError):
                config_from_args(["--training-mode", "two_stage", *override])

    def test_selected_frames_are_independent_of_reference_and_no_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_videos(root)
            config = config_from_args(["--training-mode", "two_stage", "--validation-only", "--data-root", tmp,
                                       "--image-size", "64", "--plots", "off", "--output-dir", tmp])
            split = prepare_splits(config)["val"]
            for limit, expected in ((None, 1), (3, 0)):
                config.max_video_frames = limit
                metrics = evaluate_videos(split, Selector(), Paired(), torch.device("cpu"), config)
                row = pd.read_csv(root / "validation_predictions.csv").iloc[0]
                self.assertEqual(metrics["matched"]["studies"], expected)
                self.assertEqual(metrics["direct"]["valid"], expected)
                self.assertEqual(metrics["hard"]["valid"], expected)
                if expected:
                    self.assertEqual((row.ED_frame, row.ES_frame), (10, 14))
                    self.assertEqual((row.predicted_ED_frame, row.predicted_ES_frame), (2, 6))
                    self.assertEqual(row.ED_nearest_error_frames, 0)
                    self.assertEqual(row.accepted_pairs, 2)
                    self.assertGreater(row.hard_edv_px3, row.hard_esv_px3)
                    self.assertEqual(metrics["direct"]["ef_mae_pp"], 2)
                    self.assertEqual(metrics["direct"]["edv_mae"], 1)
                else:
                    self.assertTrue(np.isnan(row.predicted_ED_frame))
                    self.assertTrue(np.isnan(row.EF_direct_pct))
                    self.assertEqual(row.selection_failure, "no_accepted_pair")
                    self.assertIsNone(metrics["hard"]["ef_mae_pp"])
                    self.assertFalse(row.ED_reference_in_prefix)

    def test_video_pair_modes_and_missing_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_videos(root)
            args = ["--training-mode", "two_stage", "--validation-only", "--data-root", tmp,
                    "--image-size", "64", "--plots", "off", "--output-dir", tmp]
            config = config_from_args(args)
            split = prepare_splits(config)["val"]
            for mode in ("first", "closest", "mean"):
                config.video_pair_selection = mode
                evaluate_videos(split, Selector(), Paired(), torch.device("cpu"), config)
                row = pd.read_csv(root / "validation_predictions.csv").iloc[0]
                self.assertEqual((row.first_ED_frame, row.first_ES_frame), (2, 6))
                self.assertEqual((row.closest_ED_frame, row.closest_ES_frame), (10, 14))
                self.assertEqual(row.closest_pair_index, 1)
                self.assertAlmostEqual(row.mean_hard_ef, (row.first_hard_ef + row.closest_hard_ef) / 2)
                self.assertAlmostEqual(row.hard_ef, row[f"{mode}_hard_ef"])
                self.assertEqual(pd.isna(row.predicted_ED_frame), mode == "mean")
                beats = pd.read_csv(root / "all_beats.csv")
                self.assertEqual(beats.pair_index.tolist(), [0, 1])
                self.assertEqual(beats.is_closest.tolist(), [False, True])
            config.video_pair_selection = "closest"
            config.max_video_frames = 10
            result = evaluate_videos(split, Selector(), Paired(), torch.device("cpu"), config)
            row = pd.read_csv(root / "validation_predictions.csv").iloc[0]
            self.assertEqual(row.accepted_pairs, 1)
            self.assertFalse(row.selection_available)
            self.assertTrue(np.isnan(row.hard_ef))
            self.assertEqual(row.estimate_selection_failure, "reference_frames_outside_decoded_video")
            self.assertEqual(result["with_selected_estimate"], 0)
            self.assertTrue(np.isfinite(row.first_hard_ef))

    def test_volume_label_filter_and_ef_only_option(self):
        self.assertAlmostEqual(get_ef_label({"EDV": 100, "ESV": 99.5}, None, "EDV", "ESV"), 0.5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_videos(root)
            path = root / "FileList.csv"
            labels = pd.read_csv(path)
            labels.loc[0, "EDV"] = np.nan
            labels.to_csv(path, index=False)
            args = ["--training-mode", "two_stage", "--validation-only", "--data-root", tmp, "--plots", "off"]
            train = prepare_splits(config_from_args(args))["train"]
            self.assertEqual(train["exclusions"], {"invalid_volume_labels": 1})
            self.assertEqual(train["meta"].EDV_clinical.tolist(), [101])
            labels.drop(columns=["EDV", "ESV"]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "EDV and ESV"):
                prepare_splits(config_from_args(args))
            train = prepare_splits(config_from_args(args + ["--ef-method", "simpson"]))["train"]
            self.assertEqual(len(train["meta"]), 2)

    def test_single_method_paths_do_not_report_inactive_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_videos(root)
            for method in ("simpson", "direct"):
                config = config_from_args(["--training-mode", "two_stage", "--ef-method", method,
                                           "--data-root", tmp, "--output-dir", tmp, "--validation-only",
                                           "--image-size", "64", "--max-plot-examples", "1"])
                split = prepare_splits(config)["val"]
                stats = evaluate_videos(split, Selector(), Paired(method), torch.device("cpu"), config)
                self.assertEqual(stats["hard" if method == "simpson" else "direct"]["valid"], 1)
                table = pd.read_csv(root / "validation_predictions.csv")
                self.assertEqual("EF_direct_pct" in table, method == "direct")
                self.assertEqual("hard_edv_px3" in table, method == "simpson")
                self.assertTrue((root / "examples/001/pair_000.png").is_file())
