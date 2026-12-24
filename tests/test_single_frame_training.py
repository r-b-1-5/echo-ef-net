"""Regression checks for independent-frame supervision and scratch training."""

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch

from src.config import RunConfig, config_from_args
from src.data import prepare_splits
from src.training.single_frame import (SingleFrameDataset, initialize_from_paired_checkpoint,
                                       restore_single_frame_checkpoint)
from src.models.unet import LocalUNet


class SingleFrameTrainingTests(unittest.TestCase):
    def test_paired_initialization_maps_outputs_and_validates_checkpoint(self):
        torch.set_num_threads(1)
        source = Path(__file__).resolve().parents[1] / "src" / "models" / "unet.py"
        import hashlib
        sha = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        provenance = {"architecture": "local_unet", "source": "src/models/unet.py", "revision": None, "sha256": sha}
        paired = LocalUNet(2, 4, bilinear=True).eval()
        single = LocalUNet(1, 2, bilinear=True).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paired.pth"
            checkpoint = {"model_provenance": provenance, "model_state_dict": paired.state_dict(), "epoch": 3}
            torch.save(checkpoint, path)
            info = initialize_from_paired_checkpoint(single, path, 32)
            self.assertEqual(info["source_image_size_status"], "unknown")
            self.assertEqual(info["source_epoch"], 3)
            x = torch.randn(1, 1, 32, 32)
            with torch.no_grad():
                out = paired(torch.cat([x, x], dim=1))
                expected = (out[:, :2] + out[:, 2:]) / 2
                torch.testing.assert_close(single(x), expected, atol=1e-5, rtol=1e-5)
            checkpoint["image_size"] = 64
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "image size does not match"):
                initialize_from_paired_checkpoint(single, path, 32)
            checkpoint["image_size"] = 32
            checkpoint["model_provenance"] = dict(provenance, architecture="other")
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "matching local U-Net"):
                initialize_from_paired_checkpoint(single, path, 32)
        with self.assertRaisesRegex(ValueError, "requires single_frame"):
            config_from_args(["--paired-init-checkpoint", "paired.pth"])

    def test_paired_is_default(self):
        self.assertEqual(config_from_args([]).training_mode, "paired")
        self.assertEqual(config_from_args(["--training-mode", "single_frame"]).training_mode, "single_frame")
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "single.json"
            config_path.write_text('{"training_mode": "single_frame"}', encoding="utf-8")
            self.assertEqual(config_from_args(["--config", str(config_path)]).training_mode, "single_frame")
            self.assertEqual(config_from_args(["--config", str(config_path), "--training-mode", "paired"]).training_mode, "paired")
        with self.assertRaisesRegex(ValueError, "single_frame"):
            config_from_args(["--training-mode", "single_frame", "--architecture", "unet_plus_plus"])

    def test_frames_retain_phase_study_and_split_alignment(self):
        images = np.zeros((2, 2, 16, 16), dtype=np.uint8)
        masks = np.zeros_like(images)
        for i in range(2):
            for phase in range(2):
                images[i, phase].fill(20 + 50 * i + 10 * phase)
                masks[i, phase, :i + phase + 1, :] = 1
        data = {"images": images, "masks": masks, "ef": np.array([55, 60]),
                "meta": pd.DataFrame([
                    {"FileName": "a.avi", "key": "a", "split": "train", "ED_frame": 4, "ES_frame": 1},
                    {"FileName": "b.avi", "key": "b", "split": "train", "ED_frame": 7, "ES_frame": 5},
                ])}
        ds = SingleFrameDataset(data, augment=False)
        self.assertEqual(len(ds), 4)
        self.assertEqual(ds.meta[["key", "split", "phase", "frame"]].values.tolist(),
                         [["a", "train", "ED", 4], ["a", "train", "ES", 1],
                          ["b", "train", "ED", 7], ["b", "train", "ES", 5]])
        for index in range(4):
            x, y = ds[index]
            study, phase = divmod(index, 2)
            self.assertEqual(tuple(x.shape), (1, 16, 16))
            self.assertEqual(tuple(y.shape), (16, 16))
            torch.testing.assert_close(x[0], torch.from_numpy(images[study, phase].astype(np.float32) / 255))
            torch.testing.assert_close(y, torch.from_numpy(masks[study, phase].astype(np.int64)))

    def test_cross_split_duplicate_rejected_before_video_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Videos").mkdir()
            (root / "FileList.csv").write_text(
                "FileName,Split,EF\na.avi,TRAIN,55\na.avi,TEST,55\nb.avi,VAL,55\n", encoding="utf-8")
            (root / "VolumeTracings.csv").write_text(
                "FileName,Frame,X1,Y1,X2,Y2\na.avi,0,1,1,2,2\n", encoding="utf-8")
            for validation_only in (False, True):
                config = RunConfig(data_root=str(root), output_dir=str(root / "out"),
                                   training_mode="single_frame", validation_only=validation_only)
                with self.subTest(validation_only=validation_only), patch.object(cv2, "VideoCapture") as capture:
                    with self.assertRaisesRegex(ValueError, "multiple official splits"):
                        prepare_splits(config)
                    capture.assert_not_called()

    def test_scratch_training_through_shared_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            (root / "Videos").mkdir(parents=True)
            rows, traces = [], []
            for name, split in [("train", "TRAIN"), ("val", "VAL"), ("test", "TEST")]:
                rows.append([name + ".avi", split, 55])
                writer = cv2.VideoWriter(str(root / "Videos" / (name + ".avi")),
                                         cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
                self.assertTrue(writer.isOpened())
                for brightness in (100, 150):
                    writer.write(np.full((32, 32, 3), brightness, dtype=np.uint8))
                writer.release()
                for frame, left, right in [(0, 5, 26), (1, 10, 21)]:
                    traces.append([name + ".avi", frame, 16, 4, 16, 27])
                    for y in (8, 12, 16, 20, 24):
                        traces.append([name + ".avi", frame, left, y, right, y])
            for name, header, values in [
                ("FileList.csv", ["FileName", "Split", "EF"], rows),
                ("VolumeTracings.csv", ["FileName", "Frame", "X1", "Y1", "X2", "Y2"], traces),
            ]:
                with (root / name).open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerows(values)
            output = Path(tmp) / "output"
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            completed = subprocess.run(
                [sys.executable, "-m", "src.train", "--training-mode", "single_frame",
                 "--data-root", str(root), "--output-dir", str(output), "--validation-only",
                 "--image-size", "32", "--epochs", "1", "--batch-size", "2",
                 "--disable-amp", "--plots", "off", "--progress", "off"],
                capture_output=True, text=True, env=env, timeout=180,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            checkpoint_path = output / "best_single_frame_local_unet_echonet.pth"
            self.assertTrue(checkpoint_path.is_file())
            self.assertTrue((output / "run_summary.txt").is_file())
            self.assertFalse((output / "test_predictions.csv").exists())
            with (output / "validation_predictions.csv").open(newline="", encoding="utf-8") as stream:
                predictions = list(csv.DictReader(stream))
            self.assertEqual(len(predictions), 2)
            self.assertEqual({p["key"] for p in predictions}, {"val"})
            self.assertEqual({p["phase"] for p in predictions}, {"ED", "ES"})
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["model_provenance"]["contract"], "single_frame")
            self.assertEqual(checkpoint["model_provenance"]["input_channels"], 1)
            self.assertEqual(checkpoint["model_provenance"]["output_classes"], 2)
            self.assertEqual(checkpoint["initialization"], "scratch")
            restored = LocalUNet(n_channels=1, n_classes=2, bilinear=True)
            provenance = checkpoint["model_provenance"]
            restore_single_frame_checkpoint(restored, checkpoint_path, torch.device("cpu"), provenance, 32)
            for name, value in restored.state_dict().items():
                torch.testing.assert_close(value, checkpoint["model_state_dict"][name])
            with self.assertRaisesRegex(ValueError, "provenance or image size"):
                restore_single_frame_checkpoint(restored, checkpoint_path, torch.device("cpu"), provenance, 64)
            with self.assertRaisesRegex(ValueError, "provenance or image size"):
                restore_single_frame_checkpoint(restored, checkpoint_path, torch.device("cpu"),
                                                dict(provenance, contract="paired"), 32)


if __name__ == "__main__":
    unittest.main()
