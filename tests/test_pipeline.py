"""Regression checks for package boundaries and the synthetic training path."""

import csv
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import src.dataset as legacy_data
import src.evaluate as legacy_evaluation
import src.losses as legacy_losses
from src.data import prepare_splits
from src.evaluation import predict_split
from src.models import LocalUNet
from src.training.objectives import soft_simpson_volume
import src.train as entrypoint


class TinyModel(torch.nn.Module):
    """Small deterministic substitute to exercise the pipeline without a clone."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 4, 1)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.copy_(torch.tensor([0., 1., 0., 1.]))

    def forward(self, value):
        return self.conv(value)


class PipelineTests(unittest.TestCase):
    def test_compatibility_exports(self):
        self.assertIs(legacy_data.prepare_splits, prepare_splits)
        self.assertIs(legacy_evaluation.predict_split, predict_split)
        self.assertIs(legacy_losses.soft_simpson_volume, soft_simpson_volume)
        # Pickles referring to the old module path can still resolve the class.
        import src.models
        self.assertIs(src.models.LocalUNet, LocalUNet)
        self.assertIs(pickle.loads(b'csrc.models\nLocalUNet\n.'), LocalUNet)

    def test_fallback_model_output_shape(self):
        model = LocalUNet(n_channels=2, n_classes=4).eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.zeros(1, 2, 32, 32)).shape), (1, 4, 32, 32))

    def test_synthetic_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            videos = root / 'Videos'
            videos.mkdir(parents=True)
            rows, traces = [], []
            for name, split in [('a', 'TRAIN'), ('b', 'VAL'), ('c', 'TEST'), ('d', 'TEST')]:
                rows.append([name + '.avi', split, 55])
                writer = cv2.VideoWriter(str(videos / (name + '.avi')),
                                         cv2.VideoWriter_fourcc(*'MJPG'), 5, (32, 32))
                self.assertTrue(writer.isOpened(), 'MJPG video writer unavailable')
                for brightness in (100, 150):
                    writer.write(np.full((32, 32, 3), brightness, dtype=np.uint8))
                writer.release()
                for frame, left, right in [(0, 5, 26), (1, 10, 21)]:
                    traces.append([name + '.avi', frame, 16, 4, 16, 27])
                    for y in (8, 12, 16, 20, 24):
                        traces.append([name + '.avi', frame, left, y, right, y])
            for filename, header, data in [
                ('FileList.csv', ['FileName', 'Split', 'EF'], rows),
                ('VolumeTracings.csv', ['FileName', 'Frame', 'X1', 'Y1', 'X2', 'Y2'], traces),
            ]:
                with (root / filename).open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerows(data)
            output = Path(tmp) / 'output'
            with patch.object(entrypoint, 'build_model', side_effect=lambda device, image_size, **kwargs: (TinyModel().to(device), {"architecture": "local_unet", "source": "test", "revision": None})):
                entrypoint.main(['--data-root', str(root), '--output-dir', str(output),
                                 '--image-size', '32', '--epochs', '1', '--batch-size', '1',
                                 '--simpson-discs', '10', '--disable-amp'])
            for name in ('best_local_unet_echonet.pth', 'test_predictions.csv', 'run_summary.txt'):
                self.assertTrue((output / name).is_file(), name)
            checkpoint = torch.load(output / 'best_local_unet_echonet.pth', map_location='cpu', weights_only=False)
            self.assertEqual(checkpoint['image_size'], 32)
            with (output / 'test_predictions.csv').open(newline='', encoding='utf-8') as stream:
                predictions = list(csv.DictReader(stream))
                self.assertEqual(len(predictions), 2)
                self.assertIn('EDV_soft_pixel3', predictions[0])
                self.assertIn('ESV_soft_pixel3', predictions[0])
            summary = (output / 'run_summary.txt').read_text(encoding='utf-8')
            self.assertIn('train=1, val=1, test=2', summary)
            self.assertIn('Test hard-mask EF valid count: 2/2', summary)
            self.assertIn('Test soft-mask ESV >= EDV:', summary)
            self.assertIn('Test hard-mask ESV >= EDV:', summary)


    def test_validation_only_does_not_open_test_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            videos = root / "Videos"
            videos.mkdir(parents=True)
            rows, traces = [], []
            # Put test first to catch unfiltered example-video inspection.
            for name, split in [("test_first", "TEST"), ("train", "TRAIN"), ("val", "VAL")]:
                rows.append([name + ".avi", split, 55])
                writer = cv2.VideoWriter(str(videos / (name + ".avi")),
                                         cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
                self.assertTrue(writer.isOpened())
                for brightness in (100, 150):
                    writer.write(np.full((32, 32, 3), brightness, dtype=np.uint8))
                writer.release()
                for frame, left, right in [(0, 5, 26), (1, 10, 21)]:
                    traces.append([name + ".avi", frame, 16, 4, 16, 27])
                    for y in (8, 12, 16, 20, 24):
                        traces.append([name + ".avi", frame, left, y, right, y])
            for filename, header, data in [
                ("FileList.csv", ["FileName", "Split", "EF"], rows),
                ("VolumeTracings.csv", ["FileName", "Frame", "X1", "Y1", "X2", "Y2"], traces),
            ]:
                with (root / filename).open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerows(data)
            output = Path(tmp) / "output"
            real_capture = cv2.VideoCapture
            opened = []
            def capture(path, *args, **kwargs):
                opened.append(Path(path).stem)
                return real_capture(path, *args, **kwargs)
            with patch.object(cv2, "VideoCapture", side_effect=capture), patch.object(
                entrypoint, "build_model", side_effect=lambda device, image_size, **kwargs:
                (TinyModel().to(device), {"architecture": "local_unet", "source": "test", "revision": None})
            ):
                entrypoint.main(["--data-root", str(root), "--output-dir", str(output),
                                 "--image-size", "32", "--epochs", "1", "--batch-size", "1",
                                 "--simpson-discs", "10", "--disable-amp", "--validation-only",
                                 "--plots", "off", "--progress", "off"])
            self.assertTrue(opened)
            self.assertNotIn("test_first", opened)
            self.assertTrue((output / "validation_predictions.csv").is_file())
            self.assertFalse(any("test" in p.name.lower() for p in output.iterdir()))
            with (output / "validation_predictions.csv").open(newline="", encoding="utf-8") as stream:
                predictions = list(csv.DictReader(stream))
            self.assertEqual([row["key"] for row in predictions], ["val"])
            summary = (output / "run_summary.txt").read_text(encoding="utf-8")
            self.assertIn("Validation hard-mask EF valid count", summary)
            self.assertIn("Validation soft-mask ESV >= EDV:", summary)
            self.assertIn("Validation hard-mask ESV >= EDV:", summary)
            with (root / "FileList.csv").open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(["test_first.avi", "TRAIN", 55])
            opened.clear()
            with patch.object(cv2, "VideoCapture", side_effect=capture):
                with self.assertRaisesRegex(ValueError, "multiple official splits"):
                    entrypoint.main(["--data-root", str(root), "--output-dir", str(output),
                                     "--validation-only", "--plots", "off"])
            self.assertFalse(opened)


if __name__ == '__main__':
    unittest.main()
