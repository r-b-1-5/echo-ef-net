"""Video input, batching and checkpoint contract regressions."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from src.video_inference import infer_video, load_paired_checkpoint, load_single_frame_checkpoint, predict_pair


class ThresholdModel(torch.nn.Module):
    def forward(self, x):
        return torch.cat([1 - x, x], dim=1)


class VideoInferenceTests(unittest.TestCase):
    def test_video_decodes_prefix_and_batches_with_original_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "video.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
            self.assertTrue(writer.isOpened())
            for value in (0, 80, 180, 255):
                writer.write(np.full((32, 32, 3), value, np.uint8))
            writer.release()
            result = infer_video(path, ThresholdModel(), torch.device("cpu"), 32,
                                 batch_size=2, max_frames=3, progress_mode="off")
            self.assertEqual(result["indices"].tolist(), [0, 1, 2])
            self.assertEqual(result["areas"].tolist(), [0, 0, 1024])
            self.assertEqual(result["fps"], 5)
            self.assertEqual(result["reported_frame_count"], 4)
            self.assertTrue(result["stopped_at_frame_limit"])

    def test_nonfinite_output_and_invalid_fps_are_explicit(self):
        class Capture:
            def __init__(self, *_): self.index = 0
            def isOpened(self): return True
            def get(self, _): return 0
            def read(self):
                self.index += 1
                return (True, np.zeros((8, 8), np.uint8)) if self.index == 1 else (False, None)
            def release(self): pass

        class InvalidModel(torch.nn.Module):
            def forward(self, x):
                return torch.full((len(x), 2, 8, 8), float("nan"))

        with patch("src.video_inference.cv2.VideoCapture", Capture):
            result = infer_video("unlabeled.avi", InvalidModel(), torch.device("cpu"), 8, progress_mode="off")
        self.assertIsNone(result["fps"])
        self.assertFalse(result["valid"][0])
        self.assertTrue(np.isnan(result["areas"][0]))

    def test_pair_contract_and_incompatible_checkpoint(self):
        class PairModel(torch.nn.Module):
            def forward(self, x):
                return torch.stack((1-x[:, 0], x[:, 0], 1-x[:, 1], x[:, 1]), dim=1)
        masks, probabilities = predict_pair(PairModel(), np.full((8, 8), 255, np.uint8),
                                           np.zeros((8, 8), np.uint8), torch.device("cpu"))
        self.assertEqual(masks.sum(axis=(1, 2)).tolist(), [64, 0])
        self.assertEqual(probabilities.shape, (2, 8, 8))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.pth"
            torch.save({"image_size": 32, "model_provenance": {"architecture": "local_unet", "contract": "single_frame"}}, path)
            with self.assertRaisesRegex(ValueError, "paired checkpoint"):
                load_paired_checkpoint(path, torch.device("cpu"), 32)
            with self.assertRaisesRegex(ValueError, "provenance"):
                load_single_frame_checkpoint(path, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
