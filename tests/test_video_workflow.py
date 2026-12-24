import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.video_workflow import DEFAULTS, run_study


class BrightForeground(torch.nn.Module):
    def forward(self, image):
        foreground = (image[:, 0] - 0.5) * 20
        return torch.stack((-foreground, foreground), dim=1)


class VideoWorkflowTests(unittest.TestCase):
    def test_unlabeled_multibeat_video_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'synthetic.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            for radius in [9, 12, 16, 12, 8, 12, 16, 12, 8, 12, 16]:
                frame = np.zeros((64, 64, 3), np.uint8)
                cv2.ellipse(frame, (32, 32), (radius, radius + 5), 0, 0, 360, (255, 255, 255), -1)
                writer.write(frame)
            writer.release()
            study = {'study_id': 'synthetic', 'video': str(path), 'split': None, 'clinical_ef': None,
                     'annotation_indices': [], 'reference': None, 'reference_exclusion_reason': 'metadata unavailable'}
            config = {**DEFAULTS, 'max_frames': None, 'simpson_discs': 8, 'progress': 'off',
                      'make_review_video': True, 'beat_selection': {'smoothing_seconds': 0,
                      'min_separation_seconds': .1, 'min_prominence': 5,
                      'min_ed_es_seconds': .05, 'max_ed_es_seconds': .8}}
            out = root / 'output'
            report, pairs = run_study(study, out, BrightForeground(), None, torch.device('cpu'), 64, config)
            self.assertEqual(report['frames_decoded'], 11)
            self.assertEqual(len(pairs), 2)
            self.assertEqual(report['valid_pairs'], 2)
            self.assertEqual([(p['ed_frame'], p['es_frame']) for p in pairs], [(2, 4), (6, 8)])
            self.assertEqual(len(pd.read_csv(out / 'frames.csv')), 11)
            self.assertTrue((out / 'pair_000.png').exists())
            self.assertTrue((out / 'review.mp4').exists())
            self.assertEqual(json.loads((out / 'trace.json').read_text())['reference_exclusion_reason'], 'metadata unavailable')


if __name__ == '__main__':
    unittest.main()
