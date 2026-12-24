import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch

from src.video_workflow import DEFAULTS, run_study
from src.models.loader import build_model
from src.video_inference import load_paired_checkpoint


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
            paired_model, provenance = build_model(torch.device('cpu'), image_size=64)
            checkpoint = root / 'paired.pth'
            torch.save({'model_provenance': provenance, 'image_size': 64,
                        'model_state_dict': paired_model.state_dict()}, checkpoint)
            restored, _ = load_paired_checkpoint(checkpoint, torch.device('cpu'), 64)
            paired_config = {**config, 'ef_source': 'paired', 'make_review_video': False}
            paired_report, paired_rows = run_study(study, root / 'paired', BrightForeground(), restored,
                                                   torch.device('cpu'), 64, paired_config)
            self.assertEqual(len(paired_rows), 2)
            self.assertEqual(paired_report['ef_source'], 'paired')
            self.assertEqual(len(pd.read_csv(root / 'paired' / 'beats.csv')), 2)
            reference = [('ED', 2, np.zeros((64, 64), np.uint8), np.zeros((64, 64), np.uint8)),
                         ('ES', 20, np.zeros((64, 64), np.uint8), np.zeros((64, 64), np.uint8))]
            with patch('src.video_workflow.predict_pair', side_effect=ValueError('bad paired output')):
                failed, failed_rows = run_study({**study, 'reference': reference}, root / 'failed',
                                                BrightForeground(), restored, torch.device('cpu'), 64, paired_config)
            self.assertIn('bad paired output', failed_rows[0]['failure_reason'])
            self.assertTrue(failed['ed_reference_in_prefix'])
            self.assertFalse(failed['es_reference_in_prefix'])
            self.assertEqual(failed['ed_nearest_error_frames'], 0)

    def test_empty_tables_have_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'flat.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (32, 32))
            self.assertTrue(writer.isOpened())
            for _ in range(4):
                writer.write(np.full((32, 32, 3), 255, np.uint8))
            writer.release()
            study = {'study_id': 'flat', 'video': str(path), 'reference': None}
            config = {**DEFAULTS, 'progress': 'off', 'make_review_video': False}
            run_study(study, root / 'out', BrightForeground(), None, torch.device('cpu'), 32, config)
            for name in ('beats.csv', 'candidates.csv'):
                self.assertTrue(pd.read_csv(root / 'out' / name).empty)


if __name__ == '__main__':
    unittest.main()
