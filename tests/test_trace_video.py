import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src import trace_video


class Capture:
    def __init__(self, path):
        self.pos = 0
    def isOpened(self):
        return True
    def set(self, key, value):
        self.pos = int(value)
    def get(self, key):
        if key == trace_video.cv2.CAP_PROP_FPS:
            return 10
        if key == trace_video.cv2.CAP_PROP_FRAME_COUNT:
            return 4
        return 8
    def read(self):
        if self.pos >= 4:
            return False, None
        value = self.pos * 40
        self.pos += 1
        return True, np.full((8, 8), value, dtype=np.uint8)
    def release(self):
        pass


class ContextModel(torch.nn.Module):
    def forward(self, x):
        # Both masks depend on both channels. Frame zero creates an invalid ED mask.
        n = len(x)
        result = torch.zeros((n, 4, 8, 8), device=x.device)
        result[:, 0] = 1
        result[:, 2] = 1
        for i in range(n):
            a = round(float(x[i, 0, 0, 0]) * 255 / 40)
            b = round(float(x[i, 1, 0, 0]) * 255 / 40)
            result[i, 1].view(-1)[:a * b] = 2
            result[i, 3].view(-1)[:a + b] = 2
        return result


class TraceTest(unittest.TestCase):
    def test_each_pair_recomputes_both_phase_heads(self):
        def volume(mask, n):
            return float(mask.sum()), None, None
        frame = lambda n: np.full((8, 8), n * 40, dtype=np.uint8)
        pairs = [[frame(2), frame(3)], [frame(1), frame(3)], [frame(2), frame(1)]]
        with patch.object(trace_video, 'simpson_volume_from_binary_mask', side_effect=volume):
            volumes = trace_video.pair_volumes(ContextModel(), pairs, torch.device('cpu'), 7)
        np.testing.assert_array_equal(volumes, [[6, 5], [3, 4], [2, 3]])

    def test_bounded_trace_uses_anchors_and_recomputes_both_heads(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            def subject(argv):
                (out / 'trace.json').write_text(json.dumps({
                    'source_files': {'video': 'synthetic.avi'},
                    'preprocessing': {'status': 'usable', 'ED_frame': 2, 'ES_frame': 3, 'EF': 55},
                }))
                (out / 'overlay.png').write_bytes(b'overlay')
            def volume(mask, n):
                count = mask.sum()
                return (float(count) if count else np.nan, None, None)
            provenance = {'architecture': 'local_unet', 'revision': None, 'sha256': 'test'}
            checkpoint = {'model_provenance': provenance, 'model_state_dict': {}, 'epoch': 1}
            with patch.object(trace_video.trace_subject, 'main', side_effect=subject), \
                 patch.object(trace_video.cv2, 'VideoCapture', Capture), \
                 patch.object(trace_video.torch, 'load', return_value=checkpoint), \
                 patch.object(trace_video, 'build_model', return_value=(ContextModel(), provenance)), \
                 patch.object(trace_video, 'simpson_volume_from_binary_mask', side_effect=volume):
                trace_video.main(['--data-root', 'unused', '--study-id', 's', '--checkpoint', 'x',
                                  '--output-dir', temp, '--image-size', '8', '--max-frames', '1', '--progress', 'off'])
            report = json.loads((out / 'trace.json').read_text())['video_trace']
            self.assertFalse(report['annotated_ed_in_curve'])
            self.assertFalse(report['annotated_es_in_curve'])
            self.assertAlmostEqual(report['baseline_paired_ef_pct'], 100 / 6)
            self.assertEqual(report['valid_ed_offset_ef'], 0)
            self.assertEqual(report['valid_es_offset_ef'], 0)
            self.assertTrue(report['stopped_at_frame_limit'])


if __name__ == '__main__':
    unittest.main()

