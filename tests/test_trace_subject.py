"""Public trace CLI checks against synthetic shared preprocessing."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.config import RunConfig
from src.data import prepare_splits


class TraceTests(unittest.TestCase):
    def test_trace_and_prediction_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            (root / 'Videos').mkdir(parents=True)
            rows, traces = [], []
            for name, split in [('a', 'TRAIN'), ('b', 'VAL'), ('c', 'TEST')]:
                rows.append([name + '.avi', split, 55])
                writer = cv2.VideoWriter(str(root / 'Videos' / (name + '.avi')),
                                         cv2.VideoWriter_fourcc(*'MJPG'), 5, (32, 32))
                self.assertTrue(writer.isOpened())
                for _ in range(2):
                    writer.write(np.full((32, 32, 3), 100, dtype=np.uint8))
                writer.release()
                for frame, left, right in [(0, 12, 19), (1, 5, 26)]:
                    traces.append([name + '.avi', frame, 16, 4, 16, 27])
                    traces.extend([[name + '.avi', frame, left, y, right, y] for y in (8, 12, 16, 20, 24)])
            rows.append(['excluded.avi', 'VAL', 51])
            for filename, header, data in [
                ('FileList.csv', ['FileName', 'Split', 'EF'], rows),
                ('VolumeTracings.csv', ['FileName', 'Frame', 'X1', 'Y1', 'X2', 'Y2'], traces),
            ]:
                with (root / filename).open('w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f); writer.writerow(header); writer.writerows(data)
            prepared = prepare_splits(RunConfig(data_root=str(root), output_dir=str(Path(tmp) / 'train'), image_size=32))
            meta = prepared['val']['meta'].iloc[0]
            output = Path(tmp) / 'trace'
            def run(study, prediction=None):
                cmd = [sys.executable, '-m', 'src.trace_subject', '--data-root', str(root), '--study-id', study,
                       '--output-dir', str(output), '--image-size', '32']
                if prediction:
                    cmd += ['--predictions-csv', str(prediction)]
                return subprocess.run(cmd, text=True, capture_output=True, env=os.environ.copy())
            completed = run('b.avi')
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((output / 'trace.json').read_text(encoding='utf-8'))
            self.assertEqual((report['study_id'], report['official_split']), ('b', 'val'))
            for field in ('ED_frame', 'ES_frame', 'ED_mask_area_px', 'ES_mask_area_px'):
                self.assertEqual(report['preprocessing'][field], int(meta[field]))
            self.assertEqual(report['saved_prediction']['prior_run_selection'], 'unknown')
            self.assertTrue((output / 'overlay.png').exists())
            completed = run('excluded')
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((output / 'trace.json').read_text(encoding='utf-8'))
            self.assertEqual(report['preprocessing']['reason'], 'video_missing')
            self.assertFalse((output / 'overlay.png').exists())
            self.assertNotEqual(run('unknown').returncode, 0)
            pred = Path(tmp) / 'pred.csv'
            for records in [
                [['b', 'val', 1, 0], ['b', 'val', 1, 0]],
                [['b', 'test', 1, 0]],
                [['b', 'val', 0, 1]],
            ]:
                with pred.open('w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f); writer.writerow(['key', 'split', 'ED_frame', 'ES_frame']); writer.writerows(records)
                self.assertNotEqual(run('b', pred).returncode, 0)
            with pred.open('w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f); writer.writerow(['key', 'split', 'ED_frame', 'ES_frame']); writer.writerow(['b', 'val', 1, 0])
            completed = run('b', pred)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((output / 'trace.json').read_text(encoding='utf-8'))
            self.assertEqual(report['saved_prediction']['status'], 'matched')


if __name__ == '__main__':
    unittest.main()
