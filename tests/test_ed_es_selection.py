"""Exercise frame selection and channel alignment using generated videos."""

import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.config import RunConfig
from src.data import prepare_splits


class SelectionTests(unittest.TestCase):
    def test_area_selection_preserves_images_masks_and_official_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            (root / 'Videos').mkdir(parents=True)
            file_rows, trace_rows = [], []
            for name, split in [('a', 'TRAIN'), ('b', 'VAL'), ('c', 'TEST')]:
                file_rows.append([name + '.avi', split, 55])
                writer = cv2.VideoWriter(str(root / 'Videos' / (name + '.avi')),
                                         cv2.VideoWriter_fourcc(*'MJPG'), 5, (32, 32))
                self.assertTrue(writer.isOpened())
                # The earlier frame is ES; the latest is ED. The middle frame
                # verifies selection by area rather than chronological order.
                for brightness in (50, 120, 200):
                    writer.write(np.full((32, 32, 3), brightness, dtype=np.uint8))
                writer.release()
                for frame, left, right in [(0, 12, 19), (1, 9, 22), (2, 5, 26)]:
                    trace_rows.append([name + '.avi', frame, 16, 4, 16, 27])
                    for y in (8, 12, 16, 20, 24):
                        trace_rows.append([name + '.avi', frame, left, y, right, y])
            for filename, header, rows in [
                ('FileList.csv', ['FileName', 'Split', 'EF'], file_rows),
                ('VolumeTracings.csv', ['FileName', 'Frame', 'X1', 'Y1', 'X2', 'Y2'], trace_rows),
            ]:
                with (root / filename).open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerows(rows)
            result = prepare_splits(RunConfig(data_root=str(root), output_dir=str(Path(tmp) / 'out'), image_size=32))
            for split, name in [('train', 'a'), ('val', 'b'), ('test', 'c')]:
                pair = result[split]
                meta = pair['meta'].iloc[0]
                self.assertEqual((meta['key'], meta['split'], meta['ED_frame'], meta['ES_frame']),
                                 (name, split, 2, 0))
                self.assertGreater(pair['images'][0, 0].mean(), pair['images'][0, 1].mean())
                self.assertGreater(pair['masks'][0, 0].sum(), pair['masks'][0, 1].sum())
                self.assertEqual(pair['masks'][0, 0].sum(), meta['ED_mask_area_px'])
                self.assertEqual(pair['masks'][0, 1].sum(), meta['ES_mask_area_px'])


if __name__ == '__main__':
    unittest.main()
