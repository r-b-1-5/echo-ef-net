"""Hard-mask Simpson disc-count regression checks."""
import unittest

import numpy as np

from src.evaluation.prediction import simpson_volume_from_binary_mask


class SimpsonDiscTests(unittest.TestCase):
    def test_supported_small_and_default_counts(self):
        mask = np.zeros((80, 80), dtype=bool)
        mask[10:70, 25:55] = True
        for count in (1, 2, 7, 8, 20):
            with self.subTest(count=count):
                volume, length, widths = simpson_volume_from_binary_mask(mask, count)
                self.assertTrue(np.isfinite(volume) and volume > 0)
                self.assertTrue(np.isfinite(length) and length > 0)
                self.assertEqual(len(widths), count)
                self.assertTrue(np.isfinite(widths).all())
                self.assertAlmostEqual(volume, np.pi / 4 * length / count * (widths ** 2).sum())

    def test_invalid_masks_and_count(self):
        volume, _, _ = simpson_volume_from_binary_mask(np.zeros((32, 32)), 1)
        self.assertTrue(np.isnan(volume))
        with self.assertRaises(ValueError):
            simpson_volume_from_binary_mask(np.zeros((32, 32)), 0)
