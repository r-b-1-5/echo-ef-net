import unittest

import numpy as np

from src.evaluation.video_ef import evaluate_pair, summarize_cohort, summarize_study


class VideoEFTests(unittest.TestCase):
    def test_equal_and_reversed_volumes_remain_valid(self):
        yy, xx = np.ogrid[:64, :64]
        small = ((xx - 32) / 9) ** 2 + ((yy - 32) / 17) ** 2 < 1
        large = ((xx - 32) / 14) ** 2 + ((yy - 32) / 22) ** 2 < 1
        equal = evaluate_pair(np.stack([small, small]), np.stack([small, small]), soft=True)
        reversed_pair = evaluate_pair(np.stack([small, large]), np.stack([small, large]), soft=True)
        self.assertAlmostEqual(equal["hard_ef"], 0)
        self.assertLess(reversed_pair["hard_ef"], 0)
        counts = summarize_cohort([], [equal, reversed_pair])["volume_diagnostics"]
        self.assertEqual(counts["hard"], {"esv_ge_edv": 2, "comparable": 2, "unavailable": 0})
        self.assertEqual(counts["soft"]["esv_ge_edv"], 2)

    def test_fallback_invalid_and_soft_contributors(self):
        empty = np.zeros((2, 32, 32))
        invalid = evaluate_pair(empty, empty)
        self.assertFalse(np.isfinite(invalid["hard_ef"]))
        pairs = [invalid, {"hard_ef": 40., "soft_ef": 150.},
                 {"hard_ef": 60., "soft_ef": np.nan}]
        study = summarize_study(pairs)
        self.assertEqual(study["first_valid_pair_index"], 1)
        self.assertEqual(study["invalid_pair_indices"], [0])
        self.assertEqual(study["mean_hard_ef"], 50.)
        self.assertEqual(study["first_soft_ef"], 100.)
        self.assertFalse(np.isfinite(study["mean_soft_ef"]))
        self.assertEqual(study["soft_valid_pairs"], 1)
        study["clinical_ef"] = 50.
        cohort = summarize_cohort([study], [invalid])
        self.assertEqual(cohort["matched_labeled_studies"], 1)
        self.assertEqual(cohort["first"]["mae"], 10.)
        self.assertIsNone(cohort["mean"]["r2"])
        self.assertEqual(cohort["volume_diagnostics"]["hard"]["unavailable"], 1)
        self.assertIsNone(cohort["soft"]["mean"]["mae"])

    def test_no_pairs_and_missing_labels(self):
        summary = summarize_study([])
        self.assertIsNone(summary["first_valid_pair_index"])
        summary["clinical_ef"] = np.nan
        report = summarize_cohort([summary], [])
        self.assertEqual(report["matched_labeled_studies"], 0)
        self.assertIsNone(report["first"]["mae"])


if __name__ == "__main__":
    unittest.main()
