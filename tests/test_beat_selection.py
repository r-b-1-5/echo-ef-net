import unittest
import numpy as np

from src.beat_selection import BeatSettings, select_beats


class BeatSelectionTests(unittest.TestCase):
    def settings(self, **overrides):
        values = dict(smoothing_seconds=0, min_separation_seconds=0,
                      min_prominence=1, min_ed_es_seconds=0, max_ed_es_seconds=2)
        values.update(overrides)
        return BeatSettings(**values)

    def test_alternating_pairs_and_trailing_ed(self):
        result = select_beats(range(11), [1, 5, 8, 5, 1, 5, 8, 5, 1, 5, 8], 10, self.settings())
        self.assertEqual([(p['ed_frame'], p['es_frame']) for p in result['pairs']], [(2, 4), (6, 8)])
        self.assertTrue(any('boundary_cycles' in f for f in result['flags']))
        # A trailing interior ED with no following ES is explicitly rejected.
        trailing = select_beats(range(12), [1, 5, 8, 5, 1, 5, 8, 5, 1, 5, 8, 7], 10, self.settings())
        self.assertTrue(any(c['frame_index'] == 10 and c['reason'] == 'no_following_eligible_es' for c in trailing['candidates']))

    def test_gaps_invalid_and_bad_fps(self):
        result = select_beats([0, 1, 2, 3, 5, 6, 7], [1, 8, 5, np.nan, 5, 1, 5], 10, self.settings())
        self.assertEqual(result['pairs'], [])
        self.assertTrue(np.isnan(result['smoothed_areas'][3]))
        self.assertTrue(any('missing_frame' in f for f in result['flags']))
        invalid = select_beats([0, 1, 2], [1, 8, 1], 0, self.settings())
        self.assertEqual(invalid['pairs'], [])
        self.assertIn('invalid_frame_rate', invalid['flags'][0])

    def test_timing_and_prominence_rejections(self):
        result = select_beats(range(7), [1, 8, 5, 1, 5, 8, 1], 10,
                              self.settings(min_ed_es_seconds=.3))
        self.assertEqual(result['pairs'], [])
        self.assertTrue(any(c['reason'] == 'ed_es_timing' for c in result['candidates']))
        low = select_beats(range(5), [1, 2, 1, 2, 1], 10, self.settings(min_prominence=2))
        self.assertTrue(all(c['reason'] == 'below_prominence' for c in low['candidates']))

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            select_beats([1, 1], [1, 2], 10)
        with self.assertRaises(ValueError):
            select_beats([1], [1], 10, {'min_ed_es_seconds': 2, 'max_ed_es_seconds': 1})


if __name__ == '__main__':
    unittest.main()
