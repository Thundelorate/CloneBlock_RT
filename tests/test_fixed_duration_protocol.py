import unittest

import numpy as np

from src.metrics.fixed_duration_protocol import (
    FragmentSelection,
    contiguous_block_starts,
    random_fragment_selections,
    validate_grid,
)


class FixedDurationProtocolTest(unittest.TestCase):
    def setUp(self):
        self.starts = np.arange(80, dtype=float)
        self.ends = self.starts + 1.0

    def test_grid_requires_exact_fragment_duration(self):
        self.assertEqual(validate_grid(16, 4), 4)
        with self.assertRaises(ValueError):
            validate_grid(16, 3)
        with self.assertRaises(ValueError):
            validate_grid(0, 1)

    def test_contiguous_candidates_reject_timeline_gap(self):
        starts = [0.0, 1.0, 3.0, 4.0]
        ends = [1.0, 2.0, 4.0, 5.0]
        np.testing.assert_array_equal(contiguous_block_starts(starts, ends, 2), [0, 2])

    def test_one_fragment_is_one_contiguous_block(self):
        selections = random_fragment_selections(
            self.starts, self.ends, 16, 1, 10, 42, "p1", "s1"
        )
        for selection in selections:
            self.assertEqual(selection.fragment_count, 1)
            self.assertEqual(len(selection.blocks), 1)
            self.assertEqual(selection.blocks[0][1] - selection.blocks[0][0], 16)
            self.assertEqual(len(selection.indices), 16)
            np.testing.assert_array_equal(np.diff(selection.indices), np.ones(15))

    def test_many_fragments_preserve_duration_and_gap(self):
        selections = random_fragment_selections(
            self.starts,
            self.ends,
            total_windows=16,
            fragment_count=4,
            repeats=25,
            seed=42,
            min_gap_windows=1,
        )
        for selection in selections:
            self.assertIsInstance(selection, FragmentSelection)
            self.assertEqual(selection.fragment_windows, 4)
            self.assertEqual(len(selection.indices), 16)
            self.assertEqual(len(np.unique(selection.indices)), 16)
            for (left_start, left_stop), (right_start, _) in zip(
                selection.blocks, selection.blocks[1:]
            ):
                self.assertGreaterEqual(right_start - left_stop, 1)

    def test_sixteen_one_second_fragments_fit_eighty_second_call(self):
        selections = random_fragment_selections(
            self.starts, self.ends, 16, 16, 5, 42, "p1", "s1"
        )
        for selection in selections:
            self.assertEqual(selection.fragment_windows, 1)
            self.assertEqual(len(selection.blocks), 16)
            self.assertTrue(np.all(np.diff(selection.indices) >= 2))

    def test_sampling_is_deterministic_and_seeded(self):
        args = (self.starts, self.ends, 8, 4, 12, 42, "p1", "s1")
        first = random_fragment_selections(*args)
        second = random_fragment_selections(*args)
        different = random_fragment_selections(
            self.starts, self.ends, 8, 4, 12, 43, "p1", "s1"
        )
        self.assertEqual(first, second)
        self.assertNotEqual(first, different)

    def test_impossible_gap_fails_cleanly(self):
        with self.assertRaises(ValueError):
            random_fragment_selections(
                np.arange(4, dtype=float),
                np.arange(1, 5, dtype=float),
                total_windows=4,
                fragment_count=4,
                repeats=1,
                seed=42,
                min_gap_windows=1,
                max_attempts_per_repeat=20,
            )


if __name__ == "__main__":
    unittest.main()
