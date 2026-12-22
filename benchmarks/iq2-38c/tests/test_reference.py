"""Reference checks for portable attention page selection and mask compaction."""

import math
import unittest

PAGE = 256


def select(masses, width, keep, sinks, recent):
    def rank(page):
        if page < sinks or page >= width - recent:
            return math.inf, page
        mass = masses[page] if page < len(masses) else 0
        return (mass if math.isfinite(mass) and mass > 0 else 0), page

    return sorted(sorted(range(width), key=rank, reverse=True)[:keep])


def gather(rows, indices):
    return [item for page in indices for item in rows[page * PAGE : (page + 1) * PAGE]]


class PortableReference(unittest.TestCase):
    def test_strong_evidence_and_required_pages(self):
        masses = [0] * 1024
        masses[9] = 0.7
        masses[17] = 0.5
        masses[998] = 0.4
        masses[10] = math.nan
        masses[51] = math.inf
        self.assertEqual(select(masses, 1024, 7, 2, 3), [0, 1, 9, 17, 1021, 1022, 1023])

    def test_new_rows_and_no_observation_for_new_pages(self):
        self.assertEqual(select([0, 0, 0.2, 0.2], 11, 6, 1, 2), [0, 2, 3, 8, 9, 10])

    def test_physical_order_and_causal_mask(self):
        pages = [0, 1, 3]
        width = 4 * PAGE
        keys = list(range(width))
        rows = gather(keys, pages)
        for pos in (width - 5, width - 4, width - 3):
            mask = [0.0 if row <= pos else -math.inf for row in keys]
            gathered = gather(mask, pages)
            self.assertEqual(len(gathered), PAGE * 3)
            self.assertEqual(gathered, [mask[row] for row in rows])
            self.assertIn(pos, rows)
            self.assertTrue(all(m == -math.inf for row, m in zip(rows, gathered) if row > pos))


if __name__ == "__main__":
    unittest.main()
