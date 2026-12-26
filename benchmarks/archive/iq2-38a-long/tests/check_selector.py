"""CPU reference checks for the Muse sparse selector."""

import math
import random
import struct
import unittest


def as_words(payload):
    return struct.unpack("<" + "H" * (len(payload) // 2), payload)


def q4_component(words, lane):
    return ((words[lane % 16 // 2] >> (8 * (lane & 1) + 4 * (lane // 16))) & 15) - 8


def q8_component(words, lane):
    value = (words[lane // 2] >> (8 * (lane & 1))) & 255
    return value - 256 if value > 127 else value


def score_key(score, page):
    bits = struct.unpack("<I", struct.pack("<f", score))[0]
    ordered = bits ^ (0xFFFFFFFF if bits & 0x80000000 else 0x80000000)
    return (ordered << 32) | page


def select_reference(scores, take, recent, sinks):
    n_pages = len(scores)
    keys = [
        (0xFFFFFFFF << 32) | page if page < sinks or page >= n_pages - recent
        else score_key(score, page)
        for page, score in enumerate(scores)
    ]
    return sorted(key & 0xFFFFFFFF for key in sorted(keys, reverse=True)[:take])


class SelectorTest(unittest.TestCase):
    def test_decode_quantized_rows(self):
        rng = random.Random(17)
        for _ in range(100):
            q4 = [rng.randint(-8, 7) for _ in range(32)]
            q8 = [rng.randint(-128, 127) for _ in range(32)]
            payload_q4 = bytes((q4[i] + 8) | ((q4[i + 16] + 8) << 4) for i in range(16))
            payload_q8 = struct.pack("<32b", *q8)
            self.assertEqual(q4, [q4_component(as_words(payload_q4), i) for i in range(32)])
            self.assertEqual(q8, [q8_component(as_words(payload_q8), i) for i in range(32)])

    def test_quest_upper_bound(self):
        rng = random.Random(286)
        q = [rng.gauss(0, 2) for _ in range(128)]
        for _ in range(50):
            keys = [[rng.gauss(0, 1) for _ in range(128)] for _ in range(256)]
            bounds = [(min(column), max(column)) for column in zip(*keys)]
            upper = sum(
                q_dim * (lo + hi) / 2 + abs(q_dim) * (hi - lo) / 2
                for q_dim, (lo, hi) in zip(q, bounds)
            )
            exact = max(sum(x * y for x, y in zip(q, key)) for key in keys)
            self.assertGreaterEqual(upper, exact)

    def test_order_with_forced_recent_and_sink_pages(self):
        rng = random.Random(418)
        for width in (1024, 2048, 4096):
            scores = [float(rng.randint(-4, 4)) for _ in range(width)]
            scores[23] = math.inf
            scores[29] = -math.inf
            recent, sinks, take = 14, 3, width // 8
            got = select_reference(scores, take, recent, sinks)
            forced = set(range(sinks)) | set(range(width - recent, width))
            by_score = sorted(range(sinks, width - recent), key=lambda i: (scores[i], i), reverse=True)
            self.assertEqual(got, sorted(forced.union(by_score[:take - len(forced)])))

    def test_dirty_page_ranges(self):
        rng = random.Random(445)
        for page_rows in (64, 128, 256):
            for _ in range(100):
                n_pages = rng.randint(3, 64)
                first = rng.randint(0, n_pages * page_rows - 1)
                count = rng.randint(1, n_pages * page_rows - first)
                begin = first // page_rows
                end = (first + count + page_rows - 1) // page_rows
                self.assertEqual(
                    set(range(begin, end)), {row // page_rows for row in range(first, first + count)}
                )

    def test_distinct_pages_in_history(self):
        for size in (260, 1024, 2048, 4096):
            sinks, recent, keep = 16, 32, 128
            intervals = [(-1.0, 1.0)] * size
            intervals[0] = (-20.0, 20.0)
            intervals[-1] = (-20.0, 20.0)
            intervals[50] = (-3.0, 1.0)
            intervals[100] = (-1.0, 2.0)
            def novelty(i):
                lo, hi = intervals[i]
                near = [intervals[j] for j in (i-1, i+1) if sinks <= j < size - recent]
                left, right = min(x[0] for x in near), max(x[1] for x in near)
                a, b = max(left-lo, 0), max(hi-right, 0)
                return (a*a+b*b) / max(1e-5, right-left+a+b)**2

            historical = range(sinks, size-recent)
            rank = sorted(historical, key=lambda i: (novelty(i), i), reverse=True)
            self.assertEqual(rank[:2], [50, 100])
            scores = [float(i) for i in range(size)]
            for i in rank[:16]:
                scores[i] = math.inf
            got = select_reference(scores, keep, recent, sinks)
            self.assertEqual(len(set(got)), keep)
            self.assertTrue(set(rank[:16]).issubset(got))
            self.assertEqual(got[:sinks], list(range(sinks)))
            self.assertEqual(got[-recent:], list(range(size-recent, size)))

    def test_sharing_reserves_a_subset_without_freezing_query_choices(self):
        rng = random.Random(83)
        for n in (255, 1024, 1025, 2048, 2049, 4096):
            sinks, recent, keep = 16, 32, 128
            historical = range(sinks, n-recent)
            reserve = set(rng.sample(historical, 24))
            words = [0] * 128
            for page in reserve:
                words[page // 32] |= 1 << (page % 32)
            choices = set()
            for _ in range(13):
                priority = [math.inf if words[i//32] >> (i%32) & 1 else rng.random() for i in range(n)]
                ids = select_reference(priority, keep, recent, sinks)
                self.assertEqual(len(ids), keep)
                self.assertTrue(reserve.issubset(ids))
                self.assertTrue(all(i < n for i in ids))
                choices.add(tuple(ids))
            self.assertEqual(len(choices), 13)


if __name__ == "__main__":
    unittest.main()
