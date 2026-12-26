import csv
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare


class Comparison(unittest.TestCase):
    def setUp(self):
        self.left = compare.load(compare.DATA, "38b")["requests"]
        self.right = compare.load(compare.DATA, "38c")["requests"]

    def csv(self):
        return list(csv.DictReader(io.StringIO(compare.table([("installed", self.left, self.right)]))))

    def test_lengths_and_fields(self):
        rows = {row["task"]: row for row in self.csv()}
        self.assertEqual(len(rows), 27)
        self.assertEqual(rows["long_list1"]["candidate_matched"], "10")
        self.assertEqual(rows["long_list1"]["scored_fields"], "12")
        self.assertEqual(rows["named"]["control_exact"], "True")
        self.assertEqual(rows["python"]["candidate_matched"], "")
        self.assertGreater(float(rows["python"]["candidate_over_control_tps"]), 2)

    def test_bad_pairs(self):
        for k, v in [("limit", 1), ("prompt_hash", "bad"), ("tokens", 0)]:
            with self.subTest(k=k):
                row = self.right["python"]
                old = row[k]
                row[k] = v
                with self.assertRaises(ValueError):
                    self.csv()
                row[k] = old
        del self.left["prose"]
        with self.assertRaises(ValueError):
            self.csv()

    def test_wrong_cache(self):
        self.right["named"]["restore"]["n_restored"] = 0
        with self.assertRaises(ValueError):
            self.csv()
