"""CPU-only checks of the published results and trace alignment."""

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

import analyze as a
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = a.load(RESULTS / "summary.json")
        with (RESULTS / "attention.csv").open(encoding="utf8", newline="") as f:
            cls.rows = list(csv.DictReader(f))

    def test_hashes(self):
        for key, expected in self.summary["sha256"].items():
            self.assertEqual(hashlib.sha256((RESULTS / key).read_bytes()).hexdigest(), expected)
        for profile, results in self.summary["profiles"].items():
            archive = a.load(a.BENCH / "results" / (profile + ".json"))["requests"]
            for name, info in results["requests"].items():
                self.assertTrue(info["exact_replay"])
                self.assertEqual(info["restored"], a.PREFIX)
                self.assertEqual(info["returned"], info["predicted"])
                for field in ("prompt_hash", "response_hash", "output_hash", "stop"):
                    self.assertEqual(info[field], archive[name][field])
                stats = info["validation"]
                self.assertLess(stats["max_lse_error"], 2e-5)
                self.assertEqual(stats["max_raw_error"], 0)
                self.assertEqual(sum(stats["decode_rows"].values()), info["predicted"] - 1)
                self.assertEqual(
                    stats["checked_head_rows"],
                    (a.WIDTH + info["predicted"] - 1 + stats["discarded_rows"]) * 13 * 32,
                )
                self.assertLess(stats.get("max_prompt_mass_difference", 0), 2e-6)
        self.assertEqual(self.summary["rounds"], len((RESULTS / "rounds.txt").read_text().splitlines()))

    def test_independent_head_means(self):
        with np.load(RESULTS / "heads.npz", allow_pickle=False) as file:
            x = file["head_mass"]
            pages = file["page_counts"]
            full = file["full_counts"]
        self.assertEqual(x.shape, (len(self.rows), 13, 32, 2, 5))
        self.assertTrue(np.all(np.isfinite(x)) and np.all((x >= 0) & (x <= 1.00001)))
        self.assertTrue(np.all(x[..., 2] <= x[..., 0] + 1e-6))
        self.assertTrue(np.all(x[..., 0] <= x[..., 4] + 1e-6))
        for i, row in enumerate(self.rows):
            self.assertEqual(int(row["row"]), i)
            self.assertTrue(np.all((pages[i] >= 0) & (pages[i] <= int(row["queries"]))))
            self.assertEqual(pages[i, :, 0].sum(), int(row["number_start_visible"]))
            self.assertEqual(pages[i, :, 1].sum(), int(row["code_visible"]))
            self.assertEqual(full[i].sum(), int(row["full"]))
            self.assertFalse(np.any(x[i, pages[i, :, 1] == 0, :, 0, 2]))
            mean = 100 * x[i].mean(axis=(0, 1), dtype=np.float64)
            for j, col in enumerate(a.FIELDS):
                for k, prefix in enumerate(("", "rescore_")):
                    self.assertAlmostEqual(float(row[prefix + col + "_pct"]), mean[k, j], delta=2e-5)

    def test_controls(self):
        b, c = [self.summary["profiles"][v]["dense_control"]["requests"] for v in ("38b", "38c")]
        self.assertEqual(set(b), set(a.CASES))
        for name in b:
            self.assertEqual(b[name]["output_hash"], c[name]["output_hash"])
            self.assertEqual(b[name]["codes"], c[name]["codes"])
        self.assertEqual(b["reason-credentials_reverse"]["codes"], ["XZX-4348", "UEQ-5093"])
        self.assertEqual(b["reason-three_depots"]["codes"], ["NQG-2313", "STF-5750", "YNT-9792"])
        self.assertEqual(b["reason-indirect_depot"]["codes"], ["QQE-5344"])
        trials = self.summary["single_batch"]["trials"]
        for t in trials.values():
            self.assertGreaterEqual(t["prefix_tokens_matching"], t["first_code_index"])
            self.assertLessEqual(t["generated_before_batch"], t["first_code_index"])
            self.assertLess(t["first_code_index"], t["generated_before_batch"] + t["batch_width"])
        r = self.summary["refresh_controls"]
        self.assertEqual(r["64"]["output_hash"], trials["11700"]["control"]["output_hash"])
        self.assertEqual(r["64"]["full_batches_after_warmup"], [64])
        self.assertTrue(r["64"]["prefix_matches"]["65"])
        self.assertFalse(r["64"]["prefix_matches"]["66"])
        self.assertEqual(r["64"]["codes"], ["QQE-5344"])
        self.assertEqual(trials["1875"]["control"]["stop"], "limit")
        for n in ("56", "66", "128"):
            self.assertEqual(r[n]["codes"], ["CKF-8770"])


class Alignment(unittest.TestCase):
    @staticmethod
    def make_batches():
        def layer(n):
            # One watched record and a distinct mass per proposal.
            data = np.zeros((n, 32, 16), dtype=np.float32)
            data[:, :, 0] = 1
            data[:, :, 6:] = np.arange(n)[:, None, None] / 100
            return np.arange(1024, dtype=np.int32), data

        return [
            ((1, rem, g, n, i, 1024), [layer(n)] * 13)
            for i, (rem, g, n) in enumerate([(128, 0, 64), (64, 0, 64), (-1, 1, 8)], 1)
        ]

    def test_acceptance_alignment(self):
        # A rejected branch with row index 1 must never be counted.
        masses, _, _, _, stats = a.align(
            self.make_batches(), {(1, 1): (8, [0, 2, 5, 6])}, dict(predicted=4), [dict(begin=12, end=27)]
        )
        np.testing.assert_allclose(masses[127:, 0, 0, 0, 0, 0], [0.63, 0, 0.02, 0.05])
        self.assertEqual(stats["discarded_rows"], 5)
        self.assertEqual(stats["nonlinear_rows"], 2)
        self.assertEqual(
            dict(
                a.views(
                    dict(question=[65, 126], predicted=4),
                    dict(first=[1, 3], final=[2, 4], question_id=[78, 80]),
                )
            )["first_start"],
            slice(128, 129),
        )

    def test_bad_observation_rejected(self):
        for column, value in [(0, 0), (1, 1), (4, 0.3), (5, 1), (6, np.nan)]:
            batch = self.make_batches()
            batch[-1][1][0][1][0, 0, column] = value
            with self.assertRaises(ValueError):
                a.align(batch, {}, dict(predicted=4), [dict(begin=12, end=27)])

    def test_missing_physical_page(self):
        batch = self.make_batches()
        ids, data = batch[-1][1][0]
        batch[-1] = (batch[-1][0], [(ids[1:], data)] * 13)
        with self.assertRaisesRegex(ValueError, "missing code page"):
            a.align(batch, {}, dict(predicted=4), [dict(begin=12, end=27)])

    def test_malformed_branch_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / "log"
            for s in ("0 1 1", "0 8", "2 3"):
                log.write_text("ATTN_BRANCH 4 8 8 " + s, encoding="ascii")
                with self.assertRaises(ValueError):
                    a.paths(log)


if __name__ == "__main__":
    unittest.main()
