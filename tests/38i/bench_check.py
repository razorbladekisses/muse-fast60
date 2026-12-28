"""Offline tests for restoration, answer classification and paired timing."""
import csv
import io
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/iq3-38i"))
from bench import run_one, save
from report import report
from suite import PREFIX, code_check


class ReplayContract(unittest.TestCase):
    def test_safe_code_checks(self):
        good = "def merge_intervals(x):\n    return x\nassert merge_intervals([]) == []"
        self.assertTrue(all(code_check("intervals", "\x60\x60\x60python\n" + good + "\n\x60\x60\x60").values()))
        self.assertFalse(code_check("lru", good)["api"])
        self.assertFalse(code_check("toposort", "def build_order(g")["syntax"])
        self.assertFalse(code_check("stream", "")["syntax"])

    def test_cache_and_stop_guards(self):
        fixture = SimpleNamespace(label="example", prefix=[1, 2, 3], n=3, size=100,
                                  snapshot=Path("test.bin"), inputs=lambda *args: [4, 5])
        opts = SimpleNamespace(probe=0)
        stats = {"n_read": 100, "n_restored": 3}
        timing = dict(cache_n=3, prompt_n=2, prompt_ms=9, predicted_n=5, predicted_ms=100, predicted_per_second=40)
        result = dict(timings=timing, truncated=False, stop_type="limit", stop=True, content="pass")
        calls = []

        def api(endpoint, body):
            calls.append(endpoint)
            if endpoint == "slots/0?action=restore":
                return stats
            self.assertEqual(endpoint, "completion")
            self.assertEqual(body["prompt"], [1, 2, 3, 4, 5])
            self.assertEqual(body["n_predict"], 7808)
            self.assertEqual(body["temperature"], 0)
            return result
        self.assertFalse(run_one(api, fixture, "lru", opts)["complete"])
        result["stop_type"] = "eos"
        self.assertTrue(run_one(api, fixture, "lru", opts)["complete"])
        self.assertEqual(calls, ["slots/0?action=restore", "completion"] * 2)
        for mapping, key, bad in [(stats, "n_read", 99), (stats, "n_restored", 2),
                                  (timing, "cache_n", 1), (timing, "prompt_n", 8),
                                  (result, "truncated", True)]:
            good = mapping[key]
            mapping[key] = bad
            with self.assertRaises(ValueError):
                run_one(api, fixture, "lru", opts)
            mapping[key] = good

    def test_weighting_and_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(validate=False, probe=0, only=None)
            save(root / "plan.json", plan)
            for profile in ("38i", "38f-fastpp"):
                folder = root / "run1" / profile / "262k"
                folder.mkdir(parents=True)
                for task, count, ms in [("lru", 901, 9000), ("intervals", 51, 1000), ("stream", 901, 5000)]:
                    t = dict(cache_n=PREFIX["262k"], predicted_n=count, predicted_ms=ms,
                             predicted_per_second=(count - 1) * 1000 / ms)
                    save(folder / (task + ".json"), dict(profile=profile, repeat=1, context="262k", task=task,
                        timings=t, suffix=[1, 3], check=dict(syntax=True, api=True, tests=True),
                        complete=task != "stream" or profile == "38f-fastpp", **plan))
            out = io.StringIO()
            report(root, out)
            rows = list(csv.DictReader(io.StringIO(out.getvalue())))
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["python_complete"], "2")
                self.assertEqual(float(row["decode_tps"]), 95.)
                self.assertEqual(row["stream"], "")


if __name__ == "__main__":
    unittest.main()
