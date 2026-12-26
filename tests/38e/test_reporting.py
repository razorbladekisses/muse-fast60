"""CPU-only regressions for the 38e benchmark harness."""
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/archive/iq3-38e"))
import bench
import coding
import inventory38e as inventory
import quality
from turn import visible


class ReportingTests(unittest.TestCase):
    def test_verified_reuse(self):
        settings = {"test": "default"}
        saved = dict(creator="38d", sha256=inventory.STATE_DIGEST, draft_sha256="compact",
                     layout={"context": 1048576}, libraries={"engine": "v1"})
        reader = dict(saved, creator="38e", draft_sha256="selective",
                      libraries={"engine": "v2"}, settings=settings)
        self.assertIs(inventory.bind_snapshot(saved, saved, {}), saved)
        with self.assertRaises(ValueError):
            inventory.bind_snapshot(saved, reader, settings)
        keys = {inventory.digest(c) for c in (saved, reader)}
        with patch.object(inventory, "MANIFESTS", keys), patch.object(
                inventory, "SETTINGS", {"38e": inventory.digest(settings)}):
            mapped = inventory.bind_snapshot(saved, reader, settings)
            run = {"profile": "38e", "binaries": reader["libraries"]}
            self.assertEqual(inventory.reader_draft(mapped, run), "selective")
            self.assertEqual(mapped["creator"], "38d")
            self.assertNotIn("reader", saved)
            for field in ("sha256", "draft_sha256", "layout", "libraries", "creator"):
                with self.assertRaises(ValueError):
                    inventory.bind_snapshot(saved, {**reader, field: "other"}, settings)
                with self.assertRaises(ValueError):
                    inventory.bind_snapshot({**saved, field: "other"}, reader, settings)
            with self.assertRaises(ValueError):
                inventory.bind_snapshot(saved, reader, {"test": "changed"})

    def test_recipient_and_prefix(self):
        paired = bench.prior.paired
        # Only the turn and inventory question are tokenized here. Exact token
        # IDs for real inputs are checked separately by the live harness.
        vocab = {}

        def encode(text):
            return [vocab.setdefault(w, len(vocab)+1) for w in re.findall(r"\S+", text)]

        def request(route, data):
            self.assertEqual(route, "tokenize")
            self.assertTrue(data["parse_special"])
            return {"tokens": encode(data["content"])}

        tail = encode(paired.heldout.OLD_QUESTION)
        prefix = [0] * (paired.WIDTH-len(tail)) + tail
        codes = ["ABC-1234", "BCD-2345", "CDE-3456"]
        direct = list(paired.speed_prompts(request, prefix, codes))
        opened = list(paired.speed_prompts(request, prefix, codes, open_turn=True))
        self.assertEqual(len(opened), 2)
        for (name, ids, limit), (tag, other, cap) in zip(direct, opened):
            self.assertEqual((tag, cap), (name, limit))
            self.assertEqual(len(ids), len(other))
            self.assertEqual(other[:-128], prefix[:-128])
            self.assertEqual(ids[:-128], prefix[:-128])
            self.assertEqual([i for i in ids[:-1] if i], [i for i in other if i])

    def test_visible_answer(self):
        raw = " to=self<|message|>internal<|eot|><|start|>assistant to=user<|message|>visible<|eot|>"
        self.assertEqual(visible(raw, True), ("visible", "reasoned"))
        self.assertEqual(visible(raw, False), ("visible", "restarted"))
        self.assertEqual(visible(" to=user<|message|>x", True), ("x", "immediate"))
        self.assertEqual(visible("value", False), ("value", "direct"))
        for opened in (True, False):
            self.assertEqual(visible(" to=self<|message|>unfinished", opened), ("", "no_final"))

    def test_zero_capacity(self):
        class Empty:
            def __init__(self, n):
                pass

            def get(self, k):
                return None

            def put(self, k, v):
                pass

            def delete(self, k):
                return False

        class Invalid(Empty):
            def get(self, k):
                return 3

        class Rejects(Empty):
            def __init__(self, n):
                if not n:
                    raise ValueError()

        self.assertTrue(quality.test_cache(Empty)["zero_capacity"])
        self.assertTrue(quality.test_cache(Rejects)["zero_capacity"])
        self.assertFalse(quality.test_cache(Invalid)["zero_capacity"])

    def test_coding_budget(self):
        def request(route, body):
            self.assertEqual(body["reasoning_budget_tokens"], 1024)
            self.assertNotIn("reasoning_budget", body)
            self.assertEqual(body["reasoning_effort"], "high")
            self.assertEqual(body["max_tokens"], 4096)
            return {"choices": [{"message": {"content": "abc"}, "finish_reason": "stop"}],
                    "timings": {"cache_n": 0}}

        with TemporaryDirectory() as tmp:
            results = {}
            coding.ask(request, results.__setitem__, Path(tmp), {1: {"prompt": "test"}})
            self.assertEqual(results["case-1"]["seed"], 170001)


if __name__ == "__main__":
    unittest.main()
