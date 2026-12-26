import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import benchmark
import heldout
import paired


class HeldoutTests(unittest.TestCase):
    def test_score_ignores_reasoning(self):
        case = heldout.Case("two", [], ("ABC-1234", "XYZ-0050"), ())
        raw = "to=self<|message|>ABC-9999 XYZ-0050<|eot|><|start|>assistant to=user<|message|>ABC-1234\nXYZ-0050<|eot|>"
        self.assertTrue(heldout.score(case, raw)["exact"])
        result = heldout.score(case, "ABC-1234\nXYZ-0050\nextra")
        self.assertEqual(result["matches"], 2)
        self.assertFalse(result["exact"])
        result = heldout.score(case, "to=self<|message|>ABC-1234\nXYZ-0050<|eot|>")
        self.assertFalse(result["final"])

    def test_evidence_requires_unique_aligned_token_match(self):
        pack = heldout._pack
        needle = pack([3570, 23])
        self.assertEqual(heldout._evidence_offset(pack([1, 3570, 23, 12]), needle), 1)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            heldout._evidence_offset(pack([3570, 23, 1, 3570, 23]), needle)
        with self.assertRaisesRegex(ValueError, "missing"):
            heldout._evidence_offset(b"x" + needle, needle)

    def test_rejects_different_prefix(self):
        original = [2] * heldout.WIDTH
        wrong_prefix = [1] * heldout.PREFIX_ROWS
        with self.assertRaisesRegex(ValueError, "prefix"):
            heldout.build_cases(None, wrong_prefix, original)

    def test_reasoning_requires_final_answer(self):
        case = heldout.Case("reason-example", [], ("33",), ())
        self.assertFalse(heldout.score(case, "33")["exact"])
        self.assertTrue(
            heldout.score(case, "to=self<|message|>44<|eot|><|start|>assistant to=user<|message|>33")["exact"]
        )

    def test_date_pinned_only_in_template(self):
        def response(route, body):
            return dict(prompt=body)

        f = paired.fixed_template(response)
        text = "Model\nCurrent date: 2027-01-02.\nUser\nCurrent date: 2027-03-04."
        out = f("apply-template", text)["prompt"]
        self.assertEqual(out, "Model\nCurrent date: 2026-12-20.\nUser\nCurrent date: 2027-03-04.")
        self.assertEqual(f("tokenize", text)["prompt"], text)
        with self.assertRaises(ValueError):
            f("apply-template", "missing")

    def test_bad_restore(self):
        def req(route, data):
            return {"timings": dict(cache_n=1, prompt_n=2, predicted_n=2)}

        with self.assertRaises(ValueError):
            paired.ask(req, [1, 2, 3], 5, 2)
        self.assertEqual(paired.ask(req, [1, 2, 3], 5, 1)["timings"]["cache_n"], 1)

    def test_cache_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / paired.INV
            path.write_bytes(b"placeholder")
            meta = benchmark.manifest(path, "38b", {"llama.dll": "0" * 64})
            side = path.with_suffix(".bin.json")
            benchmark.save(side, meta)
            self.assertEqual(benchmark.validate_cache(path), meta)
            path.write_bytes(b"different!!")
            with self.assertRaises(ValueError):
                benchmark.validate_cache(path)
            path.write_bytes(b"placeholder")
            meta["layout"]["global_kv"] = "q8_0"
            side.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                benchmark.validate_cache(path)


if __name__ == "__main__":
    unittest.main()
