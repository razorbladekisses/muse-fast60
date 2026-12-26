"""Offline checks for the retrieval scorer and continuation requests."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budgets import compare, verdict

SAMPLE = ["ABC-1245", "XQK-7002", "WYZ-3158"]
LINES = "\n".join(SAMPLE)
FINAL = " to=user<|message|>"
EOT = "<|eot|>"


class ScoringTests(unittest.TestCase):
    def test_fixed_followups_branch_and_retain_query(self):
        from followup import visible_turns, LRU
        n = 262144
        original = list(range(n))
        response = [91, 92, 93]
        calls = []

        def request(route, body):
            if route == "tokenize":
                if body["content"] == EOT:
                    return {"tokens": [999]}
                return {"tokens": [881 if LRU in body["content"] else 880, 882]}
            self.assertEqual(route, "completion")
            ids = body["prompt"]
            self.assertEqual(len(ids), n)
            self.assertEqual(ids[:n-134], original[:n-134])
            self.assertEqual(ids[n-134:-6], original[-128:])
            self.assertEqual(ids[-6:-2], response + [999])
            calls.append(ids[-2])
            return {"content": "pass", "stop_type": "eos", "tokens": [101, 102],
                    "timings": {"predicted_n": 2, "prompt_n": 134, "cache_n": n-134}}

        out = visible_turns(request, original, response, fixed=True)
        self.assertEqual(calls, [880, 881])
        self.assertTrue(out["python"]["syntax_ok"])
        self.assertEqual(len(original), n)
        self.assertEqual(response, [91, 92, 93])

    def test_final_channel_only(self):
        hidden = " to=self<|message|>" + LINES
        self.assertFalse(verdict(hidden, SAMPLE)["final"])
        self.assertEqual(verdict(hidden + FINAL + "unknown", SAMPLE)["matches"], 0)
        self.assertTrue(verdict(hidden + FINAL + LINES + EOT, SAMPLE)["exact"])
        self.assertTrue(verdict(LINES + EOT, SAMPLE, direct=True)["exact"])

    def test_order_and_format_are_separate(self):
        self.assertEqual(verdict(FINAL + LINES.replace("\n", " "), SAMPLE)["matches"], 3)
        self.assertFalse(verdict(FINAL + LINES.replace("\n", " "), SAMPLE)["exact"])
        self.assertFalse(verdict(FINAL + "\n".join(reversed(SAMPLE)), SAMPLE)["ordered"])
        self.assertEqual(verdict(FINAL + (SAMPLE[0] + "\n") * 3, SAMPLE)["matches"], 1)
        self.assertEqual(verdict(FINAL + "ZABC-1245 XQK-70021 WYZ-3158V", SAMPLE)["matches"], 0)

    def test_continuation(self):
        prompt = list(range(10240))
        answer_ids = [731, 17, 599] * 64
        calls = []

        def request(route, fields):
            if route == "tokenize":
                self.assertEqual(fields["content"], FINAL)
                self.assertTrue(fields["parse_special"])
                return {"tokens": [501, 65]}
            self.assertEqual(route, "completion")
            self.assertTrue(fields["cache_prompt"])
            tokens = fields["prompt"]
            self.assertEqual(tokens[:len(prompt)], prompt)
            direct = fields["n_predict"] == 192
            self.assertEqual(tokens[len(prompt):], [501, 65] if direct else answer_ids)
            calls.append(fields["n_predict"])
            timings = dict(cache_n=10112, prompt_n=len(tokens)-10112, predicted_n=15)
            return dict(tokens=[19]*15, timings=timings, stop_type="eos",
                        content=("" if direct else FINAL) + LINES + EOT)

        limited = compare(request, prompt, "", answer_ids, "limit", SAMPLE)
        self.assertTrue(limited["extended"]["exact"] and limited["direct"]["exact"])
        self.assertEqual(limited["extended"]["generated"], 207)
        finished = compare(request, prompt, FINAL + LINES + EOT, [97]*95, "eos", SAMPLE)
        self.assertEqual(finished["extended"]["added"], 0)
        self.assertEqual(finished["extended"]["generated"], 95)
        self.assertEqual(calls, [192, 2048-192, 192])

    def test_rejects_full_recomputation(self):
        def request(route, fields):
            if route == "tokenize":
                return {"tokens": [31]}
            return dict(tokens=[1], timings=dict(cache_n=0, prompt_n=len(fields["prompt"]), predicted_n=1))
        with self.assertRaisesRegex(AssertionError, "recomputation"):
            compare(request, [11]*9000, "", [33]*192, "limit", SAMPLE)


if __name__ == "__main__":
    unittest.main()

