"""Ensure new questions cannot accidentally send the grading key with the prompt."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_questions


def encode(text):
    return list(text.encode())


def request(route, body):
    assert route == "tokenize" and not body["parse_special"] and not body["add_special"]
    return {"tokens": encode(body["content"])}


class AuditPrompts(unittest.TestCase):
    def setUp(self):
        self.ref = SimpleNamespace(QUESTIONS=range(4))
        self.cases = []
        for n in range(4):
            reasoning = bool(n % 2)
            text = "Prior question " + str(n)
            self.cases.append(
                (
                    str(n),
                    text,
                    "secret",
                    reasoning,
                    "citation",
                    encode("Question\n" + text) + [256 + int(reasoning)],
                )
            )

    def test_only_questions_and_expected_envelopes(self):
        out = audit_questions.extend(request, self.ref, self.cases)
        self.assertEqual(len({case[0] for case in out}), 10)
        self.assertEqual(sum(row[3] for row in out), 4)
        for name, text, expected, reasoning, evidence, ids in out:
            self.assertTrue(name.startswith("audit-") and expected and evidence)
            self.assertEqual(ids, encode("Question\n" + text) + [256 + int(reasoning)])

    def test_inconsistent_template_fails(self):
        self.cases[-1][-1][-1] = 999
        with self.assertRaises(ValueError):
            audit_questions.extend(request, self.ref, self.cases)

    def test_missing_template_fails(self):
        with self.assertRaises(ValueError):
            audit_questions.extend(request, self.ref, self.cases[:-1])
