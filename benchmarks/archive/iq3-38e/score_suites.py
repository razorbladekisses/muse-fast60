"""Run the model's own unit tests separately from the independent algorithm checks."""
import argparse
import ast
import csv
import json
from pathlib import Path
import re

from coding import digest
from score_coding import FENCE, Runner


def tests_in_answer(runner, task, text):
    blocks = FENCE.findall(text) or [text]
    modules = ("toposort", "topological_sort") if task == "toposort" else ("lru_cache", "lru")
    source = blocks[0]
    files = {}
    test = next((b for b in blocks[1:] if "TestCase" in b or "def test_" in b), None)
    if test:
        for module in modules:
            files[module + ".py"] = source
    else:
        test = source
    try:
        tree = ast.parse(test)
    except (ValueError, RecursionError, SyntaxError):
        return {"outcome": "syntax"}
    unit = any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in ast.walk(tree))
    if unit and not re.search(r"\bunittest\.main\s*\(", test):
        test += "\nif __name__ == '__main__':\n    import unittest\n    unittest.main()\n"
    files["run.py"] = test
    status, log = runner.invoke(files, task)
    summary = log.decode(errors="replace")
    counts = re.findall(r"(?m)^Ran (\d+) tests? in ", summary)
    if counts:
        n = int(counts[-1])
        failures = {k: int(v) for k, v in re.findall(
            r"(failures|errors|skipped|expected failures|unexpected successes)=(\d+)", summary)}
        missed = sum(failures.values())
        outcome = "pass" if status == "ok" and n and not missed and re.search(r"(?m)^OK\s*$", summary) else "fail"
        return dict(kind="unittest", outcome=outcome, total=n, passed=n-missed, **{
            key: failures.get(key, 0) for key in ("failures", "errors", "skipped")})
    if not unit and any(isinstance(n, ast.Assert) for n in ast.walk(tree)):
        # One assertion script counts as a single suite. Never infer an assertion count.
        passed = status == "ok" and "test" in summary.lower() and "pass" in summary.lower()
        result = "pass" if passed else ("fail" if status == "assertion" else "unconfirmed")
        return dict(kind="assertions", outcome=result)
    return dict(outcome=status if status != "ok" else "unconfirmed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", nargs=2, type=Path, help="38d and 38e chat runs, in that order")
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("Run without -O")
    runner = Runner(args.runtime)
    rows = []
    for profile, root in zip(("38d", "38e"), args.folders):
        for seed in (42, 43, 44):
            folder = root / str(seed)
            report = json.loads((folder / "report.json").read_bytes())
            assert report["profile"] == profile
            for task in ("lru", "toposort"):
                text = (folder / (task + ".txt")).read_text(encoding="utf8")
                assert digest(text) == report["results"][task]["visible_hash"]
                q = tests_in_answer(runner, task, text)
                print(profile, seed, task, q, flush=True)
                rows.append(dict(profile=profile, seed=seed, task=task, answer_sha256=digest(text), **q))
    fields = ["profile", "seed", "task", "kind", "outcome", "total", "passed",
              "failures", "errors", "skipped", "answer_sha256"]
    with args.out.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
