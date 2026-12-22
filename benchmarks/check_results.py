"""Offline checks for the benchmark index and IQ2 comparison tables."""
import csv
import json
import math
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pooled(rows):
    return 1000 * sum(int(r["output_tokens"]) - 1 for r in rows) / sum(float(r["decode_ms"]) for r in rows)


def audit_files():
    linked = set()
    for doc in [ROOT.parent / "README.md", *ROOT.rglob("*.md")]:
        for link in re.findall(r"\]\(([^()\s]+)\)", doc.read_text(encoding="utf8")):
            path = link.split("#")[0]
            if path and "://" not in path:
                target = (doc.parent / path).resolve()
                assert target.exists(), (doc, path)
                linked.add(target)
    count = 0
    for f in ROOT.rglob("*"):
        if f.suffix not in {".csv", ".json", ".npz", ".html", ".txt"}:
            continue
        assert f.resolve() in linked, f
        count += 1
        if f.suffix == ".csv":
            with f.open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.reader(stream)
                header = next(rows)
                assert len(set(header)) == len(header) and all(len(row) == len(header) for row in rows), f
        if f.suffix == ".json":
            json.loads(f.read_bytes())
    print(count, "linked data files")


def check_decode():
    records = read_csv("iq2-decode/python-262k.csv")
    assert len(records) == 6
    for task in ("python0", "python1", "python2"):
        pair = [r for r in records if r["task"] == task]
        assert {r["profile"] for r in pair} == {"38c", "38b"}
        assert len({r["input_sha256"] for r in pair}) == 1
    assert len({r["snapshot_sha256"] for r in records}) == 1
    for r in records:
        assert r["restored"] == r["cached"] == "262016" and r["tail_tokens"] == "128"
        assert r["input_tokens"] == "262144" and r["stop"] == "eos"
        assert r["adaptive_refresh"] == ("1" if r["profile"] == "38c" else "0")
        assert math.isclose(pooled([r]), float(r["tok_s"]), abs_tol=1e-6)
    for tag in ("38c", "38b"):
        print(tag, "262K Python", round(pooled([r for r in records if r["profile"] == tag]), 2))
    empty = read_csv("iq2-decode/empty-cache.csv")
    prompts = json.loads((ROOT / "iq2-decode/prompts.json").read_bytes())
    assert len(empty) == 35
    for tag in sorted({r["profile"] for r in empty}):
        group = [r for r in empty if r["profile"] == tag]
        assert len(group) == len(prompts) and {r["task"] for r in group} == set(prompts)
        for r in group:
            assert r["cached"] == "0" and 1 < int(r["output_tokens"]) <= int(r["limit"])
            assert math.isclose(pooled([r]), float(r["tok_s"]), abs_tol=1e-6)
        code = pooled([r for r in group if r["task"].startswith("python")])
        prose = median(float(r["tok_s"]) for r in group if r["task"].startswith("prose"))
        lru = next(float(r["tok_s"]) for r in group if r["task"] == "lru")
        print(tag, f"empty Python / prose / LRU {code:.2f} {prose:.2f} {lru:.2f}")


def check_quality():
    for f in ROOT.glob("*/*-quality.csv"):
        for row in read_csv(f):
            if row["percent"]:
                score = 100 * int(row["correct_or_matching"]) / int(row["total"])
                assert abs(score - float(row["percent"])) <= .005, (f, row)
    records = read_csv("speculative/results.csv")
    for tag in {r["profile"] for r in records}:
        group = [r for r in records if r["profile"] == tag]
        assert len(group) == 6 and {int(r["prompt"]) for r in group} == set(range(1, 7))
        for r in group:
            assert 0 <= int(r["accepted_matching"]) <= int(r["accepted"]) <= int(r["proposed"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation is enabled.")
    audit_files()
    check_decode()
    check_quality()
    print("Benchmark index checks passed.")
