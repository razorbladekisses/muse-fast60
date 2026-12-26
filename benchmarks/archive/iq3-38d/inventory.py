"""Check 38d inventory measurements against the archived 38c inputs, offline."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ADAPTIVE = HERE.parent / "iq2-38c/adaptive/results/runs.json"
CONFIG = HERE.parents[2] / "src/iq3/profiles.json"
PREFIX = "a8e5481c26c697c2854824ca0e02ceab2ee58b1ecfea527dc94025fbb848af04"


def reference():
    runs = json.loads(ADAPTIVE.read_bytes())
    base = runs["quality-on"]["requests"] | runs["challenge-on"]["requests"]
    return base | {"python": runs["full-on"]["requests"]["python"]}


def category(name):
    if name == "python":
        return "lru"
    if name == "named" or name.startswith("stations"):
        return "codes"
    if name.startswith("long_list"):
        return "lists"
    if name.endswith("sum_two_counts"):
        return "reason-sum" if name.startswith("reason-") else "direct-sum"
    if name.startswith("reason-new_"):
        return "reason-20"
    if name.startswith("reason-challenge_"):
        return "reason-16"
    return "reason-5" if name.startswith("reason-") else "direct-5"


def collect(path, old):
    report = json.loads(path.read_bytes())
    assert (report["profile"], report["suite"]) == ("38d", "inventory")
    results = report["results"]
    assert set(results) - {"fill", "save", "snapshot"} == set(old)
    snap = results["snapshot"]
    assert snap["target_sha256"] == json.loads(CONFIG.read_bytes())["presets"]["38d"]["target_sha256"]
    assert snap["prefix_sha256"] == PREFIX and snap["prefix_tokens"] == 262016
    if "fill" in results:
        fill = results["fill"]
        assert fill["prompt_hash"] == PREFIX and fill["timings"]["cache_n"] == 0
        assert fill["timings"]["prompt_n"] == results["save"]["n_saved"] == 262016
        print(f'Cold prefill {fill["timings"]["prompt_per_second"]:.2f} tok/s')
    rows = []
    for key, control in old.items():
        r = results[key]
        assert r["prompt_hash"] == control["prompt_hash"] and r["limit"] == control["limit"], key
        assert r["restore"]["n_restored"] == 262016 and r["restore"]["n_read"] == snap["bytes"]
        assert r["tokens"] == 262144
        assert r.get("expected") == control.get("expected") and r.get("positions") == control.get("positions")
        t = r["timings"]
        rows.append(dict(task=key, group=category(key), fields=len(r.get("expected", ())) or "",
                         hits=r.get("matches", ""), exact=r.get("exact", ""), cache=t["cache_n"],
                         uncached=t["prompt_n"], prompt_ms=t["prompt_ms"], tokens=t["predicted_n"],
                         decode_ms=t["predicted_ms"], decode=r["rate"], stop=r["stop"],
                         restore_ms=r["restore"]["wall_ms"], input_sha256=r["prompt_hash"],
                         output_tokens_sha256=r["output_hash"]))
    return rows


def check(rows, old):
    assert len(rows) == len(old) == 54 and {r["task"] for r in rows} == set(old)
    totals = defaultdict(lambda: [0] * 6)
    for r in rows:
        key = r["task"]
        base = old[key]
        group = category(key)
        assert group == r["group"] and r["input_sha256"] == base["prompt_hash"]
        assert re.fullmatch("[a-f0-9]{64}", r["output_tokens_sha256"])
        assert int(r["cache"]) == 262016 and int(r["uncached"]) == 128
        assert float(r["prompt_ms"]) > 0 and float(r["restore_ms"]) > 0
        n = int(r["tokens"])
        assert 1 <= n <= base["limit"]
        if n > 1:
            assert abs(float(r["decode"]) - (n-1)*1000/float(r["decode_ms"])) < .0001
        if key == "python":
            print(f'LRU {r["decode"]} tok/s ({n} tokens, {r["stop"]})')
            continue
        fields, hits = int(r["fields"]), int(r["hits"])
        assert fields == len(base["expected"]) and 0 <= hits <= fields
        assert str(r["exact"]) in {"True", "False"}
        exact = int(str(r["exact"]) == "True")
        assert not exact or hits == fields
        values = (hits, base["matches"], fields, exact, int(base["exact"]), 1)
        for label in [group] + (["reason-all"] if group in {"reason-5", "reason-20", "reason-16"} else []):
            totals[label] = [a + b for a, b in zip(totals[label], values)]
    assert totals["reason-all"][2::3] == [70, 41]
    for label, (hits, prior, fields, exact, prev, count) in totals.items():
        print(f"{label:12} 38d {hits}/{fields} fields, {exact}/{count} exact"
              f" | IQ2 38c {prior}/{fields} fields, {prev}/{count} exact")


def check_replays(rows):
    missed = {v["task"]: v for v in rows if v["task"].startswith("reason-") and v["exact"] == "False"}
    with (HERE / "recheck.csv").open(encoding="utf8", newline="") as f:
        repeats = list(csv.DictReader(f))
    assert len(repeats) == len(missed) and {r["task"] for r in repeats} == set(missed)
    for r in repeats:
        base = missed[r["task"]]
        assert r["input_sha256"] == base["input_sha256"]
        assert r["default_hits"] == base["hits"] and r["fields"] == base["fields"]
        assert re.fullmatch("[a-f0-9]{64}", r["full_output_tokens_sha256"])
        assert 0 <= int(r["full_hits"]) <= int(r["fields"])
        assert r["full_exact"] in {"True", "False"}
        assert r["full_exact"] == "False" or r["full_hits"] == r["fields"]
        rate = (int(r["full_tokens"]) - 1) * 1000 / float(r["full_ms"])
        assert abs(rate - float(r["full_tok_s"])) < .0001
    lookups = [r for r in repeats if category(r["task"]) != "reason-sum"]
    print(f'Replayed {len(lookups)} missed reasoning lookups, '
          f'{sum(r["full_exact"] == "True" for r in lookups)} exact with full-history generation.')


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, help="Validate a new inventory report.json")
    ap.add_argument("--out", type=Path, help="New CSV to write after validation")
    a = ap.parse_args()
    if not __debug__ or (a.out and not a.report):
        ap.error("Use Python without -O. Writing a new CSV requires --report.")
    old = reference()
    if a.report:
        rows = collect(a.report, old)
    else:
        with (HERE / "inventory.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
    check(rows, old)
    if not a.report:
        check_replays(rows)
    if a.out:
        with a.out.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
