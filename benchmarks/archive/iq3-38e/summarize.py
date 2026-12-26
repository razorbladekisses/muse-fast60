"""Build paired short-chat tables from local reports, keeping response text private."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics

from bench import diagnostics, PROBES
import quality


def load(path):
    return json.loads(path.read_bytes())


def export(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(name, run, seeds):
    entries = []
    for seed in seeds:
        folder = run / str(seed)
        report = load(folder / "report.json")
        assert report.get("seed", seed) == seed
        for task, _ in PROBES:
            raw = report["results"][task]
            t = raw["timings"]
            n = t["predicted_n"] - 1
            accepted = t["draft_n_accepted"]
            assert not t.get("cache_n", 0) and n > accepted and n > 0
            assert abs(t["predicted_per_second"] - n * 1000 / t["predicted_ms"]) < .01
            assert raw["seed"] == seed
            text = (folder / (task + ".txt")).read_text(encoding="utf8")
            assert sha256(text.encode("utf8")).hexdigest() == raw["visible_hash"]
            q = quality.check(task, text, raw["stop"])
            ok = q.get("passed", q.get("status", ""))
            item = dict(profile=name, seed=seed, task=task, prompt_tokens=t["prompt_n"], output_tokens=n+1,
                        decode_ms=t["predicted_ms"], decode_tps=round(t["predicted_per_second"], 3),
                        accepted=accepted, proposed=t["draft_n"], tokens_per_step=round(n/(n-accepted), 4),
                        stop=raw["stop"], code_checks=ok,
                        graph_cases_passed=q.get("exhaustive_correct", ""),
                        cache_operations_passed=q.get("randomized_operations_passed", ""),
                        words=q.get("words", ""), opens_in_dialogue=q.get("opening_dialogue", ""),
                        length_within_10pct=q.get("near_900_words", ""),
                        repeated_8gram_max=q.get("most_repeated_8_words", ""),
                        prompt_sha256=raw["user_text_sha256"], answer_sha256=raw["visible_hash"])
            entries.append(item)
    return entries


def rates(rows):
    n = sum(i["output_tokens"] - 1 for i in rows)
    ms = sum(i["decode_ms"] for i in rows)
    a = sum(i["accepted"] for i in rows)
    p = sum(i["proposed"] for i in rows)
    return dict(pooled=round(n * 1000/ms, 3), median=round(statistics.median(i["decode_tps"] for i in rows), 3),
                tokens_per_step=round(n/(n-a), 4), acceptance_pct=round(100*a/p, 3))


def counters(run, entries, out, prefix=""):
    stats = diagnostics((run / "server.log").read_text(encoding="utf8", errors="replace"))
    if len(stats) != len(entries):
        raise ValueError("Expected one aggregate tree diagnostic per response")
    totals, levels = [], []
    for item, diag in zip(entries, stats):
        depth = diag.pop("depth")
        key = dict(seed=item["seed"], task=item["task"])
        totals.append(dict(**key, **diag))
        assert sum(m for _, m, _ in depth.values()) == diag["absent"]
        assert sum(p for _, _, p in depth.values()) == diag["pruned"]
        assert diag["blocks"] == diag["dynamic"] == diag["rounds"]
        for d, (ends, missing, pruned) in depth.items():
            levels.append(dict(**key, tokens_committed=int(d), rounds=ends, absent=missing, pruned=pruned))
    export(out / (prefix + "diagnostics.csv"), totals)
    export(out / (prefix + "depth.csv"), levels)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--out", type=Path, required=True, help="New CSV output directory")
    a = ap.parse_args()
    if not __debug__:
        ap.error("Run without -O")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, run in (("38d", a.baseline), ("38e", a.candidate)):
        subset = summarize(label, run, a.seeds)
        rows.extend(subset)
        for group, tasks in (("prose", ("lighthouse", "train")), ("code", ("lru", "toposort")),
                             ("lru", ("lru",)), ("toposort", ("toposort",))):
            print(label, group, rates([i for i in subset if i["task"] in tasks]))
    for left, right in zip(rows[:len(rows)//2], rows[len(rows)//2:]):
        assert all(left[k] == right[k] for k in ("seed", "task", "prompt_sha256", "prompt_tokens"))
    export(a.out / "chat.csv", rows)
    counters(a.candidate, rows[len(rows)//2:], a.out)


if __name__ == "__main__":
    main()
