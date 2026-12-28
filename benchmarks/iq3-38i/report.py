"""Read complete real-prefix benchmark responses and summarize by paired task."""
from collections import defaultdict
import argparse
import csv
from pathlib import Path
import statistics
import sys

from suite import PREFIX, PYTHON, TASKS, load, require


def pooled_python(items):
    timings = [x["timings"] for x in items]
    count = sum(t["predicted_n"] - 1 for t in timings)
    ms = sum(t["predicted_ms"] for t in timings)
    draft = sum(t.get("draft_n", 0) for t in timings)
    accepted = sum(t.get("draft_n_accepted", 0) for t in timings)
    rounds = sum(t["predicted_n"] - t.get("draft_n_accepted", 0) for t in timings)
    return dict(decode_tps=round(1000 * count / ms, 2) if ms else None,
                median_tps=round(statistics.median(t["predicted_per_second"] for t in timings), 2) if count else None,
                generated=sum(t["predicted_n"] for t in timings), timed_tokens=count,
                decode_seconds=round(ms / 1000, 3),
                prompt_seconds=round(sum(t.get("prompt_ms", 0) for t in timings) / 1000, 3),
                mean_decode_seconds=round(ms / len(items) / 1000, 3) if items else None,
                draft_accept_pct=round(100 * accepted / draft, 2) if draft else None,
                tokens_per_target=round((count + len(items)) / rounds, 2) if rounds else None,
                python_pass_checks=sum(all(x["check"].get(k) for k in ("syntax", "api", "tests")) for x in items),
                python_complete=len(items))


def report(root, out=sys.stdout):
    signature = load(root / "plan.json")
    require(not signature["validate"] and not signature["probe"], "Diagnostics excluded")
    by_profile = defaultdict(dict)
    suffixes = {}
    for p in root.glob("run*/*/*/*.json"):
        repeat, profile, context, task = p.relative_to(root).parts
        key = (repeat, context, p.stem)
        if context not in PREFIX or p.stem not in TASKS:
            continue
        row = load(p)
        require(repeat == f"run{row['repeat']}", f"Wrong repetition in {p}")
        require(all(row[k] == v for k, v in signature.items()), f"Wrong settings in {p}")
        require(row["profile"] == profile and row["context"] == context and row["task"] == p.stem, p)
        require(row["timings"]["cache_n"] == PREFIX[context], f"Cache length changed in {p}")
        require(suffixes.setdefault((context, p.stem), row["suffix"]) == row["suffix"], "Mismatched prompts")
        by_profile[profile][key] = row
    if not by_profile:
        return
    paired = set.intersection(*(set(records) for records in by_profile.values()))
    paired = {k for k in paired if k[-1] not in PYTHON or all(v[k]["complete"] for v in by_profile.values())}
    writer = None
    for context in PREFIX:
        for profile in sorted(by_profile):
            rows = [v for k, v in by_profile[profile].items() if k[1] == context]
            if not rows:
                continue
            complete = [x for x in rows if x["task"] in PYTHON and
                        (f"run{x['repeat']}", context, x["task"]) in paired]
            pre = [x["timings"] for x in rows if x["task"] == "prefill" and
                   (f"run{x['repeat']}", context, "prefill") in paired]
            lookup = [x for x in rows if x["task"] == "lookup" and
                      (f"run{x['repeat']}", context, "lookup") in paired]
            ms = sum(t["prompt_ms"] for t in pre)
            result = dict(context=context, profile=profile,
                          prefill_tps=round(1000 * sum(t["prompt_n"] for t in pre) / ms, 2) if ms else None,
                          **pooled_python(complete),
                          python_total=sum(x["task"] in PYTHON for x in rows),
                          incomplete=sum(x["task"] in PYTHON and not x["complete"] for x in rows),
                          retrieval=f"{sum(x['correct'] for x in lookup)}/{3 * len(lookup)}" if lookup else "",
                          prefill_count=len(pre))
            for task in PYTHON:
                result[task] = pooled_python([x for x in complete if x["task"] == task])["decode_tps"]
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    report(p.parse_args().results)
