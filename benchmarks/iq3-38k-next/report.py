"""Validate and summarize 38k-next completions without executing generated code."""
import argparse
import csv
from io import StringIO
import re
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "iq3-38i"))
from suite import CAP, PREFIX, PYTHON, TASKS, code_check, load, require

PHASES = {"pass1": TASKS, "pass2": TASKS, "full": ("cpp", "prose"), "dry": ("cpp", "prose")}
EXTRA = load(HERE / "continuations.json")


def write_table(path, rows):
    if not rows:
        return
    s = StringIO(newline="")
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(s.getvalue().encode("utf-8"))
    tmp.replace(path)


def rate(n, ms):
    return round(n * 1000 / ms, 2) if n and ms else None


def draft_stats(directory):
    """Read cumulative DFlash and n-gram counters. Return per-request deltas."""
    log = directory / "server.log"
    if not log.is_file():
        return []
    counters = {}
    result = []
    for line in log.open(encoding="utf-8", errors="replace"):
        if "server_run_i: model loaded" in line:
            counters.clear()
        if "statistics" not in line:
            continue
        match = re.search(r"statistics\s+(ngram-simple|draft-dflash2):.*?#gen drafts =\s*(\d+).*?"
                          r"#gen tokens =\s*(\d+).*?#acc tokens =\s*(\d+).*?"
                          r"dur\(b,g,a\) =\s*[\d.]+,\s*([\d.]+),", line)
        if not match:
            continue
        name, rounds, draft, accepted, elapsed = match.groups()
        new = (int(rounds), int(draft), int(accepted), float(elapsed))
        old = counters.get(name, (0, 0, 0, 0))
        counters[name] = new
        delta = tuple(a - b for a, b in zip(new, old))
        if name == "ngram-simple":
            ng = delta
        else:
            result.append((delta, ng if "ngram-simple" in counters else (0, 0, 0, 0)))
    return result


def read_records(root, partial):
    plan = load(root / "plan.json")
    restores = load(root / "restores.json")
    for label in plan["cache"]:
        r, c = restores[label]["response"], plan["cache"][label]
        require(r["n_restored"] == c["n"] == PREFIX[label] and r["n_read"] == c["size"], label)
    signatures, rows = {}, []
    for phase, tasks in PHASES.items():
        folder = root / phase
        if not folder.is_dir() and (partial or phase == "dry"):
            continue
        launch = load(folder / "launch.json")
        require(launch["settings"] == load(root / "configuration.json")["settings"], "Configuration drift")
        stats = draft_stats(folder)
        idx = 0
        for label, n in PREFIX.items():
            for task in tasks:
                file = folder / label / (task + ".json")
                if (partial or phase == "dry") and not file.exists():
                    continue
                r = load(file)
                t = r["timings"]
                require((r["profile"], r["phase"], r["task"], r["context"]) ==
                        ("38k-next", phase, task, label), file)
                require(r["seed"] == 2345 and r["temperature"] == 0, "Wrong sampler")
                require(r["sampling"] == (EXTRA["alternate"] if phase == "dry" else {}), file)
                require(t["cache_n"] == n == r["restore"]["n_restored"], "Unexpected cache hit count")
                if n:
                    require(r["restore"]["n_read"] == plan["cache"][label]["size"], file)
                tail = r["suffix"]
                require(signatures.setdefault((label, task), tail) == tail, "Different input tokens")
                require(len(tail) == t["prompt_n"] and len(r["tokens"]) == t["predicted_n"], file)
                if task in PYTHON:
                    require(PYTHON[task] == r["question"] and r["check"] == code_check(task, r["content"]), file)
                if task in CAP:
                    require(r["limit"] == CAP[task], file)
                else:
                    spec = EXTRA["prompts"][label][task]
                    require(tail == spec["suffix"] and r["limit"] == spec["limit"], file)
                if task == "prefill":
                    require(len(tail) == 4096 and t["predicted_n"] == 1, file)
                if task == "lookup":
                    expected = r["expected"]
                    lines = [s.strip() for s in r["content"].strip().splitlines()]
                    require(len(expected) == 3 and r["correct"] == sum(a == b for a,b in zip(expected, lines)), file)
                eos = r["stop_type"] == "eos"
                require(r["complete"] == eos, file)
                proposed, accepted = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
                rounds = draft_ms = ngram = None
                if idx < len(stats):
                    df, ng = stats[idx]
                    if proposed == df[1] + ng[1] and accepted == df[2] + ng[2]:
                        rounds, draft_ms, ngram = df[0], round(df[3], 3), ng[1]
                idx += 1
                check = r.get("check", {})
                rows.append(dict(phase=phase, context=label, task=task, cache=n, prompt=len(tail),
                    prompt_ms=t["prompt_ms"], prefill=rate(len(tail), t["prompt_ms"]),
                    generated=t["predicted_n"], decode_ms=t["predicted_ms"],
                    decode=rate(t["predicted_n"] - 1, t["predicted_ms"]), stop=r["stop_type"],
                    cap=r["limit"], max_8gram=r["repeat8"], restore_ms=round(r["restore_ms"], 2) if n else 0,
                    proposed=proposed, accepted=accepted, draft_rounds=rounds, draft_ms=draft_ms,
                    ngram_tokens=ngram, syntax=check.get("syntax"), api=check.get("api"),
                    tests=check.get("tests"), correct=r.get("correct"), exact=r.get("exact")))
    return rows


def pooled(rows):
    completed = [r for r in rows if r["task"] in PYTHON and r["stop"] == "eos"]
    pre = [r for r in rows if r["task"] == "prefill"]
    ret = [r for r in rows if r["task"] == "lookup"]
    total = lambda key: sum(r[key] for r in completed)
    tokens = total("generated") - len(completed)
    elapsed = total("decode_ms")
    rounds = sum(r["draft_rounds"] or 0 for r in completed) if all(r["draft_rounds"] for r in completed) else 0
    return dict(prefill=rate(sum(r["prompt"] for r in pre), sum(r["prompt_ms"] for r in pre)),
                python=rate(tokens, elapsed), python_eos=len(completed), python_attempts=sum(r["task"] in PYTHON for r in rows),
                python_static=sum(r["syntax"] and r["api"] and r["tests"] for r in completed),
                timed_tokens=tokens, decode_s=round(elapsed / 1000, 3), question_s=round(total("prompt_ms") / 1000, 3),
                draft_accept_pct=round(100 * total("accepted") / total("proposed"), 2) if total("proposed") else None,
                draft_rounds=rounds or None, tokens_per_round=round(tokens / rounds, 3) if rounds else None,
                ms_per_round=round(elapsed / rounds, 3) if rounds else None,
                draft_ms_per_round=round(total("draft_ms") / rounds, 3) if rounds else None,
                retrieval=" ".join(f"{r['correct']}/3" for r in ret),
                **{k: rate(sum(r["generated"]-1 for r in completed if r["task"]==k),
                           sum(r["decode_ms"] for r in completed if r["task"]==k)) for k in PYTHON})


def summary(rows):
    for label, n in PREFIX.items():
        group = [r for r in rows if r["context"] == label]
        if not group:
            continue
        entry = dict(context=label, cache_tokens=n, **pooled(group))
        for task in ("cpp", "prose"):
            for phase, key in (("full", task), ("dry", task + "_dry")):
                row = next((r for r in group if r["phase"] == phase and r["task"] == task), {})
                entry[key] = row.get("decode") if row.get("stop") == "eos" else None
                entry[key + "_stop"] = row.get("stop")
        yield entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--history", type=Path, help="Folder with 38j matched-contexts.csv and pooled.csv")
    args = parser.parse_args()
    out = args.out or args.root
    out.mkdir(parents=True, exist_ok=True)
    rows = read_records(args.root, args.partial)
    require(rows, "No completed requests")
    if not args.partial:
        require(len([r for r in rows if r["phase"] != "dry"]) == 56, "Missing requests")
    stats = list(summary(rows))
    passes = []
    for group in ("pass1", "pass2"):
        for label in PREFIX:
            items = [r for r in rows if r["context"] == label and r["phase"] == group]
            if items:
                passes.append(dict(phase=group, context=label, **pooled(items)))
    write_table(out / "requests.csv", rows)
    write_table(out / "passes.csv", passes)
    write_table(out / "summary.csv", stats)
    overall = pooled(rows)
    write_table(out / "overall.csv", [overall])
    print(len(rows), "requests. Overall Python", overall["python"], "tok/s.",
          overall["python_eos"], "EOS.", overall["python_static"], "with syntax, API and tests.")
    for e in stats:
        print(e["context"], "pp", e["prefill"], "python", e["python"], "responses", e["python_eos"],
              "cpp", e["cpp"] or e["cpp_stop"], "prose", e["prose"] or e["prose_stop"],
              "lookup", e["retrieval"])
    if args.history:
        with (args.history / "matched-contexts.csv").open(encoding="utf-8-sig", newline="") as f:
            prior = {(r["profile"], r["context"]): r for r in csv.DictReader(f)}
        with (args.history / "pooled.csv").open(encoding="utf-8-sig", newline="") as f:
            total = {r["profile"]:r for r in csv.DictReader(f)}
        comparison, pooled_comparison = [], []
        for name in ("38f-fastpp", "38i", "38j"):
            h = total[name]
            pooled_comparison.append(dict(profile=name, python=float(h["python_tps"]),
                completed=int(h["python_requests"]), generated=int(h["generated"]),
                seconds_for_16=float(h["mean_seconds_16_answers"])))
            for e in stats:
                h = prior[name, e["context"]]
                require(int(h["cache_tokens"]) == e["cache_tokens"], "Mismatched saved prefix")
                comparison.append(dict(profile=name, context=e["context"],
                    cache_tokens=e["cache_tokens"], prefill=h["prefill_4096"], python=h["four_python_tps"],
                    lru=h["lru_tps"], cpp=h["cpp_tps"], cpp_stop=h["cpp_stop"],
                    prose=h["prose_tps"], prose_stop=h["prose_stop"], prose_dry=h["prose_dry_tps"]))
        for e in stats:
            comparison.append(dict(profile="38k-next", **{k:e[k] for k in comparison[0] if k!="profile"}))
        num = overall["python_eos"]
        pooled_comparison.append(dict(profile="38k-next", python=overall["python"], completed=num,
            generated=overall["timed_tokens"] + num, seconds_for_16=round(overall["decode_s"]/2, 2) if num==32 else None))
        write_table(out / "comparison.csv", comparison)
        write_table(out / "python.csv", pooled_comparison)


if __name__ == "__main__":
    main()
