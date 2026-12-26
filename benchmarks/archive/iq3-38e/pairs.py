"""Check matching prompts and export data from two sequential benchmark runs."""
import argparse
import csv
from pathlib import Path
from summarize import load, export
from quality import check
from bench import diagnostics
from inventory38e import reader_draft


def inventory_group(name):
    if name == "named-2048":
        return "long-allowance"
    if name == "named" or name.startswith("stations"):
        return "codes"
    if name == "python":
        return "lru"
    if name.endswith("sum_two_counts"):
        return "reason-sum" if name.startswith("reason-") else "direct-sum"
    if name.startswith("long_list"):
        return "lists"
    if name.startswith("reason-new_"):
        return "reason-20"
    if name.startswith("reason-challenge_"):
        return "reason-16"
    return "reason-5" if name.startswith("reason-") else "direct-5"


def inventory_counters(folder, names, has_fill):
    # The first release belongs to the optional cold fill. A request with
    # no grouped tree has no counter line, so use explicit release boundaries.
    log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
    parts = log.split("stop processing: n_tokens")[int(has_fill):-1]
    assert len(parts) == len(names)
    data = []
    for task, part in zip(names, parts):
        stats = diagnostics(part)
        assert len(stats) <= 1
        if not stats:
            continue
        item = stats[0]
        item.pop("depth")
        assert item["blocks"] == 0
        data.append(dict(task=task, group=inventory_group(task), **item))
    return data


def compare_repeats(source, reports):
    with source.open(encoding="utf8", newline="") as stream:
        first = {(r["profile"], r["task"]): r for r in csv.DictReader(stream)
                 if r["group"] in ("reason-5", "reason-20", "reason-16")}
    assert len(first) == 82
    names = {task for label, task in first if label == "38d" and any(
        first["38d", task][k] != first["38e", task][k] for k in ("hits", "exact"))}
    assert names
    rows = []
    for profile, results in zip(("38d", "38e"), reports):
        assert set(results) == names | {"snapshot"}
        for task in sorted(names):
            r, ref = results[task], first[profile, task]
            assert r["prompt_hash"] == ref["prompt_sha256"]
            assert r["timings"]["cache_n"] == 262016 and r["timings"]["prompt_n"] == 128
            snap = results["snapshot"]
            rows.append(dict(profile=profile, task=task, creator=snap["creator"],
                             snapshot_sha256=snap["sha256"], cached=r["timings"]["cache_n"],
                             prompt=r["timings"]["prompt_n"], fields=ref["fields"],
                             original_hits=ref["hits"], repeat_hits=r["matches"],
                             original_exact=ref["exact"], repeat_exact=r["exact"],
                             same_output=ref["output_sha256"] == r["output_hash"],
                             prompt_sha256=r["prompt_hash"], repeat_sha256=r["output_hash"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("left", type=Path)
    ap.add_argument("right", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recheck-of", type=Path, help="Original inventory.csv for disagreement-only runs")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Use Python without -O")
    runs = [load(p / "run.json") for p in (args.left, args.right)]
    suite = runs[0]["suite"]
    assert suite in ("copy", "consistency", "inventory")
    assert runs[1]["suite"] == suite
    assert all(run["finished"] for run in runs)
    assert [run["profile"] for run in runs] == ["38d", "38e"]
    left, right = [load(p / "42/report.json")["results"] for p in (args.left, args.right)]
    omit = {"snapshot", "fill", "save"}
    names = [n for n in left if n not in omit]
    assert set(names) == set(right) - omit
    if args.recheck_of:
        assert suite == "inventory"
        for report, run in zip((left, right), runs):
            reader_draft(report["snapshot"], run)
        repeats = compare_repeats(args.recheck_of, [left, right])
        print("Same output on repeat", sum(r["same_output"] for r in repeats), "/", len(repeats))
        export(args.out, repeats)
        return
    if suite == "inventory":
        assert left["snapshot"]["prefix_sha256"] == right["snapshot"]["prefix_sha256"]
        assert left["snapshot"]["target_sha256"] == right["snapshot"]["target_sha256"]
        snapshots = []
        for report, run in zip((left, right), runs):
            snap = report["snapshot"]
            info = report.get("fill", {}).get("timings", {})
            draft = reader_draft(snap, run)
            if info:
                assert not info["cache_n"] and info["prompt_n"] == snap["prefix_tokens"] == 262016
                assert report["fill"]["prompt_hash"] == snap["prefix_sha256"]
            snapshots.append(dict(profile=run["profile"], context=snap["layout"]["context"],
                    prefix_tokens=snap["prefix_tokens"], prefix_sha256=snap["prefix_sha256"],
                    snapshot_bytes=snap["bytes"], snapshot_sha256=snap["sha256"],
                    target_sha256=snap["target_sha256"], draft_sha256=draft,
                    server_impl_sha256=run["binaries"]["llama-server-impl.dll"],
                    model_library_sha256=run["binaries"]["llama.dll"],
                    cold_ms=info.get("prompt_ms", ""), cold_tps=info.get("prompt_per_second", "")))
        assert len(names) == 55 and snapshots[0]["draft_sha256"] != snapshots[1]["draft_sha256"]
    out = []
    for name in names:
        a, b = left[name], right[name]
        for field in ("prompt_hash", "tokens", "limit", "expected", "expected_lines"):
            assert a.get(field) == b.get(field), (name, field)
        group = inventory_group(name) if suite == "inventory" else suite
        for label, record, path in (("38d", a, args.left), ("38e", b, args.right)):
            t = record["timings"]
            n = t["predicted_n"]
            expected = record.get("expected_lines", record.get("total", len(record.get("expected", []))))
            if suite == "inventory":
                assert t["cache_n"] == 262016 and t["prompt_n"] == 128
                assert record["restore"]["n_restored"] == t["cache_n"]
            code = ""
            if name in ("lru", "python"):
                text = (path / "42" / (name + ".txt")).read_text(encoding="utf8")
                q = check("lru", text, record["stop"])
                code = q.get("passed", q.get("status", "unscored"))
            out.append(dict(profile=label, group=group, task=name, fields=expected or "",
                hits=record.get("matches", record.get("correct_lines", "")), exact=record.get("exact", ""),
                same_output=a["output_hash"] == b["output_hash"], code_checks=code,
                cached=t["cache_n"], restore_ms=record.get("restore", {}).get("wall_ms", ""),
                prompt=t["prompt_n"], prompt_ms=t["prompt_ms"], limit=record.get("limit", ""),
                decode_tokens=n, decode_ms=t["predicted_ms"],
                decode_tps=round((n-1)*1000/t["predicted_ms"], 3) if n>1 else "",
                proposed=t.get("draft_n", 0), accepted=t.get("draft_n_accepted", 0),
                stop=record["stop"], prompt_sha256=record["prompt_hash"], output_sha256=record["output_hash"]))
    if suite == "inventory":
        stats = inventory_counters(args.right, names, "fill" in right)
        export(args.out.with_name("inventory-diagnostics.csv"), stats)
        export(args.out.with_name("snapshots.csv"), snapshots)
        for label in ("38d", "38e"):
            subset = [r for r in out if r["profile"] == label and r["group"] in ("reason-5", "reason-20", "reason-16")]
            assert len(subset) == 41 and sum(x["fields"] for x in subset) == 70
            print(label, "reasoning retrieval", sum(x["hits"] for x in subset), "/70",
                  sum(x["exact"] for x in subset), "/41", round(sum(x["decode_tokens"]-1 for x in subset)
                  * 1000 / sum(x["decode_ms"] for x in subset), 2), "tok/s")
    print("Same output", sum(r["same_output"] for r in out)//2, "/", len(names))
    export(args.out, out)


if __name__ == "__main__":
    main()
