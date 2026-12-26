"""Check the published comparison without loading a model or running generated code."""
import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median
from inventory38e import STATE_DIGEST

ROOT = Path(__file__).resolve().parent


def read(name, count):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count, name
    for row in rows:
        for key, v in row.items():
            if key.endswith("_sha256"):
                assert len(v) == 64 and v == v.lower() and int(v, 16) >= 0
        if row.get("decode_tps"):
            tokens = int(row.get("output_tokens", row.get("decode_tokens")))
            rate = 1000 * (tokens-1) / float(row["decode_ms"])
            assert isclose(rate, float(row["decode_tps"]), abs_tol=.001), (name, row)
            assert 0 <= int(row["accepted"]) <= int(row["proposed"])
    return rows


def paired(name, count, keys, common):
    rows = read(name, count * 2)
    groups = defaultdict(dict)
    for r in rows:
        k = tuple(r[key] for key in keys)
        assert r["profile"] not in groups[k]
        groups[k][r["profile"]] = r
    assert len(groups) == count
    for group in groups.values():
        assert set(group) == {"38d", "38e"}
        a, b = group["38d"], group["38e"]
        assert all(a[k] == b[k] for k in common)
        if "same_output" in a and "output_sha256" in a:
            assert a["same_output"] == b["same_output"] == str(a["output_sha256"] == b["output_sha256"])
    return rows


def check_replays(inventory, name, shared):
    items = {(r["profile"], r["task"]): r for r in inventory
             if r["group"] in {"reason-5", "reason-20", "reason-16"}}
    tasks = {task for label, task in items if label == "38e" and any(
        items["38d", task][field] != items["38e", task][field] for field in ("hits", "exact"))}
    repeats = paired(name, len(tasks), ("task",), ("prompt_sha256", "fields"))
    assert {r["task"] for r in repeats} == tasks
    for r in repeats:
        assert r["snapshot_sha256"] == STATE_DIGEST and (r["profile"] != r["creator"]) == shared
        assert r["cached"] == "262016" and r["prompt"] == "128"
        previous = items[r["profile"], r["task"]]
        assert r["original_hits"] == previous["hits"] and r["original_exact"] == previous["exact"]
        assert r["prompt_sha256"] == previous["prompt_sha256"] and r["fields"] == previous["fields"]
        assert r["same_output"] == str(r["repeat_sha256"] == previous["output_sha256"])
        if r["same_output"] == "True":
            assert r["repeat_hits"] == previous["hits"] and r["repeat_exact"] == previous["exact"]
    print(name, "identical to original outputs", sum(r["same_output"] == "True" for r in repeats),
          "/", len(repeats))


def diagnostics(prefix, entries):
    ids = {(r["task"], r["seed"]) for r in entries if r["profile"] == "38e"}
    overall = read(prefix + "diagnostics", len(ids))
    with (ROOT / (prefix + "depth.csv")).open(newline="", encoding="utf8") as f:
        depths = list(csv.DictReader(f))
    assert {(r["task"], r["seed"]) for r in overall} == ids == {(r["task"], r["seed"]) for r in depths}
    for item in overall:
        levels = [r for r in depths if (r["task"], r["seed"]) == (item["task"], item["seed"])]
        assert len({r["tokens_committed"] for r in levels}) == len(levels)
        for k in ("rounds", "absent", "pruned"):
            assert sum(int(r[k]) for r in levels) == int(item[k])
        assert sum(int(r["rounds"])*int(r["tokens_committed"]) for r in levels) == int(item["commits"])
        assert int(item["rounds"]) == sum(int(item[k]) for k in ("absent", "pruned", "limit", "eos"))
        assert item["rounds"] == item["blocks"] == item["dynamic"]
        assert int(item["rows"]) == 7 * int(item["rounds"]) + 8 * int(item["wide"])
        assert int(item["unique_success"]) <= int(item["successful"]) <= int(item["grafted"])


def rate(rows, key="output_tokens"):
    return 1000 * sum(int(r[key])-1 for r in rows) / sum(float(r["decode_ms"]) for r in rows)


def check_proposals(**suites):
    lookup = {(name, r["profile"], r.get("task", r.get("case")), r["seed"]): r
              for name, rows in suites.items() for r in rows}
    rows = read("proposals", len(lookup))
    for r in rows:
        timing = lookup.pop((r["suite"], r["profile"], r["task"], r["seed"]))
        for key in ("proposed", "accepted"):
            assert int(timing[key]) == int(r["ngram_" + key]) + int(r["dflash_" + key])
        for method in ("ngram_", "dflash_"):
            assert 0 <= int(r[method + "accepted"]) <= int(r[method + "proposed"])
    assert not lookup
    for name in suites:
        for profile in ("38d", "38e"):
            subset = [r for r in rows if r["suite"] == name and r["profile"] == profile]
            n = sum(int(r["ngram_accepted"]) for r in subset)
            d = sum(int(r["dflash_accepted"]) for r in subset)
            print(profile, name, "n-gram accepted", n, "/", n+d)


def check_runtime(snapshots, profiles, compact):
    manifest = paired("runtime", 4, ("suite",), ("device", "target", "requests"))
    counts = {"chat": "12", "coding": "20", "sampled-long": "6", "open-long": "6"}
    assert set(counts) == {r["suite"] for r in manifest}
    assert len({r["binaries_sha256"] for r in manifest if r["suite"] in ("chat", "coding")}) == 1
    for snap in snapshots:
        label = snap["profile"]
        preset = profiles[label]
        rows = [r for r in manifest if r["profile"] == label]
        assert len({r["settings_sha256"] for r in rows}) == 1
        for r in rows:
            assert counts[r["suite"]] == r["requests"] and r["device"] == "0"
            assert r["target"] == preset["target"]
            assert r["draft"] == preset.get("fast_draft", compact["fast_draft"])
            if r["suite"] in ("sampled-long", "open-long"):
                assert all(r[k] == snap[k] for k in ("server_impl_sha256", "model_library_sha256"))


def main():
    if not __debug__:
        raise SystemExit("Use Python without -O")
    profiles = json.loads((ROOT.parents[2] / "src/iq3/profiles.json").read_bytes())["presets"]
    compact = json.loads((ROOT.parents[2] / "src/iq2/profiles.json").read_bytes())
    key = ("seed", "task")
    chat = paired("chat", 12, key, ("prompt_tokens", "prompt_sha256"))
    initial = paired("initial-chat", 12, key, ("prompt_tokens", "prompt_sha256"))
    def control(items):
        return {(r["task"], r["seed"]): (r["answer_sha256"], r["prompt_sha256"]) for r in items
                if r["profile"] == "38d"}
    assert control(initial) == control(chat)
    assert all(r["stop"] == "stop" for r in chat)
    for name, size, limit in (("ablation", 36, "384"), ("tuning", 24, "512")):
        assert all(r["output_tokens"] == limit for r in read(name, size))
    checks = paired("consistency", 7, ("task",), ("prompt", "prompt_sha256"))
    copies = paired("copy", 2, ("task",), ("prompt", "fields", "prompt_sha256"))
    inventory = paired("inventory", 55, ("task",), ("group", "limit", "fields", "prompt_sha256"))
    check_replays(inventory, "repeats", False)
    check_replays(inventory, "shared-cache", True)
    counters = read("inventory-diagnostics", 55)
    assert {(r["group"], r["task"]) for r in counters} == {(r["group"], r["task"]) for r in inventory}
    for r in counters:
        assert r["blocks"] == "0"
        assert int(r["rounds"]) == sum(int(r[k]) for k in ("absent", "pruned", "limit", "eos"))
        assert int(r["unique_success"]) <= int(r["successful"]) <= int(r["grafted"])
    long = paired("sampled-long", 6, key, ("prompt_sha256", "prefix_sha256", "target_sha256"))
    opened = paired("open-long", 6, key, ("prompt_sha256", "prefix_sha256", "target_sha256"))
    direct = {(r["profile"], r["task"], r["seed"]): r for r in long}
    for r in opened:
        match = direct[r["profile"], r["task"], r["seed"]]
        assert r["open_turn"] == "True" and match["open_turn"] == "False"
        assert r["snapshot_sha256"] == match["snapshot_sha256"] and r["prompt_sha256"] != match["prompt_sha256"]
        assert r["response_format"] in {"reasoned", "immediate", "no_final"}
        assert match["response_format"] in {"direct", "restarted", "no_final"}
    coding = paired("coding", 20, ("case",), ("seed", "prompt_tokens", "prompt_sha256"))
    assert all(r["reasoning_budget_tokens"] == "1024" for r in coding)
    check_proposals(**{"chat": chat, "coding": coding, "sampled-long": long, "open-long": opened})
    suites = paired("suites", 6, key, ())
    for r in suites:
        a, = [c for c in chat if all(r[k] == c[k] for k in ("profile", "seed", "task"))]
        assert a["answer_sha256"] == r["answer_sha256"]
    snapshots = read("snapshots", 2)
    check_runtime(snapshots, profiles, compact)
    assert len({r["prefix_sha256"] for r in snapshots}) == 1
    assert {r["snapshot_sha256"] for r in snapshots} == {STATE_DIGEST}
    assert len({r["draft_sha256"] for r in snapshots}) == 2
    assert all(r["cached"] == "262016" and r["prompt"] == "128" for r in inventory+long+opened)
    diagnostics("", chat)
    diagnostics("long-", long)
    diagnostics("open-", opened)
    print("Greedy output pairs identical", sum(r["same_output"] == "True" for r in checks)//2, "/ 7")
    for label in ("38d", "38e"):
        def subset(items):
            return [r for r in items if r["profile"] == label]
        snap, = subset(snapshots)
        assert snap["context"] == "1048576" and snap["prefix_tokens"] == "262016"
        assert snap["target_sha256"] == profiles[label]["target_sha256"]
        assert snap["draft_sha256"] == profiles[label].get("fast_draft_sha256",compact["fast_draft_sha256"])
        assert all(all(r[k] == snap[k] for k in ("prefix_sha256", "snapshot_sha256", "target_sha256",
                                               "draft_sha256")) for r in subset(long + opened))
        q = [r for r in subset(inventory) if r["group"] in {"reason-5", "reason-16", "reason-20"}]
        assert len(q) == 41 and sum(int(r["fields"]) for r in q) == 70
        print(label, "retrieval", sum(int(r["hits"]) for r in q), "/70 fields,",
              sum(r["exact"] == "True" for r in q), "/41 answers,",
              round(rate(q,"decode_tokens"),2), "tok/s, median restore ms", median(float(r["restore_ms"]) for r in q))
        print(label, "code checks", sum(r["code_checks"] == "True" for r in subset(chat)),
              "/6, own tests", sum(r["outcome"] == "pass" for r in subset(suites)),
              "/6, additional coding tasks", sum(r["outcome"]=="pass" for r in subset(coding)), "/20")
        print(label, "lines copied", sum(int(r["hits"]) for r in subset(copies)), "/44")
        for names in (("lru", "toposort"), ("train", "lighthouse"), ("lru",), ("toposort",)):
            rows = [r for r in subset(chat) if r["task"] in names]
            print(label, "/".join(names), round(rate(rows), 2), "tok/s")
        for group, items in (("direct", long), ("open turn", opened)):
            for name in ("python", "prose"):
                rows = [r for r in subset(items) if r["task"] == name]
                complete = [r for r in rows if r["stop"] == "eos" and r["response_format"] != "no_final"]
                print(label, group, name, round(rate(rows), 2), "tok/s for all,", len(complete),
                      "completed at", round(rate(complete), 2) if complete else "n/a", "tok/s")
    print("Paired data checks passed.")


if __name__ == "__main__":
    main()
