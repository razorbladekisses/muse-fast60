"""Verify the published speed, memory and retrieval records without inference."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import re

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["run"], r["mode"], int(r["width"]), r["binary"]


def check():
    profiles = rows("profiles")
    cfg = json.loads((ROOT.parents[1] / "src/iq2/profiles.json").read_text(encoding="utf8"))
    names = {"sharecpu": "38b-sparse", "share": "fast", "terms": "recall", "cpu": "hybrid", "stream": "async"}
    published = set()
    meta = {key(row): row for row in profiles}
    assert len(meta) == len(profiles)
    events = defaultdict(list)
    checks = defaultdict(list)
    for row in rows("activation"):
        assert key(row) in meta
        events[key(row)].append(row["event"])
    for row in rows("validation"):
        p = key(row)
        assert row["check"] in events[p] and meta[p]["measured"] == "False"
        match = re.search(r"relative_L2=([0-9.eE+-]+)", row["check"])
        if match:
            assert 0.0 <= float(match.group(1)) < .05
            checks[p].append(float(match.group(1)))
    for p, r in meta.items():
        env = json.loads(r["settings"])
        if r["run"] in ("rates", "retry", "cross", "turns", "question", "finalcheck"):
            name = names.get(r["mode"], r["mode"])
            relevant = {k: v for k, v in env.items() if k not in ("MUSE_LC_INSPECT", "MUSE_PREFIX_CHECK", "MUSE_LC_ASYNC_DIAG")}
            if r["run"] == "finalcheck":
                assert r["measured"] == "False" and relevant.pop("MUSE_LC_VALIDATE") == "1"
            assert relevant == ({} if name == "base" else cfg["long_cache"][name]), p
            published.add(name)
        assert re.fullmatch("[0-9a-f]{64}", r["llama_sha256"])
        assert re.fullmatch("[0-9a-f]{64}", r["cuda_sha256"])
        assert re.fullmatch("[0-9a-f]{64}", r["server_sha256"])
        assert 0 <= float(r["min_free_MiB"]) <= 12288
        assert 0 < float(r["max_temp_C"]) < 110
        text = "\n".join(events[p])
        assert "Muse host KV active on CUDA0" in text
        assert "K (q8_0):   23.31 MiB" in text
        assert ("K (q4_0): 1872.00 MiB" if "MUSE_LC_Q4" in env else "K (q8_0): 3536.00 MiB") in text
        if p[2] > 65536:
            if "MUSE_LC_CPU" in env:
                assert "Muse hybrid attention" in text, p
            if "MUSE_LC_RECENT" in env:
                assert "Muse recent KV active" in text, p
            if env.get("MUSE_LC_ASYNC") == "1" and p[2] > 147456:
                assert "async=1" in text or "buffers=2" in text, p
            if "MUSE_LC_SPARSE" in env:
                assert "Muse LC sparse attention" in text, p
            if "MUSE_LC_DISTINCT" in env:
                assert "distinct=" + env["MUSE_LC_DISTINCT"] in text, p
            if env.get("MUSE_LC_SHARE") == "1":
                assert "sharing first-layer distinct pages" in text, p
            if env.get("MUSE_LC_TERMS") and r["input"] == "real":
                assert "matched-token reservation active" in text, p
            if env.get("MUSE_LC_QUESTION"):
                assert r["input"] == "real" and "Muse LC question tail active" in text, p
                assert "Muse direct q4_0 KV active" in text and "sparse attention nq=8 " not in text
            if "MUSE_LC_VALIDATE" in env:
                assert checks[p] and r["measured"] == "False", p

    # 38c uses separate saved-prefix measurements in ../iq2-38c.
    assert "38c" not in published and cfg["presets"]["1m-38c"]["long_cache"] == "38c"
    assert published | {"38c"} == set(cfg["long_cache"]) | {"base"}
    tasks = defaultdict(dict)
    for r in rows("requests"):
        p = key(r)
        assert meta[p]["measured"] == "True" and meta[p]["input"] == r["input"]
        assert r["task"] in ("prose", "code") and r["task"] not in tasks[p]
        assert int(r["added_tokens"]) == 128
        if r["input"] == "simulated":
            assert int(r["prefix_tokens"]) == 2112
            assert f"FILLED 26 tensors to {p[2]} rows" in events[p]
        tasks[p][r["task"]] = r
    speed = rows("speed")
    assert {key(r) for r in speed} == set(tasks) and len(tasks) == len(speed)
    expected_modes = {"base", "q4", "recent", "cpu", "stream", "sparse", "dense", "full", "sharecpu", "share"}
    widths = (262144, 524288, 1048576)
    assert {(p[1], p[2]) for p in tasks if p[0] == "rates"} == {(m, w) for m in expected_modes for w in widths}
    for task in ("code", "prose"):
        timed = {p[1:3]: v[task] for p, v in tasks.items() if p[0] == "rates"}
        assert len(timed) == 30 and len({v["prompt_sha256"] for v in timed.values()}) == 1
    for row in speed:
        p = key(row)
        pair = tasks[p]
        assert len(pair) == 2
        assert set(pair) == {"code", "prose"}
        def total(name):
            return sum(float(r[name]) for r in pair.values())
        assert abs(total("added_tokens") * 1000 / total("prompt_ms") - float(row["pp_tok_s"])) < .001
        for r in pair.values():
            assert abs(128000 / float(r["prompt_ms"]) - float(r["prefill_tps"])) < .001

    quality = rows("retrieval")
    continued = {}
    for r in quality:
        p = key(r)
        assert meta[p]["measured"] == "True" and meta[p]["input"] == "real"
        tokens = int(r["prompt_tokens"])
        assert tokens == min(p[2], 1048576-(8192 if r["followup"] == "True" else 256))
        if r["followup"] == "True":
            continued[p] = tokens
        assert list(map(int, r["positions"].split())) == [int(tokens*f) for f in (.1, .5, .9)]
        expected, returned = r["expected"].split(), r["returned_codes"].split()
        assert int(r["total"]) == len(set(expected)) == 3
        assert sum(c in returned for c in expected) == int(r["recovered"])
        assert (returned == expected) == (r["in_order"] == "True")
        if r["exact_format"] == "True":
            assert returned == expected and r["final"] == "True"
        if r["final"] == "False":
            assert not returned
        assert 0 < int(r["generated"]) <= 192 and float(r["cold_prefill_tps"]) > 0
        assert abs(tokens / float(r["prompt_s"]) - float(r["cold_prefill_tps"])) < .05
        assert not any("FILLED " in e for e in events[p])
        assert re.fullmatch("[0-9a-f]{64}", r["response_hash"])
    originals = {key(row): row for row in quality}
    channels = defaultdict(set)
    for row in rows("budgets"):
        p = key(row)
        first = originals[p]
        channel = row["channel"]
        assert channel not in channels[p] and channel in ("direct", "extended")
        channels[p].add(channel)
        assert first["prompt_hash"] == row["prompt_hash"] and row["expected"] == first["expected"]
        expected, returned = row["expected"].split(), row["returned_codes"].split()
        assert sum(c in returned for c in expected) == int(row["recovered"])
        assert (returned == expected) == (row["in_order"] == "True")
        assert row["final"] == "True" or not returned
        assert row["exact_format"] != "True" or returned == expected
        assert int(row["total_limit"]) == (192 if channel == "direct" else 2048)
        added = int(row["new_tokens"])
        assert 0 < int(row["total_tokens"]) <= int(row["total_limit"])
        assert int(row["total_tokens"]) == added + (0 if channel == "direct" else int(first["generated"]))
        assert re.fullmatch("[0-9a-f]{64}", row["response_hash"])
        history = int(row["history"])
        assert history == int(row["reused"]) + int(row["added_prompt"])
        if added:
            assert int(row["reused"]) >= int(first["prompt_tokens"])-4096
            assert history + added <= 1048576
            assert abs((added-1)*1000/float(row["new_decode_ms"])-float(row["new_decode_tps"])) < .001
            if channel == "extended":
                assert history == int(first["prompt_tokens"]) + int(first["generated"])
                assert first["stop"] == "limit"
        else:
            assert not history and channel == "extended" and first["stop"] != "limit"
            assert row["response_hash"] == first["response_hash"]
            assert not row["new_decode_ms"] and not row["new_decode_tps"]
    assert channels and all(v == {"direct", "extended"} for v in channels.values())
    challenge = [row for row in quality if row["seed"] == "1701" and row["similar"] == "True"
                 and row["prompt_tokens"] == "262144" and row["direct"] == "False"]
    assert len({r["prompt_hash"] for r in challenge}) == 1, "Different challenge prompts"
    assert {"base", "sharecpu", "terms", "question"} <= {r["mode"] for r in challenge if key(r) in channels}
    questions = defaultdict(set)
    groups = defaultdict(set)
    for row in rows("stations"):
        p = key(row)
        assert p in channels and row["question"] not in questions[p]
        questions[p].add(row["question"])
        groups[row["question"]].add(tuple(row[k] for k in ("prompt_hash", "stations", "positions", "expected")))
        assert len(set(row["stations"].split())) == len(row["positions"].split()) == 3
        assert all(0 < int(n) < 262144 for n in row["positions"].split())
        assert int(row["reused"]) + int(row["added_prompt"]) == int(row["prompt_tokens"])
        assert int(row["reused"]) >= 262144-4096 and 0 < int(row["generated"]) <= 96
        assert abs((int(row["generated"])-1)*1000/float(row["decode_ms"])-float(row["decode_tps"])) < .001
        expected, returned = row["expected"].split(), row["returned_codes"].split()
        assert len(set(expected)) == 3 and sum(c in returned for c in expected) == int(row["recovered"])
        assert len(returned) == int(row["returned_count"])
        assert sum(a == b for a, b in zip(expected, returned)) == int(row["correct_positions"])
        assert (returned == expected) == (row["in_order"] == "True")
        assert row["exact_format"] != "True" or returned == expected
    assert all(len(v) == 1 for v in groups.values())
    assert all(v == {"1","2"} for v in questions.values())
    assert {"base", "sharecpu", "terms"} <= {p[1] for p in questions}
    coverage = defaultdict(list)
    for r in rows("page-coverage"):
        coverage[key(r)].append(r)
    for r in quality:
        trace = coverage[key(r)]
        assert int(r["traced_selections"]) == len(trace)
        if trace:
            counts = [sum(int(t[tag]) for t in trace) for tag in ("Alder", "Birch", "Cedar")]
            assert counts == list(map(int, r["included_per_marker"].split()))
            for i, entry in enumerate(trace):
                assert int(entry["block"]) == 3 + 4*(i % 13)
                assert int(entry["pass"]) == 1 + i // 13
    if continued:
        usage = defaultdict(set)
        for row in rows("followup"):
            p = key(row)
            assert 1048576 >= int(row["history"]) + int(row["tokens"])
            assert int(row["history"]) == int(row["reused"]) + int(row["added"])
            assert int(row["reused"]) >= continued[p]-2048
            expected = (int(row["tokens"])-1) * 1000 / float(row["decode_ms"])
            assert abs(expected-float(row["decode_tps"])) < .001
            assert 0 <= int(row["accepted"]) <= int(row["drafted"])
            assert re.fullmatch("[0-9a-f]{64}", row["answer_hash"])
            usage[p].add(row["task"])
        assert set(usage) == set(continued)
        assert all(v == {"python", "prose"} for v in usage.values())
    source = rows("source-questions")
    source_hashes = defaultdict(set)
    source_cases = defaultdict(set)
    files = rows("source-files")
    assert len(files) == 4 and all(re.fullmatch("[0-9a-f]{64}", f["sha256"]) for f in files)
    end = int(files[0]["begin"])
    for file in files:
        assert int(file["begin"]) == end
        end += int(file["tokens"])
    modes = {"base", "q4", "full", "all", "recall", "question"}
    assert len(source) == len(modes)*8
    for row in source:
        assert int(row["prefix_tokens"]) == end and end > 65536
        assert int(row["reused"]) + int(row["added"]) == int(row["prompt_tokens"])
        assert int(row["reused"]) >= end-4096 if source_cases[row["mode"]] else int(row["reused"]) == 0
        assert int(row["generated"]) <= int(row["limit"])
        assert float(row["prompt_ms"]) > 0 if row["mode"] != "recall" else row["prompt_ms"] == ""
        assert (row["answer"].strip(chr(96)).strip() == row["expected"]) == (row["correct"] == "True")
        assert row["case"] not in source_cases[row["mode"]]
        source_cases[row["mode"]].add(row["case"])
        source_hashes[row["case"]].add(row["prompt_hash"])
    assert set(source_cases) == modes and len(source_cases["base"]) == 8
    assert all(v == source_cases["base"] for v in source_cases.values())
    assert all(len(v) == 1 for v in source_hashes.values())
    for ref in rows("source-evidence"):
        assert ref["prompt_hash"] in source_hashes[ref["case"]]
        assert int(ref["page"]) == int(ref["token_offset"]) // 256
        assert 0 <= int(ref["term_rank"]) <= int(ref["selected_count"]) <= 16
        assert 0 <= int(ref["question_only_rank"]) <= int(ref["question_only_count"]) <= 16
        file = next(r for r in files if r["path"] == ref["file"])
        assert 0 <= int(ref["token_offset"]) - int(file["begin"]) < int(file["tokens"])
    rounds = rows("rounds")
    assert len(rounds) == 2 and {r["task"] for r in rounds} == {"python", "prose"}
    for r in rounds:
        src = next(f for f in rows("followup") if f["run"] == r["run"] and f["task"] == r["task"])
        calls = int(r["calls"])
        assert calls == int(r["calls_after"]) - int(r["calls_before"]) > 0
        assert all(src[k] == r[k] for k in ("drafted", "accepted", "decode_ms"))
        assert int(r["timed_tokens"]) == int(src["tokens"])-1
        assert abs(float(r["ms_per_call"]) - float(r["decode_ms"])/calls) <= .000006
        assert abs(float(r["tokens_per_call"]) - int(r["timed_tokens"])/calls) <= .000006
        assert 0 <= int(r["reached_7_min"]) <= int(r["reached_7_max"]) <= int(r["positive"]) <= calls
        assert int(r["ngram_drafts"]) == 0
    logs = rows("source-validation")
    direct = "\n".join(r["event"] for r in logs if r["mode"]=="base")
    sparse = "\n".join(r["event"] for r in logs if r["mode"]=="recall")
    assert "Muse direct q8_0 KV active" in direct and "sparse attention" not in direct
    assert {r["mode"] for r in logs} == modes
    assert len({(r["cuda_sha256"],r["llama_sha256"]) for r in logs}) == 1
    def report(mode):
        return "\n".join(r["event"] for r in logs if r["mode"] == mode)
    assert "Muse direct q4_0 KV active" in report("q4") and "sparse attention" not in report("q4")
    assert "sparse attention" in report("full") and "sparse attention" in report("all")
    assert "matched-token reservation" not in report("all")
    assert "Muse LC question tail active" in report("question") and "Muse direct q4_0 KV active" in report("question")
    assert all(re.fullmatch("[0-9a-f]{64}",r["server_sha256"]) for r in logs)
    assert {r["server_sha256"] for r in logs if r["mode"]=="question"} == {r["server_sha256"] for r in profiles if r["mode"]=="question"}
    assert "matched-token reservation active" in sparse and "Muse LC validated" in sparse
    errors = re.findall(r"relative_L2=([0-9.eE+-]+)", sparse)
    assert errors and all(0 <= float(n) < .05 for n in errors)
    assert set(meta) == set(tasks) | set(checks) | {key(r) for r in quality}
    # External results are a separate set of published measurements. Never mix
    # those rows into the RTX 3060 timings above.
    references = rows("research-files")
    assert len({r["project"] for r in references}) == 17
    assert len({(r["project"], r["file"]) for r in references}) == len(references)
    for r in references:
        assert re.fullmatch("[0-9a-f]{40}", r["git_blob"])
        assert re.fullmatch("[0-9a-f]{40}", r["commit"])
        assert r["url"].startswith("https://github.com/" + r["project"] + "/blob/" + r["commit"] + "/")
    for r in rows("turbo-check"):
        n, ms, steps = int(r["generated"]), float(r["decode_ms"]), int(r["steps"])
        assert any(f["url"] == r["source"] for f in references)
        assert abs(n*1000/ms - float(r["author_tok_s"])) < .0001
        assert abs((n-int(r["answers"]))*1000/ms - float(r["exclude_first_tok_s"])) < .0001
        assert abs(ms/steps - float(r["ms_per_step"])) < .0001
        assert abs(n/steps - float(r["tokens_per_step"])) < .0001
    tensors = rows("draft-tensors")
    assert len({r["tensor"] for r in tensors}) == len(tensors) == 81
    assert sum(int(r["local_bytes"]) for r in tensors) + 13084960 == 1192961312
    assert sum(int(r["p8_bytes"]) for r in tensors) + 13084992 == 2959525184
    assert sum(r["selected_by_converter"] == "True" for r in tensors) == 35
    assert len(rows("draft-tokenization")) == 24
    for r in rows("draft-tokenization"):
        assert r["local_i32_sha256"] == r["p8_i32_sha256"]
        assert r["local_tokens"] == r["p8_tokens"] and r["identical"] == "True"
    replay = rows("release-replay")
    assert len(replay) == 8 and all(r["input"] == "source" for r in replay)
    assert {r["task"] for r in replay if r["input"] == "source"} == source_cases["question"]
    for r in replay:
        assert r["match"] == "True" and r["original_hash"] == r["release_hash"]
        assert float(r["new_ms"]) > 0 and float(r["old_ms"]) > 0
        old = next(a for a in source if a["mode"]=="question" and a["case"]==r["task"])
        assert old["prompt_hash"] == r["prompt_hash"] and old["answer_hash"] == r["release_hash"]
    print(f"Checked {len(profiles)} runs, {len(speed)} timed pairs, {len(quality)} real prompts and {sum(map(len, checks.values()))} numerical checks.")


def check_38b():
    cfg = json.loads((ROOT.parents[1] / "src/iq2/profiles.json").read_bytes())
    assert cfg["presets"]["1m-38b"]["long_cache"] == "question"
    assert cfg["presets"]["1m-38b-sparse"]["long_cache"] == "38b-sparse"
    settings = {**cfg["presets"]["1m"]["env"], **cfg["long_cache"]["question"]}
    real = json.loads((ROOT / "38b/standard-262144.json").read_bytes())
    sim = json.loads((ROOT / "38b/simulated-262144.json").read_bytes())
    for run in (real, sim):
        assert run["width"] == 262144 and run["mode"] == "question"
        assert run["settings"] == settings and not run["validation_only"]
        events = "\n".join(run["activation"])
        assert "question tail active" in events and "Muse LC sparse attention" in events
        assert "sparse attention nq=8 " not in events
        for component in ("llama_sha256", "server_sha256", "cuda_sha256"):
            assert re.fullmatch("[a-f0-9]{64}", run[component])
        assert run["telemetry"]["samples"] > 0 and run["telemetry"]["min_free_MiB"] > 0
    assert real["cuda_sha256"] == sim["cuda_sha256"]
    assert real["llama_sha256"] != sim["llama_sha256"] and real["server_sha256"] != sim["server_sha256"]
    assert real["fixed_followup"] and real["test"] == "retrieve" and sim["test"] == "simulate"

    def timings(t):
        assert t["predicted_n"] > 1 and t["prompt_n"] > 0
        assert abs(t["prompt_n"] * 1000 / t["prompt_ms"] - t["prompt_per_second"]) < .001
        assert abs((t["predicted_n"] - 1) * 1000 / t["predicted_ms"] - t["predicted_per_second"]) < .001

    ref = next(x for x in rows("retrieval") if key(x) == ("cross", "sharecpu", 262144, "v3"))
    assert real["tokens"] == real["timings"]["prompt_n"] == 262144 and not real["timings"]["cache_n"]
    assert real["seed"] == 611 and real["prompt_hash"] == ref["prompt_hash"]
    assert real["expected"] == ref["expected"].split()
    assert real["recovered"] == sum(code in real["returned"] for code in real["expected"])
    assert real["ordered"] == (real["expected"] == real["returned"])
    assert not real["exact"] or real["ordered"]
    timings(real["timings"])
    for name in ("prose", "python"):
        entry = real["followup"][name]
        assert entry["history"] == entry["cache_n"] + entry["prompt_n"] == 262144
        assert entry["cache_n"] >= 262144 - 2048 and entry["task"] == name
        assert entry["predicted_n"] <= entry["token_limit"]
        timings(entry)
    for name in ("code", "prose"):
        ref = next(x for x in rows("requests") if key(x) == ("rates", "sharecpu", 262144, "v3") and x["task"] == name)
        t = sim[name]["timings"]
        assert t["prompt_n"] == 128 and t["cache_n"] == 2112
        assert abs(128000 / t["prompt_ms"] - t["prompt_per_second"]) < .001
        assert sim[name]["prompt_hash"] == ref["prompt_sha256"]
    assert sum("remaining=128 chunk=8" in event for event in sim["activation"]) == 2
    assert abs(sim["prefill"] - 256000 / sum(sim[n]["timings"]["prompt_ms"] for n in ("code", "prose"))) < .001
    print("Checked the default 38b profile, 262K lookup, fixed-length follow-ups and simulated prefill.")


if __name__ == "__main__":
    check()
    check_38b()

