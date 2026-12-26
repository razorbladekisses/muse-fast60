"""Validate the released request records without a model, server or saved slots."""

import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results"
ROOT = HERE.parents[2]
WIDTH = 262144
DIRECT = ["credentials_reverse", "three_depots", "indirect_depot", "two_part_counts", "credential_and_count"]
REASON = ["reason-" + k for k in DIRECT]
SPEED = ["prose", "python"]
LISTS = ["long_list1", "long_list2"]
NUMBERS = ["stations0", "stations1"]
CONFIG = json.loads((ROOT / "src/iq2/profiles.json").read_bytes())


def load(stem):
    return json.loads((RESULTS / (stem + ".json")).read_bytes())


def digest(s):
    assert re.fullmatch("[0-9a-f]{64}", s)


def check_rate(row, cache, prefill=False):
    t = row["timings"]
    digest(row["prompt_hash"])
    digest(row["output_hash"])
    assert t["cache_n"] == cache and t["prompt_n"] == row["tokens"] - cache
    n = t["predicted_n"]
    assert 1 <= n <= row.get("limit", 32768)
    assert 0 <= t.get("draft_n_accepted", 0) <= t.get("draft_n", 0)
    assert t["prompt_ms"] > 0 and t["predicted_ms"] >= 0
    if prefill:
        assert cache == 0 and n == 1
        rate = row["tokens"] * 1000 / t["prompt_ms"]
    else:
        assert n > 1
        rate = (n - 1) * 1000 / t["predicted_ms"]
    assert abs(row["rate"] - rate) < 0.000051, (row["rate"], rate)
    if "restore" in row and row["restore"]:
        assert row["restore"]["n_restored"] == cache
    return rate


def snapshots():
    data = load("snapshots")
    inv = data["inventory"]
    assert inv["identical"] and inv["warm"]["output_hash"] == inv["restored"]["output_hash"]
    assert inv["warm"]["prompt_hash"] == inv["restored"]["prompt_hash"]
    for item in ("warm", "restored"):
        req = inv[item]
        assert req["matches"] == 3 and req["exact"]
        assert req["timings"]["cache_n"] == 262016 and req["timings"]["predicted_n"] == 117
    for name, m in data["manifests"].items():
        digest(m["sha256"])
        assert m["file"] == name and m["creator"] == "38b"
        assert (
            m["target_sha256"] == CONFIG["target_sha256"] and m["draft_sha256"] == CONFIG["fast_draft_sha256"]
        )
        assert m["layout"] == dict(
            revision="88405c1af",
            context=1048576,
            slots=1,
            global_kv="q4_0",
            swa_kv="q8_0",
            draft_kv="q8_0",
            prefill_rows=32768,
            question_tail=128,
            ubatch=64,
        )
        record = inv if name.startswith("inventory") else data["source"]
        fill = record.get("initial", record.get("fill"))
        assert record["save"]["n_saved"] == m["prefix_tokens"] == fill["tokens"]
        assert record["save"]["n_written"] == m["bytes"] and record["save"]["filename"] == name
        assert fill["timings"]["cache_n"] == 0 and fill["prompt_hash"] == m["prefix_sha256"]
    assert inv["restore"]["n_restored"] == 262016 and inv["restore"]["n_read"] == inv["bytes"] == 1182563088
    print(
        "38b restart, save / restore seconds", inv["save"]["wall_ms"] / 1000, inv["restore"]["wall_ms"] / 1000
    )
    return data["manifests"]


def quality(rows):
    def hits(keys):
        return sum(rows[k]["matches"] for k in keys)

    for key in DIRECT + REASON + LISTS + ["sum_two_counts", "reason-sum_two_counts"]:
        row = rows[key]
        assert 0 <= row["matches"] <= row["total"] == len(row["expected"])
        assert not row["exact"] or (row["final"] and row["matches"] == row["total"])
        assert row["limit"] == (
            2048 if key in REASON or key.startswith("reason-") else (160 if key in LISTS else 96)
        )
    for key in ["named"] + NUMBERS:
        row = rows[key]
        assert row["ordered"] and row["exact"] and row["found"] == row["expected"] and row["matches"] == 3
    for key in DIRECT + LISTS + NUMBERS:
        assert all(0 <= v < 262016 for v in rows[key]["positions"])
    for key in DIRECT + ["sum_two_counts"]:
        assert rows[key]["positions"] == rows["reason-" + key]["positions"]
        assert rows[key]["expected"] == rows["reason-" + key]["expected"]
    sources = [row for key, row in rows.items() if key.startswith("source-")]
    assert len(sources) == 8 and sum(s["reasoning"] for s in sources) == 2
    for s in sources:
        assert " ".join(s["response"].strip(" \n\t\r" + chr(96)).split()) == s["expected"] and s["correct"]
    assert sum(rows[k]["total"] for k in DIRECT) == 10
    assert all(rows[k]["stop"] == "eos" and rows[k]["no_reasoning"] for k in SPEED)
    assert rows["python"]["syntax_ok"] and rows["python"]["methods"] == ["delete", "get", "put"]
    assert rows["prose"]["lighthouse"] and rows["prose"]["stairs"]
    return (
        hits(LISTS),
        sum(rows[k]["exact"] for k in LISTS),
        hits(DIRECT),
        hits(["sum_two_counts"]),
        hits(REASON),
        hits(["reason-sum_two_counts"]),
    )


def paired(manifests):
    pair = [load(k) for k in ("38b", "38c")]
    a, b = (v["requests"] for v in pair)
    assert set(a) == set(b) and len(b) == 27
    evidence = load("lru-check")
    for key in a:
        for field in ("prompt_hash", "tokens", "limit", "expected", "positions", "group", "reasoning"):
            assert a[key].get(field) == b[key].get(field), (key, field)
        assert a[key]["restore"]["filename"] == b[key]["restore"]["filename"]
    for run, score in zip(pair, [(19, 0, 3, 0, 3, 0), (20, 0, 3, 0, 4, 1)]):
        rows = run["requests"]
        cfg = run["settings"]
        name = cfg["profile"]
        assert sorted(k for session in cfg["sessions"] for k in session) == sorted(rows)
        assert cfg["nmax"] == ("7" if name == "38b" else "15")
        profile = CONFIG["long_cache"]["question" if name == "38b" else "38c"].copy()
        if name == "38c":
            # The original 38c archive predates source priority and targeted reads.
            assert profile.pop("MUSE_LC_38C_ADAPTIVE_REFRESH") == "1"
            assert "MUSE_LC_38C_ADAPTIVE_REFRESH" not in cfg["env"]
        assert all(cfg["env"].get(k) == v for k, v in profile.items())
        for key, row in rows.items():
            m = manifests[row["restore"]["filename"]]
            assert m["bytes"] == row["restore"]["n_read"]
            cache = m["prefix_tokens"]
            assert cache == (88064 if key.startswith("source-") else 262016)
            assert row["tokens"] == WIDTH if cache == 262016 else 88181 < row["tokens"] < 89000
            check_rate(row, cache)
        assert quality(rows) == score
        lru = evidence[name]
        assert rows["python"]["tests"] == lru["passed"]
        assert lru["puts"] + lru["deletes"] + lru["gets"] == lru["random_operations"] == 10000
        assert lru["evictions"] == 2021 and lru["markdown_fences"]
        digest(lru["raw_sha256"])
        inventory = [r for r in rows.values() if r["tokens"] == WIDTH]
        print(
            name,
            "retrieval / prose / LRU",
            *[rows[k]["rate"] for k in ["named"] + SPEED],
            "median restore / tail ms",
            median(r["restore"]["wall_ms"] for r in inventory),
            median(r["timings"]["prompt_ms"] for r in inventory),
            "retrieval",
            score,
        )
    for label, run in load("repeats").items():
        for key in SPEED:
            x = run[key]
            check_rate(x, 262016)
            target = a if label.startswith("38b") else b
            assert x["prompt_hash"] == target[key]["prompt_hash"]
            if label == "38c-pre1" and key == "prose":
                assert x["stop"] == "limit" and x["timings"]["predicted_n"] == x["limit"] == 2560
            else:
                assert x["stop"] == "eos" and x["output_hash"] == target[key]["output_hash"]
    return a, b


def diagnostics():
    diag = load("staging")
    control, candidate = diag["control"], diag["candidate"]
    assert (
        len(control["pages"]) == 26
        and control["pages"] == candidate["pages"]
        and control["layers"] == candidate["layers"]
    )
    assert all(len(set(row)) == len(row) == 96 for row in control["pages"])
    for needle in (26214, 131072, 235929):
        assert all(needle // 256 in row for row in control["pages"])
    assert (
        set(control["requests"]) == set(candidate["requests"]) == set(diag["questions"])
        and len(diag["questions"]) == 14
    )
    for k in diag["questions"]:
        x, y = control["requests"][k], candidate["requests"][k]
        assert x["output_hash"] == y["output_hash"] and x["prompt_hash"] == y["prompt_hash"]
        for v in (x, y):
            check_rate(v, 88064 if k.startswith("source-") else 262016)
    for group in [False, True]:
        ids = [k for k in control["requests"] if k.startswith("source-") == group]
        print(
            "Staged scoring",
            len(ids),
            "questions, median ms",
            *[median(c["requests"][k]["timings"]["prompt_ms"] for k in ids) for c in (control, candidate)],
        )
    assert set(candidate["proposals"]) == {"3", "7", "15"} and candidate["phases"]["1:0"] > 0
    assert any("sharing staged keys" in x for x in candidate["events"])
    for n in (4, 8, 16):
        assert any(f"verified attention nq={n} " in x and "relative_L2=0" in x for x in candidate["events"])
    errors = [float(x.split("max_error=")[1]) for x in diag["native"] if "max_error=" in x]
    assert len(errors) == 6 and max(errors) < 3e-7
    assert sum("bitwise equal" in x for x in diag["native"]) == 2
    trials = load("experiments")
    for task in SPEED:
        for _, trial in trials.items():
            check_rate(trial[task], 262016)
        indexed = {tag: run[task] for tag, run in trials.items() if tag.startswith("index-")}
        assert len(indexed) == 4 and len({candidate["output_hash"] for candidate in indexed.values()}) == 1
        print(
            task,
            "history off/on",
            *[round(mean(x["rate"] for k, x in indexed.items() if state in k), 2) for state in ["off", "on"]],
        )
    assert trials["linear"]["server"] == trials["tree16"]["server"]


def controls(a, b):
    data = load("same-build")
    ref = data["requests"]
    assert data["control"]["hashes"] == load("38c")["settings"]["hashes"]
    assert data["control"]["env"] == load("38b")["settings"]["env"]
    assert set(ref) == set(a)
    for k, row in ref.items():
        check_rate(row, a[k]["timings"]["cache_n"])
        assert row["prompt_hash"] == a[k]["prompt_hash"] and row["limit"] == a[k]["limit"]
    identical = sum(r["output_hash"] == a[k]["output_hash"] for k, r in ref.items())
    print("38b on release build, matching outputs", identical, "/", len(a), "retrieval", quality(ref))
    for name, rows in data["capped"].items():
        assert set(rows) == set(SPEED)
        for k, v in rows.items():
            check_rate(v, 262016)
            assert v["prompt_hash"] == a[k]["prompt_hash"] and v["stop"] == "limit"
            assert v["limit"] == v["timings"]["predicted_n"] == 512
        print(name, "fixed 512 prose / LRU", *[rows[k]["rate"] for k in SPEED])
    lines = load("visible-lines")
    for name, rows in (("38b", a), ("38c", b)):
        for key, visible in lines[name].items():
            x = rows[key]
            assert x["matches"] == sum(i == j for i, j in zip(visible, x["expected"]))
            assert x["exact"] == (x["expected"] == visible)
    audit = load("code-audit")
    left, right = audit["38b"], audit["38c"]
    assert set(left) == set(right) and len(left) == 10
    for key, row in left.items():
        assert row["prompt_hash"] == right[key]["prompt_hash"]
        assert row["expected"] == right[key]["expected"]
    for name, rows in audit.items():
        assert sum(row["reasoning"] for row in rows.values()) == 4
        for k, v in rows.items():
            check_rate(v, 88064)
            assert v["limit"] == (2048 if v["reasoning"] else 128)
            normalized = " ".join(v["response"].strip(" \n\t\r" + chr(96)).split())
            assert v["correct"] == (normalized == v["expected"])
        print(name, "new C++ questions", sum(v["correct"] for v in rows.values()), "/ 10")


def draft_accounting():
    archive = load("drafts")
    for key in ("38b", "38c", "short"):
        summary = load(key)["requests"]
        for task, metrics in archive[key].items():
            row = summary[task]
            assert set(metrics) == {"ngram-simple", "draft-dflash2"}
            for field, flag in (("accepted", "draft_n_accepted"), ("proposed", "draft_n")):
                assert sum(part[field] for part in metrics.values()) == row["timings"].get(flag, 0)
            for part in metrics.values():
                assert 0 <= part["accepted"] <= part["proposed"]
            if task in ("prose", "python", "named"):
                assert metrics["ngram-simple"]["proposed"] == 0
    assert set(archive["38c"]) == set(load("38c")["requests"])


def sensitivity(candidate):
    test = load("initial48")
    assert test["settings"]["hashes"] == load("38c")["settings"]["hashes"]
    assert test["settings"]["env"] == load("38c")["settings"]["env"] | {"MUSE_LC_38C_INITIAL": "48"}
    baseline = candidate | load("code-audit")["38c"] | load("same-build")["capped"]["38c"]
    requests = test["requests"]
    assert len(requests) == 20
    for k, row in requests.items():
        ref = baseline[k]
        assert row["prompt_hash"] == ref["prompt_hash"] and row["limit"] == ref["limit"]
        assert row.get("expected") == ref.get("expected")
        check_rate(row, ref["timings"]["cache_n"])
    for name, rows in [("8 tokens", baseline), ("48 tokens", requests)]:
        print(
            name,
            "lists / fields / sum / C++ / capped prose / LRU",
            sum(rows[t]["matches"] for t in LISTS),
            sum(rows[t]["matches"] for t in REASON),
            rows["reason-sum_two_counts"]["matches"],
            sum(rows[t]["correct"] for t in requests if t.startswith("source-audit-")),
            *[rows[k]["rate"] for k in SPEED],
        )
    sys.path.insert(0, str(HERE))
    import compare

    assert compare.table(compare.archived()) == (RESULTS / "comparison.csv").read_text(encoding="utf8")


def portable():
    data = load("portable")
    for run in data["early"].values():
        assert run["baseline"]["prompt_hash"] == run["enabled"]["prompt_hash"]
        for case in ("baseline", "enabled"):
            check_rate(run[case], 0)
            assert run[case]["correct"]
    for tag, row in data["sweep"].items():
        check_rate(row, 130944)
        assert row["prompt_hash"] == data["fixture"]["prompt_hash"]
        assert "VHM-5481" in row["response"] and row["code"]
        assert row["position"] == all(str(n) in row["response"] for n in data["fixture"]["affected"])
        assert row["position"] == (tag in ("base", "initial48", "initial64"))
    for tag, row in data["cold"].items():
        check_rate(row, 0)
        assert row["correct"] and row["prompt_hash"] == data["fixture"]["prompt_hash"]
    for tag, row in data["release"].items():
        check_rate(row, 130944)
        assert row["correct"] and row["position"] and row["prompt_hash"] == data["fixture"]["prompt_hash"]
        assert row["output_hash"] == data["sweep"]["base" if tag == "baseline" else "initial48"]["output_hash"]
    assert data["release_metadata"]["cuda_sha256"] == load("38c")["settings"]["hashes"]["ggml-cuda.dll"]
    print("Resident probe (full / initial 48)", *[v["rate"] for v in data["release"].values()])


def prefill(b):
    run = load("cold")
    row = run["request"]
    assert run["settings"]["hashes"] == load("38c")["settings"]["hashes"]
    assert row["tokens"] == WIDTH and row["prompt_hash"] == b["named"]["prompt_hash"]
    check_rate(row, 0)
    assert row["exact"] and row["matches"] == 3
    with (HERE.parent / "iq2-38a-long/retrieval.csv").open(encoding="utf8", newline="") as f:
        ref = next(r for r in csv.DictReader(f) if r["run"] == "question" and r["mode"] == "question")
    assert ref["prompt_hash"] == row["prompt_hash"] and ref["recovered"] == "3"
    print("Cold prefill / named decode", 1000 * WIDTH / row["timings"]["prompt_ms"], row["rate"])


def short():
    data = load("short")
    assert data["settings"]["hashes"] == load("38c")["settings"]["hashes"]
    rows = {k.removeprefix("short-"): v for k, v in data["requests"].items()}
    with (HERE.parent / "iq2-decode/38b.csv").open(encoding="utf8", newline="") as f:
        ref = {r["task"]: r for r in csv.DictReader(f) if r["profile"] == "38b"}
    assert len(rows) == 10 and set(rows) == set(ref)
    for key, row in rows.items():
        r = ref[key]
        assert (int(r["limit"]), int(r["seed"]), int(r["input_tokens"])) == (
            row["limit"],
            row["seed"],
            row["tokens"],
        )
        assert r["input_sha256"] == row["prompt_hash"] and r["metric"] == row["metric"]
        assert row["matched_38b"] == (row["visible_hash"] == r["output_sha256"])
        check_rate(row, 0, row["metric"] == "prefill")
    code = [rows[f"python{i}"]["timings"] for i in range(3)]
    pooled = 1000 * sum(r["predicted_n"] - 1 for r in code) / sum(r["predicted_ms"] for r in code)
    print(
        "Short Python / prose / LRU",
        pooled,
        median(rows[f"prose{i}"]["rate"] for i in range(3)),
        rows["lru"]["rate"],
    )
    print(
        "Short visible matches", sum(r["matched_38b"] for r in rows.values() if r["metric"] == "decode"), "/ 7"
    )
    print("Prefill", *[rows["pp" + str(n)]["rate"] for n in (16384, 42165, 168561)])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    original, candidate = paired(snapshots())
    diagnostics()
    controls(original, candidate)
    sensitivity(candidate)
    prefill(candidate)
    short()
    draft_accounting()
    portable()
    print("38c result checks passed")
