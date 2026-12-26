"""Compare the two real 262K follow-ups at temperature 1 for each seed."""
import argparse
from hashlib import sha256
from pathlib import Path

from quality import check
from summarize import counters, export, load, rates
from turn import visible
from inventory38e import reader_draft


def collect(path, profile):
    meta = load(path / "run.json")
    assert meta["profile"] == profile and meta["suite"] == "sampled-long" and meta["finished"]
    assert len(set(meta["seeds"])) == len(meta["seeds"])
    opened = meta.get("open_turn", False)
    rows = []
    snapshots = set()
    for seed in meta["seeds"]:
        folder = path / str(seed)
        report = load(folder / "report.json")
        results = report["results"]
        assert list(results) == ["snapshot", "prose", "python"]
        snap = results["snapshot"]
        draft = reader_draft(snap, meta)
        snapshots.add(snap["sha256"])
        for task in ("prose", "python"):
            r = results[task]
            t = r["timings"]
            assert seed == r["seed"] and r["tokens"] == 262144
            assert r["restore"]["n_restored"] == t["cache_n"] == snap["prefix_tokens"] == 262016
            assert t["prompt_n"] == 128
            n = t["predicted_n"] - 1
            a = t["draft_n_accepted"]
            assert 0 <= a < n and abs(n * 1000/t["predicted_ms"] - t["predicted_per_second"]) < .01
            answer = (folder / (task + ".txt")).read_bytes()
            assert sha256(answer).hexdigest() == r["visible_hash"]
            text = answer.decode("utf8")
            # The original direct run preceded the channel-aware exporter.
            if "response_format" in r:
                response_format = r["response_format"]
            else:
                assert not opened
                text, response_format = visible(text, opened)
            q = check("lighthouse" if task == "prose" else "lru", text, r["stop"])
            rows.append(dict(
                profile=profile, seed=seed, task=task, cached=t["cache_n"],
                open_turn=opened, response_format=response_format,
                restore_ms=r["restore"]["wall_ms"], prompt=t["prompt_n"], prompt_ms=t["prompt_ms"],
                output_tokens=n + 1, decode_ms=t["predicted_ms"], decode_tps=round(t["predicted_per_second"], 3),
                accepted=a, proposed=t["draft_n"], tokens_per_step=round(n/(n-a), 4), stop=r["stop"],
                code_checks=q.get("passed", q.get("status", "")),
                cache_operations_passed=q.get("randomized_operations_passed", ""),
                words=q.get("words", ""), opens_in_dialogue=q.get("opening_dialogue", ""),
                complete_sentence=q.get("complete_sentence", ""),
                length_within_10pct=q.get("near_900_words", ""),
                repeated_8gram_max=q.get("most_repeated_8_words", ""), prompt_sha256=r["prompt_hash"],
                prefix_sha256=snap["prefix_sha256"], snapshot_sha256=snap["sha256"],
                target_sha256=snap["target_sha256"], draft_sha256=draft,
                answer_sha256=sha256(text.encode("utf8")).hexdigest()))
    assert len(snapshots) == 1
    for task in ("python", "prose"):
        items = [r for r in rows if r["task"] == task]
        print(profile, task, rates(items))
        complete = [r for r in items if r["stop"] == "eos" and r["response_format"] != "no_final"]
        if complete and len(complete) < len(items):
            print(profile, task, len(complete), "completed", rates(complete))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("Run without -O")
    left = collect(args.baseline, "38d")
    right = collect(args.candidate, "38e")
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert all(a[k] == b[k] for k in ("seed", "task", "open_turn", "prefix_sha256", "target_sha256", "prompt_sha256"))
        assert a["draft_sha256"] != b["draft_sha256"]
    args.out.mkdir(parents=True, exist_ok=True)
    opened = left[0]["open_turn"]
    export(args.out / ("open-long.csv" if opened else "sampled-long.csv"), left + right)
    counters(args.candidate, right, args.out, "open-" if opened else "long-")


if __name__ == "__main__":
    main()
