"""Separate DFlash2 and prompt matching using cumulative counters in a fresh server log."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import re
from pathlib import Path

from summarize import export, load

STATS = re.compile(
    r"statistics\s+(ngram-simple|draft-dflash2): #calls\(b,g,a\) =\s*(\d+)\s+\d+\s+\d+, "
    r"#gen drafts =\s*(\d+), #acc drafts =\s*\d+, #gen tokens =\s*(\d+), #acc tokens =\s*(\d+),"
)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf8")).hexdigest()


def split(folder):
    run = load(folder / "run.json")
    suite = run["suite"]
    assert run["finished"] and suite in ("chat", "coding", "sampled-long")
    if run.get("open_turn"):
        assert suite == "sampled-long"
        suite = "open-long"
    samples = ["sample-170"] if suite == "coding" else [str(n) for n in run["seeds"]]
    requests = []
    for sample in samples:
        report = load(folder / sample / "report.json")
        assert run["profile"] == report["profile"] and run["suite"] == report["suite"]
        for task, item in report["results"].items():
            if task == "snapshot":
                continue
            name = f"HumanEval/{item['index']}" if suite == "coding" else task
            requests.append((name, int(item.get("seed", sample)), item["timings"]))
    out = [dict(profile=run["profile"], suite=suite, task=task, seed=seed) for task, seed, _ in requests]
    log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
    previous = {}
    for method, index, rounds, proposed, accepted in STATS.findall(log):
        stem = "ngram" if method == "ngram-simple" else "dflash"
        index = int(index)
        assert 1 <= index <= len(out)
        row = out[index-1]
        for key, value in (("rounds", rounds), ("proposed", proposed), ("accepted", accepted)):
            column = stem + "_" + key
            assert column not in row
            row[column] = int(value) - previous.get(column, 0)
            assert row[column] >= 0
            previous[column] = int(value)
    for row, (_, _, timing) in zip(out, requests):
        for field, name in (("draft_n", "proposed"), ("draft_n_accepted", "accepted")):
            assert timing[field] == row["dflash_" + name] + row["ngram_" + name], (row, timing[field])
        for method in ("ngram_", "dflash_"):
            assert row[method + "accepted"] <= row[method + "proposed"]
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Optional runtime and settings table")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O")
    rows, manifest = [], []
    for folder in args.folders:
        results = split(folder)
        meta = load(folder / "run.json")
        config = meta["settings"]
        libs = meta["binaries"]
        manifest.append(dict(profile=meta["profile"], suite=results[0]["suite"], requests=len(results),
                             device=meta["device"], target=meta["target"], draft=meta["draft"],
                             settings_sha256=digest(config), binaries_sha256=digest(libs),
                             server_impl_sha256=libs["llama-server-impl.dll"], model_library_sha256=libs["llama.dll"],
                             common_sha256=libs["llama-common.dll"], cuda_sha256=libs["ggml-cuda.dll"]))
        d = sum(r["dflash_accepted"] for r in results)
        n = sum(r["ngram_accepted"] for r in results)
        print(results[0]["profile"], results[0]["suite"], len(results), "answers, accepted DFlash2", d, "n-gram", n)
        rows.extend(results)
    assert len(rows) == len({(r["profile"], r["suite"], r["task"], r["seed"]) for r in rows})
    export(args.out, rows)
    if args.manifest:
        export(args.manifest, manifest)


if __name__ == "__main__":
    main()
