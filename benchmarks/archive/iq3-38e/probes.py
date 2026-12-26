"""Export the development runs separately from full answers. Uses only real requests."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from summarize import PROBES, export, load, rates


def entries(folder, label):
    meta = load(folder / "run.json")
    assert meta["finished"] and meta["suite"] == "probe"
    config = meta["settings"]
    flags = {k.lower(): config.get("MUSE_38E_" + k, "0")
             for k in ("SELECTOR", "TREE", "SUFFIX", "BLOCK", "DIAGNOSTICS", "WIDTH", "POOL")}
    if flags["block"] == "1":
        flags["shared"] = config["MUSE_38E_SHARED"]
    if flags["tree"] == "1":
        flags["depth_scale"] = config.get("MUSE_38E_DEPTH_SCALE", "1.04")
    for seed in meta["seeds"]:
        report = load(folder / str(seed) / "report.json")
        assert report["seed"] == seed and report["profile"] == meta["profile"]
        assert list(report["results"]) == [task for task, _ in PROBES]
        for task, result in report["results"].items():
            t = result["timings"]
            n = t["predicted_n"] - 1
            assert n > t["draft_n_accepted"] and t["cache_n"] == 0
            assert result["stop"] == "length"
            yield dict(variant=label, profile=meta["profile"], seed=seed, task=task,
                       output_tokens=n+1, prompt_tokens=t["prompt_n"], decode_ms=t["predicted_ms"],
                       decode_tps=round(t["predicted_per_second"], 3),
                       proposed=t["draft_n"], accepted=t["draft_n_accepted"],
                       draft=meta["draft"], selector=flags["selector"], keep=config.get("MUSE_38E_KEEP", ""),
                       tree=flags["tree"], depth_scale=flags.get("depth_scale", ""), suffix=flags["suffix"],
                       block=flags["block"], shared=flags.get("shared", ""), pool=flags["pool"],
                       forced_width=flags["width"], diagnostics=flags["diagnostics"],
                       server_impl_sha256=meta["binaries"]["llama-server-impl.dll"],
                       model_library_sha256=meta["binaries"]["llama.dll"], answer_sha256=result["visible_hash"])


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("runs", nargs="+", metavar="label=directory")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Use Python without -O")
    rows = []
    groups = defaultdict(list)
    labels = set()
    for run in args.runs:
        label, directory = run.split("=", 1)
        assert label and label not in labels
        labels.add(label)
        for r in entries(Path(directory), label):
            group = "prose" if r["task"] in ("lighthouse", "train") else "code"
            groups[label, group].append(r)
            rows.append(r)
    for (label, group), items in groups.items():
        assert len({r["output_tokens"] for r in items}) == 1
        print(label, group, rates(items))
    export(args.out, rows)


if __name__ == "__main__":
    main()
