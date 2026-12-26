"""Check the paired list, direct-answer and second-document runs with the installed 38c build."""

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

if __package__:
    from . import report
else:
    import report

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import audit_questions  # noqa: E402

sys.path.insert(0, str(BASE.parent / "iq2-38a-long"))
import source_questions  # noqa: E402

require = report.require
SOURCE = "source-88064.bin"
SOURCE_SHA256 = "a2e7aee638744d664ee146c743e96be11a1d1b73d08d29562c78248b726f439b"
REPEATS = report.SUITES["extended"] + report.SUITES["heldout"]
CODE = ["source-" + item[0] for item in source_questions.QUESTIONS]
AUDIT = ["source-audit-" + item[0] for item in audit_questions.CASES]
KEYS = REPEATS + CODE + AUDIT


def read(path):
    return json.loads(path.read_bytes())


def command(args, mode):
    # Exercise the installed default for the second pass. summarize() checks
    # its effective settings against the explicit "on" in the primary runs.
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-B",
        "-u",
        BASE / "benchmark.py",
        "38c",
        "extended",
        "heldout",
        "source",
        "audit",
        "--trace-refresh",
        "--models",
        args.models,
        "--cache",
        args.cache,
        "--key-file",
        args.key_file,
        "--source",
        args.source,
        "--device",
        args.device,
        "--port",
        str(args.port),
        "--out",
        args.collect / ("cross-" + mode),
    ]
    if args.server:
        cmd.extend(["--server", args.server])
    if mode == "off":
        cmd.extend(["--adaptive-refresh", "off"])
    return cmd


def replay(args):
    dirs = [args.collect / ("cross-" + m) for m in ("off", "on")]
    require(not any(p.exists() for p in dirs), "Use a new directory for this replay")
    for mode, path in zip(("off", "on"), dirs):
        start = datetime.datetime.now(datetime.timezone.utc).isoformat()
        subprocess.run(command(args, mode), check=True)
        end = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with (path / "session.json").open("x", encoding="utf8") as f:
            json.dump(dict(start=start, end=end), f)


def collect(folder):
    records = {k: read(folder / (k + ".json")) for k in KEYS}
    widths = [(q["tokens"] + 255) // 256 * 256 for q in records.values()]
    log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
    traces = report.parse(log, widths=widths)
    for q, trace in zip(records.values(), traces, strict=True):
        q["attention"] = trace
    return dict(
        session=read(folder / "session.json"), settings=read(folder / "settings.json"), requests=records
    )


def summarize(pair, primary):
    """Check settings and inputs independently of any changes in model answers."""
    out = {}
    previous = None
    for mode in ("off", "on"):
        row = pair[mode]
        ref = primary["quality-" + mode]
        start, end = [datetime.datetime.fromisoformat(row["session"][k]) for k in ("start", "end")]
        require(
            start.tzinfo and end.tzinfo and start < end and (previous is None or previous <= start),
            "Sessions overlap",
        )
        previous = end
        snapshots = dict(ref["settings"]["snapshots"])
        source = snapshots[SOURCE] = row["settings"]["snapshots"][SOURCE]
        require(source["sha256"] == SOURCE_SHA256 and source["prefix_tokens"] == 88064, "Wrong source slot")
        cfg = dict(ref["settings"], snapshots=snapshots, suites=["extended", "heldout", "source", "audit"])
        require(row["settings"] == cfg, "Profile, cache or installed libraries differ from the main comparison")
        cases = row["requests"]
        require(set(cases) == set(KEYS), "Unexpected checks")
        for k in KEYS:
            q = cases[k]
            other = pair["off"]["requests"][k] if k not in REPEATS else ref["requests"][k]
            identity = ("prompt_hash", "tokens", "expected", "limit", "positions", "reasoning")
            require(all(q.get(key) == other.get(key) for key in identity), k + " changed prompts")
            cached = snapshots[report.SNAPSHOT if k in REPEATS else SOURCE]
            t, d = q["timings"], q["restore"]
            require(
                d["n_restored"] == t["cache_n"] == cached["prefix_tokens"]
                and d["filename"] == cached["file"]
                and d["n_read"] == cached["bytes"]
                and t["cache_n"] + t["prompt_n"] == q["tokens"],
                k + " wrong prefix",
            )
            n = t["predicted_n"]
            rate = round((n - 1) * 1000 / t["predicted_ms"], 4) if n > 1 else None
            require(0 < n <= q["limit"] and q["rate"] == rate, k + " timing")
            e = q["attention"]
            require(e["observed_layers"] == 13, k + " missing question layers")
            if mode == "off":
                require(not e["pages"] and not e["targets"] and "index_us" not in e, k + " unexpected refresh")
            elif n > 1:
                require("index_us" in e, k + " controller inactive")
            if k in REPEATS:
                require(
                    len(q["line_hits"]) == len(q["expected"]) and q["matches"] == sum(q["line_hits"]),
                    k + " recall",
                )
            else:
                normalized = " ".join(q["response"].strip(" \t\r\n" + chr(96)).split())
                require(q["correct"] == (normalized == q["expected"]), k + " source score")
        totals = out[mode] = {
            key: report.metrics([cases[k] for k in report.GROUPS[key]])
            for key in ("extended", "direct", "direct_sum")
        }
        totals["same_repeat_outputs"] = sum(
            cases[k]["output_hash"] == ref["requests"][k]["output_hash"] for k in REPEATS
        )
        for key, keys in (("source", CODE), ("audit", AUDIT)):
            totals[key] = dict(
                correct=sum(cases[k]["correct"] for k in keys),
                questions=len(keys),
                priority=sum(cases[k]["attention"]["pages"] > 0 for k in keys),
                additional=sum(len(cases[k]["attention"]["targets"]) for k in keys),
                same_as_off=sum(
                    cases[k]["output_hash"] == pair["off"]["requests"][k]["output_hash"] for k in keys
                ),
            )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=report.DATA)
    ap.add_argument("--collect", type=Path, help="Parent of cross-off and cross-on")
    ap.add_argument("--run", action="store_true", help="Replay both saved slots sequentially before collecting")
    for name in ("models", "cache", "key-file", "source", "server"):
        ap.add_argument("--" + name, type=Path)
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", type=int, default=18796)
    args = ap.parse_args()
    if args.run and not all((args.collect, args.models, args.cache, args.key_file, args.source)):
        ap.error("--run requires --collect, --models, --cache, --key-file and --source")
    path = args.data / "crosscheck.json"
    primary = read(args.data / "runs.json")
    report.validate(primary)
    if args.collect:
        require(not path.exists(), "Choose a report without a previous cross-check")
        if args.run:
            replay(args)
        pair = {m: collect(args.collect / ("cross-" + m)) for m in ("off", "on")}
    else:
        pair = read(path)["runs"]
    summary = summarize(pair, primary)
    if args.collect:
        with path.open("x", encoding="utf8", newline="\n") as out:
            json.dump(dict(summary=summary, runs=pair), out, indent=2, allow_nan=False)
            out.write("\n")
    else:
        require(summary == read(path)["summary"], "Stale summary")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
