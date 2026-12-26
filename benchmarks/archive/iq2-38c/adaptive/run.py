"""Run the 38c comparison once, using an existing trusted slot and one server at a time."""

import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import report
else:
    import report

HERE = Path(__file__).resolve().parent
# Counterbalance the first and last fixed-length pairs. No two servers coexist.
ORDER = (
    "quality-on",
    "challenge-on",
    "challenge-early",
    "challenge-pages",
    "challenge-off",
    "quality-off",
    "full-on",
    "full-off",
    "fixed-off-1",
    "fixed-on-1",
    "fixed-on-2",
    "fixed-off-2",
    "fixed-off-3",
    "fixed-on-3",
    "pages",
    "checks",
    "period64",
    "new-pages",
    "new-checks",
    "new-period64",
    "live",
)


def command(name, args):
    mode, suites, cap, trace = report.RUNS[name]
    if not set(suites) <= set(report.SUITES):
        raise ValueError("Only saved-prefix comparisons are supported")
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-B",
        "-u",
        HERE.parent / "benchmark.py",
        "38c",
        *suites,
        "--models",
        args.models,
        "--cache",
        args.cache,
        "--key-file",
        args.key_file,
        "--out",
        args.out / name,
        "--device",
        args.device,
        "--port",
        str(args.port),
    ]
    if name != "live":
        cmd.extend(["--adaptive-refresh", mode])
    if args.server:
        cmd.extend(["--server", args.server])
    if cap:
        cmd.extend(["--limit", str(cap)])
    if trace:
        cmd.append("--trace-refresh")
    if name in ("period64", "new-period64"):
        cmd.extend(["--refresh-interval", "64"])
    return cmd


def record(args, name, event):
    point = dict(run=name, event=event, utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    try:
        point["gpu"] = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                args.device,
                "--query-gpu=name,power.limit,pstate,clocks.mem,memory.used,temperature.gpu",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    with (args.out / "sessions.jsonl").open("a", encoding="utf8") as log:
        log.write(json.dumps(point) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "cache", "key-file", "out"):
        ap.add_argument("--" + key, required=True, type=Path)
    ap.add_argument("--server", type=Path, help="Explicit 38c server path")
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", type=int, default=18796)
    ap.add_argument("--only", choices=ORDER, nargs="+", help="Run just these trials in the given order")
    args = ap.parse_args()
    names = args.only or ORDER
    if len(set(names)) != len(names):
        ap.error("Use each trial at most once")
    slot = args.cache / report.SNAPSHOT
    if not slot.is_file() or not slot.with_suffix(".bin.json").is_file():
        ap.error("This comparison needs the existing 262016-token slot and its metadata")
    args.out.mkdir(exist_ok=False, parents=True)
    for name in names:
        print(name, flush=True)
        record(args, name, "start")
        subprocess.run(command(name, args), check=True)
        record(args, name, "end")
    if not args.only:
        subprocess.run(
            [sys.executable, "-B", HERE / "report.py", "--collect", args.out, "--data", args.out / "results"],
            check=True,
        )


if __name__ == "__main__":
    main()
