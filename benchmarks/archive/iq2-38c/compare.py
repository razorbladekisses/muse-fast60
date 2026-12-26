"""Produce a side-by-side CSV from two replay directories or the archived 38b and 38c records."""

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "results"


def load(directory, stem):
    return json.loads((directory / (stem + ".json")).read_bytes())


def archived():
    control, candidate = [load(DATA, name)["requests"] for name in ("38b", "38c")]
    extra = load(DATA, "code-audit")
    capped = load(DATA, "same-build")["capped"]
    yield "installed", control, candidate
    yield "same_build", extra["38b"], extra["38c"]
    yield "same_build_512", capped["38b"], capped["38c"]


def user_run(directory):
    rows = {}
    for p in directory.glob("*.json"):
        r = load(directory, p.stem)
        if "prompt_hash" in r and "restore" in r and "timings" in r:
            rows[p.stem] = r
    if not rows:
        raise ValueError(f"Expected individual replay records in {directory}")
    return rows


def fields(row):
    t = row["timings"]
    n = t["predicted_n"]
    rate = (n - 1) * 1000 / t["predicted_ms"] if n > 1 else None
    if not rate or abs(rate - row["rate"]) > 0.000051:
        raise ValueError("Expected a timed generation")
    score = row.get("matches", int(row["correct"]) if "correct" in row else "")
    return [
        row["restore"]["wall_ms"],
        t["prompt_ms"],
        n,
        t["predicted_ms"],
        f"{rate:.4f}",
        row["stop"],
        score,
        row.get("exact", ""),
    ]


def table(groups):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    shared = ["group", "task", "tokens", "cached", "limit", "scored_fields"]
    columns = ["restore_ms", "tail_ms", "generated", "decode_ms", "decode_tps", "stop", "matched", "exact"]
    writer.writerow(
        shared
        + [p + c for p in ("control_", "candidate_") for c in columns]
        + ["candidate_over_control_tps", "same_generated_ids", "prompt_sha256"]
    )
    for group, left, right in groups:
        if set(left) != set(right):
            raise ValueError("Expected the same tasks in both directories")
        for task, x in left.items():
            y = right[task]
            if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", task):
                raise ValueError("Unexpected task name")
            if any(
                x.get(k) != y.get(k)
                for k in ("prompt_hash", "tokens", "limit", "expected", "positions", "reasoning")
            ):
                raise ValueError("Mismatched task: " + task)
            for r in (x, y):
                if (
                    r["restore"]["n_restored"] != x["timings"]["cache_n"]
                    or r["timings"]["cache_n"] != r["restore"]["n_restored"]
                    or r["restore"]["filename"] != x["restore"]["filename"]
                    or r["tokens"] != r["timings"]["prompt_n"] + r["timings"]["cache_n"]
                ):
                    raise ValueError("Mismatched prefix: " + task)
            total = len(x["expected"]) if isinstance(x.get("expected"), list) else 1 if "correct" in x else ""
            writer.writerow(
                [
                    group,
                    task,
                    x["tokens"],
                    x["timings"]["cache_n"],
                    x["limit"],
                    total,
                    *fields(x),
                    *fields(y),
                    f"{y['rate'] / x['rate']:.4f}",
                    x["output_hash"] == y["output_hash"],
                    x["prompt_hash"],
                ]
            )
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out", type=Path, help="New CSV file. Defaults to stdout.")
    args = parser.parse_args()
    if bool(args.control) != bool(args.candidate):
        parser.error("Provide both replay directories or neither")
    if args.control:
        a, b = [load(folder, "settings") for folder in (args.control, args.candidate)]
        if not a.get("snapshots") or a["snapshots"] != b.get("snapshots"):
            parser.error("Use the same snapshot files for both runs")
        groups = [("replay", user_run(args.control), user_run(args.candidate))]
    else:
        groups = archived()
    report = table(groups)
    if args.out:
        with args.out.open("x", encoding="utf8", newline="") as f:
            f.write(report)
    else:
        sys.stdout.write(report)


if __name__ == "__main__":
    main()
