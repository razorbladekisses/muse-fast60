"""Require evidence that live 38j diagnostics ran. Reads logs only, never launches a server."""
import argparse
import re
from pathlib import Path

# A flag in the environment or a startup banner cannot satisfy these checks.
COVERAGE = {
    "mask": (r"compact verification tree descriptor validated nq=(?:8|16)\b",
             r"compact verification (?:selected mask validated|dense mask) nq=(?:8|16)\b"),
    "paged": (r"paged Q4_0 validation nq=(?:8|16)\b.*reference=mapped",),
    "refresh": (r"refresh evidence parity pages=[1-9]\d*", r"refresh request=.* published=[1-9]\d*"),
    "gpu": (r"CUDA tree matched CPU construction", r"tree ctx=.* builder=cuda\b",
            r"GPU verifier validated shadow=1 rows=[1-9]\d*"),
    "split": (r"split KV validation width=(?:8|16)\b.*mixed_rows=[1-9]\d*",),
    "fork": (r"tree ctx=.*fork_entries=[1-9]\d*",),
    "recycle": (r"recycle top4 validated deferred=[01] rows=[1-9]\d*", r"tree ctx=.*recycle_source=1\b"),
    "pool": (r"pool validated narrow=\d+ wide=[1-9]\d*",),
    "budget": (r"budget shape=[0-3] rows=(?:8|16) leaves=\d+ verify_us=[1-9]\d* commits=[1-9]\d* censored=0",),
    "second": (r"DFlash2 scratch pass verified primary lattice", r"tree ctx=.*alternate_tokens=[1-9]\d*"),
}
ERROR = re.compile(r"GGML_(?:ASSERT|ABORT)|CUDA error:|(?:Muse 38j|38j ).*(?:mismatch|failed|failure|"
                   r"missing reference|invalid receipt)|illegal memory access|device-side assert", re.I)


def audit(lines, features):
    counts = {k: [0] * len(COVERAGE[k]) for k in features}
    errors = []
    for n, line in enumerate(lines, 1):
        if ERROR.search(line):
            errors.append(n)
        if "Muse 38j" not in line:
            continue
        for name in counts:
            for i, pattern in enumerate(COVERAGE[name]):
                if re.search(pattern, line):
                    counts[name][i] += 1
    return counts, errors


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path)
    cli.add_argument("--only", default=",".join(COVERAGE), help="Comma-separated features to require")
    args = cli.parse_args()
    requested = [part.strip().lower() for part in args.only.split(",")]
    if not set(requested) <= COVERAGE.keys():
        cli.error("Unknown switch. Choose from " + ", ".join(COVERAGE))
    with args.log.open("r", encoding="utf-8-sig", errors="replace") as f:
        counts, errors = audit(f, requested)
    for feature, seen in counts.items():
        print(f"{feature:8}  " + ("observed" if all(seen) else "incomplete"))
        for pattern, count in zip(COVERAGE[feature], seen):
            if not count:
                print(f"          missing {pattern}")
    if errors:
        print("Validation errors on lines", ", ".join(map(str, errors[:16])))
    raise SystemExit(1 if errors else 2 if any(not all(n) for n in counts.values()) else 0)
