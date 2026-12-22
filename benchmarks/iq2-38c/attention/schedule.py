"""Save only the measured timing inputs to the 38c draft controller."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from replay import BENCH, CASES


def read(path):
    return json.loads(path.read_bytes())


def rounds(directory):
    if read(directory / "settings.json")["profile"] != "38c":
        raise ValueError("Expected a 38c calibration run")
    order = read(directory / "order.json")
    if order != list(CASES):
        raise ValueError("Only calibrations with three hash matches may be replayed")
    table = defaultdict(list)
    pattern = re.compile(
        r"task +(\d+) \| Muse LC adaptive DFlash depth=(\d+) drafted=(\d+) accepted=(\d+) round_us=(\d+)"
    )
    for match in pattern.finditer((directory / "server.log").read_text(encoding="utf8", errors="replace")):
        task, depth, draft, hits, elapsed = map(int, match.groups())
        if depth not in (3, 7, 15) or not 0 <= hits <= draft <= depth or elapsed < 1:
            raise ValueError("Invalid draft telemetry")
        table[task].append((depth, draft, hits, elapsed))
    archive = read(BENCH / "results/38c.json")["requests"]
    for case, rows in zip(order, table.values(), strict=True):
        info = read(directory / (case + ".json"))
        old = archive[case]
        if not info["exact_replay"] or any(
            info[k] != old[k] for k in ("prompt_hash", "output_hash", "response_hash")
        ):
            raise ValueError(f"{case} differs from the archived run")
        draft = sum(r[1] for r in rows)
        hits = sum(r[2] for r in rows)
        if not (
            draft <= info["draft_n"] == old["timings"]["draft_n"]
            and hits <= info["accepted"] == old["timings"]["draft_n_accepted"]
        ):
            raise ValueError(f"Unmatched draft counts for {case}")
        print(case, len(rows), "timed DFlash rounds", draft, "drafted", hits, "accepted")
        yield from rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = list(rounds(args.calibration))
    with args.output.open("x", encoding="ascii", newline="\n") as f:
        for row in records:
            print(*row, file=f)
