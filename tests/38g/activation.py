"""Read a fresh 38g server log without contacting the server or printing prompt text."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

# Use execution markers, never the profile name or the environment. Many are
# logged once per process, so marker counts are not operation counts.
MARKERS = {
    "hidraft": r"staged [1-9]\d* sampled historical draft rows",
    "budget": r"Muse 38g predictive verification budget active",
    "register": r"Muse 38g register (IQ[24]_XS) dispatch active",
    "maskfree": r"Muse compact tree visibility active on resident KV layers",
    "graph": r"Muse 38g CUDA segment replay active",
    "commit": r"Muse 38g deferred greedy commit active",
    "pages": r"Muse 38g historical GPU page cache active, [1-9]\d* rows per global layer",
    "overlap": r"Muse 38g overlapped verification batch active",
    "prefill": r"Muse 38g resident GSQ prefill active \(256 rows\)",
    "tree": r"Muse 38g wide sibling verification committed \((24|32) rows\)",
    "heads": r"Muse 38g per-KV-head sparse attention enabled",
    "compensate": r"Muse 38g omitted attention compensation active",
    "recovery": r"Muse 38g one-step repetition recovery active",
    "persist": r"Muse 38g persistent paired Q/K RMSNorm and RoPE active",
    "mixed": r"Muse 38g mixed KV attention uses original F16 hot rows and Q4 cold rows",
}
FALLBACKS = {
    "draft archive allocation": "unable to allocate HiDraft archive metadata",
    "draft history storage": "insufficient memory for historical draft rows",
    "draft history staging": "insufficient memory for draft staging",
    "GPU page bank allocation": "historical page cache could not allocate",
    "mixed KV allocation": "mixed KV allocation failed",
    "stateful sampler": "Muse IQ2 stateful sampler fallback",
}


def scan(lines):
    rules = {name: re.compile(pattern) for name, pattern in MARKERS.items()}
    observed = set()
    detail = {"register": set(), "tree": set()}
    fallback = Counter()
    for line in lines:
        if "Muse" in line or "sampled historical draft rows" in line:
            for name, pattern in rules.items():
                match = pattern.search(line)
                if match:
                    observed.add(name)
                    if name in detail:
                        detail[name].add(match[1])
        for reason, text in FALLBACKS.items():
            if text in line:
                fallback[reason] += 1
    return {"observed": sorted(observed), "unseen": sorted(set(MARKERS) - observed),
            "details": {key: sorted(values) for key, values in detail.items() if values},
            "fallback_messages": dict(fallback)}


def read_log(path):
    with path.open("rb") as file:
        bom = file.read(2)
    # Windows PowerShell redirection often writes UTF-16LE.
    encoding = "utf-16" if bom in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    with path.open(encoding=encoding, errors="replace") as lines:
        return scan(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--require", nargs="+", choices=sorted(MARKERS), default=[],
                        help="Fail if a marker is missing for any specified feature")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = read_log(args.log)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Observed markers for {len(result['observed'])}/{len(MARKERS)} features")
        for name in MARKERS:
            state = "observed" if name in result["observed"] else "unseen"
            values = result["details"].get(name, [])
            print(f"{name:12} {state:10} {', '.join(values)}".rstrip())
        for reason, count in result["fallback_messages"].items():
            print(f"Fallback messages for {reason} ({count})")
    if set(args.require).intersection(result["unseen"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
