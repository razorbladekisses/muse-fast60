"""Check the 313 target matrices covered by the GSQ-RCO projection inventory."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
import struct
import sys
from typing import NamedTuple


FIXTURE = Path(__file__).with_name("projections.csv")
LAYERS = 52
SHAPES = {
    "attn_q": (6656, 4096),
    "attn_gate": (6656, 4096),
    "attn_output": (4096, 6656),
    "ffn_gate": (6656, 19968),
    "ffn_up": (6656, 19968),
    "ffn_down": (19968, 6656),
    "output": (6656, 202048),
}
EXPECTED_COUNTS = {
    "attn_q": {"IQ1_M": 4, "IQ1_S": 3, "IQ2_S": 5, "IQ2_XS": 6, "IQ2_XXS": 7,
               "IQ3_S": 7, "IQ3_XXS": 9, "IQ4_XS": 1, "Q2_0": 2, "Q2_K": 2, "Q3_K": 4, "Q4_K": 2},
    "attn_gate": {"IQ1_M": 6, "IQ1_S": 4, "IQ2_S": 6, "IQ2_XS": 9, "IQ2_XXS": 7,
                  "IQ3_S": 3, "IQ3_XXS": 6, "IQ4_XS": 1, "Q2_0": 1, "Q2_K": 6, "Q3_K": 2, "Q4_K": 1},
    "attn_output": {"IQ2_S": 3, "IQ2_XXS": 1, "IQ3_S": 19, "IQ3_XXS": 9,
                    "IQ4_XS": 5, "Q2_0": 1, "Q2_K": 1, "Q3_K": 12, "Q4_K": 1},
    "ffn_gate": {"IQ1_M": 3, "IQ1_S": 3, "IQ2_S": 14, "IQ2_XS": 4, "IQ2_XXS": 4,
                 "IQ3_S": 6, "IQ3_XXS": 13, "Q2_K": 3, "Q3_K": 2},
    "ffn_up": {"IQ2_S": 14, "IQ2_XS": 1, "IQ3_S": 12, "IQ3_XXS": 12, "Q2_0": 3, "Q2_K": 7, "Q3_K": 3},
    "ffn_down": {"IQ1_S": 1, "IQ2_S": 6, "IQ2_XS": 2, "IQ3_S": 18,
                 "IQ3_XXS": 12, "IQ4_XS": 1, "Q2_0": 1, "Q2_K": 4, "Q3_K": 7},
    "output": {"IQ4_XS": 1},
}
# Values come from enum ggml_type and the block structs in ggml-common.h.
GGML_TYPES = {
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
    42: ("Q2_0", 64, 18),
}
BLOCKS = {name: (elements, nbytes) for name, elements, nbytes in GGML_TYPES.values()}
PACKED_TYPES = {"IQ3_XXS", "IQ3_S", "IQ2_S"}
DENSE_TYPES = {"IQ1_S", "IQ2_XS", "IQ2_XXS", "IQ4_XS", "Q2_0", "Q2_K", "Q3_K"}
PAIR_TYPES = PACKED_TYPES | (DENSE_TYPES - {"IQ4_XS"}) | {"IQ1_M"}
VERIFY_WIDTHS = tuple(range(2, 17))
PREFILL_WIDTHS = (64, 128)
WIDTHS = VERIFY_WIDTHS + PREFILL_WIDTHS
PAIR_ROUTES = {"packed-pair", "mixed-pair", "prefill-pair"}
VERIFY_SHAPES = set(SHAPES.values())


class Projection(NamedTuple):
    name: str
    dtype: str
    k: int
    m: int


def roles():
    for layer in range(LAYERS):
        for role in SHAPES:
            if role != "output":
                yield f"blk.{layer}.{role}.weight", role
    yield "output.weight", "output"


ROLES = dict(roles())


class GGUFHeader:
    # Fixed widths of the numeric GGUF metadata types in bytes.
    WIDTHS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def __init__(self, file, file_size):
        self.file = file
        self.file_size = file_size

    def take(self, size):
        value = self.file.read(size)
        if len(value) != size:
            raise ValueError("Truncated GGUF header")
        return value

    def nat(self, width):
        return int.from_bytes(self.take(width), "little")

    def skip(self, size):
        if size > self.file_size - self.file.tell():
            raise ValueError("Truncated GGUF header")
        self.file.seek(size, 1)

    def string(self, *, read=False):
        length = self.nat(8)
        if read:
            if length > 1 << 20:
                raise ValueError("Oversized GGUF header string")
            return self.take(length).decode("utf-8")
        self.skip(length)

    def skip_value(self, kind):
        if kind == 8:
            self.string()
        elif kind == 9:
            item_type, count = struct.unpack("<IQ", self.take(12))
            if item_type == 8:
                if count > (self.file_size - self.file.tell()) // 8:
                    raise ValueError("Truncated GGUF string array")
                for _ in range(count):
                    self.string()
            elif item_type in self.WIDTHS:
                self.skip(count * self.WIDTHS[item_type])
            else:
                raise ValueError(f"Unsupported GGUF array type {item_type}")
        elif kind in self.WIDTHS:
            self.skip(self.WIDTHS[kind])
        else:
            raise ValueError(f"Unsupported GGUF metadata type {kind}")

    def projections(self):
        if self.take(8) != b"GGUF\x03\x00\x00\x00":
            raise ValueError("Expected little-endian GGUF v3")
        tensor_count, metadata_count = struct.unpack("<QQ", self.take(16))
        if not (0 < tensor_count <= 100_000 and metadata_count <= 100_000):
            raise ValueError("Invalid GGUF header counts")
        arch = None
        for _ in range(metadata_count):
            key, kind = self.string(read=True), self.nat(4)
            if key == "general.architecture" and kind == 8:
                arch = self.string(read=True)
            else:
                self.skip_value(kind)
        if arch != "muse-glimmer":
            raise ValueError("Expected the Muse-Glimmer target architecture")
        wanted = {}
        for _ in range(tensor_count):
            name, rank = self.string(read=True), self.nat(4)
            if not 1 <= rank <= 4:
                raise ValueError(f"Invalid tensor rank for {name}")
            shape = tuple(self.nat(8) for _ in range(rank))
            kind = self.nat(4)
            self.skip(8)  # Tensor data offset. The payload is never read.
            if name not in ROLES:
                continue
            if name in wanted or rank != 2 or kind not in GGML_TYPES:
                raise ValueError(f"Unexpected projection metadata for {name}")
            wanted[name] = Projection(name, GGML_TYPES[kind][0], *shape)
        missing = ROLES.keys() - wanted.keys()
        if missing:
            raise ValueError(f"Missing GGUF projections: {', '.join(sorted(missing))}")
        return [wanted[name] for name in ROLES]


def read_gguf(path):
    with path.open("rb") as file:
        return GGUFHeader(file, path.stat().st_size).projections()


def read_fixture():
    with FIXTURE.open(encoding="utf8", newline="") as file:
        reader = csv.reader(file)
        if next(reader, ()) != list(Projection._fields):
            raise ValueError("Invalid fixture columns")
        return [Projection(name, dtype, int(k), int(m)) for name, dtype, k, m in reader]


def validate(rows):
    if [p.name for p in rows] != list(ROLES) or len(rows) != 313:
        raise ValueError("Expected all 313 projection names in layer and role order")
    counts = defaultdict(Counter)
    for p in rows:
        role = ROLES[p.name]
        if (p.k, p.m) != SHAPES[role]:
            raise ValueError(f"Unexpected {role} shape for {p.name}: {(p.k, p.m)}")
        counts[role][p.dtype] += 1
    for role, expected in EXPECTED_COUNTS.items():
        if counts[role] != expected:
            raise ValueError(f"{role} type counts changed: {dict(counts[role])}, expected {expected}")


def representatives(rows):
    seen = set()
    for p in rows:
        key = (p.dtype, p.k, p.m, ROLES[p.name])
        if key not in seen:
            yield p
            seen.add(key)


def write_include(path, rows):
    validate(rows)
    first = set(representatives(rows))
    if len(first) != 59:
        raise ValueError("Unexpected number of format and role combinations")
    with path.open("w", encoding="ascii", newline="\n") as file:
        for name, dtype, k, m in rows:
            flag = "true" if Projection(name, dtype, k, m) in first else "false"
            file.write(f'{{ GGML_TYPE_{dtype}, {k}, {m}, "{name}", {flag} }},\n')


def pair_route(gate, up, n):
    if n not in WIDTHS or ROLES[gate.name] != "ffn_gate" or ROLES[up.name] != "ffn_up":
        return None
    if gate.name.replace(".ffn_gate.", ".ffn_up.") != up.name or not {gate.dtype, up.dtype} <= PAIR_TYPES:
        return None
    if "IQ1_M" in (gate.dtype, up.dtype) and "Q3_K" not in (gate.dtype, up.dtype):
        return None
    if n in PREFILL_WIDTHS:
        return "prefill-pair"
    return "packed-pair" if {gate.dtype, up.dtype} <= PACKED_TYPES else "mixed-pair"


def standalone(p, n):
    if n not in WIDTHS:
        return set()
    if n in PREFILL_WIDTHS:
        if p.dtype in PACKED_TYPES:
            return {"prefill-iq"}
        if p.dtype == "Q4_K":
            return {"prefill-q4"}
        if p.dtype == "IQ1_M":
            return {"prefill-iq1m"}
        return {"prefill-mma"} if p.dtype in DENSE_TYPES else set()
    if p.dtype in PACKED_TYPES:
        return {"packed-iq"}
    if p.dtype == "Q4_K":
        return {"packed-q4"}
    if p.dtype == "IQ1_M":
        return {"iq1m-dp4a" if n <= 8 else "iq1m-mma"}
    if (p.dtype == "Q3_K" and n >= 3) or (p.dtype == "IQ4_XS" and n >= 6):
        return {"few-mma"}
    if p.dtype in DENSE_TYPES:
        return {"dense-mma"}
    return set()


def paths(p, n):
    """Accepted backends for the selected GSQ projections on SM86."""
    result = standalone(p, n)
    if result and ROLES[p.name] in {"ffn_gate", "ffn_up"} and p.dtype in PAIR_TYPES:
        if n in PREFILL_WIDTHS:
            result.add("prefill-pair")
        else:
            result.add("mixed-pair")
            if p.dtype in PACKED_TYPES:
                result.add("packed-pair")
    return result


LINE = re.compile(r"Muse 38f dispatch (\S+) (\S+) (\d+) (\d+) (\d+) ([\w-]+)")


def audit(rows, text):
    """Separate graph inputs from host dispatches, and reject stale or misrouted records."""
    expected = {p.name: p for p in rows}
    requests = set()
    selected = defaultdict(set)
    fallback = set()
    for line in text.splitlines():
        match = LINE.search(line)
        if not match:
            if "Muse 38f dispatch " in line:
                raise ValueError("Malformed 38f dispatch record")
            continue
        name, dtype, k, m, n, route = match.groups()
        p = Projection(name, dtype.upper(), int(k), int(m))
        n = int(n)
        if expected.get(name) != p or n not in WIDTHS:
            raise ValueError(f"Unexpected 38f projection in log: {match.group()}")
        if route == "requested":
            requests.add((name, n))
        elif p.dtype == "IQ1_M" and n >= 9 and route == "iq1m-cublas":
            # Specialized conversion still delegates matrix math to cuBLAS.
            fallback.add((name, n))
        elif route in paths(p, n):
            selected[name, n].add(route)
        else:
            raise ValueError(f"Unexpected 38f route: {match.group()}")
    if not requests:
        raise ValueError("No 38f projection requests found. Capture a fresh run with --gsq-audit.")
    if extra := (selected.keys() | fallback) - requests:
        raise ValueError(f"Dispatch without a graph request: {min(extra)}")
    for key in fallback:
        selected.pop(key, None)
    for (name, n), routes in selected.items():
        if routes & PAIR_ROUTES:
            prefix = name.rsplit(".", 2)[0]
            gate = expected[prefix + ".ffn_gate.weight"]
            up = expected[prefix + ".ffn_up.weight"]
            want = pair_route(gate, up, n)
            if (routes & PAIR_ROUTES != {want} or
                    any(want not in selected.get((p.name, n), set()) for p in (gate, up))):
                raise ValueError(f"Inconsistent paired dispatch for {prefix} at width {n}")
    return requests, dict(selected)


def report(rows, log, require_all):
    raw = log.read_bytes()
    text = raw.decode("utf-16" if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else "utf-8", errors="replace")
    requests, selected = audit(rows, text)
    seen = {name for name, _ in selected}
    total = sum(p.k*p.m for p in rows)
    count = sum(p.k*p.m for p in rows if p.name in seen)
    print(f"Recorded 38f routes for {len(seen)}/{len(rows)} matrices ({count/total:.3%} of coefficients)")
    print(f"{len(selected)}/{len(requests)} requested matrix/width combinations dispatched")
    for n in sorted({n for _, n in requests}):
        keys = {key for key in requests if key[1] == n}
        paired = sum(bool(selected.get(key, set()) & PAIR_ROUTES) for key in keys)//2
        print(f"  width {n:3d}   {len(keys & selected.keys()):3d}/{len(keys)} matrices, {paired} FFN pairs")
    missing = sorted(requests - selected.keys())
    if missing:
        print("No 38f route recorded for " + ", ".join(f"{name}@{n}" for name, n in missing))
    if require_all and (len(seen) != len(rows) or missing):
        raise ValueError("Incomplete 38f coverage for the supplied log")


def summary(rows):
    print(f"{len(rows)} GSQ-RCO target projections")
    print("Type           Matrices           Weights   Payload bytes")
    for dtype, (block, nbytes) in sorted(BLOCKS.items()):
        members = [p for p in rows if p.dtype == dtype]
        weights = sum(p.k * p.m for p in members)
        payload = sum(p.k // block * p.m * nbytes for p in members)
        print(f"{dtype:12s} {len(members):10,d} {weights:17,d} {payload:15,d}")
    # The projection inventory excludes attention K/V and embedding lookups.
    # Runtime also checks launch shape, dtype, device and graph layout.
    verify = [p for p in rows if (p.k, p.m) in VERIFY_SHAPES and all(standalone(p, n) for n in VERIFY_WIDTHS)]
    prefill = [p for p in rows if (p.k, p.m) in VERIFY_SHAPES and all(standalone(p, n) for n in PREFILL_WIDTHS)]
    pairs = sum(all(pair_route(rows[6*i + 3], rows[6*i + 4], n) for n in WIDTHS) for i in range(LAYERS))
    total = sum(p.k*p.m for p in rows)
    print(f"Covered {sum(p.k*p.m for p in verify):,} of {total:,} projection coefficients by shape and type")
    print(f"38f eligibility by dimensions and dtype: {len(verify)}/{len(rows)} verification and "
          f"{len(prefill)}/{len(rows)} prefill projections, {pairs}/{LAYERS} FFN gate/up pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, help="Compare the target GGUF's tensor headers with the fixture")
    parser.add_argument("--emit-csv", action="store_true", help="Write canonical CSV to stdout from --gguf")
    parser.add_argument("--log", type=Path, help="Read host dispatch lines captured with --gsq-audit")
    parser.add_argument("--require-all", action="store_true", help="Require every name and every requested width in the log")
    args = parser.parse_args()
    if args.emit_csv and args.gguf is None:
        parser.error("--emit-csv requires --gguf")
    if args.require_all and not args.log or args.log and args.emit_csv:
        parser.error("Use --require-all with --log. Keep --emit-csv separate.")
    try:
        if args.emit_csv:
            actual = read_gguf(args.gguf)
            validate(actual)
            sys.stdout.reconfigure(newline="\n")
            writer = csv.writer(sys.stdout, lineterminator="\n")
            writer.writerow(Projection._fields)
            writer.writerows(actual)
            return
        expected = read_fixture()
        validate(expected)
        if args.gguf:
            actual = read_gguf(args.gguf)
            for old, new in zip(expected, actual):
                if old != new:
                    raise ValueError(f"GGUF and fixture disagree: {old} != {new}")
        summary(expected)
        if args.log:
            report(expected, args.log, args.require_all)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
