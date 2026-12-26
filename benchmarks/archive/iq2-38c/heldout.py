"""Blind lookup questions on the existing seed-1701 competing inventory."""

import hashlib
import random
import re
import struct
from dataclasses import dataclass

WIDTH = 262144
PREFIX_ROWS = WIDTH - 128
SEED = 1701
OLD_QUESTION = (
    "\nReturn only the three access codes for Alder, Birch and Cedar in order, one per line. "
    "Do not explain.<|eot|><|start|>assistant"
)
FINAL = "to=user<|message|>"
ANSWER_START = "<|eot|><|start|>assistant " + FINAL
ANSWER_END = re.compile(r"<\|(?:eot|end|start)\|>")
CODE = re.compile(r"[A-Z]{3}-[0-9]{4}")


@dataclass
class Case:
    name: str
    prompt: list[int]
    expected: tuple[str, ...]
    evidence_offsets: tuple[int, ...]
    n_predict: int = 96


def _codes():
    rng = random.Random(SEED + WIDTH)
    return {
        "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3)) + "-" + str(rng.randrange(1000, 10000))
        for _ in range(3)
    }


def _station_codes():
    reserved = _codes()
    rng = random.Random(SEED + 2 * WIDTH)
    for station in range(0, 20000, 5):
        while True:
            code = (
                "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3)) + "-" + str(rng.randrange(1000, 10000))
            )
            if code not in reserved:
                yield station, code
                break


def _pack(tokens):
    return struct.pack(f"<{len(tokens)}i", *tokens)


def _evidence_offset(document, record):
    # Search whole token IDs. The packed sequence can also match at unaligned byte offsets.
    found = -1
    start = 0
    while True:
        at = document.find(record, start)
        if at < 0:
            break
        if at % 4 == 0:
            if found >= 0:
                raise ValueError("Inventory record is ambiguous")
            found = at // 4
        start = at + 1
    if found < 0:
        raise ValueError("Inventory record is missing")
    return found


def build_cases(request, prefix, original_prompt, reasoning=False):
    """Apply alternative final questions to the identical saved prefix."""
    prefix = list(prefix)
    original_prompt = list(original_prompt)
    if len(prefix) != PREFIX_ROWS or len(original_prompt) != WIDTH or original_prompt[:PREFIX_ROWS] != prefix:
        raise ValueError("Expected the original 262K prompt and its 262016-row prefix")

    def encode(text):
        return request("tokenize", dict(content=text, parse_special=True, add_special=False))["tokens"]

    old_tail = encode(OLD_QUESTION)
    if original_prompt[-len(old_tail) :] != old_tail:
        raise ValueError("Unexpected original inventory question")
    filler = original_prompt[PREFIX_ROWS : -len(old_tail)]
    document = _pack(prefix)
    codes = dict(_station_codes())
    # Keep the historical numbered-depot test separate.
    seen_stations = set(random.Random(SEED).sample(range(1500, 14000, 5), 6))

    def station(number):
        if number in seen_stations:
            raise ValueError(f"Station {number} appears in the original station suite")
        seen_stations.add(number)
        code = codes[number]
        line = f"Depot Station {number} access code is {code}.\n"
        return code, _evidence_offset(document, _pack(encode(line)))

    def bin_quantity(number, color):
        if color not in ("blue", "red"):
            raise ValueError("Unknown inventory color")
        blue, red = number * 7 % 89, number * 11 % 91
        line = f"Bin {number} holds {blue} blue and {red} red parts.\n"
        value = blue if color == "blue" else red
        return str(value), _evidence_offset(document, _pack(encode(line)))

    cases = []

    def add(name, question, evidence, expected=None):
        expected = tuple(value for value, _ in evidence) if expected is None else tuple(expected)
        offsets = tuple(at for _, at in evidence)
        if len(offsets) > 1 and max(offsets) - min(offsets) < WIDTH // 4:
            raise ValueError(f"{name} evidence is too close together")
        if any(CODE.fullmatch(value) and value in question for value in expected):
            raise ValueError(f"{name} leaks an answer")
        tail = encode("\n\n" + question + ("<|eot|><|start|>assistant" if reasoning else ANSWER_START))
        filler_count = WIDTH - PREFIX_ROWS - len(tail)
        if not 0 <= filler_count <= len(filler):
            raise ValueError(f"{name} question tail does not fit the recorded document")
        cases.append(
            Case(
                ("reason-" if reasoning else "") + name,
                prefix + filler[:filler_count] + tail,
                expected,
                offsets,
                2048 if reasoning else 96,
            )
        )

    add(
        "credentials_reverse",
        "What credentials would open the facilities labeled Depot Station 15805 and Depot Station 1875? "
        "Give exactly two access codes in that order, one per line.",
        [station(15805), station(1875)],
    )
    add(
        "three_depots",
        "A driver is visiting Depot Station 7310, then Depot Station 9325, then Depot Station 2080. "
        "List the three door credentials in travel order, one access code per line.",
        [station(7310), station(9325), station(2080)],
    )
    add(
        "indirect_depot",
        "Choose the higher-numbered station from Depot Station 3510 and Depot Station 11700. "
        "Look up that facility's entry credential and return only its access code on one line.",
        [station(11700)],
    )
    add(
        "two_part_counts",
        "A stock check needs the quantities from Bin 2772 and Bin 11008. "
        "Give the count of red parts in Bin 2772 first and the count of blue parts in Bin 11008 second. "
        "Give only two integers, one per line.",
        [bin_quantity(2772, "red"), bin_quantity(11008, "blue")],
    )
    add(
        "credential_and_count",
        "For a dispatch sheet, give the entry credential for Depot Station 995 on the first line. "
        "On the second line give how many red parts Bin 16611 contains. Give only the code and the integer.",
        [station(995), bin_quantity(16611, "red")],
    )
    operands = [bin_quantity(1382, "blue"), bin_quantity(12163, "blue")]
    add(
        "sum_two_counts",
        "How many blue parts are in Bin 1382 and Bin 12163 combined? "
        "Retrieve both blue-part counts and add them. Write just the total as one integer.",
        operands,
        [str(sum(int(value) for value, _ in operands))],
    )
    return cases


def score(case, raw):
    """Score visible answer lines, honoring the final channel in the prompt."""
    digest = hashlib.sha256(raw.encode("utf8")).hexdigest()
    text = raw.split(FINAL, 1)[-1] if FINAL in raw else raw
    if case.name.startswith("reason-") and FINAL not in raw:
        text = ""
    # A model can still emit a new role marker despite the direct-answer prefix.
    text = ANSWER_END.split(text, maxsplit=1)[0]
    if "<|message|>" in text or "to=self" in text or "to=commentary" in text:
        text = ""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    line_hits = [i < len(lines) and lines[i] == want for i, want in enumerate(case.expected)]
    return dict(
        final=bool(lines),
        matches=sum(line_hits),
        line_hits=line_hits,
        total=len(case.expected),
        exact=tuple(lines) == case.expected,
        response_hash=digest,
    )


# Fixed before measuring 38c. Answers extend beyond the initial dense span.
def extended_cases(request, prefix, p):
    if len(prefix) != PREFIX_ROWS or p[:PREFIX_ROWS] != prefix or len(p) != WIDTH:
        raise ValueError("Unrecognized document")

    def encode(s):
        return request("tokenize", dict(content=s, parse_special=True, add_special=False))["tokens"]

    document = _pack(prefix)
    codes = dict(_station_codes())
    order = random.Random(50439)
    exclude = set(random.Random(SEED).sample(range(1500, 14000, 5), 6)) | {
        12355,
        1875,
        7310,
        9325,
        2080,
        3510,
        11700,
        995,
    }
    candidates = sorted(set(range(600, 17700, 5)) - exclude)
    chosen = order.sample(candidates, 24)
    for key, group in [("long_list1", chosen[:12]), ("long_list2", chosen[12:])]:
        want = tuple(codes[j] for j in group)
        offsets = tuple(
            _evidence_offset(document, _pack(encode(f"Depot Station {j} access code is {codes[j]}.\n")))
            for j in group
        )
        question = (
            "\n\nFind the access codes of these twelve Depot Stations in the log. "
            "Return only the twelve codes in the following order, one code per line. "
            "Do not include the station numbers. Station numbers: " + ", ".join(map(str, group)) + "."
        )
        tail = encode(question + ANSWER_START)
        if not 40 < len(tail) <= 128:
            raise ValueError(len(tail))
        query = p[: -len(tail)] + tail
        yield Case(key, query, want, offsets, 160)
