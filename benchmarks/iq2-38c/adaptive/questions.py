"""Fresh record keys on the saved inventory. Nothing here is imported by the inference server."""

import random

import heldout
import paired

SAMPLE_SEED = 914753
CHALLENGE_SEED = 318166


def samples(challenge=False):
    # Exclude all questions in the historical, original reasoning and two long list suites.
    taken = set(random.Random(heldout.SEED).sample(range(1500, 14000, 5), 6))
    taken.update((12355, 1875, 7310, 9325, 2080, 3510, 11700, 995))
    candidates = sorted(set(range(600, 17700, 5)) - taken)
    taken.update(random.Random(50439).sample(candidates, 24))
    taken.add(15805)
    old_bins = {2772, 11008, 16611, 1382, 12163}
    if challenge:
        original, counts = samples()
        taken.update(i for pair in original for i in pair)
        old_bins.update(i for pair in counts for i in pair)
    rng = random.Random(CHALLENGE_SEED if challenge else SAMPLE_SEED)

    # One earlier and one later record for each pair. No retries based on answers.
    def pairs(pool, n):
        early = rng.sample([i for i in pool if 800 <= i < 8400], n)
        late = rng.sample([i for i in pool if 9400 <= i < 17500], n)
        return list(zip(early, late))

    stations = pairs(sorted(set(candidates) - taken), 7 if challenge else 16)
    bins = pairs([i for i in range(800, 17500) if i % 5 and i not in old_bins], 9 if challenge else 4)
    return stations, bins


def build(request, p, challenge=False):
    def ids(s):
        return request("tokenize", dict(content=s, parse_special=True, add_special=False))["tokens"]

    prefix = p[:-128]
    tail = ids(heldout.OLD_QUESTION)
    if len(p) != heldout.WIDTH or p[-len(tail) :] != tail:
        raise ValueError("Unexpected inventory or question")
    filler = p[len(prefix) : -len(tail)]
    doc = heldout._pack(prefix)
    codes = dict(heldout._station_codes())

    def station(i):
        value = codes[i]
        line = f"Depot Station {i} access code is {value}.\n"
        return value, heldout._evidence_offset(doc, heldout._pack(ids(line)))

    def quantity(i, color):
        blue, red = i * 7 % 89, i * 11 % 91
        line = f"Bin {i} holds {blue} blue and {red} red parts.\n"
        return str(blue if color == "blue" else red), heldout._evidence_offset(doc, heldout._pack(ids(line)))

    def case(name, question, answers):
        suffix = ids("\n\n" + question + "<|eot|><|start|>assistant")
        k = 128 - len(suffix)
        if not 0 <= k <= len(filler):
            raise ValueError((name, "bad tail length", k))
        expected, positions = zip(*answers)
        if any(heldout.CODE.fullmatch(v) and v in question for v in expected):
            raise ValueError("Question contains the answer")
        label = "reason-challenge_" if challenge else "reason-new_"
        return heldout.Case(label + name, prefix + filler[:k] + suffix, expected, positions, 2048)

    stations, bins = samples(challenge)
    if challenge:
        # This set was held back from the decision to wait for a complete
        # source prefix. Every request needs two different ordered fields.
        for i, (lo, hi) in enumerate(stations[:4]):
            a, b = (hi, lo) if i % 2 else (lo, hi)
            yield case(
                f"reverse_{i + 1:02}",
                f"The outbound route was Depot Station {a} followed by Depot Station {b}. "
                "For the return trip, list the access codes in reverse visit order. One code per line.",
                [station(b), station(a)],
            )
        for i, (lo, hi) in enumerate(bins[:6]):
            a, b = (hi, lo) if i % 2 else (lo, hi)
            x, y = ("red", "blue") if i % 3 == 0 else ("blue", "red")
            yield case(
                f"parts_{i + 1:02}",
                f"Fill the first line of a tally with the {x} part count for Bin {a}. "
                f"Fill the next line with the {y} part count for Bin {b}. Print only those two integers.",
                [quantity(a, x), quantity(b, y)],
            )
        for i in range(6):
            a = stations[4 + i // 2][i % 2]
            b = bins[6 + i // 2][1 - i % 2]
            color = "red" if i % 3 else "blue"
            fields = [
                (f"the number of {color} parts held by Bin {b}", quantity(b, color)),
                (f"the access code of Depot Station {a}", station(a)),
            ]
            if i % 2:
                fields.reverse()
            yield case(
                f"mixed_{i + 1:02}",
                f"I need {fields[0][0]} and then {fields[1][0]}. "
                "Print just those two values, each on its own line, in that order.",
                [value for _, value in fields],
            )
        return
    for i, (low, high) in enumerate(stations):
        a, b = (high, low) if i % 4 in (1, 2) else (low, high)
        left, right = station(a), station(b)
        if i < 12:
            word, target = ("smaller", min(a, b)) if i % 2 else ("larger", max(a, b))
            template = (
                "A courier can stop at Depot Station {a} or Depot Station {b}. Only the station with the "
                "{word} number is on the route. Reply with its access code alone."
                if i < 6
                else "Compare the identifiers of Depot Station {a} and Depot Station {b}. For the {word} of "
                "these identifiers, what is the door credential? Output just the access code."
            )
            yield case(
                f"choice_{i + 1:02}", template.format(a=a, b=b, word=word), [left if target == a else right]
            )
        else:
            yield case(
                f"pair_{i - 11:02}",
                f"Our stops are Depot Station {a}, followed by Depot Station {b}. "
                "Look up each door credential. Return the two access codes in route order, one per line.",
                [left, right],
            )
    for i, (low, high) in enumerate(bins):
        a, b = (low, high) if i < 2 else (high, low)
        x, y = ("blue", "red") if i % 2 else ("red", "blue")
        yield case(
            f"stock_{i + 1:02}",
            f"An order needs all the {x} parts from Bin {a} and all the {y} parts from Bin {b}. "
            "What are those two quantities? Reply with just the two counts in that order, one per line.",
            [quantity(a, x), quantity(b, y)],
        )


def run(request, write, challenge=False):
    p, _, _ = paired.fixtures(request)
    # Check every record and prompt length before scoring the first answer.
    cases = list(build(request, p, challenge))
    for c in cases:
        restore = paired.disk(request, "restore", paired.INV)
        if restore["n_restored"] != heldout.PREFIX_ROWS or c.prompt[:-128] != p[:-128]:
            raise ValueError("Unexpected prefix or restore size")
        ans = paired.ask(request, c.prompt, c.n_predict, heldout.PREFIX_ROWS)
        write(
            c.name,
            dict(
                **paired.describe(c.prompt, ans),
                restore=restore,
                limit=c.n_predict,
                expected=c.expected,
                positions=c.evidence_offsets,
                **heldout.score(c, ans["content"]),
            ),
        )
