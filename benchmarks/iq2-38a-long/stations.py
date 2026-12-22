"""Ask about six ordinary records after the named-depot test, using the same cache."""
from budgets import verdict
import hashlib
import json
import random
import struct


def prompts(request, prompt, seed, codes):
    def ids(text):
        return request("tokenize", dict(content=text, parse_special=True, add_special=False))["tokens"]

    n = len(prompt)
    assert n == 262144
    # Use a different RNG from the one which generated the values. Samples
    # are drawn before checking for survival in the token-sliced inventory.
    sample = random.Random(seed)
    chosen = sample.sample(range(1500, 14000, 5), 6)
    groups = [chosen[:3], chosen[3:]]
    decoys = random.Random(seed+2*n)
    records = {}
    for j in range(0, max(chosen)+1, 5):
        while True:
            code = "".join(decoys.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3)) + "-" + str(decoys.randrange(1000, 10000))
            if code not in codes:
                break
        if j in chosen:
            records[j] = code

    def packed(v):
        return struct.pack("<%di" % len(v), *v)

    document = packed(prompt)
    offsets = {}
    for j, code in records.items():
        needle = packed(ids(f"Depot Station {j} access code is {code}.\n"))
        at = document.find(needle)
        if at < 0 or at % 4 or document.find(needle, at+1) >= 0:
            raise ValueError(f"Station {j} is missing or ambiguous in this seed")
        offsets[j] = at//4

    def ending(names):
        return ("\nReturn only the three access codes for " + names +
                " in order, one per line. Do not explain.<|eot|><|start|>assistant")

    old = ids(ending("Alder, Birch and Cedar"))
    assert prompt[-len(old):] == old
    for group in groups:
        question = ending("Station %d, Station %d and Station %d" % tuple(group))
        query = prompt[:-len(old)] + ids(question+" to=user<|message|>")
        yield query, group, [records[j] for j in group], [offsets[j] for j in group]


def evaluate(request, prompt, seed, codes, checkpoint=None):
    results = []
    for query, stations, expected, offsets in prompts(request, prompt, seed, codes):
        a = request("completion", dict(prompt=query, n_predict=96, temperature=0, seed=2345,
                                       cache_prompt=True, return_tokens=True, stream=False))
        t = a["timings"]
        assert not a.get("truncated") and t["cache_n"] >= len(prompt) - 4096
        assert t["cache_n"] + t["prompt_n"] == len(query) and 0 < t["predicted_n"] <= 96
        record = dict(stations=stations, expected=expected, offsets=offsets, stop=a.get("stop_type"),
                      prompt_hash=hashlib.sha256(json.dumps(query).encode()).hexdigest(), timings=t,
                      **verdict(a["content"], expected, direct=True))
        results.append(record)
        if checkpoint:
            checkpoint(record)
    return results

