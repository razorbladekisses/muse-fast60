"""Check the 38a/38b short-prompt comparison without starting a server."""
from pathlib import Path
import csv
import json
import re
from statistics import median

HERE = Path(__file__).resolve().parent


def read_csv(name):
    with (HERE / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def rate(record):
    if record["metric"] == "decode":
        return 1000 * (int(record["output_tokens"]) - 1) / float(record["decode_ms"])
    assert record["metric"] == "prefill"
    return 1000 * int(record["input_tokens"]) / float(record["prefill_ms"])


def pooled(records):
    return 1000 * sum(int(x["output_tokens"]) - 1 for x in records) / sum(float(x["decode_ms"]) for x in records)


def check():
    records = read_csv("38b.csv")
    tasks = json.loads((HERE / "prompts.json").read_text(encoding="utf8"))
    assert len(tasks) == 7
    group = {(x["profile"], x["task"]): x for x in records}
    assert len(group) == len(records) == 27
    for x in records:
        assert int(x["cached"]) == 0
        assert 0 < int(x["output_tokens"]) <= int(x["limit"])
        assert 0 <= int(x["accepted"]) <= int(x["drafted"])
        assert abs(rate(x) - float(x["tok_s"])) < 0.000001
        for field in ("input_sha256", "output_sha256"):
            assert re.fullmatch("[0-9a-f]{64}", x[field])
    for task in tasks:
        a, b = group["38a", task], group["38b", task]
        for field in ("input_sha256", "input_tokens", "limit", "seed", "metric"):
            assert a[field] == b[field], (task, field)
        assert a["metric"] == "decode" and a["seed"] == "42"
        assert int(a["limit"]) == (1024 if task.startswith("prose") else 32768)
        assert a["stop"] in ("stop", "length", "boundary") and b["stop"] in ("stop", "length", "boundary")
    common = set(tasks) | {"pp16384", "pp42165", "pp168561"}
    for task in common:
        a, b = group["38b-sparse", task], group["38b", task]
        for field in ("input_sha256", "input_tokens", "limit", "seed", "metric"):
            assert a[field] == b[field], (task, field)
    for profile in ("38a", "38b-sparse", "38b"):
        code = [group[profile, f"python{i}"] for i in range(3)]
        prose = [group[profile, f"prose{i}"] for i in range(3)]
        scores = (pooled(code), median(map(rate, prose)), rate(group[profile, "lru"]))
        print(profile, "Python / prose / LRU", *(f"{v:.2f}" for v in scores))
    prior = {int(x["prompt_n"]): x["hash"] for x in read_csv("prefill.csv") if x["tag"] == "iq2-1m-38a"}
    for n in (16384, 42165, 168561):
        x = group["38b", f"pp{n}"]
        assert int(x["input_tokens"]) == n and x["metric"] == "prefill"
        assert x["limit"] == "1" and x["seed"] == "2345"
        if n != 168561:
            assert x["input_sha256"] == prior[n]
        print("Prefill", n, "38b-sparse", round(rate(group["38b-sparse", f"pp{n}"]), 1), "38b", round(rate(x), 1))


if __name__ == "__main__":
    check()
