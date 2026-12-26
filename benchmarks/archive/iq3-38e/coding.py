"""Fixed HumanEval+ sample for 38e. Generate visible answers only, without executing them."""
from hashlib import sha256
import json

# First 20 reference-checked tasks from the existing seed-170 sample.
SAMPLE = (103, 75, 38, 11, 139, 123, 110, 51, 25, 86, 59, 49, 154, 2, 157, 61, 98, 48, 92, 108)
FIXTURE = "04228b8a570ff7c346c740b91f0c6a0b323f86a26e903db8477c6f2d10f38819"
PREFIX = ("Complete this Python function. Return the full Python code including the function signature. "
          "No explanations or tests.\n")


def digest(text):
    return sha256(text.encode("utf8")).hexdigest()


def read_cases(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FIXTURE:
        raise ValueError("Use the same HumanEval+ formatted JSONL as the published run")
    items = {item["task_id"]: item for item in map(json.loads, raw.splitlines())}
    return {i: items[f"HumanEval/{i}"] for i in SAMPLE}


def ask(req, record, out, cases):
    for index, task in cases.items():
        prompt = PREFIX + task["prompt"]
        seed = 170000 + index
        r = req("v1/chat/completions", dict(
            messages=[dict(role="user", content=prompt)], seed=seed,
            temperature=1., top_p=.95, top_k=64, min_p=0., reasoning_effort="high",
            reasoning_budget_tokens=1024, max_tokens=4096, stream=False, cache_prompt=False))
        choice = r["choices"][0]
        text = choice["message"].get("content") or ""
        name = "case-" + str(index)
        (out / (name + ".txt")).write_bytes(text.encode("utf8"))
        assert r["timings"]["cache_n"] == 0
        record(name, dict(index=index, seed=seed, visible_hash=digest(text),
                          user_text_sha256=digest(prompt), stop=choice["finish_reason"],
                          timings=r["timings"]))
