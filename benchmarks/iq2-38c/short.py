"""Replay the 38b short-prompt fixtures with their original token and stop limits."""

import csv
import hashlib
import json
from pathlib import Path

import paired

HERE = Path(__file__).resolve().parents[1] / "iq2-decode"


def run(request, suite, write):
    prompts = json.loads((HERE / "prompts.json").read_bytes())
    with (HERE / "38b.csv").open(encoding="utf8", newline="") as f:
        reference = {row["task"]: row for row in csv.DictReader(f) if row["profile"] == "38b"}

    def complete(name, ids):
        ref = reference[name]
        key = paired.hash_of(ids)
        if key != ref["input_sha256"] or len(ids) != int(ref["input_tokens"]):
            raise ValueError("Prompt differs from original 38b " + name)
        limit = int(ref["limit"])
        prefill = ref["metric"] == "prefill"
        options = {} if prefill else dict(stop=["<|eot|>", "<|eom|>", "<|start|>"])
        ans = request(
            "completion",
            dict(
                prompt=ids,
                seed=int(ref["seed"]),
                temperature=0,
                n_predict=limit,
                cache_prompt=False,
                stream=False,
                return_tokens=True,
                **options,
            ),
        )
        info = paired.describe(ids, ans)
        timings = ans["timings"]
        if (
            ans.get("truncated")
            or timings["prompt_n"] != len(ids)
            or timings.get("cache_n", 0)
            or not 0 < timings["predicted_n"] <= limit
        ):
            raise ValueError("Unexpected cache reuse, truncation or output length")
        text = ans["content"]
        if not prefill and (
            not text.strip()
            or any(t in text for t in ("to=self", "<think>", "<|message|>", "<|start|>", "</think>"))
        ):
            raise ValueError("Expected a direct response")
        if prefill:
            info["rate"] = round(1000 * len(ids) / timings["prompt_ms"], 4)
        digest = hashlib.sha256(text.encode()).hexdigest()
        write(
            "short-" + name,
            dict(
                **info,
                visible_hash=digest,
                matched_38b=digest == ref["output_sha256"],
                limit=limit,
                seed=int(ref["seed"]),
                metric=ref["metric"],
            ),
        )

    if suite == "short":
        render = paired.fixed_template(request)

        def encode(text):
            prompt = render(
                "apply-template",
                dict(
                    messages=[dict(role="user", content=text)], chat_template_kwargs=dict(enable_thinking=False)
                ),
            )["prompt"]
            anchor = "<|start|>assistant"
            if text not in prompt or anchor not in prompt:
                raise ValueError("Unexpected template")
            prompt = prompt.rsplit(anchor, 1)[0] + anchor + " to=user<|message|>"
            return request("tokenize", dict(content=prompt, add_special=True, parse_special=True))["tokens"]

        warmup = encode("Reply only with the word ready.")
        request(
            "completion",
            dict(prompt=warmup, n_predict=32, seed=42, temperature=0, cache_prompt=False, stream=False),
        )
        for key in ["lru", "prose0", "prose1", "prose2", "python2", "python0", "python1"]:
            complete(key, encode(prompts[key]))
    else:
        text = "".join(f"Bin {j} holds {j * 7 % 89} blue and {j * 11 % 91} red parts.\n" for j in range(14000))
        tokens = request("tokenize", dict(content=text, add_special=True))["tokens"]
        for n in [16384, 42165] if suite == "prefill" else [168561]:
            complete("pp" + str(n), tokens[:n])
