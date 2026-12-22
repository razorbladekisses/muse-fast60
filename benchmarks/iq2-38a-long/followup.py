"""Time visible writing and code in a real, already populated 1M conversation."""
import ast
import hashlib
import json
import re

STORY = "Write a 900-word mystery set in a lighthouse with a missing staircase. Open with dialogue and include a surprise ending."
LRU = ("Implement a Python LRU cache in a single runnable .py file with configurable capacity, O(1) lookups and automatic eviction. "
       "Include get, put, and delete methods, type hints, unit tests and brief complexity comments. Use only the standard library. "
       "Return only the complete Python code.")
# Allow room for a retrieval reply, two follow-ups, their prompts, and speculative verification.
RESERVE = 8192


def digest(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def visible_turns(request, first_prompt, first_reply, checkpoint=None, keep_text=False, fixed=False):
    def ids(text):
        return request("tokenize", dict(content=text, parse_special=True, add_special=False))["tokens"]

    eot = ids("<|eot|>")
    assert len(eot) == 1
    prompt = list(first_prompt)
    generated = list(first_reply)
    result = {}
    for task, prompt_text, limit in (("prose", STORY, 2560), ("python", LRU, 4096)):
        if fixed:
            # Each follow-up branches directly from the retrieval answer.
            prompt = list(first_prompt)
            generated = list(first_reply)
        assert generated
        prompt.extend(generated)
        if prompt[-1] != eot[0]:
            prompt.extend(eot)
        # Supply the final answer channel only, with no answer text, sample code, or story prefix.
        prompt.extend(ids("<|start|>user<|message|>" + prompt_text +
                          "<|eot|><|start|>assistant to=user<|message|>"))
        if fixed:
            # Shorten only the filler just before the closing inventory question.
            # All three depot codes lie at or before 90% of the original prompt.
            n = len(first_prompt)
            extra = len(prompt) - n
            assert n == 262144 and 0 < extra < 1024
            del prompt[n-128-extra:n-128]
            assert len(prompt) == n
        assert len(prompt) + limit + 64 <= 1048576
        a = request("completion", dict(prompt=prompt, temperature=0, seed=42, n_predict=limit,
                                       return_tokens=True, stream=False, cache_prompt=True))
        t = a["timings"]
        generated = a["tokens"]
        assert len(generated) == t["predicted_n"] and t["predicted_n"] > 1
        assert not a.get("truncated") and t["cache_n"] + t["prompt_n"] == len(prompt)
        assert t["cache_n"] >= len(first_prompt) - 2048, "Server did not reuse the long prompt"
        content = a["content"].strip()
        assert content and "to=self<|message|>" not in content
        score = dict(task=task, history=len(prompt), prompt_hash=digest(json.dumps(prompt)),
                     output_hash=digest(content), stop=a.get("stop_type"), visible_words=len(content.split()),
                     token_limit=limit, **t)
        if keep_text:
            score["text"] = content
        if task == "prose":
            score.update(mentions_lighthouse="lighthouse" in content.lower(), mentions_stairs="stair" in content.lower())
        else:
            code = re.sub(r"^" + chr(96)*3 + r"(?:python)?\s*|\s*" + chr(96)*3 + "$", "", content)
            try:
                ast.parse(code)
                score["syntax_ok"] = True
            except (SyntaxError, ValueError):
                score["syntax_ok"] = False
        result[task] = score
        if checkpoint:
            checkpoint(task, score)
    return result

