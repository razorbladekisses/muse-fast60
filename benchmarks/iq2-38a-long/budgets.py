"""Disentangle a short answer limit from missing evidence in an already filled chat."""
import hashlib
import re


def verdict(text, expected, direct=False):
    channel = "to=user<|message|>"
    answer = text.split(channel)[-1].split("<|eot|>")[0].strip() if direct or channel in text else ""
    found = re.findall(r"(?<![A-Z0-9])[A-Z]{3}-[0-9]{4}(?![A-Z0-9])", answer)
    return dict(final=bool(answer), found=found, matches=sum(code in found for code in expected),
                ordered=found == expected, exact=answer.splitlines() == expected,
                response_hash=hashlib.sha256(text.encode("utf8")).hexdigest())


def compare(request, prompt, raw, ids, stop, expected, checkpoint=None):
    assert len(prompt) + 2304 <= 1048576 and len(ids) <= 192
    result = {}

    def ask(tokens, limit):
        a = request("completion", dict(prompt=tokens, n_predict=limit, temperature=0, seed=2345,
                                      cache_prompt=True, return_tokens=True, stream=False))
        t = a["timings"]
        assert not a.get("truncated") and t["prompt_n"]+t["cache_n"] == len(tokens)
        assert t["cache_n"] >= len(prompt)-4096, "Unexpected long prompt recomputation"
        assert len(a["tokens"]) == t["predicted_n"] and 0 < t["predicted_n"] <= limit
        return a["content"], a.get("stop_type"), t

    def save(name, item):
        result[name] = item
        if checkpoint:
            checkpoint(name, item)

    role = request("tokenize", dict(content=" to=user<|message|>", add_special=False, parse_special=True))["tokens"]
    # Test direct extraction first so it can reuse a recent SWA checkpoint.
    direct, dstop, dt = ask(prompt + role, 192)
    save("direct", dict(limit=192, new_prompt=len(prompt)+len(role), added=dt["predicted_n"],
                        generated=dt["predicted_n"], stop=dstop, timings=dt,
                        **verdict(direct, expected, direct=True)))
    if stop == "limit":
        # Preserve the original generated prefix exactly. Do not add a role
        # or a separator to the continuation of the same answer.
        extra, xstop, xt = ask(prompt + ids, 2048-len(ids))
        save("extended", dict(limit=2048, new_prompt=len(prompt)+len(ids), added=xt["predicted_n"],
                              generated=len(ids)+xt["predicted_n"], stop=xstop, timings=xt,
                              **verdict(raw+extra, expected)))
    else:
        save("extended", dict(limit=2048, new_prompt=0, added=0, generated=len(ids), stop=stop, timings={},
                              **verdict(raw, expected)))
    return result

