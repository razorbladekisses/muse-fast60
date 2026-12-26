"""Run paired retrieval and generation tasks on an already loaded one-slot 38b/38c server."""

import ast
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import audit_questions
import heldout

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "iq2-38a-long"))
import budgets
import followup
import measure
import source_questions  # noqa: E402
import stations

WIDTH = 262144
SEED = 1701
INV = "inventory-1701-262016.bin"
SOURCE = "source-88064.bin"


def hash_of(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def disk(request, action, name):
    t = time.perf_counter()
    result = request("slots/0?action=" + action, dict(filename=name))
    result["wall_ms"] = round((time.perf_counter() - t) * 1000, 2)
    return result


def ask(request, p, n, cache, seed=2345):
    a = request(
        "completion",
        dict(
            id_slot=0,
            prompt=p,
            n_predict=n,
            seed=seed,
            temperature=0,
            stream=False,
            cache_prompt=True,
            return_tokens=True,
        ),
    )
    t = a["timings"]
    if (
        a.get("truncated")
        or t["cache_n"] != cache
        or t["prompt_n"] + cache != len(p)
        or not 0 < t["predicted_n"] <= n
    ):
        raise ValueError(
            f"Unexpected prompt/cache or generation length {t}, expected {cache} cached / {len(p)} prompt"
        )
    return a


def describe(p, a):
    t = a["timings"]
    n = t["predicted_n"]
    return dict(
        tokens=len(p),
        prompt_hash=hash_of(p),
        output_hash=hash_of(a["tokens"]),
        stop=a.get("stop_type"),
        timings=t,
        rate=round((n - 1) * 1000 / t["predicted_ms"], 4) if n > 1 else None,
    )


def fixed_template(request):
    # The Muse renderer includes the current date. Replay the prefix with
    # the same envelope so future sessions submit the exact recorded IDs.
    def send(route, body):
        result = request(route, body)
        if route == "apply-template":
            expr = r"(?m)^Current date: [0-9]{4}-[0-9]{2}-[0-9]{2}\."
            result["prompt"], substitutions = re.subn(
                expr, "Current date: 2026-12-20.", result["prompt"], count=1
            )
            if substitutions != 1:
                raise ValueError("Unrecognized template date")
        return result

    return send


def fixtures(request):
    p, codes, pos = measure.inventory(WIDTH, SEED, fixed_template(request), similar=True)
    if hash_of(p[:-128]) != "a8e5481c26c697c2854824ca0e02ceab2ee58b1ecfea527dc94025fbb848af04":
        raise ValueError("Mismatched 38b tokenization")
    return p, codes, pos


def speed_prompts(request, p, codes, *, width=WIDTH, open_turn=False):
    def ids(t):
        return request("tokenize", dict(content=t, add_special=False, parse_special=True))["tokens"]

    for key, prompt, limit in [("prose", followup.STORY, 6144), ("python", followup.LRU, 4096)]:
        turn = ids(
            " to=user<|message|>"
            + "\n".join(codes)
            + "<|eot|><|start|>user<|message|>"
            + prompt
            + "<|eot|><|start|>assistant"
            + ("" if open_turn else " to=user<|message|>")
        )
        # Preserve the original closing question, replacing only adjacent filler.
        end = ids(heldout.OLD_QUESTION)
        if len(turn) + len(end) > 128 or p[-len(end) :] != end:
            raise ValueError((key, len(turn), len(end)))
        query = p[: -len(end) - len(turn)] + end + turn
        assert len(query) == width and query[:-128] == p[:-128]
        yield key, query, limit


def source_fixture(request, tree, audit=False):
    p, files, cases = source_questions.prepare(fixed_template(request), tree)
    if (
        len(p) != 88181
        or hash_of(p[:88064]) != "e652ce2288b9f366f2c411992268e2602dd137490684b1ac60652b95b44b64a5"
    ):
        raise ValueError("Mismatched source tokenization")
    if audit:
        cases = audit_questions.extend(request, source_questions, cases)
    return (
        p[:88064],
        files,
        [(name, p + suffix, expected, reasoning) for name, _, expected, reasoning, _, suffix in cases],
    )


def fill(request, name, prefix, scratch, write):
    f = scratch / name
    if f.exists():
        raise FileExistsError(f)
    a = ask(request, prefix, 1, 0)
    write("fill", describe(prefix, a))
    z = disk(request, "save", name)
    assert z["n_saved"] == len(prefix) and z["n_written"] == f.stat().st_size
    write("save", z)


def run(request, suite, write, tree, scratch, limit=0, save_text=None):
    def replay(name, prefix, p, n, seed=2345):
        assert p[: len(prefix)] == prefix and len(p) <= WIDTH
        d = disk(request, "restore", name)
        if d["n_restored"] != len(prefix):
            raise ValueError(d)
        a = ask(request, p, n, len(prefix), seed)
        return dict(**describe(p, a), restore=d, limit=n), a["content"]

    if suite in ("source-fill", "source", "audit"):
        prefix, files, cases = source_fixture(request, tree, suite == "audit")
        if suite == "source-fill":
            fill(request, SOURCE, prefix, scratch, write)
            return
        for key, q, expected, reasoning in cases:
            info, raw = replay(SOURCE, prefix, q, 2048 if reasoning else 128)
            answer = source_questions.visible(raw, reasoning)
            normalized = " ".join(answer.strip(" \t\r\n" + chr(96)).split())
            write(
                "source-" + key,
                dict(
                    **info,
                    expected=expected,
                    response=answer,
                    correct=normalized == expected,
                    exact=answer == expected,
                    reasoning=reasoning,
                ),
            )
        return
    p, codes, pos = fixtures(request)
    prefix = p[:-128]
    if suite == "cold":
        a = ask(request, p, 192, 0)
        write(
            "cold",
            dict(
                **describe(p, a),
                expected=codes,
                positions=pos,
                limit=192,
                **budgets.verdict(a["content"], codes),
            ),
        )
    if suite == "fill":
        fill(request, INV, prefix, scratch, write)
    if suite in ("named", "historical"):
        info, raw = replay(INV, prefix, p, 192)
        write("named", dict(**info, expected=codes, positions=pos, **budgets.verdict(raw, codes)))
    if suite in ("numbered", "historical"):
        for i, (q, g, e, o) in enumerate(stations.prompts(request, p, SEED, codes)):
            info, raw = replay(INV, prefix, prefix + q[-128:], 96)
            write(
                "stations" + str(i),
                dict(**info, group=g, expected=e, positions=o, **budgets.verdict(raw, e, True)),
            )
    if suite in ("heldout", "extended", "reason"):
        cases = (
            heldout.extended_cases(request, prefix, p)
            if suite == "extended"
            else heldout.build_cases(request, prefix, p, suite == "reason")
        )
        for case in cases:
            info, raw = replay(INV, prefix, case.prompt, case.n_predict)
            if save_text and (suite != "reason" or heldout.FINAL in raw):
                save_text(case.name, raw.split(heldout.FINAL)[-1][:600])
            write(
                case.name,
                dict(
                    **info, expected=case.expected, positions=case.evidence_offsets, **heldout.score(case, raw)
                ),
            )
    if suite in ("speed", "python", "prose"):
        for key, q, n in speed_prompts(request, p, codes):
            if suite not in ("speed", key):
                continue
            info, raw = replay(INV, prefix, q, min(n, limit) if limit else n, 42)
            answer = raw.strip()
            if save_text:
                save_text(key, answer)
            info.update(
                visible_words=len(answer.split()),
                visible_hash=followup.digest(answer),
                no_reasoning="to=self<|message|>" not in raw,
            )
            if key == "python":
                code = re.sub(r"^" + chr(96) * 3 + r"(?:python)?\s*|\s*" + chr(96) * 3 + "$", "", answer)
                try:
                    mod = ast.parse(code)
                    names = {node.name for node in ast.walk(mod) if isinstance(node, ast.FunctionDef)}
                    info.update(
                        syntax_ok=True,
                        methods=sorted({"get", "put", "delete"} & names),
                        tests=sum(s.startswith("test") for s in names),
                    )
                except (SyntaxError, ValueError):
                    info["syntax_ok"] = False
            else:
                info.update(lighthouse="lighthouse" in answer.lower(), stairs="stair" in answer.lower())
            write(key, info)
