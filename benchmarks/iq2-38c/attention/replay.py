"""Replay the four wrong 38c inventory fields, including the matching 38b runs."""

import argparse
import json
import mmap
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(BENCH))
import benchmark  # noqa: E402
import heldout  # noqa: E402
import paired  # noqa: E402

CASES = {
    "reason-credentials_reverse": [15805, 1875],
    "reason-three_depots": [7310, 9325, 2080],
    "reason-indirect_depot": [11700],
}
STATIONS = [15805, 16805, 1875, 11785, 175, 7310, 17310, 9325, 2080, 11700, 16700, 3510]


def locate(tokens, fragment):
    if not fragment:
        raise ValueError("Empty token span")
    return [i for i in range(len(tokens) - len(fragment) + 1) if tokens[i : i + len(fragment)] == fragment]


def spans(ids, prefix):
    doc = heldout._pack(prefix)
    codes = dict(heldout._station_codes())
    result = []
    for n in STATIONS:
        code = codes[n]
        line = ids(f"Depot Station {n} access code is {code}.\n")
        start = heldout._evidence_offset(doc, heldout._pack(line))
        num = ids(str(n))
        payload = ids(" " + code)
        (i,) = locate(line, num)
        (j,) = locate(line, payload)
        if line[j + len(payload) :] != ids(".\n") or i + len(num) > j:
            raise ValueError("Inventory token boundaries changed")
        result.append(
            dict(
                station=n,
                begin=start,
                id_begin=start + i,
                id_end=start + i + len(num),
                code_begin=start + j,
                code_end=start + j + len(payload),
                end=start + len(line),
            )
        )
    return result


def ranges(ids, tokens, text, lines, question, numbers):
    # Use token offsets only. The saved trace has no completion content outside
    # the public answer fields. Find the last complete final-channel suffix.
    if heldout.FINAL not in text:
        raise ValueError("Missing final channel")
    final = heldout.ANSWER_END.split(text.split(heldout.FINAL)[-1], maxsplit=1)[0]
    if [s.strip() for s in final.strip().splitlines() if s.strip()] != lines:
        raise ValueError("Visible answer differs from the original")
    marker = ids("<|message|>")
    start = max(locate(tokens, marker)) + len(marker)
    suffix = tokens[start:]
    indices = []
    pos = 0
    for n, answer in zip(numbers, lines, strict=True):
        numeric = ids(str(n))
        tail = ids("<|eot|><|start|>assistant")
        qstart = max(locate(question, ids("\n\n"))) + len(ids("\n\n"))
        qend = len(question) - len(tail)
        assert question[qend:] == tail
        (at,) = locate(question[qstart:qend], numeric)
        at += qstart
        # A leading space can merge with the first code token.
        forms = [ids(answer), ids(" " + answer)]
        a, b = min((j, j + len(pattern)) for pattern in forms for j in locate(suffix, pattern) if j >= pos)
        pos = b
        # A final answer may copy a choice already made earlier. Locate the
        # first exact tokenization of that same returned code as a second view.
        first, last = min((j, j + len(pattern)) for pattern in forms for j in locate(tokens, pattern))
        indices.append(
            dict(
                station=n,
                final=[start + a, start + b],
                first=[first, last],
                question_id=[at, at + len(numeric)],
            )
        )
    return dict(question=[qstart, qend], final_start=start, fields=indices)


def trace(request, args):
    def ids(text):
        return request("tokenize", dict(content=text, parse_special=True, add_special=False))["tokens"]

    arch = json.loads((BENCH / "results" / (args.profile + ".json")).read_bytes())
    visible = json.loads((BENCH / "results/visible-lines.json").read_bytes())[args.profile]
    p, _, _ = paired.fixtures(request)
    prefix = p[:-128]
    watch = spans(ids, prefix)
    with (args.out / "attention.bin.spans").open("x", encoding="ascii") as f:
        for w in watch:
            print(*w.values(), file=f)
    benchmark.save(args.out / "spans.json", watch)
    sequence = []
    for case in heldout.build_cases(request, prefix, p, True):
        name = case.name
        if name not in CASES or args.only and name != args.only:
            continue
        old = arch["requests"][name]
        prompt = case.prompt
        if (
            len(prompt) != 262144
            or paired.hash_of(prompt) != old["prompt_hash"]
            or prompt[:-128] != prefix
            or case.n_predict != old["limit"]
            or list(case.expected) != old["expected"]
        ):
            raise ValueError("Request does not match the archived fixture")
        for n, offset in zip(CASES[name], case.evidence_offsets, strict=True):
            assert next(w["begin"] for w in watch if w["station"] == n) == offset
        disk = paired.disk(request, "restore", paired.INV)
        if disk["n_restored"] != len(prefix) or disk["n_read"] != old["restore"]["n_read"]:
            raise ValueError("Incomplete restore")
        print(args.profile, name, "restored", disk["n_restored"], "rows", flush=True)
        ans = paired.ask(request, prompt, case.n_predict, len(prefix))
        info = paired.describe(prompt, ans)
        tokens = ans["tokens"]
        timing = info["timings"]
        score = heldout.score(case, ans["content"])
        matches = (
            info["output_hash"] == old["output_hash"]
            and score["response_hash"] == old["response_hash"]
            and info["stop"] == old["stop"] == "eos"
            and timing["predicted_n"] == old["timings"]["predicted_n"]
        )
        print(
            args.profile,
            name,
            "hash match",
            matches,
            "returned",
            len(tokens),
            "generated",
            timing["predicted_n"],
            "drafted",
            timing.get("draft_n"),
            "accepted",
            timing.get("draft_n_accepted"),
            flush=True,
        )
        info = {k: info[k] for k in ("tokens", "prompt_hash", "output_hash", "stop")}
        info.update(
            request=name,
            restored=disk["n_restored"],
            predicted=timing["predicted_n"],
            returned=len(tokens),
            response_hash=score["response_hash"],
            exact_replay=matches,
            draft_n=timing.get("draft_n"),
            accepted=timing.get("draft_n_accepted"),
        )
        if args.dense_control or args.refresh:
            # A control can change the answer. Only publish valid final code strings.
            raw = ans["content"]
            public = (
                heldout.ANSWER_END.split(raw.split(heldout.FINAL)[-1], maxsplit=1)[0]
                if heldout.FINAL in raw
                else ""
            )
            rows = [line.strip() for line in public.strip().splitlines() if line.strip()]
            info["codes"] = [s if heldout.CODE.fullmatch(s) else None for s in rows]
            info["matches"] = score["matches"]
            info["control"] = "full_decode" if args.dense_control else "refresh"
            if args.refresh:
                # Compare only prefix fingerprints through the first changed
                # verification batch. Never export generated reasoning text.
                info["refresh"] = args.refresh
                info["prefix_sha256"] = {
                    str(j): paired.hash_of(tokens[:j]) for j in (56, 64, 65, 66) if j <= len(tokens)
                }
                if len(rows) == 1 and info["codes"][0]:
                    info.update(ranges(ids, tokens, raw, rows, prompt[-128:], CASES[name]))
            benchmark.save(args.out / (name + ".json"), info)
            sequence.append(name)
            continue
        if not matches:
            benchmark.save(args.out / (name + "-mismatch.json"), info)
            if args.calibrate:
                continue
            raise ValueError("Generation changed during profiling. Do not use this trace.")
        info.update(ranges(ids, tokens, ans["content"], visible[name], prompt[-128:], CASES[name]))
        if not args.calibrate and not (args.out / "attention.bin").is_file():
            raise ValueError("The CUDA probe captured no data")
        benchmark.save(args.out / (name + ".json"), info)
        sequence.append(name)
    if not sequence and not args.calibrate:
        raise ValueError("No matching prompts")
    benchmark.save(args.out / "order.json", sequence)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", choices=["38b", "38c"])
    for flag in ("models", "cache", "key-file", "out", "server"):
        ap.add_argument("--" + flag, required=True, type=Path)
    ap.add_argument("--only", choices=list(CASES))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--schedule", type=Path)
    mode.add_argument("--dense-control", action="store_true")
    mode.add_argument("--refresh", type=int, choices=[56, 64, 66, 128])
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", type=int, default=18796)
    ap.set_defaults(suite=["reason"], initial=None, source=None, limit=0, text=False)
    args = ap.parse_args()
    if args.refresh:
        if args.profile != "38c" or args.only not in (None, "reason-indirect_depot"):
            ap.error("Refresh controls apply only to 38c and station 11700")
        args.only = "reason-indirect_depot"
    if (args.schedule or args.calibrate) and args.profile != "38c":
        ap.error("The adaptive timing control applies only to 38c")
    if args.schedule and args.only:
        ap.error("Use the complete schedule in the original order")
    production = args.calibrate or (args.dense_control and args.profile == "38c")
    for lib in () if production else ("ggml-cuda.dll", "llama-server-impl.dll"):
        with (
            (args.server.parent / lib).open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
        ):
            if data.find(b"MUSE_ATTN_TRACE") < 0:
                raise ValueError("Use a separate server compiled with attention.patch")
    benchmark.run(args, attention_probe=trace)


if __name__ == "__main__":
    main()
