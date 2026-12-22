"""Extra full-history verification at the observed first-code batch for each miss."""

import argparse
import json
import mmap
import re
from pathlib import Path

from replay import BENCH, CASES, benchmark, heldout, paired, ranges

# Fixed from the committed-path trace. The key is a station, not a token ID.
BATCH = {15805: 51, 1875: 416, 7310: 43, 11700: 64}
PHASE = re.compile(
    r"Dense attention phase request=(\d+) remaining=(-?\d+) generated=(\d+) batch=(\d+) observe=(\d+) refresh=(\d+) rows=(\d+)"
)


def visible(raw):
    text = heldout.ANSWER_END.split(raw.split(heldout.FINAL)[-1], maxsplit=1)[0] if heldout.FINAL in raw else ""
    return [s if heldout.CODE.fullmatch(s) else None for s in (line.strip() for line in text.splitlines()) if s]


def experiment(request, args):
    def ids(text):
        return request("tokenize", dict(content=text, parse_special=True, add_special=False))["tokens"]

    archive = json.loads((BENCH / "results/38c.json").read_bytes())["requests"]
    p, _, _ = paired.fixtures(request)
    prefix = p[:-128]
    summary = {}
    for case in heldout.build_cases(request, prefix, p, True):
        if case.name not in CASES:
            continue
        old = archive[case.name]
        if (
            paired.hash_of(case.prompt) != old["prompt_hash"]
            or case.prompt[:-128] != prefix
            or case.n_predict != old["limit"]
        ):
            raise ValueError("Changed case")
        targets = [n for n in CASES[case.name] if n in BATCH]

        def run(g):
            (args.out / "batch.txt").write_text(str(g) + "\n", encoding="ascii")
            disk = paired.disk(request, "restore", paired.INV)
            if disk["n_restored"] != len(prefix):
                raise ValueError("Short restore")
            start = (args.out / "server.log").stat().st_size
            answer = paired.ask(request, case.prompt, case.n_predict, len(prefix))
            with (args.out / "server.log").open("rb") as log:
                log.seek(start)
                text = log.read().decode("utf8", errors="replace")
            phases = [tuple(map(int, m.groups()[2:])) for m in PHASE.finditer(text) if m[2] == "-1"]
            triggered = re.findall(r"ATTN_ONCE (\d+) (\d+) (\d+)", text)
            if len(triggered) != int(bool(g)) or g and int(triggered[0][1]) != g:
                raise ValueError(f"Unexpected forced batch {g} {triggered}")
            info = dict(
                prompt_hash=paired.hash_of(case.prompt),
                output_hash=paired.hash_of(answer["tokens"]),
                restored=len(prefix),
                predicted=answer["timings"]["predicted_n"],
                stop=answer["stop_type"],
                codes=visible(answer["content"]),
            )
            if len(answer["tokens"]) != info["predicted"] or not phases:
                raise ValueError("Missing returned IDs or controller trace")
            return answer, info, phases

        # The output IDs stay in memory only until this pair has been compared.
        ref, base, baseline = run(0)
        if base["output_hash"] != old["output_hash"] or base["stop"] != "eos":
            raise ValueError("Unmodified 38c baseline failed to reproduce the original")
        fields = ranges(
            ids, ref["tokens"], ref["content"], base["codes"], case.prompt[-128:], CASES[case.name]
        )["fields"]
        for n in targets:
            g = BATCH[n]
            pos = CASES[case.name].index(n)
            first = fields[pos]["first"][0]
            (original,) = [row for row in baseline if row[0] == g]
            if not (g <= first < g + original[1] and original[3] == 0 and original[4] in (24576, 32768)):
                raise ValueError("Batch does not cover first code token")
            changed, trial, phases = run(g)
            (forced,) = [row for row in phases if row[0] == g]
            if forced != (g, original[1], 0, 1, 0) or [r for r in phases if r[0] < g] != [
                r for r in baseline if r[0] < g
            ]:
                raise ValueError("Controller diverged before the intervention")
            common = 0
            for x, y in zip(ref["tokens"], changed["tokens"]):
                if x != y:
                    break
                common += 1
            if common < g:
                raise ValueError("Earlier generated prefix changed")
            summary[n] = dict(
                case=case.name,
                baseline=base,
                control=trial,
                generated_before_batch=g,
                batch_width=original[1],
                normal_rows=original[4],
                first_code_index=first,
                prefix_tokens_matching=common,
                same_prefix_through_decision=common >= first,
                prior_scheduled_phases=sum(r[0] < g for r in phases),
            )
            print(
                n, "batch", g, "first", first, "common", common, base["codes"], "->", trial["codes"], flush=True
            )
            benchmark.save(args.out / f"station-{n}.json", summary[n])
    if set(summary) != set(BATCH):
        raise ValueError("Incomplete interventions")
    benchmark.save(args.out / "trials.json", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("models", "cache", "key-file", "out", "server"):
        ap.add_argument("--" + flag, required=True, type=Path)
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", type=int, default=18796)
    ap.set_defaults(
        suite=["reason"], initial=None, source=None, limit=0, text=False, profile="38c", one_batch=True
    )
    args = ap.parse_args()
    with (
        (args.server.parent / "ggml-cuda.dll").open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        if data.find(b"MUSE_ATTN_ONCE") < 0:
            ap.error("Build the separate single-batch diagnostic patch first")
    benchmark.run(args, attention_probe=experiment)
