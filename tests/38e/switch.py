"""Live check for transitions between sampled, greedy and grammar-constrained requests."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/archive/iq3-38e"))
import bench


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--server", type=Path)
    ap.add_argument("--port", type=int, default=8177)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    if not __debug__ or not a.device or "," in a.device:
        ap.error("Run on one GPU without -O")
    a.profile, a.suite = "38e", "switch"
    a.option, a.compact = [], False
    a.out = a.out.resolve()
    a.out.mkdir(parents=True)
    result = dict(profile=a.profile, suite=a.suite, checks=[])
    with tempfile.TemporaryDirectory() as tmp, bench.server(a, Path(tmp), a.out, result) as req:
        prompt = bench.prior.direct(req, "Write three paragraphs about a coastal city preparing for the first snow.")
        simple = bench.prior.direct(req, "Compute 9 times 7. Respond with just the integer.")
        grammar = bench.prior.direct(req, "Print a label.")
        def run(mode, ids, **options):
            answer = req("completion", dict(prompt=ids, id_slot=0, n_predict=96, seed=71,
                                             return_tokens=True, stream=False, cache_prompt=False,
                                             top_k=64, top_p=.95, min_p=0., **options))
            t = answer["timings"]
            assert t["cache_n"] == 0 and t["prompt_n"] == len(ids)
            text = answer["content"].strip()
            result["checks"].append(dict(mode=mode, tokens=t["predicted_n"],
                                         digest=sha256(text.encode("utf8")).hexdigest()))
            print(mode, t["predicted_n"], result["checks"][-1]["digest"][:12], flush=True)
            return text, answer["tokens"]

        first = run("sampled", prompt, temperature=1.)
        assert first[0] and len(first[1]) >= 32
        assert run("greedy", simple, temperature=0.)[0] == "63"
        assert run("grammar", grammar, temperature=.7, grammar='root ::= "sky-3190"')[0] == "sky-3190"
        assert run("greedy", simple, temperature=0.)[0] == "63"
        assert run("sampled", prompt, temperature=1.) == first
    log = (a.out / "server.log").read_text(encoding="utf8", errors="replace")
    stats = bench.diagnostics(log)
    sampled = [d for d in stats if d["blocks"]]
    assert len(sampled) == 2 and all(d["blocks"] == d["rounds"] for d in sampled)
    assert "joint verifier fallback" not in log
    result.update(finished=True, diagnostics=stats)
    bench.save(a.out / "run.json", result)


if __name__ == "__main__":
    main()
