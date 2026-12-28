"""Check both old and newly appended source references after a long prefill."""
import argparse
from copy import copy
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/iq3-38i"))
from bench import exclusive, run_one, save, server, status
from suite import CAP, CLOSE, END, WIDTH, Fixture, require

FILES = ("draft-policy.cpp", "selection.cpp", "mask-causal.cpp", "prefill-host.cpp", "transfer-policy.cpp")
SYMBOLS = ("question_start_for_cache", "check_dense_slices", "rewrites_and_restore")


def source():
    parts = {"tests/38i/" + name: Path(__file__).with_name(name).read_text(encoding="utf-8") for name in FILES}
    expected = []
    for symbol in SYMBOLS:
        matches = [path for path, text in parts.items() if re.search(r"\b" + re.escape(symbol) + r"\b", text)]
        require(len(matches) == 1, f"Missing or ambiguous symbol {symbol}")
        expected += matches
    text = "".join(f"\n\n===== FILE {name} =====\n{body}\n===== END FILE =====\n" for name, body in parts.items())
    return text, expected


def probes(api, fixture):
    def encode(text, special=False):
        return api("tokenize", dict(content=text, add_special=False, parse_special=special))["tokens"]

    text, expected = source()
    added = encode(text)
    require(len(added) >= 1024, "Too little new source")
    new_question = "\n".join([fixture.lookup["question"].splitlines()[0], *SYMBOLS])
    fresh = dict(question=new_question, expected=expected,
                 suffix=encode(END + new_question) + encode(CLOSE + " to=user<|message|>", True))
    for which, lookup in (("old", fixture.lookup), ("fresh", fresh)):
        test = copy(fixture)
        test.lookup = lookup
        suffix = test.inputs(api, "lookup")
        tail = added + suffix
        require(test.n + len(tail) + CAP["lookup"] + 16 <= WIDTH, "Appended code no longer fits")
        test.inputs = lambda client, task, data=tail: data
        yield which, test, len(added)


def run(args):
    paired = {}
    summary = []
    for profile in ("38f-fastpp", "38i"):
        folder = args.out / "run1" / profile
        folder.mkdir(parents=True, exist_ok=False)
        with server(args, profile, folder) as api:
            for label in ("512k", "1m"):
                (folder / label).mkdir()
                fixture = Fixture(args.cache_root, label)
                for which, test, count in probes(api, fixture):
                    data = run_one(api, test, "lookup", args)
                    data.update(profile=profile, task=which, appended_tokens=count, question=test.lookup["question"])
                    save(folder / label / (which + ".json"), data)
                    require(data["complete"], "Incomplete retrieval")
                    require(paired.setdefault((label, which), data["suffix"]) == data["suffix"], "Different questions")
                    status(profile, label, which, "added", count, "correct", data["correct"], "/ 3")
                    summary.append({k: data[k] for k in ("profile", "context", "task", "appended_tokens",
                                                          "question", "correct", "exact", "expected", "content")})
        log = (folder / "server.log").read_text(encoding="utf-8", errors="replace")
        require(log.count("restored the draft state") >= 4, "Draft restore missing")
        require(not re.search(r"GGML_ASSERT|CUDA error:|compact prefill is using dense fallback", log), "Server failed")
        if profile == "38i":
            seen = [int(x) for x in re.findall(r"Muse 38i compact causal prefill nq=256 nkv=(\d+)", log)]
            require(any(262144 < x <= 524288 for x in seen) and any(x > 524288 for x in seen),
                    "Expected compact causal prefill in both contexts")
    save(args.out / "after-prefill.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("models", "cache-root", "out", "bin-root", "cuda"):
        p.add_argument("--" + arg, type=lambda s: Path(s).resolve(), required=arg in ("models", "cache-root", "out"))
    opts = p.parse_args()
    opts.only, opts.probe, opts.validate = None, 0, False
    require(not opts.out.is_relative_to(opts.cache_root / "kv"), "Use an output separate from the slots")
    with exclusive(opts.cache_root):
        run(opts)
