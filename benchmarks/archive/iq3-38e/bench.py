"""Sequential 38d/38e benchmark. No prompt padding and no simulated decode."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'benchmarks/archive/iq3-38d'))
import compare as prior
from paired import hash_of
from benchmark import request_client

TOGGLES = ("SELECTOR", "TREE", "BLOCK", "SUFFIX", "DIAGNOSTICS", "POOL")
PROBES = (("lighthouse", "prose0"), ("lru", "lru"), ("train", "prose1"), ("toposort", "python2"))


def parse_setting(item):
    name, _, value = item.partition("=")
    valid = False
    if name in TOGGLES:
        valid = value in ("0", "1")
    elif name == "WIDTH":
        valid = value in ("0", "7", "15")
    elif name == "KEEP":
        valid = value.isascii() and value.isdigit() and 1 <= int(value) <= 15
    elif name in ("DEPTH_SCALE", "SHARED", "GRAFT_WEIGHT") and re.fullmatch(r"[0-9]*\.?[0-9]+", value):
        lo, hi = (.5, 1.8) if name == "DEPTH_SCALE" else (0, 1)
        valid = lo <= float(value) <= hi
    if not valid:
        raise argparse.ArgumentTypeError(f"Invalid 38e benchmark option {item!r}")
    return "MUSE_38E_" + name, value


def save(path, info):
    pending = path.with_suffix(".new")
    pending.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8")
    pending.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def server(args, scratch, out, report):
    key = secrets.token_hex(32)
    kfile = scratch / "auth.key"
    kfile.write_text(key, encoding="ascii")
    cli = [sys.executable, ROOT / "src/run.py", "iq3", args.profile, "--models", args.models,
           "--devices", args.device, "--port", str(args.port), "--key-file", kfile,
           "--dry-run", "--verify-runtime", "--verify"]
    if args.server:
        cli.extend(["--server", args.server])
    if args.suite in ("long", "inventory", "sampled-long"):
        cli.extend(["--slot-save-path", args.cache or scratch])
    spec = json.loads(subprocess.check_output(cli))
    cmd = spec["command"]
    exe = Path(cmd[0])
    settings = spec["settings"]
    if args.compact:
        compact = cli.copy()
        compact[3] = "38d"
        cmd[4] = json.loads(subprocess.check_output(compact))["command"][4]
    settings.update(args.option)
    if args.suite in ("short", "consistency", "copy"):
        for flag in ("--reasoning", "--reasoning-effort", "--reasoning-budget"):
            i = cmd.index(flag)
            del cmd[i:i+2]
        cmd.extend(["--reasoning", "off"])
    report.update(settings=settings, device=args.device, draft=Path(cmd[4]).name,
                  target=Path(cmd[2]).name, binaries={p.name: digest(p) for p in
                  [exe, *sorted(exe.parent.glob("*.dll"))]})
    save(out / "run.json", report)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_"))}
    env.update(settings, CUDA_VISIBLE_DEVICES=args.device)
    req = request_client(args.port, key)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    with (out / "server.log").open("xb") as log:
        proc = subprocess.Popen(cmd, cwd=exe.parent, env=env, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 210
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if req("health").get("status") == "ok":
                        break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(.35)
            else:
                raise RuntimeError(f"Server startup failed (exit {proc.poll()}). Check CUDA on PATH and {out / 'server.log'}")
            props = req("props")
            assert Path(props["model_path"]).name == report["target"]
            assert props["default_generation_settings"]["n_ctx"] == 1048576
            assert props["total_slots"] == 1
            yield req
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def probe(req, record, seed, limit):
    prompts = json.loads((ROOT / "benchmarks/archive/iq2-decode/prompts.json").read_bytes())
    for name, k in PROBES:
        r = req("v1/chat/completions", dict(messages=[dict(role="user", content=prompts[k])],
                temperature=1.0, top_p=.95, top_k=64, min_p=0, seed=seed,
                max_tokens=limit, cache_prompt=False, stream=False))
        choice = r["choices"][0]
        assert r["timings"]["predicted_n"] == limit and not r["timings"].get("cache_n", 0)
        record(name, dict(timings=r["timings"], stop=choice["finish_reason"],
               visible_hash=prior.paired.followup.digest(choice["message"].get("content") or "")))


def copy_tasks(req, record):
    # Exact edit with repeated identifiers. Short fields can use suffixes when
    # a full 16-token n-gram is unavailable. No item is a prefilled answer.
    for count in (12, 32):
        labels = [f"Depot ledger ticket number {n:04d}" for n in range(31, 31+count)]
        codes = [hashlib.sha256(label.encode()).hexdigest()[:7] for label in labels]
        rows = [f"{label} = {code}" for label, code in zip(labels, codes)]
        desired = [f"OK | {line}" for line in rows]
        text = ("Copy the records below exactly in their original order. Prefix each line with "
                "the five characters 'OK | ' (including the last space). No title, notes, numbering "
                "or Markdown fences. Return only the transformed lines.\n\n" + "\n".join(rows))
        prompt = prior.direct(req, text)
        answer = prior.fresh(req, prompt, 1536)
        visible = answer["content"].strip().splitlines()
        record(f"copy-{count}", dict(**prior.describe(prompt, answer), expected_lines=count,
               correct_lines=sum(a == b for a,b in zip(desired, visible)),
               output_lines=len(visible), exact=desired==visible))


def consistency(req, record, out):
    prompts = json.loads((ROOT / "benchmarks/archive/speculative/prompts.json").read_bytes())
    assert len(prompts) == 6
    for i, text in enumerate(prompts, 1):
        prompt = req("tokenize", dict(content=text, add_special=True))["tokens"]
        ans = prior.fresh(req, prompt, 96)
        record(f"greedy-{i}", dict(**prior.describe(prompt, ans), tokens_out=ans["tokens"]))
    # Every LRU answer is a full direct completion with the same fixed chat template.
    p = prior.direct(req, prior.paired.followup.LRU)
    assert hash_of(p) == prior.LRU_HASH
    reply = prior.fresh(req, p, 4096)
    (out / "lru.txt").write_text(reply["content"], encoding="utf8")
    record("lru", prior.describe(p, reply))


def diagnostics(log):
    """Parse aggregate counters, with no generated text or per-token traces."""
    result = []
    for line in log.splitlines():
        if not line.startswith("Muse 38e rounds="):
            continue
        stats = {k: int(v) for k, v in re.findall(r"([a-z_]+)=([0-9]+)", line)}
        stats["depth"] = {d: [int(v) for v in nums.split("/")]
                          for d, nums in re.findall(r"d(\d+)=([0-9]+/[0-9]+/[0-9]+)", line)}
        assert sum(stats[k] for k in ("eos", "limit", "absent", "pruned")) == stats["rounds"]
        assert sum(row[0] for row in stats["depth"].values()) == stats["rounds"]
        assert sum(int(d)*row[0] for d, row in stats["depth"].items()) == stats["commits"]
        assert stats["unique_success"] <= stats["successful"] <= stats["grafted"]
        result.append(stats)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", choices=("38d", "38e"))
    ap.add_argument("suite", choices=("chat", "probe", "short", "long", "inventory", "consistency", "copy",
                                      "coding", "sampled-long"))
    ap.add_argument("--cases", type=Path, help="HumanEval+ JSONL for the coding suite")
    ap.add_argument("--open-turn", action="store_true", help="Leave the recipient open on sampled 262K follow-ups")
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--server", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--recheck", type=Path, help="Repeat disagreements in a paired inventory.csv against the saved slot")
    ap.add_argument("--port", type=int, default=8177)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--limit", type=int, default=384)
    ap.add_argument("--option", type=parse_setting, action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--compact", action="store_true", help="Substitute the original 38d draft")
    a = ap.parse_args()
    if not __debug__ or not a.device or "," in a.device or not 1 <= a.port <= 65535:
        ap.error("Use normal Python, one device and a valid port")
    if (a.option or a.compact) and a.profile != "38e":
        ap.error("Benchmark overrides are for 38e only")
    if len(dict(a.option)) != len(a.option) or len(set(a.seeds)) != len(a.seeds):
        ap.error("Use unique settings and seeds")
    if any(not 0 <= s < 0xffffffff for s in a.seeds) or a.limit <= 1:
        ap.error("Use deterministic seeds and an output limit of at least two tokens")
    if a.suite not in ("chat", "probe", "sampled-long") and a.seeds != [42]:
        ap.error("Only chat, sampled-long and probe take seeds")
    if a.cache and a.suite not in ("inventory", "sampled-long"):
        ap.error("--cache requires inventory or sampled-long")
    if a.suite == "sampled-long" and (not a.cache or not a.cache.is_dir()):
        ap.error("Supply --cache with the snapshot directory from inventory")
    if a.open_turn and a.suite != "sampled-long":
        ap.error("--open-turn requires sampled-long")
    if a.recheck and (a.suite != "inventory" or not a.cache or not a.recheck.is_file()):
        ap.error("Use --recheck with inventory, its original --cache and the paired inventory CSV")
    if bool(a.cases) != (a.suite == "coding"):
        ap.error("Supply --cases for coding only")
    if a.cases:
        from coding import read_cases, ask
        cases = read_cases(a.cases)
    if a.cache:
        a.cache = a.cache.resolve()
        a.cache.mkdir(parents=True, exist_ok=True)
    a.out = a.out.resolve()
    a.out.mkdir(parents=True)
    summary = dict(profile=a.profile, suite=a.suite, seeds=a.seeds)
    if a.suite == "sampled-long":
        summary["open_turn"] = a.open_turn
    if a.suite == "coding":
        summary.update(seeds=[170000 + i for i in cases], sample_seed=170, fixture_sha256=digest(a.cases))
    with tempfile.TemporaryDirectory() as tmp, server(a, Path(tmp), a.out, summary) as req:
        for seed in a.seeds:
            out = a.out / ("sample-170" if a.suite == "coding" else str(seed))
            out.mkdir()
            result = dict(profile=a.profile, suite=a.suite, seed=seed, results={})
            if a.suite == "coding":
                result.pop("seed")
                result["sample_seed"] = 170

            def record(name, value):
                assert name not in result["results"]
                result["results"][name] = value
                save(out / "report.json", result)
                t = value.get("timings", {})
                print(a.profile, value.get("seed", seed), name, t.get("predicted_n"), round(t.get("predicted_per_second", 0), 2),
                      value.get("stop"), value.get("exact"), str(value.get("visible_hash", ""))[:10], flush=True)

            if a.suite == "chat":
                for extra in (False, True):
                    prior.chat(req, record, out, extra, seed)
            elif a.suite == "probe":
                probe(req, record, seed, a.limit)
            elif a.suite == "short":
                prior.short(req, record)
            elif a.suite == "long":
                prior.long(req, record, Path(tmp))
            elif a.suite == "consistency":
                consistency(req, record, out)
            elif a.suite == "copy":
                copy_tasks(req, record)
            elif a.suite == "coding":
                ask(req, record, out, cases)
            else:
                from inventory38e import run
                run(req, record, a.cache or Path(tmp), out, summary,
                    sample_seed=seed if a.suite == "sampled-long" else None, recheck=a.recheck)
    log = (a.out / "server.log").read_text(encoding="utf8", errors="replace")
    if a.suite in ("chat", "coding"):
        expected = 1024 if a.suite == "coding" else 96
        count = len(cases) if a.suite == "coding" else len(a.seeds) * len(PROBES)
        activations = [int(n) for n in re.findall(r"activated, budget=(\d+) tokens", log)]
        if activations != [expected] * count:
            raise ValueError(f"Expected {count} reasoning budgets of {expected} tokens. Saw {activations}")
        summary["reasoning_budget_tokens"] = expected
    summary["diagnostics"] = diagnostics(log)
    if a.suite in ("chat", "probe", "coding", "sampled-long") and a.profile == "38e":
        if summary["settings"].get("MUSE_38E_DIAGNOSTICS") == "1":
            count = 2 if a.suite == "sampled-long" else len(PROBES)
            assert len(summary["diagnostics"]) == (len(cases) if a.suite == "coding" else len(a.seeds) * count)
            for item in summary["diagnostics"]:
                if summary["settings"].get("MUSE_38E_BLOCK") == "1":
                    assert item["blocks"] == item["rounds"] and item["evaluated"] >= item["commits"]
                if summary["settings"].get("MUSE_38E_TREE") == "1":
                    assert item["dynamic"] == item["rounds"]
        if summary["settings"].get("MUSE_38E_SELECTOR") == "1":
            assert "sampling-aware DFlash2 shortlist active" in log
            if summary["settings"].get("MUSE_38E_POOL") == "1":
                assert "64x64 conditioned DFlash2 pool active" in log
                assert all(d["pooled"] == d["rounds"] for d in summary["diagnostics"])
        assert "joint verifier fallback" not in log
    summary["finished"] = True
    save(a.out / "run.json", summary)


if __name__ == "__main__":
    main()
