"""Run a real GSQ 38d workload or the same target with 38c settings, one server at a time."""
import argparse
import ast
from collections import Counter
from contextlib import contextmanager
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
sys.path.insert(0, str(ROOT / "benchmarks/archive/iq2-38c"))
import paired
from adaptive import questions
from benchmark import manifest, request_client

WIDTH = 73728
PREFIX_HASH = "bde93b46a0ffe5e1fb455155d71f496678366db01bef036fefb41c4b0516cc98"
LRU_HASH = "cef64e2fcbd811a5e1e3a1fa9175c778734241ac16fb627e99a5358da4cedf41"


@contextmanager
def server(a, scratch):
    key = secrets.token_hex(32)
    key_file = scratch / "key"
    key_file.write_text(key, encoding="ascii")
    cli = [sys.executable, ROOT / "src/run.py", "iq3", "38d", "--models", a.models,
           "--devices", a.device, "--port", str(a.port), "--key-file", key_file,
           "--dry-run", "--verify", "--verify-runtime"]
    if a.server:
        cli.extend(["--server", a.server])
    if a.control:
        cli.append("--gsq-control")
    if a.suite in ("long", "inventory", "named", "recheck"):
        cli.extend(["--slot-save-path", a.cache or scratch])
    spec = json.loads(subprocess.check_output(cli))
    cmd = spec["command"]
    if a.suite == "short":
        for flag in ("--reasoning", "--reasoning-effort", "--reasoning-budget"):
            i = cmd.index(flag)
            del cmd[i:i + 2]
        cmd.extend(["--reasoning", "off"])
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_"))}
    env.update(spec["settings"], CUDA_VISIBLE_DEVICES=a.device)
    if a.suite == "long":
        env.update(MUSE_LC_VALIDATE="1", MUSE_PREFIX_CHECK="1")
    if a.suite == "recheck":
        env.update(MUSE_LC_38C_INITIAL="2048", MUSE_LC_38C_TRACE="1")
    req = request_client(a.port, key)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", a.port))
    with (a.out / "server.log").open("xb") as log:
        proc = subprocess.Popen(cmd, cwd=Path(cmd[0]).parent, env=env,
                                stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 240
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if req("health").get("status") == "ok":
                        break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError("Server failed to start. See the run's server.log")
            yield req, Path(cmd[0])
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def direct(req, text):
    template = paired.fixed_template(req)("apply-template", dict(
        messages=[dict(role="user", content=text)], chat_template_kwargs=dict(enable_thinking=False)))
    before, anchor, _ = template["prompt"].rpartition("<|start|>assistant")
    assert anchor and text in before
    return req("tokenize", dict(content=before + anchor + " to=user<|message|>",
                                add_special=True, parse_special=True))["tokens"]


def describe(p, ans):
    t = ans["timings"]
    assert not ans.get("truncated") and t["prompt_n"] + t.get("cache_n", 0) == len(p)
    return dict(**paired.describe(p, ans), visible_hash=paired.followup.digest(ans["content"]))


def code_result(p, ans):
    report = describe(p, ans)
    # Check structure without executing generated code.
    src = re.sub(r"^" + chr(96)*3 + r"(?:python)?\s*|\s*" + chr(96)*3 + "$", "", ans["content"].strip())
    tree = ast.parse(src)
    methods = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert {"get", "put", "delete"} <= methods and ans["stop_type"] != "limit"
    report["test_methods"] = sum(name.startswith("test_") for name in methods)
    return report


def fresh(req, p, limit):
    ans = req("completion", dict(prompt=p, n_predict=limit, temperature=0, seed=42,
                                 return_tokens=True, stream=False, cache_prompt=False,
                                 stop=["<|eot|>", "<|eom|>", "<|start|>"]))
    assert ans["timings"]["prompt_n"] == len(p) and not ans["timings"].get("cache_n", 0)
    return ans


def short(req, record):
    assert "63" in fresh(req, direct(req, "Return only the integer that equals 7 times 9."), 32)["content"]
    p = direct(req, paired.followup.LRU)
    assert paired.hash_of(p) == LRU_HASH
    record("lru", code_result(p, fresh(req, p, 4096)))
    text = "".join(f"Bin {j} holds {j*7%89} blue and {j*11%91} red parts.\n" for j in range(4000))
    tokens = req("tokenize", dict(content=text, add_special=True))["tokens"]
    for count in (4096, 16384):
        p = tokens[:count]
        assert len(p) == count
        record("pp" + str(count), describe(p, fresh(req, p, 1)))


def chat(req, record, out, extra, seed):
    fixture = json.loads((ROOT / "benchmarks/archive/iq2-decode/prompts.json").read_bytes())
    tasks = (("train", "prose1"), ("toposort", "python2")) if extra else (("lighthouse", "prose0"), ("lru", "lru"))
    for name, key in tasks:
        prompt = fixture[key]
        limit = 8192 if name == "toposort" else 4096
        reply = req("v1/chat/completions", dict(
            messages=[dict(role="user", content=prompt)], temperature=1.0, top_p=.95,
            top_k=64, min_p=0, seed=seed, max_tokens=limit, cache_prompt=False, stream=False))
        choice = reply["choices"][0]
        answer = choice["message"].get("content") or ""
        (out / (name + ".txt")).write_text(answer, encoding="utf8")
        words = answer.split()
        phrases = Counter(zip(*(words[i:] for i in range(8))))
        stats = dict(timings=reply["timings"], stop=choice["finish_reason"],
                     user_text_sha256=paired.followup.digest(prompt), limit=limit, seed=seed,
                     visible_words=len(words), visible_hash=paired.followup.digest(answer),
                     most_repeated_8_words=max(phrases.values(), default=0))
        if name in ("lru", "toposort"):
            blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", answer, flags=re.S | re.I)
            source = "\n\n".join(blocks) if blocks else answer.strip()
            try:
                tree = ast.parse(source)
            except SyntaxError:
                stats["parseable"] = False
            else:
                methods = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
                stats.update(parseable=True, test_methods=sum(k.startswith("test_") for k in methods))
                if name == "lru":
                    stats["lru_methods"] = {"get", "put", "delete"} <= methods
        else:
            keywords = ("lighthouse", "stair") if name == "lighthouse" else ("train", "border")
            stats["mentions_both"] = all(w in answer.lower() for w in keywords)
        record(name, stats)
        assert answer and choice["finish_reason"] == "stop" and not stats["timings"].get("cache_n", 0)


def long(req, record, scratch):
    p, codes, _ = paired.measure.inventory(WIDTH, 1701, paired.fixed_template(req), similar=True)
    prefix = p[:-128]
    assert paired.hash_of(prefix) == PREFIX_HASH
    filename = "gsq-73600.bin"
    paired.fill(req, filename, prefix, scratch, record)

    def replay(ids, limit):
        info = paired.disk(req, "restore", filename)
        assert info["n_restored"] == len(prefix) and ids[:-128] == prefix
        return paired.ask(req, ids, limit, len(prefix))

    def retrieve(name):
        answer = replay(p, 2048)
        verdict = paired.budgets.verdict(answer["content"], codes)
        record(name, dict(**describe(p, answer), matches=verdict["matches"], exact=verdict["exact"]))
        return verdict

    first = retrieve("retrieval")
    for name, ids, limit in paired.speed_prompts(req, p, codes, width=WIDTH):
        if name == "python":
            record("follow-lru", code_result(ids, replay(ids, limit)))
    assert "63" in fresh(req, direct(req, "Return only the integer that equals 7 times 9."), 32)["content"]
    repeat = retrieve("repeat")
    assert first == repeat and first["exact"]


def recheck(req, record, report, snapshot):
    """Repeat missed reasoning lookups with full history during generation."""
    original = json.loads(report.read_bytes())
    prior = original["results"]
    assert original["profile"] == "38d" and original["suite"] == "inventory"
    assert prior["snapshot"] == snapshot
    p, _, _ = paired.fixtures(req)
    cases = paired.heldout.build_cases(req, p[:-128], p, True)
    cases.extend(questions.build(req, p))
    cases.extend(questions.build(req, p, challenge=True))
    assert len(cases) == 42
    for case in cases:
        prev = prior[case.name]
        assert case.n_predict == prev["limit"] == 2048
        assert paired.hash_of(case.prompt) == prev["prompt_hash"]
        if prev["exact"]:
            continue
        restore = paired.disk(req, "restore", paired.INV)
        assert restore["n_restored"] == 262016
        answer = paired.ask(req, case.prompt, case.n_predict, 262016)
        record(case.name, dict(**paired.describe(case.prompt, answer), restore=restore,
                               limit=case.n_predict, expected=case.expected, positions=case.evidence_offsets,
                               **paired.heldout.score(case, answer["content"])))


def inventory(req, record, cache, out, exe, control, named=False, misses=None):
    """Run the 38c comparison set against a separate, real GSQ prefix."""
    path = cache / paired.INV
    meta = path.with_suffix(".bin.json")
    gsq = json.loads((ROOT / "src/iq3/profiles.json").read_bytes())["presets"]["38d"]
    creator = "gsq-control" if control else "38d"
    libraries = {p.name: paired.measure.digest(p) for p in sorted(exe.parent.glob("*.dll"))}
    libraries[exe.name] = paired.measure.digest(exe)

    def identity():
        data = manifest(path, creator, libraries)
        data["target_sha256"] = gsq["target_sha256"]
        if not control:
            data["layout"]["ubatch"] = gsq["ubatch"]
            data["layout"]["prefix_rows"] = int(gsq["env"]["MUSE_GPU_PREFIX"])
        return data

    if path.exists() or meta.exists():
        if not (path.is_file() and meta.is_file()) or json.loads(meta.read_bytes()) != identity():
            raise ValueError("Incomplete or incompatible inventory. Supply a fresh GSQ cache directory.")
    elif named or misses:
        raise FileNotFoundError("The replay needs an existing inventory snapshot")
    else:
        paired.run(req, "fill", record, None, cache)
        with meta.open("x", encoding="utf8") as f:
            json.dump(identity(), f, indent=2)
    snapshot = json.loads(meta.read_bytes())
    record("snapshot", snapshot)
    if misses:
        recheck(req, record, misses, snapshot)
        return
    if named:
        p, codes, pos = paired.fixtures(req)
        restore = paired.disk(req, "restore", paired.INV)
        assert restore["n_restored"] == 262016
        answer = paired.ask(req, p, 2048, 262016)
        record("named-2048", dict(**paired.describe(p, answer), restore=restore,
                                  limit=2048, expected=codes, positions=pos,
                                  **paired.budgets.verdict(answer["content"], codes)))
        return

    def save_text(key, text):
        (out / (key + ".txt")).write_text(text, encoding="utf8")

    for suite in ("historical", "python", "reason", "heldout", "extended"):
        paired.run(req, suite, record, None, cache, save_text=save_text if suite == "python" else None)
    questions.run(req, record)
    questions.run(req, record, challenge=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite", choices=("short", "chat", "chat-extra", "long", "inventory", "named", "recheck"))
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="New directory for local logs and timing reports")
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", default=18796, type=int)
    ap.add_argument("--server", type=Path)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--seed", type=int, default=42, help="Sampling seed for chat or chat-extra")
    ap.add_argument("--cache", type=Path, help="Keep or reuse a trusted local GSQ inventory in this separate directory")
    ap.add_argument("--misses", type=Path, help="Finished 38d inventory report.json for a diagnostic recheck")
    a = ap.parse_args()
    if not __debug__ or not 1 <= a.port <= 65535:
        ap.error("Use Python without -O and a valid port")
    if a.seed != 42 and a.suite not in ("chat", "chat-extra"):
        ap.error("--seed applies only to chat or chat-extra")
    if a.suite == "recheck" and (not a.misses or not a.misses.is_file() or a.control):
        ap.error("Recheck needs a 38d --misses report.json")
    if a.misses and a.suite != "recheck":
        ap.error("--misses requires recheck")
    if a.suite in ("named", "recheck") and (a.cache is None or not (a.cache / paired.INV).is_file()):
        ap.error("Supply the existing GSQ inventory directory with --cache")
    if a.cache is not None:
        if a.suite not in ("inventory", "named", "recheck"):
            ap.error("--cache is only valid with inventory, named and recheck")
        a.cache = a.cache.resolve()
        a.cache.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True)
    report = dict(profile="gsq-control" if a.control else "38d", suite=a.suite, results={})

    def record(key, value):
        assert key not in report["results"]
        report["results"][key] = value
        (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        t = value.get("timings", {})
        if t.get("predicted_n", 0) > 1:
            print(key, t["predicted_n"], "tokens at", round(t["predicted_per_second"], 2), "tok/s", flush=True)
        elif t.get("prompt_n"):
            print(key, t["prompt_n"], "tokens at", round(t["prompt_per_second"], 2), "tok/s", flush=True)

    with tempfile.TemporaryDirectory() as tmp, server(a, Path(tmp)) as (req, exe):
        if a.suite == "long":
            long(req, record, Path(tmp))
        elif a.suite in ("inventory", "named", "recheck"):
            inventory(req, record, a.cache or Path(tmp), a.out, exe, a.control,
                      named=a.suite == "named", misses=a.misses)
        elif a.suite in ("chat", "chat-extra"):
            chat(req, record, a.out, a.suite == "chat-extra", a.seed)
        else:
            short(req, record)
    if not a.control:
        log = (a.out / "server.log").read_text(encoding="utf8", errors="replace")
        assert "Muse 38d shared mixed-quant FFN projections active" in log
        if a.suite in ("short", "long") or "fill" in report["results"]:
            assert "Muse 38d resident prefill active" in log
        if a.suite == "long":
            assert "Muse LC 38d reusing" in log and "Muse LC verified attention" in log


if __name__ == "__main__":
    main()
