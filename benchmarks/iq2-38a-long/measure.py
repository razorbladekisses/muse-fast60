"""Serial text-only 38a and 38b benchmarks. Use a fresh server per width and one GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
WIDTHS = (262144, 524288, 1048576)
PYTHON = ("Implement a Python LRU cache in a single runnable .py file with configurable capacity, O(1) lookups and automatic eviction. "
          "Include get, put, and delete methods, type hints, unit tests and brief complexity comments. Use only the standard library. "
          "Return only the complete Python code.\nfrom collections import OrderedDict\n")
PROSE = 'Write a 900-word mystery set in a lighthouse with a missing staircase. Open with dialogue and include a surprise ending.\n"'
QUERY = ("Read the shipping log and locate the three depot access codes.\nMARKERHERE\n"
         "Return only the three access codes for Alder, Birch and Cedar in order, one per line. Do not explain.")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def codes_at(n, seed):
    if not seed:
        return ["PAV-7836", "ZEK-4921", "RUM-6158"]
    rng = random.Random(seed + n)
    return ["".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3)) + "-" + str(rng.randrange(1000, 10000)) for _ in range(3)]


def inventory(n, seed, request, direct=False, similar=False):
    def encode(text, **kwargs):
        return request("tokenize", dict(content=text, add_special=False, **kwargs))["tokens"]

    codes = codes_at(n, seed)
    template = request("apply-template", dict(messages=[dict(role="user", content=QUERY)]))["prompt"]
    if direct:
        assert template.endswith("<|start|>assistant")
        template += " to=user<|message|>"
    left, right = template.split("MARKERHERE")
    tokens = request("tokenize", dict(content=left, add_special=True, parse_special=True))["tokens"]
    tail = encode(right, parse_special=True)
    filler = []
    start = 0
    decoys = random.Random(seed + 2*n)

    def line(j):
        if similar and j % 5 == 0:
            while True:
                other = "".join(decoys.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3)) + "-" + str(decoys.randrange(1000, 10000))
                if other not in codes:
                    return f"Depot Station {j} access code is {other}.\n"
        return f"Bin {j} holds {j*7%89} blue and {j*11%91} red parts.\n"

    while len(filler) < n:
        filler.extend(encode("".join(line(j) for j in range(start, start + 4000))))
        start += 4000
    positions = []
    for name, code, fraction in zip(("Alder", "Birch", "Cedar"), codes, (.1, .5, .9)):
        tokens.extend(filler[len(tokens):int(n*fraction)])
        positions.append(len(tokens))
        tokens.extend(encode(f"\nDepot {name} access code is {code}.\n"))
    tokens.extend(filler[len(tokens):n-len(tail)])
    tokens.extend(tail)
    assert len(tokens) == n and positions == [int(n*p) for p in (.1, .5, .9)]
    return tokens, codes, positions


def retrieve(width, seed, request, direct=False, similar=False, followup=False, budgets=False, stations=False, checkpoint=None, fixed=False):
    from followup import RESERVE, visible_turns
    from budgets import compare, verdict
    n = min(width, 1048576 - (RESERVE if followup else 256))
    prompt, codes, positions = inventory(n, seed, request, direct, similar)
    a = request("completion", dict(prompt=prompt, temperature=0, seed=2345, n_predict=192,
                                   return_tokens=True, cache_prompt=followup or budgets, stream=False))
    t = a["timings"]
    assert t["prompt_n"] == n and not t.get("cache_n") and not a.get("truncated")
    raw = a["content"]
    score = verdict(raw, codes, direct)
    result = dict(tokens=n, seed=seed, positions=positions, expected=codes, returned=score["found"],
                  recovered=score["matches"], ordered=score["ordered"], stop=a.get("stop_type"),
                  exact=score["exact"], timings=t, direct=direct, similar=similar, final=score["final"],
                  prompt_hash=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                  response_hash=score["response_hash"])

    def save():
        if checkpoint:
            checkpoint(result)

    save()
    # Ask short lookups before a long response displaces the SWA checkpoint.
    if budgets:
        result["budgets"] = compare(request, prompt, raw, a["tokens"], a.get("stop_type"), codes)
        save()
    if stations:
        from stations import evaluate
        result["stations"] = evaluate(request, prompt, seed, codes)
        save()
    if followup:
        def save_turn(task, score):
            result.setdefault("followup", {})[task] = score
            save()
        result["followup"] = visible_turns(request, prompt, a["tokens"], checkpoint=save_turn, fixed=fixed)
    return result


def simulate(width, request, log):
    def ids(text):
        return request("tokenize", dict(content=text, add_special=False))["tokens"]

    def complete(p, n):
        a = request("completion", dict(prompt=p, temperature=0, seed=42, n_predict=n, cache_prompt=True,
                                       return_tokens=True, ignore_eos=True, stream=False))
        t = a["timings"]
        assert t["predicted_n"] == n and not a.get("truncated")
        return dict(timings=t, prompt_hash=hashlib.sha256(json.dumps(p).encode()).hexdigest(),
                    response_hash=hashlib.sha256(a["content"].encode()).hexdigest())

    prefix = ids("".join(f"Bin {i} contains {i*11%89} red and {i*7%91} blue parts.\n" for i in range(240)))[:2112]
    complete(prefix, 8)
    if f"FILLED 26 tensors to {width} rows" not in log.read_text(errors="replace"):
        raise RuntimeError("The simulated cache was not filled. Check the test build and log.")
    result = {}
    for name, text in (("code", PYTHON), ("prose", PROSE)):
        tail = ids(text)
        prompt = prefix + ids(name + " " + "End of inventory. " * 50)[:128-len(tail)] + tail
        r = complete(prompt, 96)
        t = r["timings"]
        assert t["prompt_n"] == 128 and t["cache_n"] == 2112 and t["draft_n"] > 0
        result[name] = r
    times = [result[k]["timings"] for k in ("code", "prose")]
    result["prefill"] = 256000 / sum(r["prompt_ms"] for r in times)
    result["decode"] = 190000 / sum(r["predicted_ms"] for r in times)
    return result


def check_activation(text, settings, verify, width):
    """Fail closed on accidental CPU offload, missing features or allocation fallbacks."""
    required = ["offloaded 53/53 layers to GPU", "offloaded 6/6 layers to GPU",
                "Muse host KV active on CUDA0", "39 layers,  1/1 seqs), K (q8_0)",
                "5 layers,  1/1 seqs), K (q8_0)"]
    required.append("K (q4_0): 1872.00 MiB" if settings.get("MUSE_LC_Q4") == "1" else "K (q8_0): 3536.00 MiB")
    if settings.get("MUSE_LC_RECENT"):
        required.append("Muse recent KV active on CUDA0")
    if settings.get("MUSE_LC_CPU"):
        required.append("Muse hybrid attention on CUDA0")
    if settings.get("MUSE_LC_QUESTION"):
        required += ["Muse LC question tail active", "Muse direct q4_0 KV active"]
    if settings.get("MUSE_LC_SPARSE"):
        required.append("Muse LC sparse attention")
        if settings.get("MUSE_LC_DISTINCT"):
            required.append("distinct=" + settings["MUSE_LC_DISTINCT"])
        if settings.get("MUSE_LC_SHARE") == "1":
            required.append("sharing first-layer distinct pages")
        if settings.get("MUSE_LC_TERMS") and "MUSE_TEST_PAD_ROWS" not in settings:
            required.append("matched-token reservation active")
        if verify:
            required.append("Muse LC validated")
    else:
        required.append("Muse direct")
    if (width > 147456 or settings.get("MUSE_LC_SPARSE")) and settings.get("MUSE_LC_ASYNC") == "1" and "async=1" not in text:
        required.append("buffers=2")
    if verify:
        required.append("Muse LC verified attention")
    missing = [word for word in required if word not in text]
    if missing or any(word in text for word in ("truncated = 1", "CUDA error", "could not allocate")):
        raise RuntimeError(f"Check the server log. Missing activation records {missing}")


def run(a, width):
    key = a.key_file.read_text(encoding="utf-8-sig").strip()
    if not key:
        raise ValueError("A nonempty local key is required")
    exe = a.server.resolve(strict=True)
    lib = exe.parent / "llama.dll"
    simulation = a.test == "simulate"
    if (b"MUSE_TEST_PAD_ROWS" in lib.read_bytes()) != simulation:
        raise ValueError("Choose the simulation DLL for simulate and the regular DLL for retrieve")
    command = [sys.executable, ROOT/"src/run.py", "iq2", "1m", "--dry-run", "--models", a.models,
               "--devices", a.device, "--key-file", a.key_file, "--port", str(a.port), "--server", exe]
    if a.mode != "base":
        command.extend(["--long-cache", a.mode])
    args = json.loads(subprocess.check_output(command))
    server_impl = exe.parent / "llama-server-impl.dll"
    if a.mode == "question" and (not server_impl.is_file() or b"MUSE_LC_QUESTION" not in server_impl.read_bytes()):
        raise ValueError("Rebuild the server for question mode")
    if server_impl.is_file():
        tail_fixture = b"MUSE_TEST_PAD_ROWS" in server_impl.read_bytes()
        if tail_fixture and not simulation:
            raise ValueError("Use a production server for real prompts")
        if simulation and a.mode == "question" and not tail_fixture:
            raise ValueError("Rebuild the simulation server with the question-tail fixture")
    cmd = args["command"]
    cmd[cmd.index("-lv") + 1] = "4"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_"))}
    env.update(args["settings"])
    env.update(CUDA_VISIBLE_DEVICES=a.device, MUSE_LC_ASYNC_DIAG="1")
    if simulation:
        env.update(MUSE_TEST_PAD_ROWS=str(width), MUSE_GPU_PREFIX="0")
    else:
        env["MUSE_PREFIX_CHECK"] = "1"
    if a.check:
        env["MUSE_LC_VALIDATE"] = "1"
    if a.inspect:
        env["MUSE_LC_INSPECT"] = "1"
    out = a.out / (f"source-{a.mode}" if a.test == "source" else f"{a.test}-{a.mode}-{width}")
    path = out.with_suffix(".json")
    log = out.with_suffix(".log")
    partial = out.with_suffix(".part")
    if path.exists() or log.exists() or partial.exists():
        raise FileExistsError(f"Choose a new output directory for {out.name}")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(route, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{a.port}/"+route, data=data,
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer "+key})
        with opener.open(req, timeout=10 if body is None else 86400) as response:
            return json.load(response)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", a.port))
    print(a.mode, a.test, width, flush=True)
    with log.open("xb") as file:
        proc = subprocess.Popen(cmd, cwd=exe.parent, env=env, stdout=file, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(f"Load failed. See {log}")
                try:
                    if request("health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Model did not load")
            assert request("props")["default_generation_settings"]["n_ctx"] == 1048576
            def checkpoint(data):
                staging = partial.with_suffix(".pending")
                staging.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
                staging.replace(partial)

            if a.test == "source":
                from source_questions import evaluate
                result = evaluate(request, a.tree, checkpoint)
                width = result["prefix_tokens"]
            elif simulation:
                result = simulate(width, request, log)
            else:
                result = retrieve(width, a.seed, request, a.direct, a.similar, a.followup, a.budgets, a.stations, checkpoint, fixed=a.fixed_followup)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)
    text = log.read_text(errors="replace")
    check_activation(text, env, a.check, width)
    flags = [s.split(" I ", 1)[-1] for s in text.splitlines() if "Muse LC" in s or "Muse KV staging" in s or
             "Muse recent KV" in s or "Muse hybrid attention" in s or "Muse sparse KV selector" in s]
    if a.fixed_followup:
        result["fixed_followup"] = True
    result.update(test=a.test, width=width, mode=a.mode, validation_only=a.check, activation=flags, settings=args["settings"],
                  server_sha256=digest(server_impl) if server_impl.is_file() else None,
                  llama_sha256=digest(lib), cuda_sha256=digest(exe.parent / "ggml-cuda.dll"))
    temp = partial if not simulation else path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    temp.replace(path)
    print(path, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test", choices=("retrieve", "simulate", "source"))
    p.add_argument("--tree", type=Path, help="Clean llama.cpp 88405c1af source tree for the source questions.")
    p.add_argument("--mode", default="38b", help="Use 38b for question mode, 38b-sparse for sparse decode, base for 38a")
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--port", type=int, default=18893)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=611)
    p.add_argument("--direct", action="store_true", help="Start the final answer channel in the prompt for extraction.")
    p.add_argument("--similar", action="store_true", help="Replace every fifth filler record with an unrelated station code.")
    p.add_argument("--inspect", action="store_true", help="Log selected page indices for the first two sparse decode steps.")
    p.add_argument("--followup", action="store_true", help="Ask for the story and LRU code on the same real history with reasoning skipped.")
    p.add_argument("--budgets", action="store_true", help="Also test direct extraction and a 2048-token total budget on the same real history.")
    p.add_argument("--stations", action="store_true", help="Check six sampled numeric records using two new questions on the 262K history.")
    p.add_argument("--width", type=int, choices=WIDTHS, nargs="+")
    p.add_argument("--check", action="store_true", help="Run precision checks. Exclude these timings from comparisons.")
    p.add_argument("--fixed-followup", action="store_true", help="Branch separately from the 262K lookup and trim trailing filler to keep each input at 262,144 tokens.")
    args = p.parse_args()
    if args.fixed_followup:
        if args.test != "retrieve" or args.width != [262144] or args.direct:
            p.error("--fixed-followup requires retrieve --width 262144 and a normal retrieval answer")
        args.followup = True
    args.mode = {"all": "38b-sparse", "38b": "question"}.get(args.mode, args.mode)
    if args.test == "source":
        if args.width or not args.tree or args.direct or args.similar or args.followup:
            p.error("Use source --tree PATH. Source files determine the width and question types.")
        from source_questions import load_files
        load_files(args.tree)
        args.width = (0,)
    elif args.width is None:
        args.width = WIDTHS
    if args.stations and not (args.budgets and args.similar and args.width == [262144] and args.seed == 1701):
        p.error("--stations needs --budgets --similar --width 262144 --seed 1701")
    if args.test == "simulate" and (args.direct or args.similar or args.followup):
        p.error("Use retrieve for real prompt options")
    if args.test == "simulate" and args.mode == "recall":
        p.error("Use a real prompt for recall. Repeated rows lack the original question and token IDs.")
    if args.budgets and (args.direct or args.test != "retrieve" or max(args.width) > 1048576-2304):
        p.error("Use --budgets for a retrieval prompt with at least 2,304 free context slots")
    if "," in args.device or not args.device:
        p.error("Use one RTX 3060 device ID")
    args.out.mkdir(parents=True, exist_ok=True)
    for width in args.width:
        run(args, width)


if __name__ == "__main__":
    main()
