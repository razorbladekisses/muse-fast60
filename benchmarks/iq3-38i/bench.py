"""Sequential local benchmarks with read-only llama.cpp slot restores."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess as sp
import sys
import threading
import time

import requests
from suite import WIDTH, PREFIX, TASKS, PYTHON, CAP, Fixture, code_check, load, require

REPO = Path(__file__).resolve().parents[2]
CREATE = getattr(sp, "CREATE_NO_WINDOW", 0)
FEATURES = ("prefill", "draft", "reuse", "transfer")


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def status(*message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *message, flush=True)


def smi():
    data = sp.check_output(["nvidia-smi", "-i", "0",
                            "--query-gpu=name,memory.used,power.limit,temperature.gpu,power.draw,utilization.gpu",
                            "--format=csv,noheader,nounits"], timeout=10, creationflags=CREATE)
    name, vram, limit, temp, power, util = data.decode().strip().split(", ")
    return dict(name=name, vram=int(vram), limit=float(limit), temp=float(temp),
                watts=float(power), usage=int(util))


def sample(stop, peaks):
    while not stop.is_set():
        try:
            now = smi()
            for k in ("vram", "temp", "watts", "usage"):
                peaks[k] = max(peaks.get(k, 0), now[k])
            peaks["samples"] = peaks.get("samples", 0) + 1
        except (OSError, sp.SubprocessError, ValueError):
            peaks["missed"] = peaks.get("missed", 0) + 1
        stop.wait(3)


@contextmanager
def exclusive(root):
    import msvcrt
    with (root / "38i.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def free_gpu():
    for _ in range(16):
        gpu = smi()
        require("RTX 3060" in gpu["name"], "GPU 0 is not the expected card")
        if gpu["vram"] < 650:
            return gpu
        time.sleep(1)
    raise RuntimeError("GPU 0 appears busy, leaving other processes alone")


def config(args, profile, port, secret):
    extra = []
    if args.bin_root:
        build = "build-38i" if profile == "38i" else "build-38g"
        extra += ["--server", str(args.bin_root / build / "bin/llama-server.exe")]
    if args.only is not None:
        extra += ["--38i-only", args.only]
    if args.validate:
        extra += ["--38i-validate"]
    cfg = json.loads(sp.check_output([sys.executable, "-B", REPO / "src/run.py", "iq3", profile,
                                     "--models", args.models, "--dry-run", "--verify-runtime",
                                     "--key-file", secret, "--port", str(port), "--devices", "0",
                                     "--slot-save-path", args.cache_root / "kv", *extra]))
    cmd, flags = cfg["command"], cfg["settings"]
    profile_info = load(REPO / "src/iq3/profiles.json")["presets"][profile]
    base_info = load(REPO / "src/iq2/profiles.json")
    for path, info, role in [(Path(cmd[2]), profile_info, "target"), (Path(cmd[4]), base_info, "fast_draft")]:
        require(path.name == info[role] and path.stat().st_size == info[role + "_size"], "Wrong weights")
    require(cfg["devices"] == "0" and flags["MUSE_38F_FASTPP"] == "1", "Unexpected device or base profile")
    require(not any(k.startswith("MUSE_38H") for k in flags), "Unexpected 38h switch")
    features = {k for k in FEATURES if flags.get("MUSE_38I_" + k.upper()) == "1"}
    wanted = (set() if profile == "38f-fastpp" or args.only == "none" else
              set(args.only.split(",")) if args.only else set(FEATURES))
    require(features == wanted and ("MUSE_38I_VALIDATE" in flags) == args.validate, "Wrong features")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_"))}
    env.update(flags)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    if args.cuda:
        env["PATH"] = os.pathsep.join((str(args.cuda / "bin/x64"), str(args.cuda / "bin"), env["PATH"]))
    cmd.extend(["--timeout", "21600"])
    return cmd, env, flags


@contextmanager
def server(args, profile, directory):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"
    key = secrets.token_hex(28)
    secret = directory / (secrets.token_hex(10) + ".key")
    with secret.open("x", encoding="ascii") as f:
        f.write(key)
    try:
        cmd, env, flags = config(args, profile, port, secret)
        starting = free_gpu()
        clean = cmd.copy()
        clean[clean.index("--api-key-file") + 1] = "<temporary key file>"
        save(directory / "launch.json", dict(command=clean, settings=flags, hardware=starting))
        with requests.Session() as http, (directory / "server.log").open("ab") as log:
            http.trust_env = False
            http.headers["Authorization"] = "Bearer " + key

            def api(route, body=None):
                res = http.request("POST" if body is not None else "GET", url + route,
                                   json=body, timeout=(10, 21600 if body is not None else 20),
                                   allow_redirects=False)
                if res.status_code != 200:
                    raise RuntimeError((route, res.status_code, res.text[:500]))
                obj = res.json()
                if "error" in obj:
                    raise RuntimeError(str(obj["error"])[:500])
                return obj

            stop = threading.Event()
            peaks = {}
            thread = threading.Thread(target=sample, args=(stop, peaks), daemon=True)
            proc = sp.Popen(cmd, cwd=Path(cmd[0]).parent, env=env,
                            stdout=log, stderr=sp.STDOUT, creationflags=CREATE)
            try:
                status("load", profile, "pid", proc.pid, starting)
                thread.start()
                until = time.monotonic() + 600
                while time.monotonic() < until:
                    require(proc.poll() is None, f"Server exited with {proc.returncode}, see {directory / 'server.log'}")
                    try:
                        if api("health").get("status") == "ok":
                            break
                    except (requests.RequestException, RuntimeError):
                        pass
                    time.sleep(0.4)
                else:
                    raise TimeoutError("Loading server")
                props = api("props")
                require(props["default_generation_settings"]["n_ctx"] == WIDTH, "Expected a 1M window")
                secret.unlink(missing_ok=True)
                yield api
            finally:
                stop.set()
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=25)
                    except sp.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=25)
                thread.join(timeout=12)
                save(directory / "peaks.json", peaks)
                status("unloaded", profile, "pid", proc.pid, peaks)
    finally:
        secret.unlink(missing_ok=True)


def run_one(api, fixture, task, args):
    tail = fixture.inputs(api, task)
    limit = CAP[task] if not args.probe or task not in PYTHON else args.probe
    require(fixture.n + len(tail) + limit + 16 <= WIDTH, "Would exceed context")
    start = time.monotonic()
    if fixture.snapshot is not None:
        restored = api("slots/0?action=restore", dict(filename=fixture.snapshot.name))
        require(restored["n_restored"] == fixture.n and restored["n_read"] == fixture.size,
                f"Restore mismatch: {restored}")
    else:
        api("slots/0?action=erase", {})
        restored = {"n_restored": 0, "n_read": 0}
    restored_ms = 1000 * (time.monotonic() - start)
    status("generate", fixture.label, task, "restored", restored["n_restored"], "in", round(restored_ms), "ms")
    result = api("completion", dict(id_slot=0, prompt=fixture.prefix + tail, n_predict=limit,
                                    seed=2345, temperature=0, stream=False, cache_prompt=True,
                                    return_tokens=True))
    t = result["timings"]
    require(t["cache_n"] == fixture.n and t["prompt_n"] == len(tail) and not result["truncated"], t)
    require(0 < t["predicted_n"] <= limit and t["prompt_ms"] > 0, t)
    if task != "prefill" and t["predicted_n"] > 1:
        require(abs(t["predicted_per_second"] * t["predicted_ms"] / 1000 - t["predicted_n"] + 1) < .01,
                "Unknown decode clock convention")
    eos = result.get("stop_type") == "eos" and bool(result.get("stop"))
    text = result["content"]
    record = dict(context=fixture.label, task=task, suffix=tail, restore=restored, restore_ms=restored_ms,
                  stop_type=result.get("stop_type"), complete=eos, content=text, tokens=result.get("tokens"),
                  limit=limit, timings=t)
    if task == "lookup":
        paths = fixture.lookup["expected"]
        lines = [x.strip() for x in text.strip().splitlines()]
        record.update(expected=paths, correct=sum(i == j for i, j in zip(paths, lines)), exact=paths == lines)
    if task in PYTHON:
        record.update(question=PYTHON[task], check=code_check(task, text))
    return record


def benchmark(args):
    signature = {"suite": 1, "probe": args.probe, "validate": args.validate,
                 "only": args.only, "seed": 2345, "temperature": 0}
    manifest = args.out / "plan.json"
    if manifest.exists():
        require(load(manifest) == signature, "Use a different output directory for different settings")
    else:
        save(manifest, signature)
    for repeat in range(1, args.repeat + 1):
        # Reverse the order for even repetitions, leaving the question order fixed.
        for profile in (args.profiles if repeat % 2 else args.profiles[::-1]):
            folder = args.out / f"run{repeat}" / profile
            folder.mkdir(exist_ok=True, parents=True)
            missing = [(context, task) for context in args.context for task in args.tasks
                       if not (folder / context / (task + ".json")).exists()]
            if not missing:
                continue
            with server(args, profile, folder) as api:
                for context in args.context:
                    todo = [task for label, task in missing if label == context]
                    if not todo:
                        continue
                    fixture = Fixture(args.cache_root, context)
                    sub = folder / context
                    sub.mkdir(exist_ok=True)
                    for task in todo:
                        status("start", profile, repeat, context, task)
                        data = run_one(api, fixture, task, args)
                        data.update(profile=profile, repeat=repeat, **signature)
                        save(sub / (task + ".json"), data)
                        t = data["timings"]
                        status("result", profile, context, task, "prefill", round(t["prompt_per_second"], 2),
                               "decode", round(t["predicted_per_second"], 2), "tokens", t["predicted_n"],
                               "stop", data["stop_type"], data.get("check", data.get("correct", "")))
    status("suite finished", args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--bin-root", type=Path, help="Optional local root with build-38g/bin and build-38i/bin")
    p.add_argument("--cache-root", type=Path, required=True, help="Existing FastPP root with 38f/, kv/ and remaining38f/")
    p.add_argument("--cuda", type=Path, help="CUDA installation root if DLLs are not on PATH")
    p.add_argument("--out", type=Path, required=True, help="Unique output per configuration and build")
    p.add_argument("--profiles", nargs="+", choices=("38f-fastpp", "38i"), default=["38f-fastpp", "38i"])
    p.add_argument("--context", nargs="+", choices=tuple(PREFIX), default=list(PREFIX))
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--only", help="38i ablation switches, comma separated, or none")
    p.add_argument("--validate", action="store_true", help="Extra GPU checks, timings excluded from reports")
    p.add_argument("--probe", type=int, default=0, help="Short diagnostic limit for Python, excluded from reports")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--inspect", action="store_true", help="Check fixture sizes without starting a model")
    a = p.parse_args()
    if (a.only or a.validate) and a.profiles != ["38i"]:
        p.error("Use --profiles 38i with diagnostic or feature switches")
    if not 0 <= a.probe <= 7808 or a.repeat < 1:
        p.error("Bad probe or repeat count")
    a.cache_root = a.cache_root.resolve(strict=True)
    a.out = a.out.resolve()
    a.models = a.models.resolve(strict=True)
    if a.cuda:
        a.cuda = a.cuda.resolve(strict=True)
    for context in a.context:
        fixture = Fixture(a.cache_root, context)
        status("fixture", context, len(fixture.prefix), getattr(fixture, "size", 0))
    if a.inspect:
        return
    require(not a.out.is_relative_to(a.cache_root / "kv"), "Output must be separate from slots")
    a.out.mkdir(exist_ok=True, parents=True)
    with exclusive(a.cache_root):
        benchmark(a)


if __name__ == "__main__":
    main()
