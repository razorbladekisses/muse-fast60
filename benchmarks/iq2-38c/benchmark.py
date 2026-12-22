"""Replay a real 38b/38c prompt on one local, authenticated llama-server instance."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import paired
import short
from paired import measure

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "src/iq2/profiles.json").read_bytes())
SOURCES = {"source", "source-fill", "audit"}
FRESH = {"fill", "source-fill", "cold"}
SHORT = ("short", "prefill", "prefill168")
SUITES = SHORT + (
    "historical",
    "extended",
    "heldout",
    "reason",
    "transfer",
    "challenge",
    "source",
    "audit",
    "speed",
    "python",
    "prose",
    "cold",
    "fill",
    "source-fill",
)
FIXTURES = {
    paired.INV: (262016, "a8e5481c26c697c2854824ca0e02ceab2ee58b1ecfea527dc94025fbb848af04"),
    paired.SOURCE: (88064, "e652ce2288b9f366f2c411992268e2602dd137490684b1ac60652b95b44b64a5"),
}


def save(path, data):
    with path.open("x", encoding="utf8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def manifest(path, creator, hashes):
    rows, prefix = FIXTURES[path.name]
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": measure.digest(path),
        "prefix_tokens": rows,
        "prefix_sha256": prefix,
        "template_date": "2026-12-20",
        "target_sha256": CONFIG["target_sha256"],
        "draft_sha256": CONFIG["fast_draft_sha256"],
        "creator": creator,
        "libraries": hashes,
        "layout": {
            "revision": "88405c1af",
            "context": 1048576,
            "slots": 1,
            "global_kv": "q4_0",
            "swa_kv": "q8_0",
            "draft_kv": "q8_0",
            "prefill_rows": 32768,
            "question_tail": 128,
            "ubatch": 64,
        },
    }


def validate_cache(path):
    meta = json.loads(path.with_suffix(".bin.json").read_bytes())
    if meta["creator"] not in ("38b", "38c") or not meta["libraries"]:
        raise ValueError("Expected a trusted 38b or 38c benchmark prefix")
    if meta != manifest(path, meta["creator"], meta["libraries"]):
        raise ValueError(f"Snapshot has changed or has an incompatible layout: {path}")
    return meta


def request_client(port, key):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(route, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/" + route, data=data, headers=headers)
        with opener.open(req, timeout=10 if data is None else 3600) as response:
            return json.load(response)

    return request


def run(args, *, attention_probe=None):
    if not __debug__:
        raise ValueError("Use Python without -O to keep fixture checks active")
    if set(SHORT).intersection(args.suite) and not set(args.suite).issubset(SHORT):
        raise ValueError("Run short benchmarks separately from the long-context suites")
    if len(set(args.suite)) != len(args.suite) or (len(args.suite) > 1 and FRESH.intersection(args.suite)):
        raise ValueError("Use a single new server for each fill or cold run. Omit duplicate suites.")
    if "speed" in args.suite and ({"python", "prose"} & set(args.suite)):
        raise ValueError("Speed includes both Python and prose")
    if SOURCES.intersection(args.suite) and not args.source:
        raise ValueError("Supply --source with a clean 88405c1af tree")
    if not 1 <= args.port <= 65535 or not args.device or "," in args.device or args.limit < 0:
        raise ValueError("Expected one CUDA device, a valid port and a nonnegative cap")
    if args.limit and not set(args.suite).intersection({"speed", "prose", "python"}):
        raise ValueError("--limit applies only to speed tasks")
    if args.initial is not None and (
        args.profile != "38c"
        or not 0 <= args.initial <= 4096
        or set(args.suite).intersection(set(SHORT) | FRESH)
    ):
        raise ValueError("--initial requires a 38c replay and 0 to 4096 committed tokens")
    args.cache = args.cache.resolve(strict=True)
    if not args.cache.is_dir():
        raise ValueError("Supply an existing local cache directory")
    key = args.key_file.read_text(encoding="utf-8-sig").splitlines()[0].strip()
    if not key:
        raise ValueError("Missing local key")
    args.out = args.out.resolve()
    if args.out.exists():
        raise FileExistsError(f"Use a new report directory: {args.out}")
    snapshots = {}
    for suite in args.suite:
        if suite == "cold" or suite in SHORT:
            continue
        name = paired.SOURCE if suite in SOURCES else paired.INV
        path = args.cache / name
        if suite in FRESH:
            if path.exists() or path.with_suffix(".bin.json").exists():
                raise FileExistsError(f"Refusing to overwrite {path}")
        elif name not in snapshots:
            snapshots[name] = validate_cache(path)
    cli = [
        sys.executable,
        "-B",
        ROOT / "src/run.py",
        "iq2",
        args.profile,
        "--models",
        args.models,
        "--devices",
        args.device,
        "--port",
        str(args.port),
        "--key-file",
        args.key_file,
        "--slot-save-path",
        args.cache,
        "--dry-run",
        "--verify",
        "--verify-runtime",
    ]
    if args.server:
        cli += ["--server", args.server]
    if attention_probe is not None and args.profile == "38c":
        # The archived attention probes reproduce the original schedule.
        cli += ["--adaptive-refresh", "off"]
    elif getattr(args, "adaptive_refresh", None) is not None:
        if args.profile != "38c":
            raise ValueError("Adaptive refresh requires 38c")
        cli += ["--adaptive-refresh", "on" if args.adaptive_refresh == "early" else args.adaptive_refresh]
    spec = json.loads(subprocess.check_output(cli))
    cmd = spec["command"]
    if set(args.suite).issubset(SHORT):
        for flag in ("--reasoning-budget", "--reasoning-effort", "--reasoning"):
            if flag in cmd:
                i = cmd.index(flag)
                del cmd[i : i + 2]
        cmd.extend(["--reasoning", "off"])
    exe = Path(cmd[0]).resolve(strict=True)
    settings = spec["settings"]
    if getattr(args, "adaptive_refresh", None) == "early":
        # Benchmark-only comparison. Allow a read up to two tokens before
        # the ambiguous source boundary instead of waiting for that prefix.
        settings["MUSE_LC_38C_ADAPTIVE_REFRESH"] = "early"
    if getattr(args, "trace_refresh", False):
        settings["MUSE_LC_38C_TRACE"] = "1"
    if getattr(args, "refresh_interval", None) is not None:
        if args.profile != "38c" or not 1 <= args.refresh_interval <= 1048576:
            raise ValueError("Expected a 38c refresh interval between 1 and 1048576")
        settings["MUSE_LC_38C_REFRESH"] = str(args.refresh_interval)
    if args.initial is not None:
        settings["MUSE_LC_38C_INITIAL"] = str(args.initial)
    for k, v in CONFIG["long_cache"]["question"].items():
        if settings.get(k) != v:
            raise ValueError(f"Incompatible prefill setting {k}")
    if any(
        cmd[cmd.index(k) + 1] != v
        for k, v in {
            "-c": "1048576",
            "-ub": "64",
            "-np": "1",
            "--host": "127.0.0.1",
            "--device": "CUDA0",
            "--spec-draft-device": "CUDA0",
        }.items()
    ):
        raise ValueError("Incompatible launch settings")
    hashes = {lib.name: measure.digest(lib) for lib in sorted(exe.parent.glob("*.dll"))}
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_"))
    }
    env.update(settings)
    env.update(CUDA_VISIBLE_DEVICES=args.device)
    if attention_probe is not None:
        if args.suite != ["reason"] or args.initial is not None or not args.server:
            raise ValueError(
                "Attention tracing requires the diagnostic server and the archived reasoning suite"
            )
        if getattr(args, "one_batch", False):
            env["MUSE_ATTN_ONCE"] = str(args.out / "batch.txt")
            env["MUSE_LC_38C_TRACE"] = "1"
        elif getattr(args, "dense_control", False) and args.profile == "38c":
            # Leave the adaptive controller at production speed. The longest
            # possible response fits in this initial full-history span.
            settings["MUSE_LC_38C_INITIAL"] = env["MUSE_LC_38C_INITIAL"] = "2048"
            env["MUSE_LC_38C_TRACE"] = "1"
        elif getattr(args, "calibrate", False):
            env["MUSE_LC_38C_TRACE"] = "1"
        else:
            env["MUSE_ATTN_TRACE"] = str(args.out / "attention.bin")
            if getattr(args, "dense_control", False):
                settings["MUSE_ATTN_DENSE"] = env["MUSE_ATTN_DENSE"] = "1"
            if getattr(args, "refresh", None):
                settings["MUSE_LC_38C_REFRESH"] = env["MUSE_LC_38C_REFRESH"] = str(args.refresh)
                env["MUSE_LC_38C_TRACE"] = "1"
            if getattr(args, "schedule", None):
                env["MUSE_ATTN_SCHEDULE"] = str(args.schedule.resolve(strict=True))
    request = request_client(args.port, key)
    args.out.mkdir(parents=True)

    def write(key, value):
        save(args.out / (key + ".json"), value)
        print(
            key,
            value.get("rate"),
            value.get("timings", {}).get("predicted_n"),
            value.get("correct", value.get("exact")),
            flush=True,
        )

    def save_text(key, content):
        with (args.out / (key + ".txt")).open("x", encoding="utf8") as f:
            f.write(content)

    save(
        args.out / "settings.json",
        dict(
            profile=args.profile,
            suites=args.suite,
            env=settings,
            hashes=hashes,
            nmax=cmd[cmd.index("--spec-draft-n-max") + 1],
            snapshots=snapshots,
            limit=args.limit,
        ),
    )
    with socket.socket() as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(("127.0.0.1", args.port))
    with (args.out / "server.log").open("xb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=exe.parent,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("Server exited. Check server.log")
                try:
                    if request("health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Server startup")
            if request("props")["default_generation_settings"]["n_ctx"] != 1048576:
                raise ValueError("Expected a 1M slot")
            if attention_probe is not None:
                return attention_probe(request, args)
            for suite in args.suite:
                if suite in ("transfer", "challenge"):
                    from adaptive import questions

                    questions.run(request, write, challenge=suite == "challenge")
                    continue
                if suite in SHORT:
                    short.run(request, suite, write)
                    continue
                paired.run(
                    request, suite, write, args.source, args.cache, args.limit, save_text if args.text else None
                )
                if suite in ("fill", "source-fill"):
                    path = args.cache / (paired.SOURCE if suite == "source-fill" else paired.INV)
                    meta = manifest(path, args.profile, hashes)
                    save(path.with_suffix(".bin.json"), meta)
                    save(args.out / "snapshot.json", meta)
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", choices=("38b", "38c"))
    ap.add_argument("suite", choices=SUITES, nargs="+")
    for flag in ("models", "cache", "key-file", "out"):
        ap.add_argument("--" + flag, required=True, type=Path)
    ap.add_argument("--server", type=Path)
    ap.add_argument("--source", type=Path, help="Clean upstream source for the C++ suite")
    ap.add_argument("--device", default="0", help="Single CUDA device ordinal or UUID")
    ap.add_argument("--port", type=int, default=18796)
    ap.add_argument("--initial", type=int, help="38c replay only. Override the initial full-attention span.")
    ap.add_argument(
        "--adaptive-refresh", choices=("on", "off", "pages", "checks", "early"), help="38c refresh policy"
    )
    ap.add_argument("--trace-refresh", action="store_true", help="Log attention phase and refresh decisions")
    ap.add_argument("--refresh-interval", type=int, help="Set the 38c periodic backstop for comparison")
    ap.add_argument(
        "--text", action="store_true", help="Save visible generated text locally. Never execute model output."
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional token cap for speed tests. Zero uses the full fixture limits.",
    )
    run(ap.parse_args())
