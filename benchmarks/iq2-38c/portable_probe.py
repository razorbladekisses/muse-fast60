"""Check resident GQA attention with the Qwen3.5-4B Q4_K_M fixture, one process at a time."""

import argparse
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import benchmark
import paired

sys.path.insert(0, str(benchmark.ROOT / "src"))
import resident


def prompt(request, size):
    def encode(text):
        return request("tokenize", dict(content=text, parse_special=True, add_special=False))["tokens"]

    pre = encode("<|im_start|>user\nHere is the inventory.\n")
    question = encode(
        "\nWhat code does the harbor office use? Copy the code exactly, then explain where you found it in around 60 words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    middle = encode("\nThe harbor office code is VHM-5481.\n")
    filler = encode("".join(f"Bin {i} contains {i % 990} items.\n" for i in range(size // 5)))
    ids = (
        pre
        + filler[len(pre) : size // 2]
        + middle
        + filler[size // 2 + len(middle) : size - len(question)]
        + question
    )
    if len(ids) != size or ids[size // 2 : size // 2 + len(middle)] != middle:
        raise ValueError("Incorrect evidence offset")
    return ids


def restore_prefix(request, args, ids, enabled):
    """Optionally share the Q8 prefix between two separate resident servers."""
    if args.cache is None:
        return None
    prefix = ids[:-128]
    path = args.cache / f"qwen35-4b-{len(prefix)}-direct-q8.bin"
    sidecar = path.with_suffix(".bin.json")
    if not path.exists():
        if enabled or sidecar.exists():
            raise ValueError("Incomplete snapshot. Choose a new cache directory.")
        first = paired.ask(request, prefix, 1, 0)
        save = paired.disk(request, "save", path.name)
        if save["n_saved"] != len(prefix) or save["n_written"] != path.stat().st_size:
            raise ValueError("Short save")
        benchmark.save(
            sidecar,
            dict(
                fill=paired.describe(prefix, first),
                save=save,
                hash=benchmark.measure.digest(path),
                model=args.metadata,
            ),
        )
    meta = json.loads(sidecar.read_bytes())
    if (
        meta["fill"]["prompt_hash"] != paired.hash_of(prefix)
        or meta["fill"]["tokens"] != len(prefix)
        or meta["save"]["filename"] != path.name
        or any(meta["model"][k] != args.metadata[k] for k in ("sha256", "cache", "width"))
        or meta["hash"] != benchmark.measure.digest(path)
    ):
        raise ValueError("Unexpected Q8 snapshot. Choose a new cache directory.")
    restored = paired.disk(request, "restore", path.name)
    if restored["n_restored"] != len(prefix) or restored["n_read"] != path.stat().st_size:
        raise ValueError("Short restore")
    return restored


def run(args, enabled):
    label = "enabled" if enabled else "baseline"
    cmd, settings = resident.prepare(
        server=args.server,
        model=args.model,
        key_file=args.key_file,
        port=args.port,
        device=args.device,
        context=args.width + 1024,
        rows=args.rows,
        initial=args.initial,
        enabled=enabled,
        trace=True,
        cache=args.cache,
    )
    env = resident.environment(settings)
    key = args.key_file.read_text(encoding="utf-8-sig").splitlines()[0].strip()
    if not key:
        raise ValueError("Missing local key")
    request = benchmark.request_client(args.port, key)
    with socket.socket() as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(("127.0.0.1", args.port))
    log = args.out / (label + ".log")
    with log.open("xb") as f:
        proc = subprocess.Popen(
            cmd,
            cwd=args.server.parent,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("Load failed")
                try:
                    if request("health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Server startup")
            ids = prompt(request, args.width)
            restored = restore_prefix(request, args, ids, enabled)
            answer = paired.ask(request, ids, 128, len(ids) - 128 if restored else 0, 42)
            info = paired.describe(ids, answer)
            text = answer["content"]
            info.update(
                response=text,
                correct="VHM-5481" in text,
                restore=restored,
                initial=args.initial if enabled else None,
                rows=args.rows if enabled else None,
            )
            if args.width == 131072:
                # The inserted statement intersects records 4799 and 4800 in this tokenization.
                if info["prompt_hash"] != "86aba6cfa5d66318cf211c5b815627a471220455bcb7f003c822ed45579738c1":
                    raise ValueError("Unexpected Qwen fixture tokenization")
                info["position"] = all(re.search(rf"\b{n}\b", text) for n in (4799, 4800))
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)
    lines = log.read_text(encoding="utf8", errors="replace").splitlines()
    events = [
        s.split(" I ", 1)[-1]
        for s in lines
        if "Dense sparse attention active" in s or "Dense attention reuse request" in s
    ]
    info.update(events=events)
    benchmark.save(args.out / (label + ".json"), info)
    if bool(events) != enabled or (enabled and not any("Dense sparse attention active" in s for s in events)):
        raise ValueError("Unexpected attention dispatch")
    print(label, args.width, info["rate"], info["correct"], info.get("position"), flush=True)
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for option in ("server", "model", "key-file", "out"):
        ap.add_argument("--" + option, required=True, type=Path)
    ap.add_argument("--width", type=int, default=131072)
    ap.add_argument("--initial", type=int, default=48, help="Initial full-attention answer tokens")
    ap.add_argument("--rows", type=int, default=24576)
    ap.add_argument("--cache", type=Path, help="Optional directory for a trusted Q8 prefix")
    ap.add_argument("--port", type=int, default=18796)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    if not 65536 < a.width <= 262144 or not a.device or "," in a.device:
        raise ValueError("Use one CUDA device and a width between 65,537 and 262,144")
    if not (0 <= a.initial <= 64 and 4096 <= a.rows < a.width and a.rows <= 131072 and a.rows % 256 == 0):
        raise ValueError("Use 0 to 64 initial tokens and a multiple of 256 rows below the prompt width")
    if a.cache is not None:
        a.cache = a.cache.resolve(strict=True)
        if not a.cache.is_dir():
            raise ValueError("Expected a local cache directory")
    for name in ("model", "key_file", "server"):
        setattr(a, name, getattr(a, name).resolve(strict=True))
    a.out.mkdir(parents=True, exist_ok=False)
    a.metadata = dict(
        model=a.model.name,
        sha256=benchmark.measure.digest(a.model),
        cuda_sha256=benchmark.measure.digest(a.server.parent / "ggml-cuda.dll"),
        cache="q8_0",
        width=a.width,
    )
    benchmark.save(a.out / "metadata.json", a.metadata)
    first = run(a, False)
    second = run(a, True)
    if first["prompt_hash"] != second["prompt_hash"]:
        raise ValueError("Mismatched fixture")
