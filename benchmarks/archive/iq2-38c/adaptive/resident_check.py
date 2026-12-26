"""Optional portability check on a previously saved Qwen3.5-4B Q8 slot. Never fills or saves."""

import argparse
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import benchmark
import heldout
import paired
import portable_probe
import resident

MODEL = "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
SIZE = 131072


def cases(request, p):
    if paired.hash_of(p) != "86aba6cfa5d66318cf211c5b815627a471220455bcb7f003c822ed45579738c1":
        raise ValueError("Unexpected portable fixture")
    yield "location", p, ["VHM-5481"]

    def encode(s):
        return request("tokenize", dict(content=s, parse_special=True, add_special=False))["tokens"]

    document = heldout._pack(p[:-128])
    for i, bins in enumerate(((1267, 3691, 8072), (7533, 918, 5516)), 1):
        lines = [f"Bin {number} contains {number % 990} items." for number in bins]
        for line in lines:
            heldout._evidence_offset(document, heldout._pack(encode(line + "\n")))
        prompt = (
            f"\n\nFor a stock check I need the entries for Bin {bins[0]}, Bin {bins[1]} and Bin {bins[2]}. "
            "Quote the entire original line for each one in the requested order, including its item count "
            "and final period. Copy the lines exactly, with no introduction or additional comments."
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        tail = encode(prompt)
        if not 55 <= len(tail) <= 128 or any(line in prompt for line in lines):
            raise ValueError("Unexpected portable query length or leaked answer")
        yield f"copy{i}", p[: -len(tail)] + tail, lines


def trial(a, enable):
    label = "on" if enable else "off"
    cmd, env = resident.prepare(
        server=a.server,
        model=a.model,
        key_file=a.key_file,
        port=a.port,
        device=a.device,
        context=SIZE + 1024,
        initial=8,
        enabled=True,
        adaptive_refresh=enable,
        trace=True,
        cache=a.cache,
    )
    request = benchmark.request_client(
        a.port, a.key_file.read_text(encoding="utf-8-sig").splitlines()[0].strip()
    )
    log = a.out / (label + ".log")
    with socket.socket() as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(("127.0.0.1", a.port))
    with log.open("xb") as f:
        proc = subprocess.Popen(
            cmd,
            cwd=a.server.parent,
            env=resident.environment(env),
            stdout=f,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("See server log")
                try:
                    if request("health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Startup")
            fixture = portable_probe.prompt(request, SIZE)
            results = {}
            for name, p, expected in cases(request, fixture):
                if len(p) != SIZE or p[:-128] != fixture[:-128]:
                    raise ValueError("Prefix changed")
                restore = portable_probe.restore_prefix(request, a, p, True)
                offset = log.stat().st_size
                ans = paired.ask(request, p, 128, SIZE - 128, 42)
                trace = log.read_bytes()[offset:].decode("utf8", errors="replace")
                values = ans["content"].strip()
                info = paired.describe(p, ans)
                info.update(
                    restore=restore,
                    expected=expected,
                    hits=sum(s in values for s in expected),
                    exact_lines=values.splitlines() == expected,
                    location=all(re.search(rf"\b{n}\b", values) for n in (4799, 4800))
                    if name == "location"
                    else None,
                    layers=trace.count("Dense attention reuse request="),
                    index=re.findall(r"Dense refresh index request=\d+ rules=(\d+) elapsed_us=(\d+)", trace),
                    anchors=trace.count("Dense anchored pages request="),
                    triggers=re.findall(
                        r"Dense targeted refresh request=\d+ generated=(\d+) batch=(\d+)", trace
                    ),
                )
                if not info["layers"] or bool(info["index"]) != enable:
                    raise ValueError(f"Unexpected portable dispatch for {name}")
                print(
                    label,
                    name,
                    info["hits"],
                    info["rate"],
                    info["layers"],
                    info["index"],
                    info["anchors"],
                    info["triggers"],
                    flush=True,
                )
                results[name] = info
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    benchmark.save(a.out / (label + ".json"), results)
    return results


def summarize(path):
    """Keep token hashes and visible scores. Discard log text and local paths."""
    metadata = json.loads((path / "metadata.json").read_bytes())
    rows = {}
    for label in ("off", "on"):
        rows[label] = json.loads((path / (label + ".json")).read_bytes())
        for key, row in rows[label].items():
            if (
                row["timings"]["cache_n"] != SIZE - 128
                or row["timings"]["prompt_n"] != 128
                or row["restore"]["n_restored"] != SIZE - 128
                or row["layers"] != 8
            ):
                raise ValueError("Wrong Qwen cache, question or active layer count")
            if any(int(batch) != 1 for _, batch in row["triggers"]):
                raise ValueError("A one-row decode was expected")
            if row["prompt_hash"] != rows["off"][key]["prompt_hash"]:
                raise ValueError("Unpaired portable prompts")
    return {"settings": metadata, **rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "cache", "model", "key-file", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--port", type=int, default=18796)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    for name in ("server", "cache", "model", "key_file"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    slot = args.cache / "qwen35-4b-130944-direct-q8.bin"
    if (
        not slot.is_file()
        or not slot.with_suffix(".bin.json").is_file()
        or benchmark.measure.digest(args.model) != MODEL
    ):
        raise ValueError("Expected a saved 130944-row Qwen3.5-4B slot and its original model")
    args.out.mkdir(exist_ok=False, parents=True)
    args.metadata = dict(
        sha256=MODEL,
        cache="q8_0",
        width=SIZE,
        initial=8,
        slot_sha256=benchmark.measure.digest(slot),
        cuda_sha256=benchmark.measure.digest(args.server.parent / "ggml-cuda.dll"),
        server_sha256=benchmark.measure.digest(args.server.parent / "llama-server-impl.dll"),
    )
    benchmark.save(args.out / "metadata.json", args.metadata)
    trial(args, False)
    trial(args, True)
    benchmark.save(args.out / "paired.json", summarize(args.out))
