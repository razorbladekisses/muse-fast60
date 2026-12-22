"""Launch the optional 38c attention path for text models with GPU-resident GQA."""

import argparse
import json
import mmap
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def server_path():
    return ROOT / "build-iq2" / "bin" / "llama-server.exe"


def check_runtime(server, adaptive_refresh=False):
    for lib, markers in {
        "ggml-cuda.dll": (
            b"dense_attention_phase_v1",
            b"Dense sparse attention active",
            b"MUSE_LC_38C_EVIDENCE_MAX",
        ),
        "llama-server-impl.dll": (b"dense_attention_phase_v1", b"MUSE_LC_38C_MIN_CONTEXT"),
    }.items():
        if adaptive_refresh:
            markers += (b"dense_attention_refresh_v1",)
            if lib == "llama-server-impl.dll":
                markers += (b"MUSE_LC_38C_ADAPTIVE_REFRESH",)
        path = server.parent / lib
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as dll:
            if any(dll.find(mark) < 0 for mark in markers) or dll.find(b"MUSE_TEST_PAD_ROWS") >= 0:
                raise ValueError(f"Expected a production 38c build at {path}")


def prepare(
    *,
    server,
    model,
    key_file,
    device,
    port,
    context,
    rows=24576,
    initial=48,
    kv="q8_0",
    enabled=True,
    adaptive_refresh=False,
    trace=False,
    cache=None,
    alias="portable",
    verify=True,
):
    """Build a command and explicit environment overrides. No Muse weights or speculative settings."""
    if not 1 <= port <= 65535 or not device.strip() or "," in device:
        raise ValueError("Use one GPU and a valid port")
    if not 1 <= context <= 1048576 or not 0 <= initial <= 4096:
        raise ValueError("Context must be 1 to 1048576, initial tokens 0 to 4096")
    if not 4096 <= rows <= 131072 or rows % 256 or kv not in ("q8_0", "q4_0", "f16"):
        raise ValueError("Use 4096 to 131072 rows in multiples of 256 and q8_0, q4_0 or f16 KV")
    if cache is not None and not cache.is_dir():
        raise ValueError("Provide an existing directory for trusted snapshots")
    if adaptive_refresh and (not enabled or context <= 65536 or rows >= context):
        raise ValueError("Adaptive refresh requires long-context sparse attention")
    if verify:
        for path in (server, model, key_file):
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing or empty file: {path}")
        with key_file.open(encoding="utf-8-sig") as f:
            if not f.readline().strip():
                raise ValueError("A local API key is required")
        check_runtime(server, adaptive_refresh)
    env = {"CUDA_VISIBLE_DEVICES": device}
    if enabled and context > 65536 and rows < context:
        env.update(
            MUSE_LC_38C="1",
            MUSE_LC_38C_OBSERVE="64",
            MUSE_LC_38C_EVIDENCE_MAX="1",
            MUSE_LC_38C_INITIAL=str(initial),
            MUSE_LC_38C_ROWS=str(rows),
        )
        if trace:
            env["MUSE_LC_38C_TRACE"] = "1"
        if adaptive_refresh:
            env["MUSE_LC_38C_ADAPTIVE_REFRESH"] = "1"
    cmd = [
        str(server.resolve()),
        "-m",
        str(model.resolve()),
        "--alias",
        alias,
        "--offline",
        "--no-webui",
        "--no-agent",
        "--no-mmproj",
        "--no-slots",
        "--no-context-shift",
        "--api-key-file",
        str(key_file.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-np",
        "1",
        "-fa",
        "on",
        "-ngl",
        "99",
        "-fit",
        "off",
        "-c",
        str(context),
        "-b",
        "1024",
        "-ub",
        "512",
        "-ctk",
        kv,
        "-ctv",
        kv,
        "--cache-ram",
        "0",
        "-lv",
        "4",
    ]
    if cache is not None:
        cmd.extend(["--slot-save-path", str(cache.resolve())])
    return cmd, env


def environment(settings):
    return {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(("MUSE_", "GGML_CUDA_", "LLAMA_ARG_", "LLAMA_KV_"))
    } | settings


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--key-file", type=Path, required=True)
    ap.add_argument("--server", type=Path, default=server_path())
    ap.add_argument("--device", default="0", help="Single device number or UUID")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--context", type=int, default=132096)
    ap.add_argument("--initial", type=int, default=48, help="Initial full-attention answer tokens")
    ap.add_argument("--rows", type=int, default=24576, help="Selected rows in a long, eligible attention layer")
    ap.add_argument("--kv", choices=("q8_0", "q4_0", "f16"), default="q8_0")
    ap.add_argument("--slot-save-path", type=Path)
    ap.add_argument("--baseline", action="store_true", help="Disable page selection")
    ap.add_argument("--adaptive-refresh", action="store_true", help="Read all history at ambiguous source copies")
    ap.add_argument("--trace", action="store_true", help="Show attention path choices")
    ap.add_argument(
        "--dry-run", action="store_true", help="Validate inputs and print settings without starting a server"
    )
    args = ap.parse_args()
    try:
        cmd, settings = prepare(
            server=args.server,
            model=args.model,
            key_file=args.key_file,
            device=args.device,
            port=args.port,
            context=args.context,
            rows=args.rows,
            initial=args.initial,
            kv=args.kv,
            enabled=not args.baseline,
            adaptive_refresh=args.adaptive_refresh,
            trace=args.trace,
            cache=args.slot_save_path,
            alias=args.model.stem,
        )
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    if args.dry_run:
        print(json.dumps(dict(command=cmd, settings=settings), indent=2))
        return
    code = subprocess.call(cmd, cwd=args.server.resolve().parent, env=environment(settings))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
