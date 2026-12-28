"""Check real ggml projection dispatch with generated weights. No model required."""

import argparse
import ctypes
import os
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path(__file__).resolve().parents[2] / "build-38l")
    parser.add_argument("--pair", action="store_true",
                        help="Require a visible desktop RTX 3060, RTX 3050 8 GB pair in that order.")
    args = parser.parse_args()
    for key in tuple(os.environ):
        if key.startswith("MUSE_"):
            del os.environ[key]
    root = Path(__file__).resolve().parents[2]
    launch = json.loads(subprocess.check_output([
        sys.executable, "-B", root / "src/run.py", "iq3", "38l", "--models", args.build,
        "--server", args.build / "bin/llama-server.exe", "--dry-run", "--validate",
        "--only-38l", "tp,attn,graphs,overlap,balance",
    ]))
    os.environ.update(launch["settings"])
    binary = (args.build / "bin" / "ggml-cuda.dll").resolve(strict=True)
    with os.add_dll_directory(str(binary.parent)):
        lib = ctypes.CDLL(str(binary))
        check = lib.muse_38l_runtime_self_test_v1
        check.argtypes = [ctypes.c_int]
        check.restype = ctypes.c_int
        status = check(int(args.pair))
    if status == 2:
        parser.exit(2, "The requested CUDA device configuration is unavailable.\n")
    if status == 3:
        parser.exit(3, "The synthetic fixture needs at least 512 MiB free per selected device.\n")
    if status:
        parser.exit(1, "38l dispatch, numerical validation or graph replay failed.\n")
    placement = "RTX 3060 + RTX 3050" if args.pair else "two logical branches on CUDA0"
    print(f"38l graph dispatch passed on {placement}. "
          "Covered full FFN, both projection shapes, raw/Q8, serial/overlap, graph replay, "
          "1/8/65 rows, queued submissions, budget fallback and a weight update.")


if __name__ == "__main__":
    main()
