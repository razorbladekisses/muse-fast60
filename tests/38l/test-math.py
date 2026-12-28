"""Validate 38l CUDA shard arithmetic on synthetic input."""
import argparse
import ctypes
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "build-38l",
    )
    parser.add_argument("--device", type=int, default=0, help="Visible CUDA index for an SM86 device")
    args = parser.parse_args()

    build = args.build.resolve(strict=True)
    binary = (build / "bin" / "ggml-cuda.dll").resolve(strict=True)
    with os.add_dll_directory(str(binary.parent)):
        cuda = ctypes.CDLL(str(binary))
        check = cuda.muse_38l_math_self_test_v1
        check.argtypes = [ctypes.c_int]
        check.restype = ctypes.c_int
        ret = check(args.device)

    if ret == 2:
        parser.exit(2, f"CUDA{args.device} is unavailable or does not support SM86\n")
    if ret:
        parser.exit(1, f"Shard arithmetic fixture failed on CUDA{args.device}\n")
    print(f"CUDA{args.device} shard math passed for 19 formats, five layouts, five batch sizes and SwiGLU.")


if __name__ == "__main__":
    main()
