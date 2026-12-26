"""Check the patched 38d headers on Windows. Use --gpu to run the SM86 equivalence test."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="Patched llama.cpp source tree")
    ap.add_argument("--gpu", action="store_true", help="Requires a free SM86 GPU and nvcc")
    args = ap.parse_args()
    root = args.source.resolve(strict=True)
    cuda = root / "ggml/src/ggml-cuda"
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        def check(*cmd, **env):
            subprocess.run(cmd, cwd=tmp, env=os.environ | env, check=True)

        for name, include in (("prefix", cuda), ("sampled", root / "tools/server")):
            exe = Path(tmp) / (name + ".exe")
            check("cl", "/nologo", "/std:c++17", "/EHsc", "/W4", "/UNDEBUG",
                  "/I", here, "/I", include, here / (name + ".cpp"), "/Fe:" + str(exe))
            if name == "prefix":
                for rows in ("4096", "0"):
                    check(exe, MUSE_LC_RECENT="512", MUSE_LC_38D_PREFIX=rows)
            else:
                check(exe)
        if args.gpu:
            exe = Path(tmp) / "gate-check.exe"
            check("nvcc", "-O3", "-std=c++17", "-arch=sm_86", "-use_fast_math", "-extended-lambda",
                  "-Xcompiler", "/MD", "-I", cuda, here / "gate-check.cu", "-o", exe)
            check(exe)


if __name__ == "__main__":
    run()
