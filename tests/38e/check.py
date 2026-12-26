"""Compile portable CPU tests against a patched llama.cpp checkout."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="Checkout with the shared IQ2/GSQ patch applied")
    ap.add_argument("--compiler", default="cl" if os.name == "nt" else "c++")
    a = ap.parse_args()
    root = a.source.resolve(strict=True)
    here = Path(__file__).resolve().parent
    flags = [root / name for name in ("include", "common", "ggml/include", "tools/server", "src", "src/models")]
    msvc = Path(a.compiler).stem.lower() in ("cl", "clang-cl")
    compiler = shutil.which(a.compiler)
    if not compiler:
        ap.error(f"Compiler not found: {a.compiler}")
    with tempfile.TemporaryDirectory() as tmp:
        env = {k: v for k, v in os.environ.items() if not k.startswith("MUSE_")}
        for name in ("block", "suffix", "shortlist", "tree"):
            exe = Path(tmp) / (name + (".exe" if os.name == "nt" else ""))
            cpp = here / (name + ".cpp")
            if msvc:
                cmd = [compiler, "/nologo", "/std:c++17", "/EHsc", "/W4", "/O2", "/UNDEBUG",
                       *("/I" + str(p) for p in flags), cpp, "/Fe:" + str(exe)]
            else:
                cmd = [compiler, "-std=c++17", "-O2", "-Wall", "-UNDEBUG",
                       *("-I" + str(p) for p in flags), cpp, "-o", exe]
            subprocess.run(cmd, check=True, cwd=tmp, env=env)
            if name == "tree":
                for mode in ("fixed", "dynamic"):
                    settings = dict(MUSE_38E_SUFFIX="1", MUSE_38E_GRAFT_WEIGHT="1", MUSE_38E_POOL="1",
                                    MUSE_38E_TREE=str(int(mode == "dynamic")))
                    subprocess.run([exe, mode], check=True, cwd=tmp, env=env | settings)
            else:
                subprocess.run([exe], check=True, cwd=tmp, env=env)


if __name__ == "__main__":
    main()
