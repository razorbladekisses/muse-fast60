"""CPU correctness tests only. Use a C++17 shell and a 38h source tree."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


here = Path(__file__).resolve().parent
root = here.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("--runtime", action="store_true", help="Check compiled DLLs in build-38h via the dry-run launcher")
parser.add_argument("--checked", action="store_true", help="Enable compiler and standard-library runtime checks")
args = parser.parse_args()
tree = args.source.resolve(strict=True)
if not __debug__:
    parser.error("Run this validation without -O")
incs = (tree / "src", tree / "ggml/src", tree / "ggml/src/ggml-cuda", tree / "tools/server")
msvc = os.name == "nt"
compiler = shutil.which("cl" if msvc else "c++")
if not compiler:
    parser.error("Run from a compiler shell with C++17 support")
with tempfile.TemporaryDirectory() as tmp:
    wd = Path(tmp)
    tests = sorted(here.glob("*.cpp"))
    required = {"edit-policy", "evidence", "inputs", "probe", "reader", "salience"}
    if required - {t.stem for t in tests}:
        parser.error("Incomplete 38h test sources")
    for src in tests:
        exe = wd / (src.stem + (".exe" if msvc else ""))
        if msvc:
            mode = ["/Od", "/RTC1", "/MTd", "/D_ITERATOR_DEBUG_LEVEL=2"] if args.checked else ["/O2"]
            opts = ["/nologo", "/std:c++17", "/W4", "/WX", "/EHsc", *mode, "/utf-8", "/UNDEBUG", "/D_CRT_SECURE_NO_WARNINGS",
                    *("/I" + str(d) for d in incs), "/Fe:" + str(exe)]
        else:
            mode = ["-O1", "-D_GLIBCXX_ASSERTIONS", "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all"] if args.checked else ["-O2"]
            opts = ["-std=c++17", *mode, "-Wall", "-Wextra", "-Werror", "-UNDEBUG",
                    *("-I" + str(d) for d in incs), "-o", str(exe)]
        subprocess.run([compiler, *opts, src], cwd=wd, check=True)
        if src.stem == "edit-policy":
            for master, edit in (("0", "1"), ("1", "0"), ("1", "1")):
                subprocess.run([exe, str(int(master == edit == "1"))], cwd=wd, check=True,
                               env=dict(os.environ, MUSE_38H=master, MUSE_38H_EDIT=edit))
        else:
            subprocess.run([exe], cwd=wd, check=True)
        print("Passed", src.stem)
    if args.runtime:
        for extra in ([], ["--38h-only", "none"], ["--38h-validate"]):
            subprocess.run([sys.executable, "-B", root / "src/run.py", "iq3", "38h", "--models", tmp,
                            "--dry-run", "--verify-runtime", *extra], cwd=wd, check=True, stdout=subprocess.DEVNULL)
        print("Passed 38h runtime identity checks")
