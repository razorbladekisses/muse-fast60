"""CPU and launch-contract tests. Run from an x64 MSVC shell."""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SWITCHES = ("prefill", "draft", "reuse", "transfer")


def check(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def profiles(runtime=False):
    def config(profile, *extra, bad=False):
        # Inherited switches must never leak into a different profile.
        env = dict(os.environ, MUSE_38I_VALIDATE="1", MUSE_38I="1", MUSE_38I_DRAFT="1", MUSE_38H="1")
        cmd = [sys.executable, "-B", ROOT / "src/run.py", "iq3", profile,
               "--dry-run", "--models", HERE, *extra]
        if runtime and not bad:
            cmd.append("--verify-runtime")
        run = sp.run(cmd, capture_output=True, env=env, text=True)
        check(run.returncode == (2 if bad else 0), [cmd, run.stderr, run.returncode])
        if not bad:
            return json.loads(run.stdout)

    ref = config("38f-fastpp")
    base = ref["settings"]
    check(not any(k.startswith(("MUSE_38H", "MUSE_38I")) for k in base), "38f-fastpp changed")
    for n in range(5):
        for case in itertools.combinations(SWITCHES, n):
            expected = base.copy()
            if case:
                expected["MUSE_38I"] = "1"
                expected.update({"MUSE_38I_" + k.upper(): "1" for k in case})
            active = config("38i", "--38i-only", ",".join(case) or "none")
            disabled = [k for k in SWITCHES if k not in case]
            inverse = config("38i", *(["--38i-disable", ",".join(disabled)] if disabled else []))
            check(active == inverse and active["settings"] == expected, ("wrong flags", case))
            check(active["command"][1:] == ref["command"][1:] and active["devices"] == "0", "control mismatch")
            check(Path(active["command"][0]).parents[1].name == "build-38i", "wrong build")
    check(config("38i", "--38i-validate")["settings"].get("MUSE_38I_VALIDATE") == "1", "diagnostics")
    config("38i", "--38i-only", "none", "--38i-validate", bad=True)
    config("38i", "--38i-only", "typo", bad=True)
    config("38i", "--38h-validate", bad=True)
    config("38i", "--devices", "0,1", bad=True)
    config("38f-fastpp", "--38i-only", "prefill", bad=True)
    config("38h", "--38i-validate", bad=True)
    if runtime:
        config("38i", "--server", ref["command"][0], "--verify-runtime", bad=True)
    print("38i launch contract passed for all 16 combinations, inverse flags and invalid inputs", flush=True)


def cpu(tree, debug):
    tests = sorted(HERE.glob("*.cpp"))
    check(len(tests) >= 5, "Missing tests")
    flags = ["/Od", "/RTC1", "/MTd", "/D_ITERATOR_DEBUG_LEVEL=2"] if debug else ["/O2", "/MT"]
    paths = ("include", "src", "common", "ggml/include", "ggml/src", "ggml/src/ggml-cuda",
             "ggml/src/ggml-cpu", "tools/server")
    with tempfile.TemporaryDirectory(prefix="38i-", dir=tree.parent) as tmp:
        for test in tests:
            cmd = ["cl", "/nologo", "/std:c++17", "/EHsc", "/utf-8", "/W4", "/WX", "/D_CRT_SECURE_NO_WARNINGS", *flags,
                   *["/I" + str(tree / p) for p in paths], test]
            sp.run(cmd, cwd=tmp, check=True)
            sp.run([str(Path(tmp) / (test.stem + ".exe"))], cwd=tmp, check=True, timeout=90)
    print("Passed", len(tests), "CPU tests", "(checked)" if debug else "(release)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="38i source tree for C++ tests")
    parser.add_argument("--checked", action="store_true")
    parser.add_argument("--runtime", action="store_true", help="Inspect built DLLs too")
    args = parser.parse_args()
    if args.source:
        cpu(args.source.resolve(strict=True), args.checked)
    profiles(args.runtime)
