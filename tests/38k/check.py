"""Correctness checks for the 38k overlay. No benchmark, model or saved slot is required."""
import argparse
import io
import json
import os
from pathlib import Path
import runpy
import subprocess as sp
import sys
import tempfile
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAUNCH = ROOT / "src/run.py"
OVERLAY = ROOT / "src/38k"
FEATURES = "dual groups rerank span fused stream".split()
INCLUDES = ("", "include", "src", "common", "ggml/include", "ggml/src", "ggml/src/ggml-cuda", "ggml/src/ggml-cpu")
CLEAN = {k: v for k,v in os.environ.items()
         if not k.startswith(("MUSE_", "LLAMA_ARG_", "LLAMA_KV_", "GGML_CUDA_", "CUDA_VISIBLE_DEVICES"))}


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def execute(exe, cwd, env, markers=(), absent=()):
    p = sp.run([exe], cwd=cwd, env=env, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, errors="replace", timeout=240)
    print(p.stdout.strip(), flush=True)
    check(p.returncode == 0, f"{exe.name} returned {p.returncode}")
    for marker in markers:
        check(marker in p.stdout, "Missing " + marker)
    for marker in absent:
        check(marker not in p.stdout, "Unexpected " + marker)


def launcher(build=None):
    code = compile(LAUNCH.read_bytes(), str(LAUNCH), "exec")

    def resolve(profile, *args, bad=False):
        argv = [str(LAUNCH), "iq3", profile, "--models", str(HERE), "--dry-run", *map(str, args)]
        out, errors = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(out), redirect_stderr(errors):
            try:
                exec(code, {"__file__": str(LAUNCH), "__name__": "__main__"})
            except SystemExit as exc:
                check(bad and exc.code == 2 and "error:" in errors.getvalue(), errors.getvalue())
                return
        check(not bad, argv)
        return json.loads(out.getvalue())

    with patch.dict(os.environ, {"MUSE_38K": "1", "MUSE_38K_FULL_PREFILL": "1", "MUSE_38K_VALIDATE": "1"}):
        parent = resolve("38i")
        full = resolve("38k")
        command = full["command"]
        check(Path(command[0]).parents[1].name == "build-38k", "wrong executable")
        check(command[1:] == parent["command"][1:] and full["devices"] == "0", "parent command drift")
        check(not any(name.startswith("MUSE_38K") for name in parent["settings"]), "38i contamination")
        check("MUSE_38I" in full["settings"] and not any(k.startswith("MUSE_38J") for k in full["settings"]),
              "expected a direct 38i child")
        check(command[command.index("-c")+1] == "1048576" and "IQ3_XXS" in command[2] and
              "mixed-IQ2_S" in command[4], "wrong context or weights")
        for mask in range(1 << len(FEATURES)):
            yes = [f for i, f in enumerate(FEATURES) if mask & (1 << i)]
            no = [f for f in FEATURES if f not in yes]
            subset = resolve("38k", "--38k-only", ",".join(yes) or "none")
            inverse = resolve("38k", "--38k-disable", ",".join(no)) if no else full
            delta = {"MUSE_38K": "1", **{"MUSE_38K_" + f.upper(): "1" for f in yes}} if yes else {}
            check(subset == inverse and subset["settings"] == parent["settings"] | delta and
                  subset["command"] == command and subset["devices"] == "0", yes)
        diagnostic = resolve("38k", "--38k-validate")
        check(diagnostic["settings"] == full["settings"] | {"MUSE_38I_VALIDATE": "1", "MUSE_38K_VALIDATE": "1"},
              "missing diagnostic flags")
        check(resolve("38k", "--38k-only", "none", "--38k-full-prefill")["settings"] ==
              parent["settings"] | {"MUSE_38K": "1", "MUSE_38K_FULL_PREFILL": "1"}, "full prompt isolation")
        check(resolve("38k", "--38k-greedy")["command"] == command + ["--temp", "0"], "sampler drift")
        for opts in (("38i", "--38k-only", "dual"), ("38i", "--38k-validate"), ("38i", "--38k-greedy"),
                     ("38k", "--38k-only", "dual,"), ("38k", "--38k-only", "none", "--38k-validate"),
                     ("38k", "--38k-disable", "wrong"), ("38k", "--38k-only", "dual", "--38k-disable", "dual"),
                     ("38k", "--38i-only", "none"), ("38k", "--devices", "0,1"), ("38i", "--38k-full-prefill")):
            resolve(*opts, bad=True)
        if build:
            exe = build / "bin/llama-server.exe"
            resolve("38k", "--server", exe, "--verify-runtime")
            previous = ROOT / "build-38i/bin/llama-server.exe"
            if previous.is_file():
                resolve("38k", "--server", previous, "--verify-runtime", bad=True)
            sp.run([exe, "--version"], cwd=exe.parent, check=True, env=CLEAN, timeout=60)
    print("38k launcher passed 64 combinations, inverses, isolated parent and invalid flags", flush=True)
    return diagnostic["settings"]


def overlay(parent):
    manifest = json.loads((OVERLAY / "files.json").read_bytes())
    names = set(manifest["before"]) | {"ggml/src/muse-38i-mask.h", "ggml/include/muse-38i-draft-policy.h",
                                       "src/muse-38i-prefill.h"}
    install = runpy.run_path(str(OVERLAY / "apply.py"))["process"]
    with tempfile.TemporaryDirectory(prefix="38k-overlay-", dir=parent.parent) as tmp:
        tree = Path(tmp)
        for name in sorted(names):
            target = tree/name
            target.parent.mkdir(parents=True, exist_ok=True)
            if (parent/name).is_file():
                target.write_bytes((parent/name).read_bytes())

        def snapshot():
            return {p.relative_to(tree).as_posix(): p.read_bytes() for p in tree.rglob("*") if p.is_file()}

        def reject(verify, reverse):
            before = snapshot()
            try:
                install(tree, verify, reverse)
            except ValueError:
                check(snapshot() == before, "failed operation changed files")
                return
            raise AssertionError("accepted a wrong source tree")

        original = snapshot()
        reject(True, False)
        reject(False, True)
        replace = os.replace
        calls = 0

        def interrupt(src, dst):
            nonlocal calls
            calls += 1
            if calls == len(manifest["before"]):
                raise OSError("simulated interruption")
            return replace(src, dst)

        with patch.object(os, "replace", side_effect=interrupt):
            try:
                install(tree, False, False)
            except OSError as exc:
                check(str(exc) == "simulated interruption", exc)
            else:
                raise AssertionError("missed fault injection")
        check(snapshot() == original, "failed rollback")
        install(tree, False, False)
        install(tree, True, False)
        reject(False, False)
        probe = tree/"ggml/src/ggml-cuda/muse-38k-policy.h"
        expected = probe.read_bytes()
        probe.write_bytes(expected.replace(b"MUSE_38K", b"MUSE_38Z"))
        reject(True, False)
        reject(False, True)
        probe.write_bytes(expected)
        install(tree, False, True)
        check(snapshot() == original, "rollback byte mismatch")
    print("38k overlay refused mismatches and restored the parent after interruption", flush=True)


def compiled(source, settings, build, args):
    roots = [str(source / p) for p in INCLUDES]
    env = CLEAN | {"CUDA_VISIBLE_DEVICES": "0"}
    with tempfile.TemporaryDirectory(prefix="38k-fixtures-", dir=source.parent) as tmp:
        def cpp(test, libs=()):
            exe = Path(tmp)/(test.stem + ".exe")
            flags = ["/Od", "/RTC1", "/MTd", "/D_ITERATOR_DEBUG_LEVEL=2"] if args.checked and not libs else ["/O2", "/MD"]
            sp.run(["cl", "/nologo", "/std:c++17", "/EHsc", "/utf-8", "/W3", "/Gy", "/D_CRT_SECURE_NO_WARNINGS",
                    *flags, *["/I"+p for p in roots], test, "/Fe:"+str(exe), "/link", "/OPT:REF", *libs],
                   cwd=tmp, env=env, check=True)
            return exe

        if args.only in ("host", "all"):
            execute(cpp(HERE/"test-policy.cpp"), tmp, env, markers=["38k policy"])
        if args.cuda and args.only in ("cuda", "all"):
            for stem in ("test-route", "test-fused"):
                exe = Path(tmp)/(stem+".exe")
                sp.run(["nvcc", "-std=c++17", "-arch=sm_86", "--use_fast_math", "--expt-relaxed-constexpr",
                        "-Xcompiler=/utf-8,/Zc:preprocessor", *["-I"+p for p in roots], HERE/(stem+".cu"), "-o", exe],
                       cwd=tmp, env=env, check=True)
                execute(exe, tmp, env)
        if args.cuda and build and args.only in ("runtime", "all"):
            ggml = build/"ggml/src"
            libs = [ggml/"ggml-base.lib", ggml/"ggml.lib", ggml/"ggml-cpu.lib", ggml/"ggml-cuda/ggml-cuda.lib"]
            live = env | settings | {"PATH": str(build/"bin") + os.pathsep + env["PATH"]}
            runner = cpp(HERE/"test-runtime.cpp", libs)
            prompt = "38k mapped I/O and attention graph passed"
            fused = ["38k fused tile width=8 bank=1", "38k fused tile width=16 bank=1",
                     "routing verified channels=4", "rerank=1 span=1",
                     "38k packed comparison nq=8", "38k packed comparison nq=16"]
            execute(runner, tmp, live, markers=[prompt, "full=0 rewrite=1", *fused])
            execute(runner, tmp, live | {"MUSE_38K_STREAM": "0", "MUSE_38K_FUSED": "0"},
                    markers=[prompt, "routing verified channels=4"], absent=["38k fused tile"])
            for async_copy in ("0", "1"):
                execute(runner, tmp, live | {"MUSE_38K_FULL_PREFILL": "1", "MUSE_LC_ASYNC": async_copy},
                        markers=[prompt, "Muse 38k full prompt nq=256", "full=1 rewrite=1", *fused])
            execute(runner, tmp, live | {"MUSE_QA_LONG_KV": "1"},
                    markers=[prompt, "38i sparse selector validated reuse", "pages=4096", *fused])
            control = {k:v for k,v in live.items() if not k.startswith("MUSE_38K")}
            execute(runner, tmp, control, markers=[prompt], absent=["Muse 38k"])
            execute(runner, tmp, live | {"MUSE_38K_VALIDATE": "0", "MUSE_38I_VALIDATE": "0"},
                    markers=[prompt], absent=["routing verified", "packed comparison"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--parent", type=Path)
    ap.add_argument("--build", type=Path, default=ROOT/"build-38k")
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--runtime", action="store_true")
    ap.add_argument("--checked", action="store_true")
    ap.add_argument("--only", choices=("host", "cuda", "runtime", "all"), default="all")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Enable assertions")
    if args.only == "runtime" and not (args.runtime and args.cuda) or args.only == "cuda" and not args.cuda:
        ap.error("Supply --cuda for CUDA checks and --runtime --cuda for runtime checks")
    if not args.source and (args.cuda or args.checked or args.only != "all"):
        ap.error("Supply --source for compiled checks")
    if args.parent:
        overlay(args.parent.resolve(strict=True))
    build = args.build.resolve(strict=True) if args.runtime else None
    settings = launcher(build)
    if args.source:
        source = args.source.resolve(strict=True)
        runpy.run_path(str(OVERLAY/"apply.py"))["process"](source, True, False)
        compiled(source, settings, build, args)
