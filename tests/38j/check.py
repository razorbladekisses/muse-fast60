"""Deterministic 38j checks. Uses only generated tensors, never a model or a timing run."""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FEATURES = "mask paged refresh gpu split fork recycle pool budget second".split()
OVERLAY = ROOT / "src/38j"
PROFILE = ROOT / "src/run.py"
INCLUDES = ("", "include", "src", "common", "ggml/include", "ggml/src", "ggml/src/ggml-cuda",
            "ggml/src/ggml-cpu", "tools/server", "vendor", "tools/mtmd")
CLEAN = {k: v for k, v in os.environ.items()
         if not k.startswith(("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_", "CUDA_VISIBLE_DEVICES"))}


def check(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def log_reader():
    # A banner or a CPU fallback alone cannot establish live CUDA coverage.
    with tempfile.TemporaryDirectory(prefix="38j-log-", dir=HERE.parent) as tmp:
        path = Path(tmp) / "session.log"
        def expect(*features, rc):
            command = [sys.executable, "-B", HERE / "live.py", path]
            if features:
                command.extend(["--only", ",".join(features)])
            result = sp.run(command, capture_output=True, env=CLEAN, timeout=30)
            check(result.returncode == rc and not result.stderr, (features, result.returncode, result.stderr))

        path.write_text("Muse 38j CUDA tree graph active, source=device\n", encoding="utf8")
        expect("gpu", rc=2)
        path.write_text("Muse 38j split KV validation width=8 mixed_rows=0\n", encoding="utf8")
        expect("split", rc=2)
        with path.open("a", encoding="utf8") as f:
            f.write("Muse 38j split KV validation width=8 mixed_rows=128\n")
        expect("split", rc=0)
        expect(rc=2)
        with path.open("a", encoding="utf8") as f:
            f.write("Muse 38j tree validation mismatch CPU shape=0 CUDA shape=1\n")
        expect("split", rc=1)
    print("38j live diagnostic success, failure and incomplete coverage passed", flush=True)


def launcher(build=None, exhaustive=False):
    code = compile(PROFILE.read_bytes(), str(PROFILE), "exec")

    def config(profile, *flags):
        args = [str(PROFILE), "iq3", profile, "--dry-run", "--models", str(HERE), *map(str, flags)]
        out = io.StringIO()
        with patch.object(sys, "argv", args), redirect_stdout(out):
            exec(code, {"__file__": str(PROFILE), "__name__": "__main__"})
        return json.loads(out.getvalue())

    with patch.dict(os.environ, {"MUSE_38J": "1", "MUSE_38J_VALIDATE": "1", "MUSE_38J_POOL": "1"}):
        reference = config("38i")
        full = config("38j")
        parent = reference["settings"]
        check("MUSE_38I" in parent and not any(k.startswith("MUSE_38J") for k in parent), "38i isolation")
        check(full["command"][1:] == reference["command"][1:], "38j command drifted from 38i")
        check(Path(full["command"][0]).parents[1].name == "build-38j", "wrong runtime")
        check(full["devices"] == "0" and full["command"][full["command"].index("-c") + 1] == "1048576",
              "device or context mismatch")
        all_on = (1 << len(FEATURES)) - 1
        masks = range(all_on + 1) if exhaustive else sorted({0, all_on, 0b1010101010, 0b0101010101} |
                    {1 << i for i in range(len(FEATURES))} | {all_on ^ (1 << i) for i in range(len(FEATURES))})
        for mask in masks:
            yes = [k for i, k in enumerate(FEATURES) if mask & 1 << i]
            no = [k for k in FEATURES if k not in yes]
            value = config("38j", "--38j-only", ",".join(yes) or "none")
            inverse = config("38j", "--38j-disable", ",".join(no)) if no else full
            delta = {"MUSE_38J": "1", **{"MUSE_38J_" + k.upper(): "1" for k in yes}} if yes else {}
            check(value == inverse and value["command"] == full["command"] and
                  value["settings"] == parent | delta, f"switch mismatch {yes}")
        greedy = config("38j", "--38j-greedy")
        check(greedy["command"] == full["command"] + ["--temp", "0"] and
              greedy["settings"] == full["settings"], "greedy default drift")
        diag = config("38j", "--38j-validate")
        check(diag["settings"] == full["settings"] | {"MUSE_38J_VALIDATE": "1"}, "validation flags")
        for bad in (("38j", "--38j-only", "none", "--38j-validate"), ("38j", "--38j-only", "bad"),
                    ("38j", "--38j-disable", "mask,"), ("38j", "--38j-only", "gpu", "--38j-disable", "pool"),
                    ("38j", "--devices", "0,1"), ("38j", "--38i-only", "draft"), ("38i", "--38j-only", "fork"),
                    ("38f-fastpp", "--38j-validate"), ("38i", "--38j-greedy")):
            run = sp.run([sys.executable, "-B", PROFILE, "iq3", *bad, "--dry-run", "--models", HERE],
                         capture_output=True, env=CLEAN)
            check(run.returncode == 2 and b"error:" in run.stderr, bad)
        if build:
            exe = build / "bin/llama-server.exe"
            config("38j", "--server", exe, "--verify-runtime")
            sp.run([exe, "--version"], cwd=exe.parent, env=CLEAN, check=True, timeout=90)
        print(f"38j launcher verified {len(masks)} configurations and their inverses", flush=True)
    return diag["settings"]


def overlay(parent):
    files = json.loads((OVERLAY / "files.json").read_bytes())
    names = set(files["before"]) | {"ggml/src/muse-38i-mask.h", "src/muse-38i-prefill.h",
                                    "ggml/include/muse-38i-draft-policy.h"}
    with tempfile.TemporaryDirectory(prefix="overlay-", dir=parent.parent) as tmp:
        tree = Path(tmp)
        originals = {}
        for name in names:
            target = tree / name
            target.parent.mkdir(parents=True, exist_ok=True)
            path = parent / name
            if path.is_file():
                shutil.copyfile(path, target)
                originals[name] = target.read_bytes()

        def apply(*args, reject=False):
            p = sp.run([sys.executable, "-B", OVERLAY / "apply.py", tree, *args], capture_output=True)
            check(p.returncode == (2 if reject else 0), [p.returncode, p.stderr, args])

        def snapshot():
            return {n: (tree / n).read_bytes() for n in names if (tree / n).is_file()}

        # Fail a late replacement, after updates to both existing files and
        # newly created headers. The complete original tree must be restored.
        update = runpy.run_path(str(OVERLAY / "apply.py"))["process"]
        replace = os.replace
        injected = False

        def interrupt(staged, output):
            nonlocal injected
            if not injected and Path(output).name == "server-context.cpp":
                injected = True
                raise OSError("38j test interrupted write")
            return replace(staged, output)

        with patch.object(os, "replace", side_effect=interrupt):
            try:
                update(tree, False, False)
            except OSError as error:
                check(str(error) == "38j test interrupted write", str(error))
        check(injected and snapshot() == originals, "partial write was not rolled back")
        check({f.relative_to(tree).as_posix() for f in tree.rglob("*") if f.is_file()} == set(originals),
              "rollback left unexpected files")
        apply()
        apply("--verify")
        apply(reject=True)
        probe = tree / "tools/server/server-context.cpp"
        data = probe.read_bytes()
        probe.write_bytes(data.replace(b"muse-38j-server.h", b"muse-38z-server.h"))
        changed = snapshot()
        apply("--verify", reject=True)
        apply("--reverse", reject=True)
        check(changed == snapshot(), "refused reverse changed a file")
        probe.write_bytes(data)
        apply("--reverse")
        check(snapshot() == originals, "rollback did not restore original bytes")
        apply("--reverse", reject=True)
        print("38j apply, refusal and byte-for-byte rollback passed", flush=True)


def execute(exe, cwd, env, *args, markers=(), absent=()):
    p = sp.run([exe, *args], cwd=cwd, env=env, text=True, encoding="utf8", errors="replace",
               stderr=sp.STDOUT, stdout=sp.PIPE, timeout=180)
    print(p.stdout.strip(), flush=True)
    check(p.returncode == 0, f"{exe.name} exited {p.returncode}")
    for item in markers:
        check(item in p.stdout, f"{exe.name} missed {item}")
    for item in absent:
        check(item not in p.stdout, f"{exe.name} unexpectedly reported {item}")
    if "runtime" in exe.name:
        for bad in ("parity failure", "validation mismatch", "history validation failed",
                    "CUDA tree unavailable", "builder=cpu", "fork_entries=0 "):
            check(bad not in p.stdout, f"{exe.name} reported {bad}")


def fixtures(source, settings, build, checked, cuda, only):
    include = [str(source / inc) for inc in INCLUDES]
    runtime = sorted(HERE.glob("test-runtime-*.cpp"))
    host = sorted(set(HERE.glob("*.cpp")) - set(runtime))
    kernels = sorted(HERE.glob("*.cu"))
    check(len(host) >= 8 and len(kernels) >= 5 and len(runtime) >= 4, "missing fixtures")
    passed = []
    with tempfile.TemporaryDirectory(prefix="38j-check-", dir=source.parent) as tmp:
        def cpp(test, libraries=()):
            exe = Path(tmp) / (test.stem + ".exe")
            flags = ["/Od", "/RTC1", "/MTd", "/D_ITERATOR_DEBUG_LEVEL=2"] if checked and not libraries else ["/O2", "/MD"]
            # Both src and common have unicode.h. Match the CMake test include order.
            roots = [str(source / "common"), *include] if test.name == "test-reasoning-budget.cpp" else include
            args = ["cl", "/nologo", "/std:c++17", "/EHsc", "/utf-8", "/W3", "/Gy",
                    "/D_CRT_SECURE_NO_WARNINGS", *flags, *["/I" + p for p in roots],
                    test, "/Fe:" + str(exe), "/link", "/OPT:REF", *libraries]
            sp.run(args, cwd=tmp, env=CLEAN, check=True)
            return exe

        if only in ("all", "host"):
            for test in host:
                exe = cpp(test)
                if test.name == "test-38j-refresh.cpp":
                    execute(exe, tmp, CLEAN)
                    for options, expected in (("1011", "off"), ("0111", "off"), ("1101", "off"),
                                              ("1110", "on"), ("1111", "validate")):
                        keys = ("MUSE_LC_38C", "MUSE_38J", "MUSE_38J_REFRESH", "MUSE_38J_VALIDATE")
                        execute(exe, tmp, CLEAN | dict(zip(keys, options)), expected)
                elif test.name == "test-fork-38j.cpp":
                    opts = CLEAN | dict(MUSE_38J="1", MUSE_38J_FORK="1", MUSE_38J_VALIDATE="1")
                    execute(exe, tmp, opts)
                    for key in ("MUSE_38J", "MUSE_38J_FORK"):
                        execute(exe, tmp, opts | {key: "0"}, "off")
                else:
                    execute(exe, tmp, CLEAN)
                    if test.name == "test-recycle-38j.cpp":
                        execute(exe, tmp, CLEAN, "disabled")
                        execute(exe, tmp, CLEAN, "live")
                        for bad in ("mismatch", "missing_gpu", "invalid_gpu", "missing_reference"):
                            result = sp.run([exe, bad], cwd=tmp, env=CLEAN, capture_output=True, timeout=30)
                            check(result.returncode == 42, f"recycle validation missed {bad}")
                passed.append(test.name)
        gpu_env = CLEAN | {"CUDA_VISIBLE_DEVICES": "0"}
        if cuda and only in ("all", "cuda"):
            for test in kernels:
                exe = Path(tmp) / (test.stem + "-cuda.exe")
                sp.run(["nvcc", "-std=c++17", "-arch=sm_86", "--use_fast_math", "--expt-relaxed-constexpr",
                        "-Xcompiler=/utf-8,/Zc:preprocessor", *["-I" + p for p in include], test, "-o", exe],
                       cwd=tmp, env=CLEAN, check=True)
                execute(exe, tmp, gpu_env)
                passed.append(test.name)
        if build and only in ("all", "runtime"):
            bindir = build / "bin"
            dll_env = gpu_env | {"PATH": str(bindir) + os.pathsep + CLEAN["PATH"]}
            ggml = build / "ggml/src"
            base = ggml / "ggml-base.lib"
            libs = [base, ggml / "ggml.lib", ggml / "ggml-cpu.lib", ggml / "ggml-cuda/ggml-cuda.lib"]
            reason = source / "tests/test-reasoning-budget.cpp"
            reason_libs = [base, ggml / "ggml.lib", build / "src/llama.lib", build / "common/llama-common.lib"]
            execute(cpp(reason, reason_libs), tmp, dll_env)
            passed.append(reason.name)
            if cuda:
                for test in runtime:
                    exe = cpp(test, libs)
                    env = dll_env | settings
                    if "tree" in test.name:
                        execute(exe, tmp, env | {"MUSE_38J_VALIDATE": "0"})
                    markers = []
                    if "tree" in test.name:
                        markers = ["Muse 38j CUDA tree matched CPU construction", "builder=cuda",
                                   "fork_entries=", "alternate_tokens=3", "recycle_source=1"]
                    if "attn" in test.name:
                        markers = ["Muse 38j paged Q4_0 validation nq=8 ", "Muse 38j paged Q4_0 validation nq=16 ",
                                   "reference=mapped", "Muse 38j split KV validation width=",
                                   "Muse 38j refresh evidence parity", "38j mapped CUDA graph validation passed"]
                    if "commit" in test.name:
                        path = ["Muse 38j GPU greedy commitment path active", "38j registry validated 104 KV tensors"]
                        chained = ["38j tree to server receipt checked rows=" + str(w) for w in (8, 16)]
                        execute(exe, tmp, env | {"MUSE_38J_VALIDATE": "0"},
                                markers=path + [msg + " shadow=0" for msg in chained])
                        markers = path + ["Muse 38j CUDA tree matched CPU construction"] + [
                            msg + " shadow=1" for msg in chained]
                    execute(exe, tmp, env, markers=markers)
                    if "attn" in test.name:
                        mixed = env | {"MUSE_LC_38D_PREFIX": "0", "MUSE_QA_REWRITE": "1"}
                        execute(exe, tmp, mixed, markers=[*markers, "mixed_rows=512", "mixed_rows=256"])
                        # Diagnostics synchronize the two streams. Exercise their normal event ordering too.
                        end = "38j mapped CUDA graph validation passed"
                        paged = "Muse 38j paged Q4_0 attention"
                        split = "Muse 38j split KV width="
                        execute(exe, tmp, mixed | {"MUSE_38J_VALIDATE": "0", "MUSE_QA_VARIED": "1"},
                                markers=[end, paged, split],
                                absent=["paged Q4_0 validation", "split KV validation"])
                        execute(exe, tmp, mixed | {"MUSE_38J_SPLIT": "0"},
                                markers=[end, paged, "reference=mapped"], absent=[split])
                        execute(exe, tmp, mixed | {"MUSE_38J_PAGED": "0", "MUSE_38J_REFRESH": "0"},
                                markers=[end, paged, split], absent=["38j refresh evidence parity"])
                        execute(exe, tmp, mixed | {"MUSE_38J_PAGED": "0", "MUSE_38J_SPLIT": "0"},
                                markers=[end, "compact verification selected mask validated"], absent=[paged, split])
                        varied = env | {"MUSE_QA_VARIED": "1"}
                        execute(exe, tmp, varied | {"MUSE_LC_ASYNC": "0"},
                                markers=[*markers, "buffers=1", "varied keys and interior masks verified nkv=73728"])
                        execute(exe, tmp, varied | {"MUSE_QA_LONG_KV": "1", "MUSE_38I_VALIDATE": "1",
                                                  "MUSE_QA_REWRITE": "1"},
                                markers=[*markers, "dense verification FP32 nq=8 nkv=1048576 compact=0",
                                         "dense verification FP32 nq=16 nkv=1048576 compact=1",
                                         "refresh evidence parity pages=4096",
                                         "38i sparse selector validated reuse",
                                         "38i historical GPU page cache validation found",
                                         "varied keys and interior masks verified nkv=1048576"])
                    passed.append(test.name)
    check(passed, "No fixtures selected")
    print("Passed", len(passed), "fixtures", ", ".join(passed), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, help="Exercise overlay rollback on a temporary copy of 38i")
    parser.add_argument("--source", type=Path, help="Patched 38j source for C++ tests")
    parser.add_argument("--checked", action="store_true", help="Enable MSVC run-time checks for host fixtures")
    parser.add_argument("--runtime", action="store_true", help="Check the built DLLs and link runtime tests")
    parser.add_argument("--build", type=Path, default=ROOT / "build-38j")
    parser.add_argument("--cuda", action="store_true", help="Run numerical fixtures on CUDA0")
    parser.add_argument("--exhaustive", action="store_true", help="Test every switch combination")
    parser.add_argument("--only", choices=("all", "cuda", "host", "runtime"), default="all")
    args = parser.parse_args()
    if (args.cuda or args.checked or args.only != "all") and not args.source:
        parser.error("Pass --source for compiled tests.")
    if args.only == "cuda" and not args.cuda or args.only == "runtime" and not args.runtime:
        parser.error("Enable --cuda or --runtime to match --only.")
    if args.parent:
        overlay(args.parent.resolve(strict=True))
    build = args.build.resolve(strict=True) if args.runtime else None
    log_reader()
    settings = launcher(build, args.exhaustive)
    if args.source:
        fixtures(args.source.resolve(strict=True), settings, build, args.checked, args.cuda, args.only)
