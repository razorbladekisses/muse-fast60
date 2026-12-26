"""Untimed 38g policy and synthetic CUDA graph checks. Never load a model."""
import argparse
import filecmp
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import activation
import head_fixture

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FEATURES = set("hidraft budget register maskfree graph commit pages overlap prefill "
               "tree heads compensate recovery persist mixed".split())
HOST = ("profiles", "budget", "recovery", "overlap", "tree", "history", "policy", "visibility", "boundary")
GPU = ("markers", "commit", "upload", "mask", "pages", "heads", "compensate", "mixed", "graph", "persist",
       "register", "prefill", "reference")


def run(source, build, work, tests, reference, device, mapped):
    source = source.resolve(strict=True)
    build = build.resolve()
    ggml = source / "ggml"
    cuda = ggml / "src/ggml-cuda"
    lib = build / "ggml/src"
    libraries = [lib / "ggml-base.lib", lib / "ggml-cuda/ggml-cuda.lib", lib / "ggml.lib"]
    verify = cuda / "muse-next/verify"
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_"))}
    env.update(CUDA_VISIBLE_DEVICES=device, PATH=str(build / "bin") + os.pathsep + env["PATH"],
               PYTHONDONTWRITEBYTECODE="1")
    base = {"MUSE_38G": "1", "MUSE_38F_GSQ": "1"}
    lc = base | {"MUSE_LC_38C": "1", "MUSE_KV_DIRECT": "10", "MUSE_IQ2_1M": "1"}
    head_flags = ["--mapped-head"] if mapped else []

    def execute(*command, extra=None, quiet=False, needs=(), avoids=()):
        p = subprocess.run(command, cwd=work, env=env | (extra or {}), text=True, errors="replace",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if not quiet or p.returncode:
            print(p.stdout, end="", flush=True)
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, command)
        for text in needs:
            if text not in p.stdout:
                raise AssertionError(f"{command[0]} did not confirm {text}")
        for text in avoids:
            if text in p.stdout:
                raise AssertionError(f"{command[0]} unexpectedly reported {text}")
        return p.stdout

    def cpp(name, backend=False, includes=(), flags=()):
        exe = work / (name.replace("/", "-") + ".exe")
        incs = ["/I" + str(p) for p in (*includes, ggml / "include", source / "src", cuda)]
        execute("cl", "/nologo", "/std:c++17", "/EHsc", "/MD", "/O2", "/UNDEBUG", *flags,
                *incs, HERE / (name + ".cpp"), "/Fe:" + str(exe),
                *(["/link", *libraries] if backend else []))
        return exe

    def kernel(name, *flags):
        exe = work / (name.replace("/", "-") + ".exe")
        incs = ["-I" + str(p) for p in (verify, ggml / "include", ggml / "src", cuda)]
        execute("nvcc", "-std=c++17", "-arch=sm_86", "-O2", "-extended-lambda", "-Xcompiler",
                "/MD,/Zc:preprocessor,/UNDEBUG", *incs, *flags, HERE / (name + ".cu"), "-o", exe)
        execute(exe)

    def dry(profile="38g", *args):
        return json.loads(execute(sys.executable, "-B", ROOT / "src/run.py", "iq3", profile, "--models", work,
                                  "--dry-run", *args, quiet=True))

    def prefill(*args):
        execute(sys.executable, "-B", HERE / "prefill/validate.py", "--source", source,
                "--build", build, "--ref", ROOT, *head_flags, *args)

    if any(name in GPU for name in tests):
        dry("38g", "--verify-runtime", "--server", build / "bin/llama-server.exe")
    for name in tests:
        print(f"\n[{name}]", flush=True)
        if name == "profiles":
            ref = dry("38f")
            active = dry()
            assert Path(active["command"][0]).parents[1].name == "build-38g"
            assert active["devices"] == "0"
            assert active["settings"] == ref["settings"] | {"MUSE_38G": "1", "MUSE_38G_TREE_ROWS": "32"} | {
                "MUSE_38G_" + f.upper(): "1" for f in FEATURES}
            assert active["command"][active["command"].index("-c")+1] == "1048576"
            control = dry("38g", "--38g-only", "none")
            control["command"][0] = ref["command"][0]
            assert control == ref
            for feature in sorted(FEATURES):
                switch = "MUSE_38G_" + feature.upper()
                chosen = dry("38g", "--38g-only", feature)
                disabled = dry("38g", "--38g-disable", feature)
                assert switch not in disabled["settings"]
                assert chosen["settings"][switch] == "1"
                for f in FEATURES - {feature}:
                    assert ("MUSE_38G_" + f.upper()) not in chosen["settings"]
                    assert disabled["settings"]["MUSE_38G_" + f.upper()] == "1"
                cmd = chosen["command"]
                assert cmd[cmd.index("-b")+1] == ("512" if feature == "prefill" else "128")
                assert cmd[cmd.index("-ub")+1] == ("256" if feature == "prefill" else "128")
            print("All 15 independent switches and 38f control passed")
        elif name == "budget":
            execute(cpp("budget/check", includes=[source / "tools/server"], flags=["/W4", "/WX"]))
        elif name == "recovery":
            detector = cpp("recovery/check", flags=["/W4", "/WX", "/D_CRT_SECURE_NO_WARNINGS"])
            flags = base | {"MUSE_38G_RECOVERY": "1"}
            execute(detector, "on", extra=flags)
            for invalid in ({"MUSE_38G": "0"}, {"MUSE_38F_GSQ": "0"}, {"MUSE_38G_RECOVERY": "01"},
                            {"MUSE_38C_FASTPP": "1"}, {"MUSE_38E_TREE": "1"}):
                execute(detector, "off", extra=flags | invalid)
        elif name == "overlap":
            execute(cpp("overlap/batch"))
        elif name == "tree":
            execute(cpp("tree/verify-tree", includes=[source / sub for sub in
                    ("src", "tools/server", "common", "include", "vendor")]))
        elif name == "history":
            execute(cpp("hidraft/archive", flags=["/W4", "/WX"]))
        elif name == "policy":
            execute(cpp("pages/policy"))
        elif name == "visibility":
            execute(cpp("mask/predicate"))
        elif name == "boundary":
            prefill()
        elif name == "markers":
            # Check the scanner against the actual log formats in the DLLs.
            # This is a format test only. A message embedded in a binary does
            # not establish that the feature executed during a request.
            assert set(activation.MARKERS) == FEATURES
            marker_lines = []
            for dll in ("ggml-cuda", "llama", "llama-common", "llama-server-impl"):
                data = (build / "bin" / (dll + ".dll")).read_bytes()
                patterns = re.findall(rb"(?:Muse (?:38g |compact tree )|staged %d sampled )[ -~]{5,}", data)
                marker_lines.extend(p.decode("ascii").replace("%d", w) for p in patterns for w in ("24", "32"))
            empty = activation.scan(["MUSE_38G_TREE=1", "Muse 38g wide sibling verification active",
                    "Muse 38g CUDA segment capture active", "Muse 38g compact greedy verification submitted",
                    "Muse 38g mixed KV allocation failed, using mapped Q4 rows"])
            assert not empty["observed"] and empty["fallback_messages"] == {"mixed KV allocation": 1}
            for encoding in ("utf-8", "utf-16"):
                path = work / "marker-formats.log"
                path.write_text("\n".join(marker_lines), encoding=encoding)
                parsed = activation.read_log(path)
                assert not parsed["unseen"], parsed
                assert parsed["details"] == {"tree": ["24", "32"], "register": ["IQ2_XS", "IQ4_XS"]}
            print("All 15 log formats matched the compiled runtime and UTF-16 redirection")
        elif name == "commit":
            kernel("commit/verify")
            opts = base | {"MUSE_38G_COMMIT": "1", "MUSE_NEXT_GPU_VERIFY": "0"}
            execute(cpp("commit/backend", True, [verify], ["/DGGML_SHARED"]), extra=opts)
            execute(cpp("commit/round", True, [source / sub for sub in
                    ("src", "tools/server", "common", "include", "vendor")], ["/DGGML_SHARED"]),
                    extra=opts | {"MUSE_38G_TREE": "1", "MUSE_38G_TREE_ROWS": "32"},
                    needs=["Muse 38g deferred greedy commit active", "forced mid-path fallback"])
        elif name == "upload":
            execute(cpp("hidraft/upload", True))
        elif name == "mask":
            kernel("mask/tile", "-use_fast_math", libraries[0])
            execute(cpp("mask/graph", True))
        elif name == "pages":
            kernel("pages/planner")
            execute(cpp("pages/page_graph", True), "--external", extra=lc | {
                "MUSE_38G_PAGES": "1", "MUSE_38G_PAGE_VALIDATE": "1", "MUSE_38G_HIDRAFT": "1",
                "MUSE_38G_PAGE_ROWS": "65536", "MUSE_LC_RECENT": "8192", "MUSE_LC_ASYNC": "1",
                "MUSE_LC_SPARSE": "8192", "MUSE_LC_VALIDATE": "1"})
        elif name == "heads":
            graph = cpp("heads/head_graph", True)
            opts = lc | {"MUSE_LC_38C_TRACE": "1", "MUSE_LC_SPARSE": "1048576", "MUSE_LC_38C_PROTECT": "0",
                         "MUSE_LC_38C_INITIAL": "0", "MUSE_38G_HEADS_VALIDATE": "1", "MUSE_38G_HEAD_MASS": "90"}
            execute(graph, "legacy", extra=opts)
            for feature in ("HEADS", "PAGES", "COMPENSATE", "MIXED"):
                opts["MUSE_38G_" + feature] = "1"
                execute(graph, extra=opts)
            for width in (8, 16, 24, 32):
                execute(graph, extra=dry()["settings"] | opts | {"TEST_QUERIES": str(width)},
                        needs=[f"SET_ROWS hot precision and external overwrite passed at width {width}"])
        elif name == "compensate":
            kernel("compensate/check")
            graph = cpp("compensate/graph", True)
            opts = lc | {"MUSE_LC_SPARSE": "1048576", "MUSE_LC_38C_MIN_CONTEXT": "4096", "MUSE_LC_38C_ROWS": "8192",
                         "MUSE_LC_38C_WIDE": "8192", "MUSE_LC_38C_REFRESH": "128", "MUSE_LC_38C_INITIAL": "0",
                         "MUSE_LC_SINKS": "4096", "MUSE_LC_TAIL": "8192", "MUSE_HOST_KV": "1"}
            execute(graph, "sparse", extra=opts)
            opts.update(MUSE_38G_COMPENSATE="1", MUSE_38G_COMPENSATE_PERCENT="100")
            execute(graph, "compensated", extra=opts)
            execute(graph, "grouped", extra=opts | {"MUSE_38G_HEADS": "1"})
        elif name == "mixed":
            kernel("mixed/rows")
        elif name == "graph":
            markers = ("Muse 38g CUDA segment capture active", "Muse 38g CUDA segment replay active")
            for fixture, opts in [("replay", base | {"MUSE_LC_38C": "1", "MUSE_LC_38C_MIN_CONTEXT": "4096"}),
                                  ("alternate", lc | {"MUSE_LC_ASYNC": "1"})]:
                replay = cpp("graph/" + fixture, True)
                execute(replay, "eager.bin", extra=opts, avoids=markers)
                execute(replay, "graph.bin", extra=opts | {"MUSE_38G_GRAPH": "1"}, needs=markers)
                assert (work / "graph.bin").stat().st_size > 0
                assert filecmp.cmp(work / "eager.bin", work / "graph.bin", shallow=False)
        elif name == "persist":
            execute(cpp("persist/qk_graph", True), extra=base | {"MUSE_38G_PERSIST": "1"},
                    needs=["persistent paired Q/K RMSNorm and RoPE active"])
        elif name == "register":
            extra = ["--reference-build", reference.resolve()] if reference else []
            execute(sys.executable, "-B", HERE / "register/check.py", source, build, ROOT,
                    "--device", device, *head_flags, *extra)
        elif name == "prefill":
            prefill("--gpu")
        elif name == "reference":
            # Leave the archived test and reference files intact. Compile a
            # private copy with the overlay headers and the same pinned hashes.
            replica = work / "reference"
            fixtures = replica / "tests/38f"
            shutil.copytree(ROOT / "tests/38f", fixtures, ignore=shutil.ignore_patterns("__pycache__"))
            for rel in ("src/run.py", "src/iq2/profiles.json", "src/iq3/profiles.json"):
                (replica / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, replica / rel)
            template = fixtures / "coverage_graph.cpp"
            if mapped:
                template.write_text(head_fixture.prepare(template, True), encoding="utf8")
            headers = str(ggml / "include")
            opts = {"INCLUDE": headers + os.pathsep + env.get("INCLUDE", ""),
                    "NVCC_PREPEND_FLAGS": '-I"' + headers + '" ' + env.get("NVCC_PREPEND_FLAGS", "")}
            execute(sys.executable, "-B", fixtures / "check.py", source, "--build", build,
                    "--gpu", "--pinned", "--device", device, extra=opts)
        print(f"PASS {name}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="Source with the 38g overlay applied")
    ap.add_argument("--build", type=Path, default=ROOT / "build-38g", help="CMake build directory")
    ap.add_argument("--reference-build", type=Path, help="Separate 38f build for the 24/32-row cross-check")
    ap.add_argument("--device", default="0")
    ap.add_argument("--mapped-head", action="store_true",
                    help="Keep just the synthetic classifier weights in mapped RAM to reduce test VRAM.")
    ap.add_argument("--gpu", action="store_true", help="Also run untimed CUDA and compiled graph tests")
    ap.add_argument("--only", choices=(*HOST, *GPU), nargs="+", help="Run just these suites")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Assertions must be enabled")
    if args.only and not args.gpu and set(args.only).intersection(GPU):
        ap.error("Add --gpu to run CUDA tests")
    if "," in args.device:
        ap.error("Select one SM86 device")
    tests = args.only or (HOST + GPU if args.gpu else HOST)
    with tempfile.TemporaryDirectory(prefix="muse38g-") as temp:
        run(args.source, args.build, Path(temp), tests, args.reference_build, args.device, args.mapped_head)
    print(f"\nPassed {len(tests)} suites. No model or timing runs.")


if __name__ == "__main__":
    main()
