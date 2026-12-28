"""38k-next correctness suite. Uses generated tensors and temporary slot files only."""
import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRODUCT = REPO / "src/38k-next"
INCLUDES = ("", "include", "src", "src/models", "common", "ggml/include", "ggml/src",
            "ggml/src/ggml-cuda", "ggml/src/ggml-cpu", "tools/server", "vendor", "tools/mtmd")
CLEAN = {k: v for k, v in os.environ.items()
         if not k.upper().startswith(("MUSE_", "LLAMA_ARG_", "LLAMA_KV_", "GGML_CUDA_", "CUDA_VISIBLE_DEVICES"))}
CLEAN["CUDA_VISIBLE_DEVICES"] = "0"
CLEAN["PYTHONDONTWRITEBYTECODE"] = "1"
HOST = ("iq3-packing", "kv-cache-policy", "prefill-host", "route-policy", "slots", "test-slot-publish", "test-burst-chain", "test-burst-kv", "test-38kn-overlap",
        "test-dense-question", "test-draft-pipeline", "test-draft-scheduler", "test-graph-policy",
        "test-refresh-cost", "test-selector", "test-sm86-tune", "test-switches", "test-weight-layout")
RUNTIME = ("copy-burst-linked", "test-greedy-output", "sampling-policy", "test-draft-imatrix", "test-selector", "test-38kn-fusion-runtime", "test-cross-layer-runtime",
           "prefill-graph", "route-live", "test-dense-question-runtime", "test-runtime-graphs",
           "test-runtime-head-38kn", "test-scratch-graph", "test-weight-runtime", "test-kv-transition")
PARENT = {"attention": "38k/test-runtime.cpp", "split": "38j/test-runtime-attn-38j.cpp",
          "pool": "38j/test-runtime-pool-38j.cpp", "tree": "38j/test-runtime-tree-38j.cpp",
          "commit": "38j/test-runtime-commit-38j.cpp", "projection": "38f/graph.cpp"}


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def windows_commit_mib():
    """The Windows commit limit can be exhausted while physical RAM remains free."""
    import ctypes as ct
    class Status(ct.Structure):
        _fields_ = [("length", ct.c_uint32), ("load", ct.c_uint32)] + [
            (name, ct.c_uint64) for name in ("total_ram", "free_ram", "limit", "available",
                                             "max_address", "free_address", "extended")]
    info = Status()
    info.length = ct.sizeof(info)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(info)):
        raise ct.WinError()
    return info.available >> 20


def wait_for_commit(seconds):
    if not seconds:
        return
    deadline = time.monotonic() + seconds
    free = windows_commit_mib()
    if free >= 2048:
        return
    print(f"Waiting for Windows commit headroom ({free} MiB available)", flush=True)
    while free < 2048:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Insufficient Windows commit headroom ({free} MiB available)")
        time.sleep(min(4, remaining))
        free = windows_commit_mib()
    print(f"Resuming with {free} MiB of available commit", flush=True)


def flags(*items, validate=True):
    m = sum(1 << (i - 1) for i in set(items))
    values = {"MUSE_38KN": "1", "MUSE_38KN_MASK": f"{m:09x}"}
    if validate:
        values["MUSE_38KN_VALIDATE"] = "1"
    return values


def command(cmd, cwd, env=CLEAN, *, markers=(), absent=(), timeout=300, verbose=False):
    result = sp.run(cmd, cwd=cwd, env=env, stdout=sp.PIPE, stderr=sp.STDOUT,
                    text=True, errors="replace", timeout=timeout)
    output = result.stdout
    missing = [m for m in markers if m not in output]
    unexpected = [m for m in absent if m in output]
    if result.returncode or missing or unexpected:
        print(output[:6000] + ("\n...\n" + output[-3000:] if len(output) > 6000 else ""), flush=True)
        raise AssertionError(f"{Path(cmd[0]).name} returned {result.returncode}, "
                             f"missing={missing}, unexpected={unexpected}")
    if verbose:
        print(output.strip(), flush=True)
    return output


class Fixtures:
    def __init__(self, args, temp):
        self.dir = temp
        self.args = args
        self.build = args.build.resolve()
        self.binary_dir = self.build / "bin"
        self.includes = [str(args.source.resolve() / sub) for sub in INCLUDES]
        self.env = CLEAN | {"PATH": str(self.binary_dir) + os.pathsep + CLEAN["PATH"]}
        self.failures = []
        self.passed = []
        self.selected = set(args.only.split(",")) if args.only else set()
        self.visited = set()

    def execute(self, name, fn, *params):
        if self.selected and name not in self.selected:
            return
        self.visited.add(name)
        print("CHECK", name, flush=True)
        try:
            wait_for_commit(self.args.wait_for_memory)
            fn(*params)
        except (OSError, ValueError, AssertionError, sp.SubprocessError) as exc:
            self.failures.append(name)
            print("FAILED", name, str(exc), flush=True)
            if self.args.fail_fast:
                raise
        else:
            self.passed.append(name)
            print("PASS", name, flush=True)

    def run(self, exe, *args, env=None, markers=(), absent=()):
        wait_for_commit(self.args.wait_for_memory)
        return command([exe, *args], self.dir, self.env if env is None else env, markers=markers,
                       absent=absent, verbose=self.args.verbose)

    def cpp(self, name, linked=False):
        source = HERE.parent / PARENT[name] if name in PARENT else HERE / (name + ".cpp")
        out = self.dir / (name + ("-linked" if linked else "") + ".exe")
        flags = (["/Od", "/RTC1", "/MTd", "/D_ITERATOR_DEBUG_LEVEL=2"]
                 if self.args.checked and not linked else ["/O2", "/MD"])
        libs = []
        if linked:
            ggml = self.build / "ggml/src"
            libs = [ggml / "ggml-base.lib", ggml / "ggml.lib", ggml / "ggml-cpu.lib",
                    ggml / "ggml-cuda/ggml-cuda.lib"]
            if name in ("sampling-policy", "test-draft-imatrix", "tree"):
                libs += [self.build / "src/llama.lib", self.build / "common/llama-common.lib"]
            if name == "test-selector":
                flags.append("/DMUSE_SELECTOR_RUNTIME")
        command(["cl", "/nologo", "/std:c++17", "/EHsc", "/utf-8", "/W3", "/Gy",
                 "/D_CRT_SECURE_NO_WARNINGS", *flags, *["/I"+p for p in self.includes], source,
                 "/Fo:"+str(out.with_suffix(".obj")), "/Fe:"+str(out), "/link", "/OPT:REF", *libs],
                self.dir, self.env)
        return out

    def host(self, name):
        exe = self.cpp(name)
        if name in ("slots", "test-slot-publish"):
            self.run(exe, self.dir)
        elif name == "test-switches":
            for mask in ("0", "fffffffff", "000000001", "800000000", "8ff1100af", "1ff"):
                self.run(exe, env=self.env | {"MUSE_38KN": "1", "MUSE_38KN_MASK": mask},
                         markers=[f"{int(mask, 16):09x}"])
        elif name == "test-refresh-cost":
            env = self.env | {"MUSE_LC_38C": "1", "MUSE_38J": "1", "MUSE_38J_REFRESH": "1"}
            self.run(exe, env=env)
            self.run(exe, "off", env=env)
            self.run(exe, "on", env=env | flags(29))
            self.run(exe, env=env | flags(29))
            self.run(exe, "off", env=env | flags(29) | {"MUSE_38J_REFRESH": "0"})
        elif name == "test-dense-question":
            self.run(exe, env=self.env | flags(21))
            self.run(exe, env=self.env | flags())
        else:
            self.run(exe)

    def cuda(self, source):
        out = self.dir / (source.stem + ".exe")
        command(["nvcc", "-std=c++17", "-arch=sm_86", "--use_fast_math", "--expt-relaxed-constexpr",
                 "--extended-lambda", "-Xcompiler=/utf-8,/Zc:preprocessor", *["-I"+p for p in self.includes],
                 source, "-o", out], self.dir, self.env, timeout=900)
        self.run(out)

    def launcher(self):
        self.run(sys.executable, "-B", HERE / "test-launch.py")
        if self.args.runtime:
            self.run(sys.executable, "-B", PRODUCT/"run.py", "--dry-run", "--verify-runtime",
                     "--models", self.dir, "--server", self.binary_dir/"llama-server.exe", "--selector", "cpu")

    def settings(self, diagnostic=False):
        args = ["--validate"] if diagnostic else []
        result = command([sys.executable, "-B", PRODUCT / "run.py", "--dry-run", "--greedy",
                         "--models", self.dir, "--server", self.binary_dir / "llama-server.exe",
                         "--selector", "cpu", *args], self.dir, self.env)
        return self.env | json.loads(result)["settings"]

    def runtime(self, name):
        exe = self.cpp(name, linked=True)
        if name == "copy-burst-linked":
            self.run(exe)
            self.run(exe, "--mapped")
            self.run(exe, "--fresh", markers=["Fresh CUDA n-gram proposal changed normalized embeddings and passed fallback checks"])
            self.run(exe, "--tokens", markers=["Token lookup, successive device proposals and later rejection passed"])
        elif name == "test-greedy-output":
            self.run(exe, env=self.env | flags(5,36), markers=["Strict greedy winners and lazy raw-logit recovery passed"])
        elif name == "test-draft-imatrix":
            matrix = self.dir / "fixture data.imatrix"
            self.run(exe, matrix)
            self.run(sys.executable, "-B", HERE / "test-draft-calibration.py", "--ggml-base",
                     self.binary_dir/"ggml-base.dll", "--temp", self.dir, "--collector-fixture", matrix)
        elif name == "sampling-policy":
            self.run(exe)
        elif name == "test-selector":
            env = self.env | flags(12)
            self.run(exe, "mapped", env=env)
            self.run(exe, "resident", env=env)
            self.run(exe, "cpu", env=env | {"GGML_CUDA_NO_PINNED": "1"})
        elif name == "test-38kn-fusion-runtime":
            for mask in ("000000040", "000000000", "1800000C0"):
                self.run(exe, mask)
        elif name == "test-cross-layer-runtime":
            for mask in ("400000040", "000000040", "480000040"):
                self.run(exe, mask)
        elif name == "prefill-graph":
            self.run(exe, "wide")
            self.run(exe, "rotated")
        elif name == "test-scratch-graph":
            env = self.env | {"MUSE_KV_DIRECT": "10"}
            fp32 = "Muse 38k-next FP32 direct Q4 KV active"
            if self.args.parent_build:
                old = (self.args.parent_build / "bin").resolve()
                require(old != self.binary_dir and (old / "ggml-cuda.dll").is_file(), "Invalid parent build")
                old_env = env | {"PATH": str(old) + os.pathsep + CLEAN["PATH"]}
                parent_output = self.dir / "uniform-parent.f32"
                child_output = self.dir / "uniform-control.f32"
                self.run(exe, parent_output, env=old_env | flags(), absent=[fp32])
                self.run(exe, child_output, env=env | flags(), absent=[fp32])
                previous, current = parent_output.read_bytes(), child_output.read_bytes()
                require(len(previous) == 2 * (8 + 16) * 32 * 128 * 4 and previous == current,
                        "Uniform direct-attention control differs from 38k")
            else:
                self.run(exe, env=env | flags(), absent=[fp32])
            self.run(exe, env=env | flags(9),
                     markers=["Muse 38k-next: shared attention workspace capacity=19021824",
                              fp32 + " nq=8 nkv=66048", fp32 + " nq=16 nkv=66048",
                              "38k-next uniform FP32 stress passed"])
        elif name == "test-kv-transition":
            self.run(exe, markers=["38k-next borrowed prefix, recent-ring attention and byte restore passed"])
        elif name == "route-live":
            self.run(exe, env=self.settings() | flags(23,24), markers=["reuse=1", "reuse=0"])
        elif name == "test-runtime-head-38kn":
            self.run(exe)
            self.run(exe, "dense")
        elif name == "test-weight-runtime":
            base = self.env | {"MUSE_38F_GSQ":"1", "MUSE_IM":"1", "MUSE_IQ2_ACCEL":"82", "MUSE_GEMM0":"3"}
            self.run(exe, env=base | flags(2))
            self.run(exe, "native", env=base | flags(1,2))
            self.run(exe, "native", env=base | flags(1,2,3,10) | {"MUSE_GEMM0":"2"})
        elif name == "test-runtime-graphs":
            env = self.env | flags(6) | {"MUSE_38F_GSQ":"1", "MUSE_IM":"1", "MUSE_IQ2_ACCEL":"127",
                "MUSE_IQ2_1M":"1", "MUSE_LC_SPARSE":"1048576", "MUSE_LC_ASYNC":"1", "MUSE_KV_DIRECT":"10"}
            self.run(exe, env=env, markers=[f"CUDA segment replay with resident KV attention, width={i}"
                                          for i in (8,16)])
        elif name == "test-dense-question-runtime":
            env = self.env | {"MUSE_38J":"1", "MUSE_38J_PAGED":"1", "MUSE_LC_38C":"1",
                "MUSE_LC_38C_REUSE":"1", "MUSE_LC_38C_EVIDENCE_MAX":"1", "MUSE_LC_38C_TRACE":"1",
                "MUSE_LC_ASYNC":"1", "MUSE_KV_DIRECT":"10", "MUSE_LC_RECENT":"8192",
                "MUSE_GPU_PREFIX":"65536", "MUSE_LC_38D_PREFIX":"65536"}
            for enabled in [(28,), (21,), (21,28)]:
                self.run(exe, env=env | flags(*enabled))
            self.run(exe, env=env | flags(21,28) | {"MUSE_LC_38C_EVIDENCE_MAX":"0", "MUSE_LC_38C_OBSERVE_ROWS":"5"})
            if self.args.long_kv:
                self.run(exe, "long", env=env | flags(21,28))
        else:
            raise AssertionError("Unregistered runtime case")

    def integrated(self, name):
        exe = self.cpp(name, linked=True)
        configured = self.settings(diagnostic=True)
        if name == "attention":
            def capture(env):
                data = self.dir / "attention.f32"
                require(not data.exists(), "Unexpected capture file")
                self.run(exe, env=env | {"MUSE_QA_CAPTURE": "1"},
                         markers=["38k mapped I/O and attention graph passed"])
                result = data.read_bytes()
                data.unlink()
                require(len(result) == 2 * (8+8+16+8+16+8+4)*32*128*4, "Incomplete capture")
                return result
            base = {k:v for k,v in self.settings().items() if not k.startswith("MUSE_38KN")}
            control = capture(base)
            if self.args.parent_build:
                old = self.args.parent_build.resolve() / "bin"
                require(old != self.binary_dir and (old / "ggml-cuda.dll").is_file(), "Invalid parent build")
                prior = capture(base | {"PATH": str(old) + os.pathsep + CLEAN["PATH"]})
                require(prior == control, "38k-next disabled differs from 38k")
                print("Parent control matches", len(prior)//4, "float values", flush=True)
            # Only require identical capture bytes where the page set and arithmetic are fixed.
            for enabled in [(9,), (24,), (25,26), (9,24,25,26)]:
                require(capture(base | flags(*enabled, validate=False)) == control,
                        f"Capture differs for {enabled}")
            self.run(exe, env=configured, markers=["38k mapped I/O and attention graph passed"])
            self.run(exe, env=configured | {"MUSE_38I_PAGE_ROWS": "0"})
            self.run(exe, env=configured | {"MUSE_38K_FULL_PREFILL": "1"})
            self.run(exe, env=configured | {"MUSE_QA_TREE": "1"})
            if self.args.long_kv:
                self.run(exe, env=configured | {"MUSE_QA_LONG_KV":"1", "MUSE_38K_FULL_PREFILL":"1"})
        elif name == "split":
            case = {"MUSE_QA_REWRITE":"1", "MUSE_QA_VARIED":"1"}
            marker = "38j mapped CUDA graph validation passed"
            self.run(exe, env=configured | case, markers=[marker])
            self.run(exe, env=self.settings() | case, markers=[marker])
            self.run(exe, env=configured | case | {"MUSE_38J_SPLIT":"0"}, markers=[marker])
            self.run(exe, env=configured | case | {"MUSE_LC_38D_PREFIX":"0"}, markers=[marker])
            if self.args.long_kv:
                self.run(exe, env=configured | case | {"MUSE_QA_LONG_KV":"1"},
                         markers=[marker, "varied keys and interior masks verified nkv=1048576"])
        elif name == "projection":
            path = self.dir / "projections.bin"
            env = configured | {"MUSE_38F_AUDIT": "1"}
            def project(settings, markers=()):
                require(not path.exists(), "Unexpected projection file")
                self.run(exe, path, env=settings, markers=markers)
                output = path.read_bytes()
                path.unlink()
                require(output, "Missing projection results")
                return output
            ref = project(env | flags())
            packed = project(env | flags(32), ["streamed-iq3-xxs", "streamed-iq3-xxs-pair"])
            require(ref == packed, "Packed IQ3 projections differed from original outputs")
            require(ref == project(env), "Auto projections differed from original outputs")
        else:
            self.run(exe, env=configured)
            self.run(exe, env=self.settings())

    def check(self):
        if not self.args.cuda_only:
            self.execute("launcher", self.launcher)
            for name in HOST:
                self.execute(name, self.host, name)
        if self.args.cuda:
            for source in sorted(HERE.glob("*.cu")):
                self.execute(source.stem, self.cuda, source)
        if self.args.runtime:
            for name in RUNTIME:
                self.execute("live-" + name, self.runtime, name)
            for name in PARENT:
                self.execute("graph-" + name, self.integrated, name)
        missed = self.selected - self.visited
        print(f"Passed {len(self.passed)}. Failed {len(self.failures)}. Missing {len(missed)}.", flush=True)
        if self.failures:
            print("Failed", ", ".join(self.failures), flush=True)
        if missed:
            print("Unmatched tests", ", ".join(sorted(missed)), flush=True)
        return int(bool(missed or self.failures or not self.passed))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--build", type=Path, default=REPO/"build-38k-next")
    ap.add_argument("--parent-build", type=Path)
    ap.add_argument("--cuda", action="store_true", help="Include small standalone SM86 correctness fixtures.")
    ap.add_argument("--runtime", action="store_true", help="Exercise the production DLLs using synthetic tensors.")
    ap.add_argument("--long-kv", action="store_true", help="Include generated 1M-row KV fixtures in --runtime.")
    ap.add_argument("--checked", action="store_true", help="Use MSVC checked iterators on standalone CPU fixtures.")
    ap.add_argument("--only", help="Comma-separated test names. DLL tests use the live- or graph- prefix.")
    ap.add_argument("--cuda-only", action="store_true", help="Exclude the standalone host and launcher tests.")
    ap.add_argument("--wait-for-memory", type=int, default=0, metavar="SECONDS",
                    help="Wait up to this long for 2 GiB of Windows commit headroom before a fixture.")
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.wait_for_memory < 0 or (args.wait_for_memory and os.name != "nt"):
        ap.error("--wait-for-memory needs a nonnegative Windows timeout.")
    if not (args.source/"ggml/src/muse-38kn.h").is_file():
        ap.error("Supply the installed 38k-next source")
    if args.runtime and not (args.build/"bin/ggml-cuda.dll").is_file():
        ap.error("Missing 38k-next DLLs. Build the server first.")
    if (args.parent_build or args.long_kv) and not args.runtime:
        ap.error("--parent-build and --long-kv require --runtime")
    if args.cuda_only and not (args.cuda or args.runtime):
        ap.error("Select --cuda and/or --runtime")
    with tempfile.TemporaryDirectory(prefix="38kn-fixtures-", dir=args.source.resolve().parent) as folder:
        return Fixtures(args, Path(folder)).check()


if __name__ == "__main__":
    raise SystemExit(main())
