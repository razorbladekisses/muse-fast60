"""Run synthetic Muse 38l correctness fixtures from an MSVC x64 prompt.

Use --cuda with CUDA 13.2 and a completed 38l build to include RTX 3060 checks.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOST = ("launcher", "balance", "kv-policy", "match", "vision-cpu")
PAIR = ("pair-runtime", "pair-kv", "pair-vision")
CUDA = ("graph", "link", "kv-attention", "shards", "math", "vision-cuda", "vision-virtual", "muse-vision", "runtime", "kv-fallback", "kv-virtual")
ISOLATED_ENV = (
    "MUSE_", "LLAMA_ARG_", "LLAMA_KV_", "GGML_CUDA_", "GGML_BACKEND_",
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_LAUNCH_BLOCKING",
)
BUILD_DLLS = ("ggml-base.dll", "ggml.dll", "ggml-cpu.dll", "ggml-cuda.dll")
INCLUDES = ("ggml/include", "ggml/src", "ggml/src/ggml-cuda")


def clean_env(build, work):
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(ISOLATED_ENV)}
    # Other Muse builds can already be on PATH in a developer prompt.
    paths = [entry for entry in env["PATH"].split(os.pathsep)
             if entry and not any((Path(entry.strip('"')) / dll).is_file() for dll in BUILD_DLLS)]
    env["PATH"] = os.pathsep.join([str(build / "bin"), *paths])
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TEMP"] = env["TMP"] = str(work)
    return env


def cuda_device(env, work):
    tool = shutil.which("nvidia-smi.exe", path=env["PATH"])
    if tool is None:
        raise RuntimeError("nvidia-smi.exe is required to identify the RTX 3060")
    result = subprocess.run(
        [tool, "--query-gpu=name,uuid", "--format=csv,noheader"],
        cwd=work, env=env, check=True, capture_output=True, text=True, timeout=15,
    )
    matches = [uuid for name, uuid in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
               if name.strip() == "NVIDIA GeForce RTX 3060" and uuid.startswith("GPU-")]
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one NVIDIA GeForce RTX 3060 for --cuda")
    return matches[0]


class Suite:
    def __init__(self, source, build, work):
        self.source = source
        self.build = build
        self.work = work
        self.env = clean_env(build, work)
        self.includes = [source / path for path in INCLUDES]
        self.ggml = build / "ggml/src"

    def command(self, *args, timeout=300):
        subprocess.run(args, cwd=self.work, env=self.env, check=True, timeout=timeout)

    def python(self, script, *args):
        self.command(sys.executable, "-B", HERE / script, *args)

    def compiler(self, name):
        path = shutil.which(name, path=self.env["PATH"])
        if path is None:
            raise RuntimeError(f"{name} is required. Load the MSVC x64/CUDA developer environment.")
        return path

    def cpp(self, name, *libs, options=()):
        exe = self.work / f"{name}.exe"
        self.command(
            self.compiler("cl.exe"), "/nologo", "/std:c++17", "/EHsc", "/O2", "/utf-8",
            "/MD", *options, *[f"/I{include}" for include in self.includes], HERE / f"{name}.cpp",
            f"/Fo:{exe.with_suffix('.obj')}", f"/Fe:{exe}", *libs,
        )
        self.command(exe)

    def nvcc(self, name, *sources, options=(), args=()):
        exe = self.work / f"{name}.exe"
        self.command(
            self.compiler("nvcc.exe"), "-std=c++17", "-arch=sm_86",
            *[f"-I{include}" for include in self.includes], *options,
            *sources, HERE / f"{name}.cu", "-o", exe, timeout=600,
        )
        self.command(exe, *args)

    def shards(self):
        cuda = self.env.get("CUDA_PATH")
        if not cuda:
            raise RuntimeError("Set CUDA_PATH to the CUDA 13.2 toolkit")
        cuda = Path(cuda)
        self.cpp(
            "test-shards", self.ggml / "ggml-base.lib", self.ggml / "ggml-cuda/ggml-cuda.lib",
            cuda / "lib/x64/cudart.lib", options=(f"/I{cuda / 'include'}",),
        )

    def vision(self, device=None):
        args = ("--device", device) if device else ()
        self.python("check-vision.py", "--source", self.source, "--build", self.build, *args)

    def virtual_vision(self):
        self.env["GGML_CUDA_DEVICES"] = "2"
        try:
            self.vision("CUDA1")
        finally:
            self.env.pop("GGML_CUDA_DEVICES", None)

    def kv(self, virtual):
        self.python("test-kv-runtime.py", "--source", self.source, "--build", self.build, "--temp", self.work,
                    "--devices", self.env["CUDA_VISIBLE_DEVICES"], *(("--virtual",) if virtual else ()))

    def resolve_pair(self, devices):
        # Resolve PCI adapter order with the same UUID and VRAM checks as a
        # real launch, before starting any fixture or initializing CUDA.
        result = subprocess.run([
            sys.executable, "-B", ROOT / "src/run.py", "iq3", "38l",
            "--models", self.work, "--dry-run", "--devices", devices,
        ], cwd=self.work, env=self.env, capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError(result.stderr.strip().splitlines()[-1] or "GPU pair preflight failed")
        info = json.loads(result.stdout)
        if not info["hardware_verified"]:
            raise RuntimeError("Preflight did not identify the requested GPU pair")
        return info["devices"]

    def pair_kv(self):
        self.python("test-kv-runtime.py", "--source", self.source, "--build", self.build, "--temp", self.work,
                    "--devices", self.env["CUDA_VISIBLE_DEVICES"], "--expect-secondary")

    def run(self, selected, parent, devices):
        cases = {
            "launcher": (self.python, "test-launcher.py"),
            "balance": (self.cpp, "test-balance"),
            "kv-policy": (self.cpp, "test-kv-policy"),
            "match": (self.cpp, "test-match", self.ggml / "ggml-base.lib"),
            "vision-cpu": (self.vision,),
            "overlay": (self.python, "test-overlay.py", "--source", self.source, "--parent", parent),
            "graph": (lambda: self.nvcc("test-graph", options=("-Xcompiler=/W4",), args=("0",)),),
            "link": (lambda: self.nvcc(
                "test-link", self.includes[-1] / "muse-38l-link.cu",
                options=("-O3", "--use_fast_math", "--extended-lambda"),
            ),),
            "kv-attention": (lambda: self.nvcc(
                "test-kv-attention", options=(
                    "--use_fast_math", "--expt-relaxed-constexpr", "-Xcompiler=/utf-8,/Zc:preprocessor",
                ),
            ),),
            "shards": (self.shards,),
            "math": (self.python, "test-math.py", "--build", self.build, "--device", "0"),
            "vision-cuda": (self.vision, "CUDA0"),
            "vision-virtual": (self.virtual_vision,),
            "muse-vision": (self.python, "check-muse-vision.py", "--source", self.source, "--build", self.build),
            "kv-fallback": (self.kv, False),
            "kv-virtual": (self.kv, True),
            "runtime": (self.python, "test-runtime.py", "--build", self.build),
            "pair-runtime": (self.python, "test-runtime.py", "--build", self.build, "--pair"),
            "pair-kv": (self.pair_kv,),
            "pair-vision": (self.python, "check-muse-vision.py", "--source", self.source,
                            "--build", self.build, "--physical"),
        }
        if any(name in selected for name in PAIR):
            pair = self.resolve_pair(devices)
        if any(name in selected for name in CUDA):
            device = cuda_device(self.env, self.work)
        for name in selected:
            if name in CUDA:
                self.env["CUDA_VISIBLE_DEVICES"] = device
            elif name in PAIR:
                self.env["CUDA_VISIBLE_DEVICES"] = pair
            run, *args = cases[name]
            print(f"CHECK {name}", flush=True)
            run(*args)
            print(f"PASS {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Prepared Muse 38l llama.cpp source")
    parser.add_argument("--build", type=Path, default=ROOT / "build-38l", help="Muse 38l CMake build")
    parser.add_argument("--cuda", action="store_true", help="Include synthetic tests on the RTX 3060")
    parser.add_argument("--pair", metavar="PRIMARY,SECONDARY",
                        help="Require these 3060 and 3050 8 GB nvidia-smi indices or UUIDs for physical link tests")
    parser.add_argument("--parent", type=Path, help="Prepared 38k-next source for the optional overlay test")
    parser.add_argument(
        "--only", action="append", choices=(*HOST, "overlay", *CUDA, *PAIR),
        help="Run only the selected check. Repeat to select multiple checks.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python with assertions enabled")
    checks = (*HOST, *(("overlay",) if args.parent else ()), *(CUDA if args.cuda else ()), *(PAIR if args.pair else ()))
    if args.only:
        missing = set(args.only) - set(checks)
        if missing:
            parser.error(f"{', '.join(sorted(missing))} require --cuda, --pair or --parent")
        checks = tuple(check for check in checks if check in args.only)
    try:
        source = args.source.resolve(strict=True)
        build = args.build.resolve()
        parent = args.parent.resolve(strict=True) if args.parent else None
        with tempfile.TemporaryDirectory(prefix="muse-38l-check-", dir=build.parent) as temp:
            Suite(source, build, Path(temp)).run(checks, parent, args.pair)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"38l fixture failed: {error}\n")
    print(f"Passed {len(checks)} synthetic checks.", flush=True)


if __name__ == "__main__":
    main()
