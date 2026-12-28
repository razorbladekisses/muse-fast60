"""Run the existing mapped-attention graph fixture through the 38l backend."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--build", type=Path, required=True)
    cli.add_argument("--temp", type=Path, required=True)
    cli.add_argument("--devices", required=True, help="CUDA_VISIBLE_DEVICES in primary,secondary order.")
    cli.add_argument("--expect-secondary", action="store_true", help="Require the split to run on two SM86 GPUs.")
    cli.add_argument("--virtual", action="store_true",
                     help="Exercise both ggml devices on the single visible 3060.")
    cli.add_argument("--compile-only", action="store_true")
    args = cli.parse_args()
    if args.virtual and (args.expect_secondary or not args.devices.strip() or "," in args.devices):
        cli.error("--virtual requires one visible device and cannot be combined with --expect-secondary.")
    source = args.source.resolve(strict=True)
    build = args.build.resolve(strict=True)
    temp = args.temp.resolve(strict=True)
    bins = build / "bin"
    libs = build / "ggml/src"
    compiler_env = {name: value for name, value in os.environ.items() if not name.upper().startswith(
        ("MUSE_", "GGML_CUDA_", "CUDA_VISIBLE_DEVICES", "LLAMA_ARG_", "LLAMA_KV_"))}
    with tempfile.TemporaryDirectory(prefix="kv-runtime-", dir=temp) as path:
        work = Path(path)
        exe = work / "route-live.exe"
        includes = ["ggml/src", "ggml/include"]
        libraries = ["ggml-base.lib", "ggml.lib", "ggml-cuda/ggml-cuda.lib"]
        subprocess.run(["cl", "/nologo", "/std:c++17", "/EHsc", "/W3", "/O2", "/MD",
            *["/I" + str(source / name) for name in includes],
            HERE / "kv-live.cpp", "/Fe:" + str(exe),
            "/link", *[libs / name for name in libraries]], cwd=work, env=compiler_env, check=True)
        if args.compile_only:
            return
        launch = json.loads(subprocess.check_output(
            [sys.executable, "-B", REPO / "src/run.py", "iq3", "38l", "--models", work, "--server",
             bins / "llama-server.exe", "--dry-run", "--greedy", "--validate", "--only-38l", "kv",
             "--38l-kv-mib", "128"], cwd=work, env=compiler_env))
        env = compiler_env | launch["settings"]
        env["MUSE_38KN_MASK"] = f"{(1 << 22) | (1 << 23):09x}"
        env["MUSE_38KN_VALIDATE"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = args.devices
        if args.virtual:
            env["GGML_CUDA_DEVICES"] = "2"
        env["PATH"] = str(bins) + os.pathsep + compiler_env["PATH"]
        result = subprocess.run([exe], cwd=work, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=180)
        marker = "Muse 38l secondary historical KV validated width=8 CUDA1_pages="
        fallback = "Muse 38l secondary historical KV using primary path (secondary SM86 GPU unavailable)"
        expected, forbidden = (marker, fallback) if args.expect_secondary or args.virtual else (fallback, marker)
        if result.returncode or expected not in result.stdout or forbidden in result.stdout:
            print(result.stdout)
            raise RuntimeError(f"KV graph fixture exited {result.returncode}, expected {expected!r}")
        if args.virtual:
            print("Virtual CUDA1 with both logical devices on the RTX 3060")
        print(next(line for line in result.stdout.splitlines() if expected in line))


if __name__ == "__main__":
    main()

