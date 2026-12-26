"""Build native checks in a temporary directory from a patched llama.cpp tree."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(tree, device, arch, compile_only):
    cuda = tree / "ggml/src/ggml-cuda"
    if not (cuda / "dense-attention-policy.h").is_file():
        raise ValueError("Supply a llama.cpp tree patched with the 38c IQ2 source")
    env = {k: v for k, v in os.environ.items() if not k.startswith("MUSE_")}
    if not device or "," in device:
        raise ValueError("Select one GPU")
    env.update(CUDA_VISIBLE_DEVICES=device)
    with tempfile.TemporaryDirectory() as folder:

        def call(cmd, **var):
            subprocess.run(cmd, cwd=folder, check=True, env=env | var)

        for label, include in [
            ("policy", cuda),
            ("draft", tree / "tools/server"),
            ("refresh", tree / "tools/server"),
            ("history", tree / "common"),
        ]:
            output = Path(folder) / (label + ".exe")
            call(
                [
                    "cl",
                    "/nologo",
                    "/std:c++17",
                    "/W4",
                    "/WX",
                    "/EHsc",
                    "/O2",
                    "/D_CRT_SECURE_NO_WARNINGS",
                    "/I" + str(include),
                    HERE / ("test_" + label + ".cpp"),
                    "/Fe:" + str(output),
                ]
            )
            call([output])
            if label == "draft":
                for threshold, expected in [(4352, 4352), (4351, 65536), (1048577, 65536)]:
                    call([output, str(expected)], MUSE_LC_38C_MIN_CONTEXT=str(threshold))
        for label in ["attention", "selection"]:
            output = Path(folder) / (label + ".exe")
            flags = ["-O3", "-std=c++17", "--use_fast_math", "-arch=" + arch, "-Xcompiler=/Zc:preprocessor"]
            if label == "attention":
                flags += [
                    "--extended-lambda",
                    "--expt-relaxed-constexpr",
                    "-Xcompiler=/Gy",
                    "-Xlinker=/OPT:REF",
                    "-DGGML_USE_CUDA",
                    "-DGGML_CUDA_USE_GRAPHS",
                ]
            call(
                [
                    "nvcc",
                    HERE / (label + ".cu"),
                    "-o",
                    output,
                    *flags,
                    "-I" + str(cuda),
                    "-I" + str(tree / "ggml/src"),
                    "-I" + str(tree / "ggml/include"),
                ]
            )
            if not compile_only:
                call([output])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--device", default="0")
    p.add_argument("--arch", default="sm_86")
    p.add_argument("--skip-gpu", action="store_true", help="Compile the CUDA tests without launching them")
    args = p.parse_args()
    run(args.source.resolve(strict=True), args.device, args.arch, args.skip_gpu)
