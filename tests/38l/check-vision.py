"""Build a small linked vision placement fixture from a Visual Studio x64 prompt."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="38l llama.cpp source")
    parser.add_argument("--build", type=Path, required=True, help="CMake build with GGML import libraries")
    parser.add_argument("--device", help="Optional CUDA device for the synthetic graph")
    args = parser.parse_args()

    source = args.source.resolve(strict=True)
    build = args.build.resolve(strict=True)
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(build / "bin"), env["PATH"]])
    with tempfile.TemporaryDirectory(prefix="muse-38l-vision-") as work:
        exe = Path(work) / "test-vision.exe"
        cmd = [
            "cl.exe", "/nologo", "/O2", "/utf-8", "/std:c++17", "/EHsc", "/MD", "/DGGML_SHARED",
            f"/I{source / 'ggml' / 'include'}", f"/I{source / 'tools' / 'mtmd'}",
            str(Path(__file__).with_name("test-vision.cpp").resolve()),
            str(build / "ggml" / "src" / "ggml.lib"),
            str(build / "ggml" / "src" / "ggml-base.lib"),
            f"/Fe:{exe}",
        ]
        subprocess.run(cmd, cwd=work, env=env, check=True)
        subprocess.run([str(exe), *([args.device] if args.device else [])], env=env, cwd=work, check=True)


if __name__ == "__main__":
    main()
