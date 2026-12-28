"""Check actual Muse vision graphs with synthetic weights on virtual or physical CUDA1."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Installed 38l llama.cpp source")
    parser.add_argument("--build", type=Path, required=True, help="38l CMake build")
    parser.add_argument("--physical", action="store_true", help="Use hardware UUIDs from the pair preflight.")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    build = args.build.resolve(strict=True)

    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"],
        text=True,
    ).splitlines()
    cards = [line.split(",", 1)[1].strip() for line in gpus if line.split(",", 1)[0].strip() == "NVIDIA GeForce RTX 3060"]
    if len(cards) != 1:
        raise RuntimeError("The fixture requires exactly one RTX 3060")

    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(build / "bin"), env["PATH"]])
    if args.physical:
        second = [line.split(",", 1)[1].strip() for line in gpus if line.split(",", 1)[0].strip() == "NVIDIA GeForce RTX 3050"]
        approved = {f"{cards[0]},{card}" for card in second}
        if env.get("CUDA_VISIBLE_DEVICES") not in approved:
            raise RuntimeError("Run the physical check via check.py --pair with the 3060 and 3050.")
        env.pop("GGML_CUDA_DEVICES", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = cards[0]
        env["GGML_CUDA_DEVICES"] = "2"
    with tempfile.TemporaryDirectory(prefix="muse-38l-vision-", dir=build) as work:
        work = Path(work)
        exe = work / "test-muse-vision.exe"
        mtmd = build / "tools" / "mtmd"
        libs = [
            build / "ggml" / "src" / "ggml.lib",
            build / "ggml" / "src" / "ggml-base.lib",
        ]
        mtmd_objects = sorted((mtmd / "CMakeFiles" / "mtmd.dir").rglob("*.obj"))
        for core in ("mtmd.cpp.obj", "mtmd-subcontext.cpp.obj", "mtmd-graph.cpp.obj"):
            if not any(obj.name == core for obj in mtmd_objects):
                raise RuntimeError(f"Missing 38l CMake object {core}")
        libs.extend(mtmd_objects)
        libs.extend([build / "src" / "llama.lib", build / "vendor" / "hash" / "vendor-hash.lib"])

        cmd = [
            "cl.exe", "/nologo", "/O2", "/utf-8", "/std:c++17", "/EHsc", "/MD", "/DGGML_SHARED", "/DLLAMA_SHARED",
            f"/I{source / 'ggml' / 'include'}", f"/I{source / 'include'}", f"/I{source / 'tools' / 'mtmd'}",
            str(Path(__file__).with_name("test-muse-vision.cpp").resolve()),
            *map(str, libs),
            f"/Fe:{exe}",
        ]
        subprocess.run(cmd, cwd=work, env=env, check=True)
        subprocess.run([str(exe)], cwd=work, env=env, check=True)


if __name__ == "__main__":
    main()
