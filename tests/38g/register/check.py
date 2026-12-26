"""Untimed live graph parity check for 38g register-staged GSQ projections."""

import argparse
import filecmp
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import head_fixture


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="38g llama.cpp source tree")
    parser.add_argument("build", type=Path, help="38g shared CUDA build")
    parser.add_argument("repo", type=Path, help="Muse repository with tests/38f and the 38f profile")
    parser.add_argument("--device", default="0")
    parser.add_argument("--mapped-head", action="store_true")
    parser.add_argument("--reference-build", type=Path,
                        help="Also compare 24- and 32-row projections with this separate 38f build")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    build = args.build.resolve(strict=True)
    repo = args.repo.resolve(strict=True)
    fixture = repo / "tests/38f"
    spec = importlib.util.spec_from_file_location("projection_inventory", fixture / "coverage.py")
    inventory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inventory)
    rows = inventory.read_fixture()
    library = build / "ggml/src"
    binary = build / "bin"
    clean = {key: value for key, value in os.environ.items() if not key.startswith(
        ("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_"))}
    clean["CUDA_VISIBLE_DEVICES"] = args.device
    clean["PATH"] = str(binary) + os.pathsep + clean["PATH"]
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        invocation = subprocess.check_output([
            sys.executable, "-B", repo / "src/run.py", "iq3", "38f", "--server", binary / "llama-server.exe",
            "--models", work, "--devices", args.device, "--dry-run", "--verify-runtime", "--gsq-audit"],
            cwd=work, env=clean)
        base = clean | json.loads(invocation)["settings"]
        candidate = base | {"MUSE_38G": "1", "MUSE_38G_REGISTER": "1"}
        inventory.write_include(work / "gsq-inventory.inc", rows)
        exe = work / "coverage_graph.exe"
        program = work / "coverage_graph.cpp"
        program.write_text(head_fixture.prepare(fixture / "coverage_graph.cpp", args.mapped_head), encoding="utf-8")
        subprocess.run([
            "cl", "/nologo", "/std:c++17", "/EHsc", "/MD", "/O2", "/UNDEBUG", "/I", source / "ggml/include",
            "/I", work, program, "/Fe:" + str(exe), "/link",
            library / "ggml-base.lib", library / "ggml-cuda/ggml-cuda.lib"], cwd=work, env=clean, check=True)

        cases = {
            "iq2_xs": ("dense-mma", "register-iq2-xs"),
            "iq4_xs": ("few-mma", "register-iq4"),
        }
        for dtype, (reference_route, register_route) in cases.items():
            paths = []
            dispatches = []
            for name, settings in (("38f", base), ("38g", candidate)):
                out = work / f"{dtype}-{name}.bin"
                result = subprocess.run([exe, out, dtype], cwd=work, env=settings, text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if result.returncode:
                    print(result.stdout[-3000:])
                    result.check_returncode()
                marker = f"Muse 38g register {dtype.upper()} dispatch active"
                if (name == "38g") != (marker in result.stdout):
                    raise RuntimeError(f"{name}: unexpected register activation for {dtype}")
                routes = {row[:5] for row in inventory.LINE.findall(result.stdout)
                          if row[5] == (reference_route if name == "38f" else register_route)}
                if not routes:
                    raise RuntimeError(f"{name} did not exercise {dtype} dispatch")
                dispatches.append(routes)
                paths.append(out)

            want_widths = range(2 if dtype == "iq2_xs" else 6, 17)
            if set(int(row[4]) for row in dispatches[1]) != set(want_widths):
                raise RuntimeError(f"Incomplete verification width coverage for {dtype}")
            if dtype == "iq4_xs" and not any(row[0] == "output.weight" for row in dispatches[1]):
                raise RuntimeError("The IQ4_XS output head did not dispatch the register kernel")
            if dispatches[0] != dispatches[1]:
                raise RuntimeError(f"{dtype} dispatch coverage differs from 38f")
            if not paths[0].stat().st_size or not filecmp.cmp(*paths, shallow=False):
                raise RuntimeError(f"{dtype} graph results differ from 38f")
            print(f"{dtype} passed {len(dispatches[1])} dispatch checks with byte-exact graph output")

        if args.reference_build:
            check_wide(program, source, library, work, clean, base, candidate,
                       args.reference_build.resolve(strict=True), binary)


def check_wide(fixture, source, library, work, clean, base, candidate, reference, binary):
    # Keep the existing finite/nonzero checks and weight generation for all
    # target shapes, and run both standalone projections and fused graph shapes.
    template = fixture.read_text(encoding="utf-8")
    program = work / "wide_graph.cpp"
    program.write_text(template[:template.index("int main(")] + r"""
int main(int argc, char ** argv) {
    require(argc == 2, "Specify the result file");
    require(ggml_backend_cuda_get_device_count() > 0, "No CUDA device");
    std::ofstream file(argv[1], std::ios::binary | std::ios::trunc);
    require(bool(file), "Unable to open result file");
    constexpr std::array<int, 2> rows = {24, 32};
    for (const auto & p : cases) {
        run(p, file, rows);
    }
    for (int layer = 0; layer < 52; ++layer) {
        run_layer(layer, file, rows);
        run_pair(6*layer + 3, 6*layer + 4, file, rows);
    }
    file.close();
    require(bool(file), "Unable to close result file");
}
""", encoding="utf-8")
    exe = work / "wide_graph.exe"
    subprocess.run([
        "cl", "/nologo", "/std:c++17", "/EHsc", "/MD", "/O2", "/UNDEBUG", "/I", source / "ggml/include",
        "/I", work, program, "/Fe:" + str(exe), "/link",
        library / "ggml-base.lib", library / "ggml-cuda/ggml-cuda.lib"], cwd=work, env=clean, check=True)
    paths = []
    for name, runtime, settings in (
            ("38f", reference / "bin", base),
            ("38g", binary, candidate | {"MUSE_38G_TREE": "1", "MUSE_38G_TREE_ROWS": "32"})):
        path = work / f"wide-{name}.bin"
        env = settings | {"PATH": str(runtime) + os.pathsep + clean["PATH"].split(os.pathsep, 1)[1]}
        subprocess.run([exe, path], cwd=work, env=env, check=True)
        paths.append(path)

    if not paths[0].stat().st_size or not filecmp.cmp(*paths, shallow=False):
        raise RuntimeError("24- and 32-row projection graphs differ from 38f")
    print("24- and 32-row graphs matched 38f for all 313 projections and 52 FFN pairs")


if __name__ == "__main__":
    run()
