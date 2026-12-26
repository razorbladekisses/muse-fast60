"""Compare the live 256-row CUDA dispatch with two 128-row passes. No timings or models."""
import argparse
import collections
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import head_fixture

REPO = Path(__file__).resolve().parents[3]

def replace(s, old, new):
    if s.count(old) != 1:
        raise RuntimeError(f"38f fixture changed: {old}")
    return s.replace(old, new)

def fixture(reference, mapped=False):
    s = head_fixture.prepare(reference, mapped)
    i = s.index("void write_output(")
    j = s.index("\ntemplate<size_t Count>\nvoid run(", i)
    s = s[:i] + r"""// Save the two reference panels and compare the whole 256-row output.
void compare_output(ggml_tensor * tensor, int pass, std::vector<float> & expected) {
    const size_t count = static_cast<size_t>(ggml_nelements(tensor));
    if (pass < 2) {
        require(tensor->ne[1] == 128, "Reference must contain 128 rows");
        expected.resize((pass + 1)*count);
        ggml_backend_tensor_get(tensor, expected.data() + pass*count, 0, count*sizeof(float));
        return;
    }
    require(tensor->ne[1] == 256 && expected.size() == count, "Wrong comparison size");
    std::vector<float> values(count);
    ggml_backend_tensor_get(tensor, values.data(), 0, count*sizeof(float));
    for (int row = 0; row < 256; ++row) {
        bool nonzero = false;
        for (int64_t col = 0; col < tensor->ne[0]; ++col) {
            const size_t index = static_cast<size_t>(row)*tensor->ne[0] + col;
            const float x = values[index], y = expected[index];
            nonzero |= x != 0.0f;
            if (!(std::isfinite(x) && std::isfinite(y) && x == y)) {
                std::fprintf(stderr, "Mismatch at row %d, element %lld: %.8g vs %.8g\n",
                             row, static_cast<long long>(col), x, y);
                std::exit(1);
            }
        }
        require(nonzero, "A panel was not written");
    }
}
""" + s[j:]
    # Only retain the original projection and paired projection fixtures.
    begin = s.index("// Build two independent projection subgraphs")
    end = s.index("// Inspect both raw projections", begin)
    s = s[:begin] + s[end:]
    s = replace(s, "const projection &test, std::ofstream &file,",
                "const projection &test,")
    s = replace(s, "int gate_index, int up_index, std::ofstream &file,",
                "int gate_index, int up_index,")
    s = replace(s, """    for (size_t i = 0; i < Count; ++i) {
        ggml_backend_tensor_set(inputs[i], input.data(), 0, ggml_nbytes(inputs[i]));
        require(ggml_backend_graph_compute(backend, graphs[i]) == GGML_STATUS_SUCCESS, "CUDA graph failed");
        write_output(outputs[i], file);
    }""", """    std::fprintf(stderr, "Projection %s\\n", test.name);
    std::vector<float> expected;
    for (size_t i = 0; i < Count; ++i) {
        const size_t offset = i == 1 ? size_t(128)*test.input : 0;
        ggml_backend_tensor_set(inputs[i], input.data() + offset, 0, ggml_nbytes(inputs[i]));
        require(ggml_backend_graph_compute(backend, graphs[i]) == GGML_STATUS_SUCCESS, "CUDA graph failed");
        compare_output(outputs[i], int(i), expected);
    }""")
    i = s.index("    for (const auto &b : graphs) {")
    j = s.index("    ggml_backend_buffer_free(buffer);", i)
    s = s[:i] + """    std::fprintf(stderr, "Pair %s / %s\\n", gate.name, up.name);
    std::vector<float> expected_gate, expected_up;
    for (size_t i = 0; i < Count; ++i) {
        const auto &b = graphs[i];
        const size_t offset = i == 1 ? size_t(128)*gate.input : 0;
        ggml_backend_tensor_set(b.x, values.data() + offset, 0, ggml_nbytes(b.x));
        require(ggml_backend_graph_compute(backend, b.graph) == GGML_STATUS_SUCCESS, "CUDA pair graph failed");
        compare_output(b.gate, int(i), expected_gate);
        compare_output(b.up, int(i), expected_up);
    }
""" + s[j:]
    i = s.index("int main(int argc")
    return s[:i] + """int main(int argc, char ** argv) {
    require(argc == 2, "Specify projections or pairs");
    require(ggml_backend_cuda_get_device_count() > 0, "No CUDA device");
    const std::array<int, 3> panels = {128, 128, 256};
    if (std::string(argv[1]) == "projections") {
        for (const auto & p : cases) run(p, panels);
    } else {
        require(std::string(argv[1]) == "pairs", "Unknown suite");
        for (int gate = 3; gate < 312; gate += 6) run_pair(gate, gate + 1, panels);
    }
    std::puts("256-row output matches both 128-row panels");
}
"""

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--ref", type=Path, default=REPO)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--mapped-head", action="store_true")
    args = parser.parse_args()
    build = args.build.resolve()
    baseline = args.ref.resolve() / "tests/38f"
    sys.path.insert(0, str(baseline))
    import coverage

    rows = coverage.read_fixture()
    expected = {p.name for p in rows}
    pair_names = {x.name for i in range(3, 312, 6) for x in rows[i:i+2]}
    source = args.source.resolve()
    include = source / "ggml/include"

    def run(*command, **kwargs):
        return subprocess.run(command, check=True, **kwargs)

    with tempfile.TemporaryDirectory(prefix="muse-38g-prefill-") as td:
        scratch = Path(td)
        guard = scratch / "guard.exe"
        cpp = Path(__file__).resolve().with_name("guard.cpp")
        run("cl", "/nologo", "/std:c++17", "/EHsc", "/I"+str(include),
            "/I"+str(source/"ggml/src/ggml-cuda"), "/I"+str(source/"src"), cpp,
            "/Fe:" + str(guard), cwd=scratch)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MUSE_", "GGML_CUDA_", "LLAMA_"))}
        run(guard, "off", env=env)
        run(guard, "off", env=env | {"MUSE_38F_GSQ": "1", "MUSE_38G_PREFILL": "1"})
        run(guard, "off", env=env | {"MUSE_38F_GSQ": "1", "MUSE_38G": "1", "MUSE_38G_PREFILL": "2"})
        run(guard, "on", env=env | {"MUSE_38F_GSQ": "1", "MUSE_38G": "1", "MUSE_38G_PREFILL": "1"})
        hybrid = env | {"MUSE_38F_GSQ": "1", "MUSE_38G": "1", "MUSE_38G_PREFILL": "1",
                        "MUSE_38F_FASTPP": "1", "MUSE_LC_38D_PREFILL": "1", "MUSE_LC_38D_PREFIX": "65536",
                        "MUSE_GPU_PREFIX": "65536", "MUSE_LC_38C": "1", "MUSE_KV_DIRECT": "10",
                        "MUSE_HOST_KV": "1", "MUSE_IQ2_1M": "1", "MUSE_1M_TILE": "64"}
        run(guard, "hybrid", env=hybrid)
        run(guard, "on", env=hybrid | {"MUSE_38F_FASTPP": "0"})
        print("Prefill width, split dispatch and mapped boundary guards passed")
        if not args.gpu:
            return
        script = args.ref.resolve() / "src/run.py"
        cfg = json.loads(subprocess.check_output([
            sys.executable, "-B", script, "iq3", "38f", "--dry-run", "--models", str(scratch)]))
        env |= cfg["settings"]
        env.update(MUSE_38G="1", MUSE_38G_PREFILL="1", MUSE_38F_AUDIT="1",
                   CUDA_VISIBLE_DEVICES=env.get("CUDA_VISIBLE_DEVICES", "0"), PATH=str(build/"bin")+os.pathsep+env["PATH"])

        coverage.write_include(scratch / "gsq-inventory.inc", rows)
        (scratch / "panels.cpp").write_text(fixture(baseline / "coverage_graph.cpp", args.mapped_head), encoding="utf-8")
        lib = build / "ggml/src"
        exe = scratch / "panels.exe"
        run("cl", "/nologo", "/std:c++17", "/EHsc", "/MD", "/O2", "/I"+str(include), "panels.cpp",
            "/Fe:" + str(exe), "/link", lib/"ggml-base.lib", lib/"ggml-cuda/ggml-cuda.lib", cwd=scratch)
        for suite, names, routes in [
            ("projections", expected, {"prefill-iq", "prefill-iq1m", "prefill-mma", "prefill-q4"}),
            ("pairs", pair_names, {"prefill-pair"}),
        ]:
            result = subprocess.run([exe, suite], env=env, cwd=scratch,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if result.returncode:
                print(result.stdout, end="", flush=True)
                result.check_returncode()
            audit = collections.defaultdict(set)
            for name, route in re.findall(r"Muse 38f dispatch (\S+) \S+ \d+ \d+ 256 (\S+)", result.stdout):
                if route != "requested":
                    audit[name].add(route)
            if set(audit) != names or any(not rs or not rs <= routes for rs in audit.values()):
                raise RuntimeError((suite, sorted(names-audit.keys()), sorted(audit.keys()-names),
                                    {k: v for k,v in audit.items() if not v <= routes}))
            print(f"{suite}: {len(names)} exact 256-row outputs with native dispatch")

if __name__ == "__main__":
    main()
