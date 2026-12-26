"""Check 38f profile isolation and CUDA correctness. Never start a model or collect timings."""
import argparse
from collections import Counter
import filecmp
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import coverage as inventory


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MARKERS = (
    "Muse 38f packed verification active (kind 3)",
    "Muse 38f packed verification active (kind 5)",
    "Muse 38f paired FFN 8 active",
    "Muse 38f paired FFN 16 active",
    "Muse 38f mixed FFN fusion active",
    "Muse 38f shared IQ3 prefill active (kind 3)",
    "Muse 38f shared IQ3 prefill active (kind 7)",
)


def launch(profile, tmp, build, device, gpu, *options):
    command = [sys.executable, "-B", ROOT / "src/run.py", "iq3", profile, "--dry-run",
               "--models", tmp, "--devices", device, "--server", build / "bin/llama-server.exe"]
    if gpu:
        command.append("--verify-runtime")
    command.extend(options)
    return json.loads(subprocess.check_output(command, cwd=tmp))


def check_inventory(rows):
    inventory.validate(rows)
    assert len(set(inventory.representatives(rows))) == 59
    assert sum(p.k*p.m for p in rows) == 26_331_348_992
    assert all(inventory.standalone(p, n) for n in inventory.WIDTHS for p in rows)
    assert all(not inventory.paths(p, n) for n in (1, 17, 63, 65, 127, 129) for p in rows)
    for n in inventory.WIDTHS:
        routes = Counter(inventory.pair_route(rows[i], rows[i+1], n) for i in range(3, 312, 6))
        want = {"prefill-pair": 52} if n in inventory.PREFILL_WIDTHS else {"packed-pair": 26, "mixed-pair": 26}
        assert routes == want, (n, routes)
    # An explicit cuBLAS fallback and a missing launch must never count as
    # direct-kernel coverage. Reject stale, mismatched, and truncated records.
    sample = "Muse 38f dispatch blk.0.attn_gate.weight iq1_m 6656 4096 16 "
    key = ("blk.0.attn_gate.weight", 16)
    request = sample + "requested\n"
    for fallback in ("", sample + "iq1m-cublas"):
        assert inventory.audit(rows, request + fallback) == ({key}, {})
    assert inventory.audit(rows, request + sample + "iq1m-mma") == ({key}, {key: {"iq1m-mma"}})
    gate = "Muse 38f dispatch blk.0.ffn_gate.weight q3_K 6656 19968 128 "
    up = "Muse 38f dispatch blk.0.ffn_up.weight iq2_s 6656 19968 128 "
    pair = gate + "requested\n" + up + "requested\n" + gate + "prefill-pair\n"
    assert len(inventory.audit(rows, pair + up + "prefill-pair")[1]) == 2
    for bad in ("", sample, sample + "iq1m-mma", request + sample + "dense-mma",
                pair, pair + up + "prefill-iq", pair.replace(" 128 ", " 65 ") + up + "prefill-pair",
                (pair + up + "prefill-pair").replace(" 128 ", " 16 "),
                (pair + up + "prefill-pair").replace(" 128 ", " 16 ").replace("prefill-pair", "packed-pair"),
                request.replace("6656", "6657"), request.replace("iq1_m", "iq3_s")):
        try:
            inventory.audit(rows, bad)
        except ValueError:
            continue
        raise AssertionError("Invalid dispatch log accepted")


def check_projections(exe, tmp, rows, env, base, audited, excluded, pinned):
    # The representative sweep exercises all width-specific decisions.
    # The layer graphs cover all names in their actual mixed-format pairings.
    standalone = set(inventory.representatives(rows))
    controls = set(rows[:4]) | {next(p for p in rows if p.dtype == "Q2_K")}
    samples = {}
    layer_pairs = {}
    for i in range(3, 312, 6):
        gate, up = rows[i:i+2]
        samples.setdefault((gate.dtype, up.dtype), (gate, up))
        layer_pairs[gate.name] = layer_pairs[up.name] = (gate, up)
    assert len(samples) == 28 and len(layer_pairs) == 104
    controls.update(samples["IQ1_M", "Q3_K"])
    pair_cases = {p for pair in samples.values() for p in pair}
    for suite, cases, widths in (("all", standalone, inventory.VERIFY_WIDTHS),
                                 ("layers", rows, inventory.VERIFY_WIDTHS),
                                 ("prefill-all", standalone, inventory.PREFILL_WIDTHS),
                                 ("prefill-layers", rows, inventory.PREFILL_WIDTHS),
                                 ("pairs", pair_cases, (2,3,5,8,9,16,64,128)),
                                 ("controls", controls, (8,16,64,128)),
                                 ("precision", samples["IQ1_M", "Q3_K"], (9,16,64,128))):
        expected = {(p.name, n) for p in cases for n in widths}
        omitted = set()
        active = audited
        if suite == "controls":
            active = excluded
            disabled = set(active["MUSE_38F_EXCLUDE"].split(","))
            omitted = {(p.name, n) for p in cases for n in widths if p.dtype in disabled}
            assert omitted and omitted != expected
        elif suite == "precision":
            omitted = {(p.name, n) for p in cases for n in widths if p.dtype == "IQ1_M"}
        files = []
        for profile, settings in (("38d", base), ("38f", active)):
            target = tmp / f"{suite}-{profile}.bin"
            proc = subprocess.run([exe, target, suite], cwd=tmp, env=env | settings, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if proc.returncode:
                print(proc.stdout[-2400:], flush=True)
                proc.check_returncode()
            if profile == "38f":
                requested, selected = inventory.audit(rows, proc.stdout)
                if suite == "precision":
                    assert proc.stdout.count(" iq1m-cublas") == len(omitted)
                assert requested == expected, (suite, sorted(requested ^ expected)[:10])
                assert selected.keys() == expected - omitted, (suite, sorted(selected.keys() ^ (expected - omitted))[:10])
                paired = suite in ("layers", "prefill-layers", "pairs")
                for p in cases:
                    for n in widths:
                        key = (p.name, n)
                        if key in omitted:
                            continue
                        if paired and p.name in layer_pairs:
                            want = {inventory.pair_route(*layer_pairs[p.name], n)}
                        else:
                            want = inventory.standalone(p, n)
                        assert selected[key] == want, (suite, key, selected[key], want)
            else:
                assert "Muse 38f" not in proc.stdout
            assert target.stat().st_size > 0
            files.append(target)
        assert filecmp.cmp(*files, shallow=False), f"{suite} outputs differ from 38d"
        if pinned:
            reference = pinned[suite]
            assert len(expected - omitted) == reference["dispatches"]
            assert len(omitted) == reference.get("exclusions", 0) + reference.get("fallbacks", 0)
            if "widths" in reference:
                assert [n for n in reference["widths"] if n in inventory.WIDTHS] == list(widths)
            assert files[0].stat().st_size == reference["output_bytes"]
            with files[0].open("rb") as output:
                digest = hashlib.file_digest(output, "sha256").hexdigest()
            assert digest == reference["sha256"], f"{suite} differs from archived 38d"
            if "routes" in reference:
                routes = Counter(route for values in selected.values() for route in values)
                assert dict(routes) == reference["routes"], (suite, routes)
            print(f"{suite} matches archived 38d SHA-256 {digest}", flush=True)
        print(f"38f {suite} passed. {len(expected - omitted)} direct dispatches, "
              f"{len(omitted)} reference paths, byte-exact outputs", flush=True)
        for path in files:
            path.unlink()


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="Patched llama.cpp source tree")
    ap.add_argument("--build", type=Path, default=ROOT / "build-iq2")
    ap.add_argument("--gpu", action="store_true", help="Run synthetic checks on the SM86 device")
    ap.add_argument("--pinned", action="store_true", help="Also check the archived RTX 3060 reference hashes")
    ap.add_argument("--device", default="0", help="Single visible SM86 device ID")
    args = ap.parse_args()
    if args.pinned and not args.gpu:
        ap.error("--pinned requires --gpu")
    if not __debug__:
        ap.error("Run without -O")
    source = args.source.resolve(strict=True)
    rows = inventory.read_fixture()
    check_inventory(rows)
    pinned = None
    if args.pinned:
        pinned = json.loads((HERE / "reference.json").read_text(encoding="utf8"))
        csv = inventory.FIXTURE.read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(csv).hexdigest() == pinned["inventory_sha256_lf"]
        target = json.loads((ROOT / "src/iq3/profiles.json").read_text(encoding="utf8"))["presets"]["38f"]
        assert target["target"] == pinned["target"] and target["target_sha256"] == pinned["target_sha256"]
        assert pinned["widths"] == list(range(2, 17))
        assert pinned["prefill_widths"] == list(inventory.PREFILL_WIDTHS)
    build = args.build.resolve()
    cuda = source / "ggml/src/ggml-cuda"
    clean = {k: v for k, v in os.environ.items() if not k.startswith(
        ("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_"))}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        def check(*cmd, env=clean):
            subprocess.run(cmd, cwd=tmp, env=env, check=True)

        profiles = {p: launch(p, tmp, build, args.device, args.gpu) for p in ("38d", "38f")}
        baseline = profiles["38d"]
        candidate = profiles["38f"]
        assert candidate["command"] == baseline["command"]
        assert candidate["devices"] == baseline["devices"] == args.device
        assert "MUSE_38F_GSQ" not in baseline["settings"]
        assert candidate["settings"] == baseline["settings"] | {"MUSE_38F_GSQ": "1"}
        audited = launch("38f", tmp, build, args.device, args.gpu, "--gsq-audit")
        excluded = launch("38f", tmp, build, args.device, args.gpu, "--gsq-audit", "--gsq-exclude",
                          "IQ1_M,Q2_K,iq3_xxs")
        assert audited["command"] == excluded["command"] == candidate["command"]
        assert audited["settings"] == candidate["settings"] | {"MUSE_38F_AUDIT": "1"}
        assert excluded["settings"] == audited["settings"] | {"MUSE_38F_EXCLUDE": "IQ1_M,IQ3_XXS,Q2_K"}
        host = tmp / "guards.exe"
        cl = ("cl", "/nologo", "/std:c++17", "/EHsc", "/MD", "/O2", "/UNDEBUG")
        check(*cl, "/I", cuda, HERE / "guards.cpp", "/Fe:" + str(host))
        env = clean | candidate["settings"]
        check(host, "on", env=env)
        check(host, "off", env=clean | baseline["settings"])
        for override in ({"MUSE_38F_GSQ": "0"}, {"MUSE_38F_GSQ": "1x"}, {"MUSE_IW": "2"},
                         {"MUSE_IM": "0"}, {"MUSE_IQ2_ACCEL": "1"}):
            check(host, "off", env=env | override)
        print("38f shape guards and profile isolation passed", flush=True)
        if not args.gpu:
            return

        device_env = clean | {"CUDA_VISIBLE_DEVICES": args.device,
                              "PATH": str(build / "bin") + os.pathsep + clean["PATH"]}
        fixture = tmp / "equivalence.exe"
        check("nvcc", "-O3", "-std=c++17", "-arch=sm_86", "-use_fast_math", "-extended-lambda",
              "-Xcompiler", "/MD", "-I", cuda, HERE / "equivalence.cu", "-o", fixture)
        check(fixture, env=device_env)
        graph = tmp / "graph.exe"
        lib = build / "ggml/src"
        check(*cl, "/I", source / "ggml/include", HERE / "graph.cpp", "/Fe:" + str(graph),
              "/link", lib / "ggml-base.lib", lib / "ggml-cuda/ggml-cuda.lib")
        outputs = {}
        for profile, invocation in profiles.items():
            path = tmp / (profile + ".bin")
            result = subprocess.run([graph, path], cwd=tmp, env=device_env | invocation["settings"],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            print(result.stdout, end="", flush=True)
            result.check_returncode()
            if profile == "38f":
                for marker in MARKERS:
                    assert marker in result.stdout, "Missing dispatch marker " + marker
            else:
                assert "Muse 38f" not in result.stdout
                assert "Muse 38d shared mixed-quant FFN projections active" in result.stdout
            outputs[profile] = path.read_bytes()
        assert outputs["38d"] and outputs["38d"] == outputs["38f"], "Graph outputs differ"
        print("38d and 38f synthetic graph outputs match byte for byte")
        inventory.write_include(tmp / "gsq-inventory.inc", rows)
        graph = tmp / "coverage_graph.exe"
        check(*cl, "/I", source / "ggml/include", "/I", tmp, HERE / "coverage_graph.cpp", "/Fe:" + str(graph),
              "/link", lib / "ggml-base.lib", lib / "ggml-cuda/ggml-cuda.lib")
        check_projections(graph, tmp, rows, device_env, baseline["settings"],
                          audited["settings"], excluded["settings"], pinned)


if __name__ == "__main__":
    run()
