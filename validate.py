"""Smoke test with a scratch copy of the pinned llama.cpp source."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

src = Path(__file__).resolve().parent / "src"


def run(name, *args):
    return subprocess.check_output([sys.executable, src / name, *args], text=True)


def reject(*args):
    result = subprocess.run([sys.executable, src / "run.py", *args, "--models", tmp, "--dry-run"],
                            capture_output=True)
    assert result.returncode == 2 and b"error:" in result.stderr, args


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("upstream", type=Path, help="Unpatched llama.cpp source at the revision in INSTALL.md")
args = parser.parse_args()
if not __debug__ or not (args.upstream / "common/speculative.cpp").is_file():
    parser.error("Use normal Python and supply the unpatched llama.cpp source directory")

with tempfile.TemporaryDirectory() as tmp:
    tree = shutil.copytree(args.upstream, Path(tmp) / "source", ignore=shutil.ignore_patterns(".git", "build*"))
    for family in ("iq2", "iq3"):
        run("apply.py", family, tree)
        print(run("apply.py", family, tree, "--verify"))
        if family == "iq2":
            overlay = json.loads((src / "38g/files.json").read_text(encoding="utf8"))
            original = {p: (tree / p).read_bytes() for p, h in overlay["before"].items() if h is not None}
            run("38g/apply.py", tree)
            print(run("38g/apply.py", tree, "--verify"))
            for overlay, probe in (("38h", "src/muse-38h-reader.h"), ("38i", "src/muse-38i-prefill.h")):
                manifest = json.loads((src / overlay / "files.json").read_text(encoding="utf8"))
                before = {p: (tree / p).read_bytes() if val else None for p, val in manifest["before"].items()}
                helper = f"{overlay}/apply.py"
                run(helper, tree)
                print(run(helper, tree, "--verify"))
                if overlay == "38i":
                    # Apply the child before reversing its parent. The child tests also
                    # check independent feature gates and transactional rollback.
                    subprocess.run([sys.executable, "-B", src.parent / "tests/38j/check.py",
                                    "--parent", tree], check=True)
                    subprocess.run([sys.executable, "-B", src.parent / "tests/38k/check.py",
                                    "--parent", tree], check=True)
                    run(helper, tree, "--verify")
                # Neither a second application nor a reverse over a local edit may overwrite a file.
                edited = tree / probe
                data = edited.read_bytes()
                for flags in ([], ["--reverse"]):
                    expected = data + b"// uncommitted change\n" if flags else data
                    edited.write_bytes(expected)
                    attempt = subprocess.run([sys.executable, src / helper, tree, *flags], capture_output=True)
                    assert attempt.returncode == 2 and b"differs from" in attempt.stderr, attempt.stderr
                    assert edited.read_bytes() == expected
                edited.write_bytes(data)
                run(helper, tree, "--reverse")
                for p, data in before.items():
                    assert ((tree / p).read_bytes() if (tree / p).exists() else None) == data, p
                print(f"{overlay} rollback restored its parent byte for byte")
            run("38g/apply.py", tree, "--verify")
            run("38g/apply.py", tree, "--reverse")
            for p, data in original.items():
                assert (tree / p).read_bytes() == data, f"38g reversal changed {p}"
            print("38g rollback restored all original files byte for byte")
            run("apply.py", family, tree, "--verify")
        run("apply.py", family, tree, "--reverse")
        cfg = json.loads((src / family / "profiles.json").read_text(encoding="utf8"))
        for name in cfg["presets"]:
            launch = json.loads(run("run.py", family, name, "--dry-run", "--models", tmp))
            cmd = launch["command"]
            if name == "1m-38c-fastpp":
                assert launch == json.loads(run("run.py", "iq2", "38c-fastpp", "--dry-run", "--models", tmp))
                ref = json.loads(run("run.py", "iq2", "38c", "--dry-run", "--models", tmp))
                expected = ref["command"]
                expected[expected.index("-b") + 1] = "512"
                expected[expected.index("-ub") + 1] = "256"
                assert cmd == expected and launch["devices"] == "0"
                assert launch["settings"] == ref["settings"] | {
                    "MUSE_38C_FASTPP": "1", "MUSE_GPU_PREFIX": "32768",
                    "MUSE_1M_TILE": "64", "MUSE_LC_RECENT": "16384"}
            else:
                assert "MUSE_38C_FASTPP" not in launch["settings"]
            if name != "38e":
                assert not any(k.startswith("MUSE_38E_") for k in launch["settings"])
            if name not in ("38f", "38f-fastpp", "38g", "38h", "38i", "38j", "38k"):
                assert not any(k.startswith("MUSE_38F_") for k in launch["settings"])
            if name not in ("38g", "38f-fastpp", "38h", "38i", "38j", "38k"):
                assert not any(k.startswith("MUSE_38G") for k in launch["settings"])
            assert ("MUSE_38F_FASTPP" in launch["settings"]) == (name in ("38f-fastpp", "38h", "38i", "38j", "38k"))
            assert any(k.startswith("MUSE_38H") for k in launch["settings"]) == (name == "38h")
            assert any(k.startswith("MUSE_38I") for k in launch["settings"]) == (name in ("38i", "38j", "38k"))
            assert any(k.startswith("MUSE_38J") for k in launch["settings"]) == (name == "38j")
            assert any(k.startswith("MUSE_38K") for k in launch["settings"]) == (name == "38k")
            assert "--no-mmproj" in cmd and cfg["presets"][name].get("target", cfg["target"]) == Path(cmd[2]).name
            if name in ("38d", "38e", "38f", "38f-fastpp", "38g", "38h", "38i", "38j", "38k"):
                old = json.loads(run("run.py", "iq2", "38c", "--dry-run", "--models", tmp))
                if name == "38d":
                    control = json.loads(run("run.py", family, name, "--gsq-control", "--dry-run", "--models", tmp))
                    assert control["settings"] == old["settings"]
                    assert control["command"][:2] == old["command"][:2] and control["command"][3:] == old["command"][3:]
                    assert "mixed-IQ2_S" in cmd[4]
                elif name in ("38j", "38k"):
                    parent = json.loads(run("run.py", family, "38i", "--dry-run", "--models", tmp))
                    assert Path(cmd[0]).parents[1].name == "build-" + name
                    parent["command"][0] = cmd[0]
                    assert cmd == parent["command"]
                    assert json.loads(run("run.py", family, name, "--dry-run", "--models", tmp,
                                          f"--{name}-only", "none")) == parent
                elif name in ("38h", "38i"):
                    parent = json.loads(run("run.py", family, "38f-fastpp", "--dry-run", "--models", tmp))
                    assert Path(cmd[0]).parents[1].name == "build-" + name
                    parent["command"][0] = cmd[0]
                    assert cmd == parent["command"]
                    features = {"38h": ("edit", "retain", "salience", "surprise"),
                                "38i": ("transfer", "reuse", "prefill", "draft")}[name]
                    prefix = "MUSE_" + name.upper()
                    def variant(*extra):
                        return json.loads(run("run.py", family, name, "--dry-run", "--models", tmp, *extra))
                    assert variant(f"--{name}-only", "none") == parent
                    for mask in range(1, 1 << len(features)):
                        group = [k for i, k in enumerate(features) if mask & (1 << i)]
                        expected = parent["settings"] | {prefix: "1"} | {prefix + "_" + k.upper(): "1" for k in group}
                        only = variant(f"--{name}-only", ",".join(group))
                        assert only["settings"] == expected and only["command"] == cmd
                        disabled = ",".join(k for k in features if k not in group)
                        assert only == (variant(f"--{name}-disable", disabled) if disabled else launch)
                    diag = variant(f"--{name}-disable", ",".join(features[:2]), f"--{name}-validate")
                    expected = {prefix + "_" + k.upper(): "1" for k in features[2:]}
                    assert diag["settings"] == parent["settings"] | {prefix: "1", prefix + "_VALIDATE": "1"} | expected
                elif name == "38g":
                    previous = json.loads(run("run.py", family, "38f", "--dry-run", "--models", tmp))
                    assert Path(cmd[0]).parents[1].name == "build-38g"
                    control = json.loads(run("run.py", family, name, "--dry-run", "--models", tmp,
                                             "--38g-only", "none"))
                    control["command"][0] = previous["command"][0]
                    assert control == previous
                    expected = previous["command"].copy()
                    expected[0] = cmd[0]
                    expected[expected.index("-b")+1] = "512"
                    expected[expected.index("-ub")+1] = "256"
                    assert cmd == expected
                    assert launch["settings"]["MUSE_38G"] == "1"
                    assert launch["settings"]["MUSE_38G_TREE_ROWS"] == "32"
                    assert all(cfg["presets"][name][key] == cfg["presets"]["38f"][key]
                               for key in ("target", "target_size", "target_sha256"))
                elif name == "38f-fastpp":
                    ref = json.loads(run("run.py", family, "38f", "--dry-run", "--models", tmp))
                    expected = ref["command"]
                    assert Path(cmd[0]).parents[1].name == "build-38g"
                    expected[0] = cmd[0]
                    expected[expected.index("-b")+1] = "512"
                    expected[expected.index("-ub")+1] = "256"
                    assert cmd == expected
                    assert launch["settings"] == ref["settings"] | {
                        "MUSE_38G": "1", "MUSE_38G_PREFILL": "1", "MUSE_38F_FASTPP": "1"}
                elif name == "38f":
                    previous = json.loads(run("run.py", family, "38d", "--dry-run", "--models", tmp))
                    assert cmd == previous["command"]
                    assert launch["settings"] == previous["settings"] | {"MUSE_38F_GSQ": "1"}
                    diag = json.loads(run("run.py", family, name, "--dry-run", "--models", tmp,
                                          "--gsq-audit", "--gsq-exclude", "q2_k, IQ4_XS,Q2_K"))
                    assert diag["command"] == cmd
                    assert diag["settings"] == launch["settings"] | {
                        "MUSE_38F_AUDIT": "1", "MUSE_38F_EXCLUDE": "IQ4_XS,Q2_K"}
                    for key in ("target_sha256", "target_size"):
                        assert cfg["presets"][name][key] == cfg["presets"]["38d"][key]
                else:
                    assert Path(cmd[4]).name == cfg["presets"][name]["fast_draft"]
                    opts = launch["settings"]
                    for feature in ("DIAGNOSTICS", "SELECTOR", "TREE", "BLOCK", "SUFFIX"):
                        assert opts["MUSE_38E_" + feature] == "1"
                    assert 0 < float(opts["MUSE_38E_SHARED"]) < 1
                    assert 1 <= int(opts["MUSE_38E_KEEP"]) < 16
                    assert Path(cmd[4]).name != Path(old["command"][4]).name
                    assert cmd[2] == json.loads(run("run.py", "iq3", "38d", "--dry-run", "--models", tmp))["command"][2]
                assert "GSQ-RCO-IQ3_XXS" in cmd[2]
                assert launch["devices"] == "0" and cmd[cmd.index("-c") + 1] == "1048576"
                assert cmd[cmd.index("-ub") + 1] == ("256" if name in ("38g", "38f-fastpp", "38h", "38i", "38j", "38k") else "128")
                assert launch["settings"] == old["settings"] | cfg["presets"][name]["env"]
            else:
                assert not any(k.startswith("MUSE_LC_38D_") for k in launch["settings"])
            print(family, name, Path(cmd[4]).name)
    reject("iq2", "38d")
    reject("iq2", "38e")
    reject("iq2", "38f")
    reject("iq2", "38c-fastpp", "--devices", "0,1")
    reject("iq2", "38c-fastpp", "--long-cache", "full")
    reject("iq2", "38c-fastpp", "--gsq-audit")
    reject("iq2", "38c", "--gsq-control")
    reject("iq3", "38d", "--long-cache", "38c")
    reject("iq3", "38d", "--devices", "0,1")
    reject("iq3", "38d", "--verify")
    reject("iq3", "38e", "--devices", "0,1")
    reject("iq3", "38e", "--gsq-control")
    reject("iq3", "38e", "--verify")
    reject("iq3", "38f", "--devices", "0,1")
    reject("iq3", "38f", "--long-cache", "38c")
    reject("iq3", "38f", "--gsq-control")
    reject("iq3", "38d", "--gsq-audit")
    reject("iq3", "38e", "--gsq-exclude", "IQ1_M")
    reject("iq3", "38f", "--gsq-exclude", "BAD_TYPE")
    reject("iq3", "38f", "--gsq-exclude", "q2_k,")
    reject("iq3", "38f", "--verify")
    for args in [(), ("iq3",)]:
        assert json.loads(run("run.py", *args, "--models", tmp, "--dry-run")) == json.loads(
            run("run.py", "iq3", "38f-fastpp", "--models", tmp, "--dry-run"))
    reject("iq2")
    reject("iq2", "38g")
    reject("iq3", "38f-fastpp", "--38g-only", "tree")
    reject("iq3", "38f-fastpp", "--devices", "0,1")
    reject("iq3", "38f", "--38g-only", "tree")
    reject("iq3", "38g", "--devices", "0,1")
    reject("iq3", "38g", "--verify")
    reject("iq3", "38g", "--long-cache", "38c")
    reject("iq3", "38g", "--gsq-control")
    reject("iq3", "38g", "--38g-disable", "unknown")
    reject("iq3", "38g", "--38g-only", "tree,")
    reject("iq3", "38g", "--38g-only", "none", "--38g-disable", "budget")
    reject("iq3", "38g", "--38g-disable", "tree", "--38g-tree-rows", "24")
    reject("iq3", "38g", "--38g-tree-rows", "31")

    reject("iq2", "38h")
    reject("iq3", "38h", "--devices", "0,1")
    reject("iq3", "38h", "--38g-only", "tree")
    reject("iq3", "38h", "--38h-only", "none", "--38h-validate")
    reject("iq3", "38h", "--38h-only", "invalid")
    reject("iq3", "38h", "--38h-disable", "edit,")
    reject("iq3", "38h", "--38h-disable", "edit", "--38h-only", "retain")
    reject("iq3", "38f-fastpp", "--38h-validate")
    reject("iq3", "38g", "--38h-only", "none")
    reject("iq2", "38k")
    reject("iq3", "38k", "--devices", "0,1")
    reject("iq3", "38j", "--38k-greedy")
    reject("iq3", "38k", "--38k-only", "none", "--38k-validate")
    reject("iq2", "38j")
    reject("iq3", "38j", "--devices", "0,1")
    reject("iq3", "38j", "--38i-disable", "transfer")
    reject("iq3", "38i", "--38j-only", "none")
    reject("iq3", "38j", "--38j-only", "none", "--38j-validate")
    reject("iq3", "38j", "--38j-disable", "tree")
    reject("iq3", "38j", "--38j-disable", "mask", "--38j-only", "pool")
    reject("iq2", "38i")
    reject("iq3", "38i", "--devices", "0,1")
    reject("iq3", "38i", "--38g-only", "tree")
    reject("iq3", "38i", "--38i-only", "none", "--38i-validate")
    reject("iq3", "38i", "--38i-only", "invalid")
    reject("iq3", "38i", "--38i-disable", "transfer,")
    reject("iq3", "38i", "--38i-disable", "transfer", "--38i-only", "reuse")
    reject("iq3", "38f-fastpp", "--38i-validate")
    reject("iq3", "38g", "--38i-only", "none")
