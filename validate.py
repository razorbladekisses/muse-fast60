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
            h = json.loads((src / "38h/files.json").read_text(encoding="utf8"))
            before = {p: (tree / p).read_bytes() if val else None for p, val in h["before"].items()}
            run("38h/apply.py", tree)
            print(run("38h/apply.py", tree, "--verify"))
            # Neither a second application nor a reverse over a local edit
            # may modify the user's files. Exercise this only on the copy.
            for args in [[], ["--reverse"]]:
                edited = tree / "src/muse-38h-reader.h"
                data = edited.read_bytes()
                if args:
                    edited.write_bytes(data + b"// uncommitted change\n")
                attempt = subprocess.run([sys.executable, src / "38h/apply.py", tree, *args], capture_output=True)
                assert attempt.returncode == 2 and b"differs from" in attempt.stderr, attempt.stderr
                assert edited.read_bytes() == (data + b"// uncommitted change\n" if args else data)
                edited.write_bytes(data)
            run("38h/apply.py", tree, "--reverse")
            for p, data in before.items():
                assert ((tree / p).read_bytes() if (tree / p).exists() else None) == data, p
            print("38h rollback restored its parent byte for byte")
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
            if name not in ("38f", "38f-fastpp", "38g", "38h"):
                assert not any(k.startswith("MUSE_38F_") for k in launch["settings"])
            if name not in ("38g", "38f-fastpp", "38h"):
                assert not any(k.startswith("MUSE_38G") for k in launch["settings"])
            assert ("MUSE_38F_FASTPP" in launch["settings"]) == (name in ("38f-fastpp", "38h"))
            assert any(k.startswith("MUSE_38H") for k in launch["settings"]) == (name == "38h")
            assert "--no-mmproj" in cmd and cfg["presets"][name].get("target", cfg["target"]) == Path(cmd[2]).name
            if name in ("38d", "38e", "38f", "38f-fastpp", "38g", "38h"):
                old = json.loads(run("run.py", "iq2", "38c", "--dry-run", "--models", tmp))
                if name == "38d":
                    control = json.loads(run("run.py", family, name, "--gsq-control", "--dry-run", "--models", tmp))
                    assert control["settings"] == old["settings"]
                    assert control["command"][:2] == old["command"][:2] and control["command"][3:] == old["command"][3:]
                    assert "mixed-IQ2_S" in cmd[4]
                elif name == "38h":
                    parent = json.loads(run("run.py", family, "38f-fastpp", "--dry-run", "--models", tmp))
                    assert Path(cmd[0]).parents[1].name == "build-38h"
                    parent["command"][0] = cmd[0]
                    assert cmd == parent["command"]
                    flags = {"MUSE_38H_" + f: "1" for f in ("EDIT", "RETAIN", "SALIENCE", "SURPRISE")}
                    assert launch["settings"] == parent["settings"] | {"MUSE_38H": "1"} | flags
                    assert json.loads(run("run.py", family, name, "--dry-run", "--models", tmp,
                                          "--38h-only", "none")) == parent
                    for mask in range(1, 1 << len(flags)):
                        group = {k: v for i, (k, v) in enumerate(flags.items()) if (mask >> i) & 1}
                        names = ",".join(k[9:].lower() for k in group)
                        only = json.loads(run("run.py", family, name, "--dry-run", "--models", tmp,
                                              "--38h-only", names))
                        assert only["settings"] == parent["settings"] | {"MUSE_38H": "1"} | group
                        assert only["command"] == cmd
                        disabled = ",".join(k[9:].lower() for k in flags if k not in group)
                        if disabled:
                            assert only == json.loads(run("run.py", family, name, "--dry-run", "--models", tmp,
                                                          "--38h-disable", disabled))
                    diag = json.loads(run("run.py", family, name, "--dry-run", "--models", tmp,
                                          "--38h-disable", "retain,edit", "--38h-validate"))
                    assert diag["settings"] == parent["settings"] | {"MUSE_38H": "1", "MUSE_38H_VALIDATE": "1",
                        "MUSE_38H_SALIENCE": "1", "MUSE_38H_SURPRISE": "1"}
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
                assert cmd[cmd.index("-ub") + 1] == ("256" if name in ("38g", "38f-fastpp", "38h") else "128")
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
