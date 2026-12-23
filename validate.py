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
        run("apply.py", family, tree, "--reverse")
        cfg = json.loads((src / family / "profiles.json").read_text(encoding="utf8"))
        for name in cfg["presets"]:
            launch = json.loads(run("run.py", family, name, "--dry-run", "--models", tmp))
            cmd = launch["command"]
            if name != "38e":
                assert not any(k.startswith("MUSE_38E_") for k in launch["settings"])
            if name != "38f":
                assert not any(k.startswith("MUSE_38F_") for k in launch["settings"])
            assert "--no-mmproj" in cmd and cfg["presets"][name].get("target", cfg["target"]) == Path(cmd[2]).name
            if name in ("38d", "38e", "38f"):
                old = json.loads(run("run.py", "iq2", "38c", "--dry-run", "--models", tmp))
                if name == "38d":
                    control = json.loads(run("run.py", family, name, "--gsq-control", "--dry-run", "--models", tmp))
                    assert control["settings"] == old["settings"]
                    assert control["command"][:2] == old["command"][:2] and control["command"][3:] == old["command"][3:]
                    assert "mixed-IQ2_S" in cmd[4]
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
                assert cmd[cmd.index("-ub") + 1] == "128"
                assert launch["settings"] == old["settings"] | cfg["presets"][name]["env"]
            else:
                assert not any(k.startswith("MUSE_LC_38D_") for k in launch["settings"])
            print(family, name, Path(cmd[4]).name)
    reject("iq2", "38d")
    reject("iq2", "38e")
    reject("iq2", "38f")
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
