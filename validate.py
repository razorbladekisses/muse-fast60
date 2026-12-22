"""Smoke test with a scratch copy of the pinned llama.cpp source."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

src = Path(__file__).resolve().parent / "src"


def run(name, *args):
    return subprocess.check_output([sys.executable, src / name, *args], text=True)


with tempfile.TemporaryDirectory() as tmp:
    tree = shutil.copytree(sys.argv[1], Path(tmp) / "source", ignore=shutil.ignore_patterns(".git", "build*"))
    for family in ("iq2", "iq3"):
        run("apply.py", family, tree)
        print(run("apply.py", family, tree, "--verify"))
        run("apply.py", family, tree, "--reverse")
        cfg = json.loads((src / family / "profiles.json").read_text(encoding="utf8"))
        for name in cfg["presets"]:
            cmd = json.loads(run("run.py", family, name, "--dry-run", "--models", tmp))["command"]
            assert "--no-mmproj" in cmd and cfg["target"] in cmd[2]
            print(family, name, Path(cmd[4]).name)
