"""Apply exactly one Muse patch to llama.cpp 88405c1af."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("family", choices=["iq2", "iq3"])
parser.add_argument("source", type=Path)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--verify", action="store_true")
mode.add_argument("--reverse", action="store_true")
args = parser.parse_args()
base = Path(__file__).resolve().parent / args.family
root = args.source.resolve(strict=True)
files = json.loads((base / "files.json").read_text())


def check(state):
    for name, expected in files[state].items():
        path = root / name
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            parser.error(f"Unsafe path {name}")
        actual = None
        if path.exists():
            actual = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            parser.error(f"{name} differs from {state} manifest. Check revision and family.")


if not args.verify:
    check("after" if args.reverse else "before")
    cmd = ["git", "apply", "--whitespace=nowarn"]
    if args.reverse:
        cmd.append("--reverse")
    for flags in (["--check"], []):
        subprocess.run([*cmd, *flags, base / "muse.patch"], cwd=root, check=True)
check("before" if args.reverse else "after")
print(args.family, "verified", len(files["after"]), "files")
