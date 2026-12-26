"""Apply the isolated 38h overlay to a fresh copy of the verified 38g source."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def digest(path):
    return hashlib.sha256(lf(path)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--reverse", action="store_true", help="Return this copy to the 38g source.")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    source = args.source.resolve(strict=True)
    base = folder.parent / "38g" / "files.json"
    shared = folder.parent / "iq2" / "files.json"
    patch = folder / "muse.patch"
    files = json.loads(lf(folder / "files.json"))
    if digest(base) != files["base"] or digest(patch) != files["patch"]:
        parser.error("The shared manifest or 38h patch has changed. Use matching revisions.")
    overlay = json.loads(lf(base))
    if overlay["base"] != digest(shared) or digest(base.with_name("muse.patch")) != overlay["patch"]:
        parser.error("Mismatched 38g parent overlay or IQ2 manifest")
    parents = json.loads(lf(shared))["after"] | overlay["after"]
    paths = set(files["before"])
    if not paths or paths != set(files["after"]) or any(".." in Path(p).parts for p in paths):
        parser.error("Incomplete 38h manifest")
    names = re.findall(rb"^diff --git a/([A-Za-z0-9_./-]+) b/\1$", lf(patch), re.M)
    if len(names) != len(paths) or {n.decode("ascii") for n in names} != paths:
        parser.error("Patch paths differ from the 38h manifest")
    for name, expected in files["before"].items():
        if name in parents and parents[name] != expected:
            parser.error(f"Mismatched shared source for {name}")

    def check(state):
        for name, expected in (parents | files[state]).items():
            path = source / name
            if path.resolve() != path or not path.resolve().is_relative_to(source) or path.is_symlink():
                parser.error(f"Unsafe source path for {name}")
            actual = digest(path) if path.is_file() else None
            if actual != expected or (expected is None and path.exists()):
                parser.error(f"{name} differs from 38h {state} manifest. Check the 38g overlay and source revision.")

    target = "before" if args.reverse else "after"
    if not args.verify:
        check("after" if args.reverse else "before")
        # Git for Windows can write CRLF to every changed file, including
        # existing LF sources alongside a CRLF base patch. Preserve each
        # file's own convention when crossing the overlay boundary.
        endings = {}
        for name, original in files["before"].items():
            if original is None:
                continue
            data = (source / name).read_bytes()
            crlf = data.count(b"\r\n")
            if crlf == 0 or crlf == data.count(b"\n"):
                endings[name] = b"\r\n" if crlf else b"\n"
        cmd = ["git", "apply", "--whitespace=nowarn"]
        if args.reverse:
            cmd.append("--reverse")
        for flags in (["--check"], []):
            subprocess.run([*cmd, *flags, patch], cwd=source, check=True)
        check(target)
        for name, newline in endings.items():
            path = source / name
            data = path.read_bytes()
            restored = data.replace(b"\r\n", b"\n").replace(b"\n", newline)
            if data != restored:
                path.write_bytes(restored)
    check(target)
    print(f"Verified 38h {'base' if args.reverse else 'overlay'} and shared source ({len(paths | parents.keys())} files)")


if __name__ == "__main__":
    main()
