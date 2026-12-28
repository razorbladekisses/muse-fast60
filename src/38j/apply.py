"""Apply an isolated 38j delta to a clean copy of the 38i source tree."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile


def lf(data):
    return data.replace(b"\r\n", b"\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse(folder):
    manifest = json.loads((folder / "files.json").read_bytes())
    before, after = manifest["before"], manifest["after"]
    require(manifest["parent"] == "38i" and before and before.keys() == after.keys(),
            "Expected a 38j delta based on 38i.")
    result = {}
    data = lf((folder / "muse.patch").read_bytes())
    for block in re.split(rb"(?m)^diff --git ", data):
        if not block:
            continue
        head, sep, body = block.partition(b"\n")
        m = re.fullmatch(rb"a/([A-Za-z0-9_./-]+) b/\1", head)
        require(m and sep, "Malformed 38j file header")
        name = m.group(1).decode("ascii")
        rel = PurePosixPath(name)
        require(name in before and name not in result and rel.as_posix() == name and
                rel.parts[0] in ("common", "include", "src", "ggml", "tests", "tools") and
                all(part not in ("", ".", "..") and not part.endswith(".") for part in rel.parts),
                f"Unexpected 38j path {name}")
        header = (b"new file mode 100644\n--- /dev/null\n" if before[name] is None else
                  b"--- a/" + m.group(1) + b"\n") + b"+++ b/" + m.group(1) + b"\n"
        require(body.startswith(header), f"Malformed 38j header for {name}")
        hunks = []
        for hunk in re.split(rb"(?m)^@@ -", body[len(header):]):
            if not hunk:
                continue
            meta, _, delta = hunk.partition(b"\n")
            pos = re.fullmatch(rb"(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", meta)
            require(pos and delta.endswith(b"\n"), f"Malformed 38j change for {name}")
            a, n, b, k = (int(x or b"1") for x in pos.groups())
            left, right = [], []
            for line in delta[:-1].split(b"\n"):
                require(line and line[0] in b" +-", f"Invalid patch line for {name}")
                if line[:1] != b"+":
                    left.append(line[1:] + b"\n")
                if line[:1] != b"-":
                    right.append(line[1:] + b"\n")
            require(len(left) == n and len(right) == k, f"Incomplete 38j change for {name}")
            hunks.append(((a - int(n > 0), left), (b - int(k > 0), right)))
        require(hunks, f"Missing changes for {name}")
        result[name] = hunks
    require(result.keys() == before.keys(), "38j patch and manifest cover different files")
    return result, before, after


def transform(path, old, new, hunks, reverse):
    """Validate every input hunk and preserve the base file's newline convention."""
    original = path.read_bytes() if path.is_file() else None
    require((old is None and not path.exists()) or
            (old is not None and original is not None and len(lf(original)) == old),
            f"{path} differs from the expected input. Use a clean copy of the matching overlay.")
    raw = original or b""
    data = lf(raw)
    require(b"\r" not in data and raw.count(b"\r\n") in (0, data.count(b"\n")),
            f"Mixed newlines in {path}")
    lines = data.splitlines(keepends=True)
    result, offset = [], 0
    for pair in hunks:
        (start, consumed), (target, produced) = reversed(pair) if reverse else pair
        require(offset <= start <= len(lines) and lines[start:start + len(consumed)] == consumed,
                f"{path} differs from 38j source at line {start + 1}")
        result.extend(lines[offset:start])
        require(len(result) == target, f"Incorrect patch position for {path}")
        result.extend(produced)
        offset = start + len(consumed)
    result.extend(lines[offset:])
    output = b"".join(result)
    require(len(output) == (new or 0), f"Incorrect output size for {path}")
    if b"\r\n" in raw:
        output = output.replace(b"\n", b"\r\n")
    return original, output if new is not None else None


def replace(path, data):
    if data is None:
        path.unlink()
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(data)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def process(root, verify, reverse):
    root = root.resolve(strict=True)
    entries, before, after = parse(Path(__file__).resolve().parent)
    undo = reverse or verify
    src, dst = (after, before) if undo else (before, after)
    for marker in ("ggml/src/muse-38i-mask.h", "src/muse-38i-prefill.h", "ggml/include/muse-38i-draft-policy.h"):
        require((root / marker).is_file(), "Start with an isolated 38i source tree.")
    changes = {}
    for name, hunks in entries.items():
        path = root / name
        require(path.parent.is_dir() and not path.is_symlink() and path.resolve() == path
                and path.resolve().is_relative_to(root), f"Unsafe or missing source path {path}")
        changes[path] = transform(path, src[name], dst[name], hunks, undo)
    if verify:
        print(f"Verified {len(entries)} 38j files and their changed regions.")
        return
    applied = []
    try:
        for path, (original, updated) in changes.items():
            require((not path.exists()) if original is None else path.read_bytes() == original,
                    f"{path} changed during preflight")
            replace(path, updated)
            applied.append(path)
    except BaseException:
        for path in reversed(applied):
            replace(path, changes[path][0])
        raise
    print(f"Applied {'38j to 38i' if undo else '38i to 38j'} across {len(applied)} files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="Check the installed overlay without writing.")
    modes.add_argument("--reverse", action="store_true", help="Restore the original 38i files.")
    args = parser.parse_args()
    try:
        process(args.source, args.verify, args.reverse)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.error(str(error))
