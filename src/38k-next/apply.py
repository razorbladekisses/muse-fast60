"""Apply an isolated 38k-next delta to a clean copy of the 38k source tree."""
import argparse
import difflib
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
    require(manifest["parent"] == "38k" and before and before.keys() == after.keys(),
            "Expected a 38k-next delta based on 38k.")
    result = {}
    seen = set()
    data = lf((folder / "muse.patch").read_bytes())
    for block in re.split(rb"(?m)^diff --git ", data):
        if not block:
            continue
        head, sep, body = block.partition(b"\n")
        m = re.fullmatch(rb"a/([A-Za-z0-9_./-]+) b/\1", head)
        require(m and sep, "Malformed 38k-next file header")
        name = m.group(1).decode("ascii")
        rel = PurePosixPath(name)
        require(name in before and name not in result and name.casefold() not in seen and rel.as_posix() == name and
                rel.parts and rel.parts[0] in ("common", "include", "src", "ggml", "tests", "tools") and
                all(part not in ("", ".", "..") and not part.endswith(".") for part in rel.parts),
                f"Unexpected 38k-next path {name}")
        header = (b"new file mode 100644\n--- /dev/null\n" if before[name] is None else
                  b"--- a/" + m.group(1) + b"\n") + b"+++ b/" + m.group(1) + b"\n"
        require(body.startswith(header), f"Malformed 38k-next header for {name}")
        hunks = []
        for hunk in re.split(rb"(?m)^@@ -", body[len(header):]):
            if not hunk:
                continue
            meta, _, delta = hunk.partition(b"\n")
            pos = re.fullmatch(rb"(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", meta)
            require(pos and delta.endswith(b"\n"), f"Malformed 38k-next change for {name}")
            a, n, b, k = (int(x or b"1") for x in pos.groups())
            left, right = [], []
            for line in delta[:-1].split(b"\n"):
                require(line and line[0] in b" +-", f"Invalid patch line for {name}")
                if line[:1] != b"+":
                    left.append(line[1:] + b"\n")
                if line[:1] != b"-":
                    right.append(line[1:] + b"\n")
            require(len(left) == n and len(right) == k, f"Incomplete 38k-next change for {name}")
            hunks.append(((a - int(n > 0), left), (b - int(k > 0), right)))
        require(hunks, f"Missing changes for {name}")
        seen.add(name.casefold())
        result[name] = hunks
    require(result.keys() == before.keys(), "38k-next patch and manifest cover different files")
    return result, before, after


def transform(path, old, new, hunks, reverse):
    """Validate every input hunk and preserve the base file's newline convention."""
    original = path.read_bytes() if path.is_file() else None
    require((old is None and not path.exists()) or
            (old is not None and original is not None and len(lf(original)) == old),
            f"{path} differs from the expected input. Use a clean copy of the matching overlay.")
    raw = original or b""
    data = lf(raw)
    require(b"\r" not in data, f"Unexpected carriage return in {path}")
    lines = data.splitlines(keepends=True)
    originals = raw.splitlines(keepends=True)
    windows = raw.count(b"\r\n")
    crlf = 2*windows > len(lines)
    mixed = 0 < windows < len(lines)
    result, offset = [], 0
    for pair in hunks:
        (start, consumed), (target, produced) = reversed(pair) if reverse else pair
        require(offset <= start <= len(lines) and lines[start:start + len(consumed)] == consumed,
                f"{path} differs from 38k-next source at line {start + 1}")
        result.extend(originals[offset:start])
        require(len(result) == target, f"Incorrect patch position for {path}")
        inserted = [s.replace(b"\n", b"\r\n") for s in produced] if crlf else list(produced)
        if mixed:
            # The parent has isolated LF comments inside CRLF files.
            # Preserve unchanged lines even when they occur in a patch hunk.
            for i, j, count in difflib.SequenceMatcher(None, consumed, produced, autojunk=False).get_matching_blocks():
                inserted[j:j+count] = originals[start+i:start+i+count]
        result.extend(inserted)
        offset = start + len(consumed)
    result.extend(originals[offset:])
    output = b"".join(result)
    require(len(lf(output)) == (new or 0), f"Incorrect output size for {path}")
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
    for marker in ("ggml/src/ggml-cuda/muse-38k-policy.h", "ggml/src/ggml-cuda/muse-38k-route.cuh", "src/muse-38k-io.h"):
        require((root / marker).is_file(), "Start with an isolated 38k source tree.")
    changes = {}
    for name, hunks in entries.items():
        path = root / name
        require(path.parent.is_dir() and not path.is_symlink() and path.resolve() == path
                and not any(getattr(p, "is_junction", lambda: False)() for p in (path, *path.parents) if p != root)
                and path.resolve().is_relative_to(root), f"Unsafe or missing source path {path}")
        changes[path] = transform(path, src[name], dst[name], hunks, undo)
    if verify:
        print(f"Verified {len(entries)} 38k-next files and their changed regions.")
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
    print(f"Applied {'38k-next to 38k' if undo else '38k to 38k-next'} across {len(applied)} files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="Check the installed overlay without writing.")
    modes.add_argument("--reverse", action="store_true", help="Restore the original 38k files.")
    args = parser.parse_args()
    try:
        process(args.source, args.verify, args.reverse)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.error(str(error))
