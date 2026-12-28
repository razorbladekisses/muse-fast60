"""Apply an isolated 38l delta to a clean copy of the 38k-next source tree."""
import argparse
import difflib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import runpy
import stat
import tempfile


PRODUCT = Path(__file__).resolve().parent
PARENT = PRODUCT.parent / "38k-next"
MARKERS = (
    "common/muse-38kn-pipeline.h",
    "ggml/src/ggml-cuda/muse-38kn-graph-policy.h",
    "src/muse-38kn-slot-validate.h",
)
TOP_LEVEL = ("common", "ggml", "include", "src", "tests", "tools")


def lf(data):
    return data.replace(b"\r\n", b"\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate 38l manifest key")
    return result


def valid_name(name):
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", name):
        return False
    path = PurePosixPath(name)
    return (
        path.as_posix() == name
        and (name == "CMakeLists.txt" or len(path.parts) > 1 and path.parts[0] in TOP_LEVEL)
        and all(
            part not in (".", "..")
            and not part.endswith(".")
            and not PureWindowsPath(part).is_reserved()
            for part in path.parts
        )
    )


def parse(folder):
    manifest = json.loads((folder / "files.json").read_bytes(), object_pairs_hook=manifest_object)
    require(isinstance(manifest, dict) and manifest.keys() == {"parent", "before", "after"},
            "Malformed 38l manifest")
    before, after = manifest["before"], manifest["after"]
    require(manifest["parent"] == "38k-next" and isinstance(before, dict) and isinstance(after, dict)
            and before and before.keys() == after.keys(), "Expected a 38l delta based on 38k-next.")
    for name in before:
        sizes = before[name], after[name]
        require(valid_name(name) and sizes != (None, None) and
                all(size is None or type(size) is int and size >= 0 for size in sizes),
                f"Invalid 38l manifest entry {name}")

    result = {}
    seen = set()
    data = lf((folder / "muse.patch").read_bytes())
    blocks = re.split(rb"(?m)^diff --git ", data)
    require(not blocks[0] and b"\r" not in data and b"\0" not in data, "Malformed 38l patch")
    for block in blocks[1:]:
        head, separator, body = block.partition(b"\n")
        match = re.fullmatch(rb"a/([A-Za-z0-9_./-]+) b/\1", head)
        require(match and separator, "Malformed 38l file header")
        filename = match.group(1)
        name = filename.decode("ascii")
        require(name in before and name.casefold() not in seen, f"Unexpected 38l path {name}")
        if before[name] is None:
            header = b"new file mode 100644\n--- /dev/null\n+++ b/" + filename + b"\n"
        elif after[name] is None:
            header = b"deleted file mode 100644\n--- a/" + filename + b"\n+++ /dev/null\n"
        else:
            header = b"--- a/" + filename + b"\n+++ b/" + filename + b"\n"
        require(body.startswith(header), f"Malformed 38l header for {name}")
        parts = re.split(rb"(?m)^@@ -", body[len(header):])
        require(not parts[0] and len(parts) > 1, f"Missing changes for {name}")
        hunks = []
        for hunk in parts[1:]:
            meta, _, delta = hunk.partition(b"\n")
            pos = re.fullmatch(rb"(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", meta)
            require(pos and delta.endswith(b"\n"), f"Malformed 38l change for {name}")
            a, n, b, k = (int(x or b"1") for x in pos.groups())
            left, right = [], []
            for line in delta[:-1].split(b"\n"):
                require(line and line[0] in b" +-", f"Invalid patch line for {name}")
                if line[:1] != b"+":
                    left.append(line[1:] + b"\n")
                if line[:1] != b"-":
                    right.append(line[1:] + b"\n")
            require(len(left) == n and len(right) == k and left != right,
                    f"Invalid 38l change for {name}")
            hunks.append(((a - int(n > 0), left), (b - int(k > 0), right)))
        seen.add(name.casefold())
        result[name] = hunks
    require(result.keys() == before.keys(), "38l patch and manifest cover different files")
    return result, before, after


def safe_stat(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    require(not stat.S_ISLNK(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ), f"Unsafe source path {path}")
    return info


def source_root(path):
    root = Path(os.path.abspath(path))
    info = safe_stat(root)
    require(info is not None and stat.S_ISDIR(info.st_mode) and root.resolve(strict=True) == root,
            f"Unsafe or missing source directory {root}")
    return root


def source_file(root, name):
    path = root
    parts = PurePosixPath(name).parts
    for part in parts[:-1]:
        path /= part
        info = safe_stat(path)
        require(info is not None and stat.S_ISDIR(info.st_mode), f"Missing source directory {path}")
    path /= parts[-1]
    info = safe_stat(path)
    require(info is None or stat.S_ISREG(info.st_mode), f"Expected a regular source file at {path}")
    return path, info


def transform(path, original, old, new, hunks, reverse):
    """Validate every input hunk and preserve the base file's newline convention."""
    require((original is None and old is None) or
            (original is not None and old is not None and len(lf(original)) == old),
            f"{path} differs from the expected input. Use a clean copy of the matching overlay.")
    raw = original or b""
    data = lf(raw)
    require(b"\r" not in data, f"Unexpected carriage return in {path}")
    lines = data.splitlines(keepends=True)
    originals = raw.splitlines(keepends=True)
    windows = raw.count(b"\r\n")
    crlf = 2 * windows > len(lines)
    mixed = 0 < windows < len(lines)
    result, offset = [], 0
    for pair in hunks:
        (start, consumed), (target, produced) = reversed(pair) if reverse else pair
        require(offset <= start <= len(lines) and lines[start:start + len(consumed)] == consumed,
                f"{path} differs from the expected source at line {start + 1}")
        result.extend(originals[offset:start])
        require(len(result) == target, f"Incorrect patch position for {path}")
        inserted = [s.replace(b"\n", b"\r\n") for s in produced] if crlf else list(produced)
        if mixed:
            for i, j, count in difflib.SequenceMatcher(None, consumed, produced, autojunk=False).get_matching_blocks():
                inserted[j:j + count] = originals[start + i:start + i + count]
        result.extend(inserted)
        offset = start + len(consumed)
    result.extend(originals[offset:])
    output = b"".join(result)
    require(len(lf(output)) == (new or 0), f"Incorrect output size for {path}")
    return output if new is not None else None


def replace(path, data):
    if data is None:
        path.unlink()
        return
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(data)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def process(root, verify, reverse):
    root = source_root(root)
    entries, before, after = parse(PRODUCT)
    undo = reverse or verify
    src, dst = (after, before) if undo else (before, after)
    for marker in MARKERS:
        _, info = source_file(root, marker)
        require(info is not None, "Start with an isolated 38k-next source tree.")
    changes = {}
    for name, hunks in entries.items():
        path, info = source_file(root, name)
        original = path.read_bytes() if info is not None else None
        updated = transform(path, original, src[name], dst[name], hunks, undo)
        changes[name] = original, updated

    if verify:
        print(f"Verified {len(entries)} 38l files and their changed regions.")
        return
    if not reverse:
        # Preflight all parent overlay paths before any 38l file is replaced.
        parent_process = runpy.run_path(str(PARENT / "apply.py"))["process"]
        parent_process(root, True, False)

    applied = []
    try:
        for name, (original, updated) in changes.items():
            path, info = source_file(root, name)
            current = path.read_bytes() if info is not None else None
            require(current == original, f"{path} changed during preflight")
            replace(path, updated)
            applied.append(name)
    except BaseException:
        for name in reversed(applied):
            path, _ = source_file(root, name)
            replace(path, changes[name][0])
        raise
    print(f"Applied {'38l to 38k-next' if undo else '38k-next to 38l'} across {len(applied)} files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="Check the installed overlay without writing.")
    modes.add_argument("--reverse", action="store_true", help="Restore the original 38k-next files.")
    args = parser.parse_args()
    try:
        process(args.source, args.verify, args.reverse)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.error(str(error))
