"""Validate the 38l overlay on staged files without changing either source tree."""
import argparse
import errno
import json
from pathlib import Path
import runpy
import sys
import tempfile
from unittest.mock import patch


PRODUCT = Path(__file__).resolve().parents[2] / "src" / "38l"
sys.path.insert(0, str(PRODUCT))
import apply as overlay

PARENT_MARKERS = (
    "ggml/src/ggml-cuda/muse-38k-policy.h",
    "ggml/src/ggml-cuda/muse-38k-route.cuh",
    "src/muse-38k-io.h",
)


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def expect_refusal(fn, message):
    try:
        fn()
    except (ValueError, OSError) as error:
        check(message in str(error), f"Expected {message!r}, got {error!r}")
        return
    raise AssertionError(f"Expected preflight refusal containing {message!r}")


def read_file(path):
    return path.read_bytes() if path.is_file() else None


def test_manifest(stage, before, after):
    for name in ("common/../escape.cpp", "common/NUL.cpp"):
        manifest = {
            "parent": "38k-next",
            "before": {**before, name: None},
            "after": {**after, name: 1},
        }
        (stage / "files.json").write_text(json.dumps(manifest), encoding="utf-8")
        expect_refusal(lambda: overlay.parse(stage), "Invalid 38l manifest entry")


def test(parent, source):
    check(parent != source and not Path.cwd().is_relative_to(parent) and not Path.cwd().is_relative_to(source),
          "Run from a work directory outside both source trees")
    _, before, after = overlay.parse(PRODUCT)
    parent_verify = runpy.run_path(str(overlay.PARENT / "apply.py"))["process"]
    parent_verify(parent, True, False)
    overlay.process(source, True, False)

    parent_files = json.loads((overlay.PARENT / "files.json").read_bytes())["after"]
    entries = set(before) | set(parent_files) | set(overlay.MARKERS) | set(PARENT_MARKERS)
    expected = {name: read_file(parent / name) for name in entries}
    check(all((expected[name] is None) == (size is None) for name, size in before.items()),
          "Missing original or unexpectedly occupied new path")

    with tempfile.TemporaryDirectory(prefix="38l-overlay-", dir=Path.cwd()) as tmp:
        scratch = Path(tmp)
        test_manifest(scratch, before, after)
        stage = scratch / "source"
        for name, data in expected.items():
            path = stage / name
            path.parent.mkdir(exist_ok=True, parents=True)
            if data is not None:
                path.write_bytes(data)

        def check_original():
            for name, data in expected.items():
                check(read_file(stage / name) == data, f"Staged original differs in {name}")

        expect_refusal(lambda: overlay.process(stage, True, False), "differs from the expected input")

        added = next(name for name, size in before.items() if size is None)
        occupant = stage / added
        occupant.write_bytes(b"occupied")
        expect_refusal(lambda: overlay.process(stage, False, False), "differs from the expected input")
        check(occupant.read_bytes() == b"occupied", "Existing file overwritten")
        occupant.unlink()
        check_original()

        marker = stage / overlay.MARKERS[0]
        try:
            occupant.symlink_to(marker)
        except OSError as error:
            if error.errno not in (errno.ENOSYS, errno.EPERM, errno.EACCES) and getattr(error, "winerror", None) != 1314:
                raise
            if sys.platform != "win32":
                print("Skipped symlink fixture because this host disallows creating symlinks.")
            else:
                # Normal Windows accounts may create junctions without the
                # separate symbolic-link privilege. Check the same reparse guard.
                import _winapi
                target = scratch / "junction-target"
                target.mkdir()
                _winapi.CreateJunction(str(target), str(occupant))
                try:
                    expect_refusal(lambda: overlay.process(stage, False, False), "Unsafe source path")
                    check(not any(target.iterdir()), "Junction target was modified")
                finally:
                    occupant.rmdir()
                print("Windows junction refusal passed.")
        else:
            expect_refusal(lambda: overlay.process(stage, False, False), "Unsafe source path")
            check(occupant.is_symlink() and marker.read_bytes() == expected[overlay.MARKERS[0]],
                  "Symlink refusal changed the fixture")
            occupant.unlink()

        unchanged_parent = next(name for name, size in parent_files.items() if size is not None and name not in before)
        parent_file = stage / unchanged_parent
        parent_file.write_bytes(expected[unchanged_parent] + b"\n")
        expect_refusal(lambda: overlay.process(stage, False, False), unchanged_parent.replace("/", "\\") if
                       sys.platform == "win32" else unchanged_parent)
        parent_file.write_bytes(expected[unchanged_parent])
        check_original()

        replace = overlay.replace
        writes = 0

        def flaky(path, data):
            nonlocal writes
            writes += 1
            if writes == 8:
                raise OSError("injected fixture failure")
            replace(path, data)

        with patch.object(overlay, "replace", flaky):
            expect_refusal(lambda: overlay.process(stage, False, False), "injected fixture failure")
        check(writes == 15, "Partial update did not exercise rollback")
        check_original()

        overlay.process(stage, False, False)
        overlay.process(stage, True, False)
        expect_refusal(lambda: overlay.process(stage, False, False), "differs from the expected input")
        for name, size in after.items():
            generated = read_file(stage / name)
            compiled = read_file(source / name)
            if size is None:
                check(generated is None and compiled is None, f"Removed file still exists at {name}")
            else:
                check(generated is not None and compiled is not None and overlay.lf(generated) == overlay.lf(compiled),
                      f"Generated source differs from the 38l tree in {name}")
        old_bytes = occupant.read_bytes()
        tampered = bytes([old_bytes[0] ^ 1]) + old_bytes[1:]
        occupant.write_bytes(tampered)
        expect_refusal(lambda: overlay.process(stage, True, False), "differs from the expected source")
        expect_refusal(lambda: overlay.process(stage, False, True), "differs from the expected source")
        check(occupant.read_bytes() == tampered, "Verification changed source")
        occupant.write_bytes(old_bytes)
        overlay.process(stage, False, True)
        check_original()
        parent_verify(stage, True, False)
    print("38l parent validation, preflight, rollback, install, verification and byte-exact reversal passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    args = parser.parse_args()
    test(args.parent.resolve(strict=True), args.source.resolve(strict=True))
