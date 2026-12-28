"""Apply and reverse the delta on staged copies only. No user source is changed."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PRODUCT = HERE.parents[1] / "src" / "38k-next"
sys.path.insert(0, str(PRODUCT))
import apply as overlay

MARKERS = ("ggml/src/ggml-cuda/muse-38k-policy.h", "ggml/src/ggml-cuda/muse-38k-route.cuh", "src/muse-38k-io.h")


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def expect_refusal(fn):
    try:
        fn()
    except (ValueError, OSError):
        return
    raise AssertionError("Expected preflight refusal")


def test(parent, source):
    manifest = json.loads((PRODUCT / "files.json").read_text(encoding="utf8"))
    check(parent != source, "Parent and child must differ")
    overlay.process(source, True, False)
    entries = set(manifest["before"]) | set(MARKERS)
    expected = {p: (parent/p).read_bytes() if (parent/p).is_file() else None for p in entries}
    check(all((v is None) == (manifest["before"].get(p, 1) is None) for p,v in expected.items()),
          "Missing original or unexpectedly occupied new path")
    with tempfile.TemporaryDirectory(prefix="38kn-overlay-", dir=source.parent) as tmp:
        stage = Path(tmp)
        for name, data in expected.items():
            path = stage / name
            path.parent.mkdir(exist_ok=True, parents=True)
            if data is not None:
                path.write_bytes(data)

        def check_original():
            for name, data in expected.items():
                path = stage / name
                check((not path.exists()) if data is None else path.read_bytes() == data,
                      f"Rollback changed {name}")

        # Check the entire change set before writing its first file.
        new_name = next(p for p,v in manifest["before"].items() if v is None)
        occupant = stage / new_name
        occupant.write_bytes(b"occupied")
        expect_refusal(lambda: overlay.process(stage, False, False))
        check(occupant.read_bytes() == b"occupied", "Existing file overwritten")
        occupant.unlink()
        check_original()

        # Fault injection after several successful replacements.
        replace = overlay.replace
        writes = 0
        def flaky(path, data):
            nonlocal writes
            writes += 1
            if writes == 8:
                raise OSError("injected fixture failure")
            replace(path, data)
        with patch.object(overlay, "replace", flaky):
            expect_refusal(lambda: overlay.process(stage, False, False))
        check(writes == 15, "Partial update did not exercise rollback")
        check_original()
        overlay.process(stage, False, False)
        overlay.process(stage, True, False)
        expect_refusal(lambda: overlay.process(stage, False, False))
        for name in manifest["after"]:
            check(overlay.lf((stage/name).read_bytes()) == overlay.lf((source/name).read_bytes()),
                  f"Generated source differs from compiled tree in {name}")
        old_bytes = occupant.read_bytes()
        occupant.write_bytes(bytes([old_bytes[0] ^ 1]) + old_bytes[1:])
        expect_refusal(lambda: overlay.process(stage, True, False))
        expect_refusal(lambda: overlay.process(stage, False, True))
        check(occupant.read_bytes() != old_bytes, "Verification changed source")
        occupant.write_bytes(old_bytes)
        overlay.process(stage, False, True)
        check_original()
    print("Overlay preflight, rollback, install, verification and byte-exact reversal passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    args = parser.parse_args()
    test(args.parent.resolve(strict=True), args.source.resolve(strict=True))
