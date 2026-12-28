"""Deterministic tests for activation-weighted draft conversion."""

import argparse
import ctypes
from io import BytesIO
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "38k-next"))
import calibrate_draft as draft


def gguf(tensors, *, alignment=64, metadata=None):
    fields = {"general.alignment": (draft.U32, alignment)}
    fields.update(metadata or {})
    out = BytesIO()
    out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields)))
    for key, (kind, value) in fields.items():
        draft.write_string(out, key)
        out.write(struct.pack("<I", kind))
        if kind == draft.STRING:
            draft.write_string(out, value)
        elif kind == draft.ARRAY:
            dtype, data = value
            out.write(struct.pack("<IQ" + draft.KV_FORMAT[dtype] * len(data), dtype, len(data), *data))
        else:
            out.write(struct.pack("<" + draft.KV_FORMAT[kind], value))
    offset = 0
    for name, dims, kind, data in tensors:
        assert draft.row_size(kind, dims[0]) * math.prod(dims[1:]) == len(data)
        draft.write_string(out, name)
        out.write(struct.pack("<I" + "Q" * len(dims) + "IQ", len(dims), *dims, kind, offset))
        offset = draft.align(offset + len(data), alignment)
    out.write(b"\0" * (-out.tell() % alignment))
    for _, _, _, data in tensors:
        out.write(data)
        out.write(b"\0" * (-len(data) % alignment))
    out.seek(0)
    return out


def legacy(name, values, samples):
    key = name.encode("utf-8")
    return struct.pack("<ii", 1, len(key)) + key + struct.pack("<ii", samples, len(values)) + struct.pack(
        "<" + "f" * len(values), *values,
    )


def float_bytes(values):
    return struct.pack("<" + "f" * len(values), *values)


class DraftCalibrationTests(unittest.TestCase):
    matrix: Path
    quant: draft.Quantizer

    @classmethod
    def setUpClass(cls):
        cls.quant = draft.Quantizer(GGML_BASE)

    def test_normalization(self):
        weights = draft.normalized_importance((9.0, 1.0, 0.0), 2, "fixture")
        self.assertAlmostEqual(weights[0] / weights[1], 9.0)
        self.assertGreater(weights[2], 0.0)
        for values, count in [((0.0, 0.0), 7), ((1.0, -1.0), 2), ((math.nan, 1.0), 2), ((1.0,), 0)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                draft.normalized_importance(values, count, "invalid")

    def test_legacy_and_gguf_imatrix(self):
        name = "blk.0.ffn_up.weight"
        values = [1.0, 9.0, 0.0, 32.0] * 64
        size = len(values)
        binary = legacy(name, values, 512)
        together = gguf([
            (name + ".in_sum2", (size,), draft.F32, float_bytes(values)),
            (name + ".counts", (1,), draft.F32, float_bytes([512.0])),
        ]).getvalue()
        with tempfile.TemporaryDirectory(dir=TEMP) as dirname:
            path = Path(dirname) / "fixture.imatrix"
            path.write_bytes(binary)
            expected = draft.load_importance(path, {name: size})[name]
            path.write_bytes(together)
            self.assertEqual(draft.load_importance(path, {name: size})[name], expected)
            path.write_bytes(binary[:-4])
            with self.assertRaises(ValueError):
                draft.load_importance(path, {name: size})
            path.write_bytes(binary)
            with self.assertRaisesRegex(ValueError, "width differs"):
                draft.load_importance(path, {name: size + 1})
            with self.assertRaisesRegex(ValueError, "Missing draft activation statistics"):
                draft.load_importance(path, {"another": size})
            path.write_bytes(struct.pack("<i", 2) + binary[4:] * 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                draft.load_importance(path, {name: size})

    def test_gguf_rewrite_and_real_weighted_quantization(self):
        weight = "blk.0.ffn_up.weight"
        protected = "selector_predecessor.weight"
        cols, rows = 256, 5
        rng = random.Random(7)
        values = [rng.uniform(-1.0, 1.0) for _ in range(cols * rows)]
        protected_data = bytes.fromhex("804000c0")
        src = gguf([
            (weight, (cols, rows), draft.F32, float_bytes(values)),
            (protected, (2, 1), draft.BF16, protected_data),
        ])
        index = draft.read_index(src, {})
        importance = draft.normalized_importance([64.0 if j % 8 == 0 else 1.0 for j in range(cols)], 512, weight)
        out = BytesIO()
        specs = {weight: ((cols, rows), draft.IQ2_XS), protected: ((2, 1), None)}
        draft.build(src, out, index, self.quant, {weight: importance}, 2, specs=specs)
        result = draft.read_index(out, {draft.MARKER, 'general.file_type'})
        self.assertEqual(result.metadata[draft.MARKER], (draft.STRING, draft.CALIBRATION_METHOD))
        self.assertEqual(result.metadata['general.file_type'], (draft.U32, draft.FTYPE_IQ2_XS))
        self.assertEqual(result.tensors[weight].kind, draft.IQ2_XS)
        t = result.tensors[protected]
        out.seek(result.data_start + t.offset)
        self.assertEqual(out.read(t.size), protected_data)

        t = result.tensors[weight]
        out.seek(result.data_start + t.offset)
        weighted = out.read(t.size)
        equal = (ctypes.c_float * cols)(*([1.0] * cols))
        uniform = self.quant.chunk(draft.F32, draft.IQ2_XS, cols, rows, float_bytes(values), equal)
        self.assertNotEqual(weighted, uniform)
        decode = self.quant.bind("dequantize_row_iq2_xs", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64], None)

        def weighted_sse(data):
            floats = (ctypes.c_float * (cols * rows))()
            decode(data, floats, len(floats))
            return math.fsum(importance[i % cols] * (values[i] - floats[i]) ** 2 for i in range(len(values)))

        self.assertLess(weighted_sse(weighted), weighted_sse(uniform))
        with self.assertRaisesRegex(ValueError, "requires per-column"):
            self.quant.chunk(draft.F32, draft.IQ2_XS, cols, rows, float_bytes(values), None)

    def test_validated_checkpoint_abi_guard(self):
        spec = {"blk.0.ffn_up.weight": ((256, 1), draft.IQ2_XS)}
        meta = dict(draft.MODEL_METADATA)
        meta[draft.MARKER] = (draft.STRING, draft.CALIBRATION_METHOD)
        meta["general.file_type"] = (draft.U32, draft.FTYPE_IQ2_XS)
        blob = ("blk.0.ffn_up.weight", (256, 1), draft.IQ2_XS, bytes(74))
        with tempfile.TemporaryDirectory(dir=TEMP) as dirname, patch.object(draft, "EXPECTED", spec):
            path = Path(dirname) / "layout.gguf"
            path.write_bytes(gguf([blob], metadata=meta).getvalue())
            self.assertEqual(draft.validate_calibrated_draft(path)[draft.MARKER], meta[draft.MARKER])
            meta["dflash.block_count"] = (draft.U32, 7)
            path.write_bytes(gguf([blob], metadata=meta).getvalue())
            with self.assertRaisesRegex(ValueError, "Expected Muse 1.5"):
                draft.validate_calibrated_draft(path)
            meta["dflash.block_count"] = (draft.U32, 5)
            path.write_bytes(gguf([blob], metadata=meta).getvalue()[:-1])
            with self.assertRaisesRegex(ValueError, "Unexpected bytes after"):
                draft.validate_calibrated_draft(path)
            meta.pop(draft.MARKER)
            path.write_bytes(gguf([blob], metadata=meta).getvalue())
            with self.assertRaisesRegex(ValueError, "Expected a 38k-next"):
                draft.validate_calibrated_draft(path)

    def test_qat86_preserved_projection_guard(self):
        # Eight identical Q4_K scale/minimum pairs, including the high bits.
        block = bytearray(144)
        block[4:16] = bytes([36 | 128] * 4 + [63 | 192] * 4 + [4 | 240] * 4)
        self.assertTrue(draft.uniform_q4_scales(block))
        block[9] ^= 1
        self.assertFalse(draft.uniform_q4_scales(block))
        with self.assertRaisesRegex(ValueError, "Nonuniform Q4_K"):
            draft.copy_tensor(BytesIO(block), BytesIO(), draft.Tensor("fc.weight", (256, 1), draft.Q4_K, 0))

    def test_calibrated_file_rejects_invalid_qat86_before_launch(self):
        spec = {"fc.weight": ((256, 1), None)}
        meta = dict(draft.MODEL_METADATA)
        meta[draft.MARKER] = (draft.STRING, draft.CALIBRATION_METHOD)
        meta["general.file_type"] = (draft.U32, draft.FTYPE_IQ2_XS)
        with tempfile.TemporaryDirectory(dir=TEMP) as td, patch.object(draft, "EXPECTED", spec):
            path = Path(td) / "projection.gguf"
            raw = bytearray(144)
            for valid in (True, False):
                raw[9] = 0 if valid else 1
                blob = ("fc.weight", (256, 1), draft.Q4_K, bytes(raw))
                path.write_bytes(gguf([blob], metadata=meta).getvalue())
                if valid:
                    self.assertEqual(draft.validate_calibrated_draft(path)[draft.MARKER], meta[draft.MARKER])
                else:
                    with self.assertRaisesRegex(ValueError, "Nonuniform Q4_K"):
                        draft.validate_calibrated_draft(path)
        self.assertFalse(draft.uniform_q4_scales(bytes(143)))

    def test_collector_output_matches_converter(self):
        self.assertEqual(draft.load_importance(self.matrix).keys(), draft.IMPORTANCE_COLS.keys())
        importance = draft.load_importance(self.matrix)["blk.0.ffn_gate.weight"]
        self.assertAlmostEqual(importance[0] / importance[1], 4.0, places=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ggml-base", type=Path, required=True)
    parser.add_argument("--temp", type=Path, required=True)
    parser.add_argument("--collector-fixture", type=Path, required=True)
    args, unittest_options = parser.parse_known_args()
    GGML_BASE, TEMP = args.ggml_base, args.temp
    DraftCalibrationTests.matrix = args.collector_fixture
    unittest.main(argv=[sys.argv[0], *unittest_options])

