"""Convert the Muse 1.5 DFlash2 draft using measured activation importance."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
from typing import BinaryIO


F32, F16, Q8_0, Q4_K, IQ2_XS, IQ3_XXS, IQ2_S, BF16 = (0, 1, 8, 12, 17, 18, 22, 30)
Q2_K, Q3_K, IQ2_XXS, IQ1_S, IQ3_S, IQ4_XS, IQ1_M, Q2_0 = (10, 11, 16, 19, 21, 23, 29, 42)
# GGUF type IDs and sizes in the pinned ggml.h and ggml-common.h. The target
# parser shares this table. The converter has a separate draft type allowlist.
ROW_FORMAT = {
    Q2_K: (256, 84), Q3_K: (256, 110), IQ2_XXS: (256, 66), IQ1_S: (256, 50),
    IQ3_S: (256, 110), IQ4_XS: (256, 136), IQ1_M: (256, 56), Q2_0: (64, 18),
    F32: (1, 4), F16: (1, 2), Q8_0: (32, 34), Q4_K: (256, 144),
    IQ2_XS: (256, 74), IQ3_XXS: (256, 98), IQ2_S: (256, 82), BF16: (1, 2),
}

U32, I32, STRING, ARRAY, BOOL = 4, 5, 8, 9, 7
KV_FORMAT = {0: "B", 1: "b", 2: "H", 3: "h", U32: "I", I32: "i", 6: "f", BOOL: "?", 10: "Q", 11: "q", 12: "d"}
MARKER = "muse.dflash.activation_calibration"
CALIBRATION_METHOD = "iq2_xs.input_mean_square.v1"
FTYPE_IQ2_XS = 20
MAX_HEADER = 64 << 20
MAX_IMPORTANCE = 64 << 20

MODEL_METADATA = {
    "general.architecture": (STRING, "dflash"),
    "dflash.block_count": (U32, 5),
    "dflash.embedding_length": (U32, 6656),
    "dflash.feed_forward_length": (U32, 19968),
    "dflash.block_size": (U32, 16),
    "dflash.conv_kernel_size": (U32, 2),
    "dflash.conv_group_size": (U32, 16),
    "dflash.selector_rank": (U32, 256),
    "dflash.selector_top_k": (U32, 16),
    "dflash.target_layers": (ARRAY, (I32, (2, 14, 26, 38, 50))),
}


def expected_tensors():
    specs = {
        "enc.output_norm.weight": ((6656,), None),
        "output_norm.weight": ((6656,), None),
        "fc.weight": ((33280, 6656), None),
        "selector_hidden.weight": ((6656, 256), None),
        "selector_predecessor.weight": ((256, 202048), None),
        "selector_successor.weight": ((256, 202048), None),
    }
    layer = {
        "attn_conv_base": ((6656, 2, 2), None),
        "attn_conv_proj.weight": ((6656, 1664), Q4_K),
        "attn_k.weight": ((6656, 1024), None),
        "attn_k_norm.weight": ((128,), None),
        "attn_norm.weight": ((6656,), None),
        "attn_output.weight": ((4096, 6656), IQ3_XXS),
        "attn_q.weight": ((6656, 4096), IQ3_XXS),
        "attn_q_norm.weight": ((128,), None),
        "attn_v.weight": ((6656, 1024), None),
        "ffn_conv_base": ((6656, 2, 2), None),
        "ffn_conv_proj.weight": ((6656, 1664), Q4_K),
        "ffn_down.weight": ((19968, 6656), IQ2_XS),
        "ffn_gate.weight": ((6656, 19968), IQ2_XS),
        "ffn_norm.weight": ((6656,), None),
        "ffn_up.weight": ((6656, 19968), IQ2_XS),
    }
    specs.update((f"blk.{index}.{name}", spec) for index in range(5) for name, spec in layer.items())
    return specs


EXPECTED = expected_tensors()
IMPORTANCE_COLS = {name: dims[0] for name, (dims, typ) in EXPECTED.items() if typ == IQ2_XS}


def read_exact(fp: BinaryIO, size: int) -> bytes:
    data = fp.read(size)
    if len(data) != size:
        raise ValueError("Unexpected end of file")
    return data


def align(offset, alignment):
    return (offset + alignment - 1) // alignment * alignment


def row_size(kind, columns):
    if kind not in ROW_FORMAT:
        raise ValueError(f"Unsupported GGML type {kind}")
    block, size = ROW_FORMAT[kind]
    if columns <= 0 or columns % block:
        raise ValueError(f"Type {kind} cannot store a row of {columns} values")
    return columns // block * size


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple[int, ...]
    kind: int
    offset: int

    @property
    def rows(self):
        return math.prod(self.dims[1:])

    @property
    def size(self):
        return row_size(self.kind, self.dims[0]) * self.rows


@dataclass(frozen=True)
class Index:
    metadata: dict
    metadata_offsets: dict[str, int]
    tensors: dict[str, Tensor]
    data_start: int
    alignment: int
    metadata_end: int
    file_size: int


class BoundedReader:
    def __init__(self, fp, limit):
        self.fp = fp
        self.limit = limit

    def read(self, size):
        if size < 0 or size > self.limit - self.fp.tell():
            raise ValueError("Invalid data length")
        return read_exact(self.fp, size)

    def skip(self, size):
        if size < 0 or size > self.limit - self.fp.tell():
            raise ValueError("Invalid data length")
        self.fp.seek(size, os.SEEK_CUR)

    def unpack(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))

    def string(self, max_size=1 << 20):
        size, = self.unpack("Q")
        if size > max_size:
            raise ValueError("GGUF string exceeds allowed length")
        return self.read(size).decode("utf-8")

    def value(self, typ, keep):
        if typ == STRING:
            if keep:
                return self.string()
            size, = self.unpack("Q")
            return self.skip(size)
        if typ == ARRAY:
            inner, count = self.unpack("IQ")
            if count > 2_000_000 or inner not in {*KV_FORMAT, STRING}:
                raise ValueError("Invalid GGUF array")
            if keep and count > 16:
                raise ValueError("Invalid metadata field length")
            if keep:
                return (inner, tuple(self.value(inner, True) for _ in range(count)))
            if inner != STRING:
                return self.skip(count * struct.calcsize("<" + KV_FORMAT[inner]))
            # Tokenizer string arrays can contain hundreds of thousands of entries.
            for _ in range(count):
                self.value(STRING, False)
            return None
        if typ not in KV_FORMAT:
            raise ValueError(f"Unsupported metadata type {typ}")
        fmt = KV_FORMAT[typ]
        if keep:
            return self.unpack(fmt)[0]
        return self.skip(struct.calcsize("<" + fmt))


def read_index(fp, fields):
    file_size = fp.seek(0, os.SEEK_END)
    fp.seek(0)
    r = BoundedReader(fp, min(file_size, MAX_HEADER))
    if r.read(4) != b"GGUF" or r.unpack("I") != (3,):
        raise ValueError("Expected a little-endian GGUF version 3 file")
    tensor_count, kv_count = r.unpack("QQ")
    if not 0 < tensor_count <= 32_768 or kv_count > 4096:
        raise ValueError("Unexpected GGUF table size")
    metadata = {}
    metadata_offsets = {}
    names = set()
    for _ in range(kv_count):
        key = r.string(4096)
        if not key or key in names:
            raise ValueError(f"Invalid or duplicate GGUF key {key!r}")
        names.add(key)
        kind, = r.unpack("I")
        keep = key in fields or key == "general.alignment"
        location = fp.tell()
        value = r.value(kind, keep)
        if keep:
            metadata[key] = (kind, value)
            metadata_offsets[key] = location
    metadata_end = fp.tell()
    group = metadata.get("general.alignment", (U32, 32))
    if group[0] != U32 or not (8 <= group[1] <= 4096 and group[1] & (group[1] - 1) == 0):
        raise ValueError("Unsupported GGUF alignment")
    alignment = group[1]
    tensors = {}
    for _ in range(tensor_count):
        name = r.string(63)
        ndims, = r.unpack("I")
        if not name or name in tensors or not 1 <= ndims <= 4:
            raise ValueError(f"Invalid or duplicate GGUF tensor {name!r}")
        dims = r.unpack("Q" * ndims)
        typ, offset = r.unpack("IQ")
        if any(not 0 < d <= 1 << 28 for d in dims) or offset % alignment:
            raise ValueError(f"Invalid tensor layout for {name}")
        tensors[name] = Tensor(name, dims, typ, offset)
    data_start = align(fp.tell(), alignment)
    last = 0
    for t in tensors.values():
        if t.offset != last or t.size + t.offset > file_size - data_start:
            raise ValueError(f"Noncontiguous or truncated tensor {t.name}")
        last = align(t.offset + t.size, alignment)
    if data_start + last != file_size:
        raise ValueError("Unexpected bytes after the tensor data")
    return Index(metadata, metadata_offsets, tensors, data_start, alignment, metadata_end, file_size)


def read_draft(fp, *, calibrated):
    index = read_index(fp, {*MODEL_METADATA, "general.quantization_version", "general.file_type", MARKER})
    for key, pair in MODEL_METADATA.items():
        if index.metadata.get(key) != pair:
            raise ValueError(f"Expected Muse 1.5 DFlash2 metadata {key}")
    if index.metadata.get("general.quantization_version", (U32, 2)) != (U32, 2):
        raise ValueError("Expected GGML quantization version 2")
    if index.metadata.get("general.file_type", (U32, 0))[0] != U32:
        raise ValueError("Invalid DFlash2 file type field")
    if calibrated and (index.metadata.get(MARKER) != (STRING, CALIBRATION_METHOD) or
                       index.metadata.get("general.file_type") != (U32, FTYPE_IQ2_XS)):
        raise ValueError("Expected a 38k-next activation-calibrated draft")
    if not calibrated and MARKER in index.metadata:
        raise ValueError("Choose the original DFlash2 assistant as the conversion source")
    if set(index.tensors) != EXPECTED.keys():
        raise ValueError("Unexpected DFlash2 tensor roster")
    for name, (dims, target) in EXPECTED.items():
        info = index.tensors[name]
        if info.dims != dims:
            raise ValueError(f"Unexpected DFlash2 shape for {name}")
        if name.startswith("selector_"):
            allowed = (BF16,)
        elif name.endswith(("_norm.weight", "_conv_base")) or name == "output_norm.weight":
            allowed = (F32,)
        elif calibrated and target is not None:
            allowed = (target,)
        else:
            allowed = (F32, F16, Q8_0, Q4_K, BF16)
            if target == IQ3_XXS:
                allowed = (*allowed, IQ3_XXS)
        if info.kind not in allowed:
            raise ValueError(f"Unsupported source type {info.kind} for {name}")
    return index


def validate_calibrated_draft(path):
    """Check metadata, layout and the scale invariant used by the QAT86 loader."""
    try:
        with Path(path).open("rb") as fp:
            index = read_draft(fp, calibrated=True)
            # A Q4_K type tag alone does not guarantee the repeated scale/minimum
            # required by QAT86. Also check third-party or restored artifacts.
            for tensor in index.tensors.values():
                if tensor.kind == Q4_K and tensor.name in QAT_PROJECTIONS:
                    fp.seek(index.data_start + tensor.offset)
                    for _ in checked_chunks(fp, tensor):
                        pass
    except (UnicodeError, struct.error) as exc:
        raise ValueError("Malformed calibrated GGUF") from exc
    return index.metadata


def normalized_importance(values, samples, name):
    if samples < 1 or not math.isfinite(samples):
        raise ValueError(f"Missing activation observations for {name}")
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError(f"Invalid activation sums for {name}")
    total = math.fsum(values)
    if total <= 0:
        raise ValueError(f"Zero activation energy for {name}")
    # A common multiplier does not change weighted code selection. Keep a
    # positive floor for inactive columns, since the native solver divides by
    # weighted sums, and bound influence from outliers in narrow samples.
    scale = len(values) / total
    return tuple(max(1e-4, min(256.0, value * scale)) for value in values)


def read_legacy_importance(fp, size, columns):
    r = BoundedReader(fp, size)
    entries, = r.unpack("i")
    if not 0 < entries <= 1024:
        raise ValueError("Unexpected importance matrix entry count")
    observed = {}
    for _ in range(entries):
        length, = r.unpack("i")
        if not 0 < length <= 127:
            raise ValueError("Invalid importance tensor name")
        name = r.read(length).decode("utf-8")
        samples, width = r.unpack("ii")
        if not 0 < width <= 1 << 20 or name in observed:
            raise ValueError(f"Invalid or duplicate importance entry {name}")
        if name in columns:
            if width != columns[name]:
                raise ValueError(f"Activation width differs for {name}")
            observed[name] = normalized_importance(r.unpack("f" * width), samples, name)
        else:
            r.skip(width * 4)
            observed[name] = None
    # Old llama-imatrix writers may append (chunk count, dataset).
    if fp.tell() < size:
        chunks, length = r.unpack("ii")
        if chunks < 0 or not 0 <= length <= 1 << 20:
            raise ValueError("Malformed importance matrix trailer")
        r.skip(length)
    if fp.tell() != size:
        raise ValueError("Unexpected importance matrix trailer")
    return observed


def read_gguf_importance(fp, columns):
    index = read_index(fp, {})
    observed = {}
    for tensor in index.tensors.values():
        if not tensor.name.endswith(".in_sum2"):
            continue
        name = tensor.name.removesuffix(".in_sum2")
        observed[name] = None
        if name not in columns:
            continue
        count = index.tensors.get(name + ".counts")
        width = columns[name]
        if (tensor.kind != F32 or tensor.dims not in ((width,), (width, 1)) or count is None
                or count.kind != F32 or math.prod(count.dims) != 1):
            raise ValueError(f"Invalid sums or counts for {name}")
        fp.seek(index.data_start + count.offset)
        samples, = struct.unpack("<f", read_exact(fp, 4))
        fp.seek(index.data_start + tensor.offset)
        values = struct.unpack("<" + "f" * width, read_exact(fp, width * 4))
        observed[name] = normalized_importance(values, samples, name)
    return observed


def load_importance(path, columns=IMPORTANCE_COLS):
    with Path(path).open("rb") as fp:
        size = fp.seek(0, os.SEEK_END)
        if not 4 <= size <= MAX_IMPORTANCE:
            raise ValueError("Importance matrix has an invalid file size")
        fp.seek(0)
        magic = read_exact(fp, 4)
        fp.seek(0)
        observed = read_gguf_importance(fp, columns) if magic == b"GGUF" else read_legacy_importance(fp, size, columns)
    if columns is IMPORTANCE_COLS and any(name.startswith("blk.") and not name.startswith(
            ("blk.0.", "blk.1.", "blk.2.", "blk.3.", "blk.4.")) for name in observed):
        raise ValueError("Use importance statistics collected from the five-layer DFlash2 draft")
    missing = set(columns).difference(observed)
    if missing:
        raise ValueError("Missing draft activation statistics for " + ", ".join(sorted(missing)))
    return {name: observed[name] for name in columns}


class Quantizer:
    def __init__(self, path):
        lib = Path(path).resolve(strict=True)
        if os.name == "nt":
            with os.add_dll_directory(str(lib.parent)):
                self.dll = ctypes.CDLL(str(lib))
        else:
            self.dll = ctypes.CDLL(str(lib))
        ptr, integer, long = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        self.quantize = self.bind("ggml_quantize_chunk", [integer, ptr, ptr, long, long, long, ptr], ctypes.c_size_t)
        self.validate = self.bind("ggml_validate_row_data", [integer, ptr, ctypes.c_size_t], ctypes.c_bool)
        self.initialize = self.bind("ggml_quantize_init", [integer], None)
        self.dequantize = {
            F16: self.bind("ggml_fp16_to_fp32_row", [ptr, ptr, long], None),
            BF16: self.bind("ggml_bf16_to_fp32_row", [ptr, ptr, long], None),
            Q8_0: self.bind("dequantize_row_q8_0", [ptr, ptr, long], None),
            Q4_K: self.bind("dequantize_row_q4_K", [ptr, ptr, long], None),
        }
        native_row_size = self.bind("ggml_row_size", [integer, long], ctypes.c_size_t)
        for kind in ROW_FORMAT:
            if native_row_size(kind, 256) != row_size(kind, 256):
                raise ValueError("ggml-base library uses different quantization layouts")

    def bind(self, name, arguments, result):
        func = getattr(self.dll, name)
        func.argtypes, func.restype = arguments, result
        return func

    def chunk(self, src, dst, cols, rows, data, importance):
        if cols <= 0 or not 0 < rows <= 192 or len(data) != row_size(src, cols) * rows:
            raise ValueError("Invalid quantization chunk shape")
        if dst == IQ2_XS and (importance is None or len(importance) != cols):
            raise ValueError("IQ2_XS requires per-column activation importance")
        if not self.validate(src, data, len(data)):
            raise ValueError("Invalid GGML source weights")
        values = (ctypes.c_float * (cols * rows))()
        if src == F32:
            ctypes.memmove(values, data, len(data))
        else:
            self.dequantize[src](data, values, len(values))
        # Some finite BF16 inputs overflow the native codebook search's square.
        if any(not math.isfinite(v) or abs(v) > 65504.0 for v in values):
            raise ValueError("Weights exceed the finite range of the GGML quantizer")
        size = row_size(dst, cols) * rows
        result = (ctypes.c_byte * size)()
        if self.quantize(dst, values, result, 0, rows, cols, importance) != size or not self.validate(dst, result, size):
            raise ValueError("Native quantizer returned invalid tensor data")
        return bytes(result)


def write_string(out, value):
    data = value.encode("utf-8")
    out.write(struct.pack("<Q", len(data)))
    out.write(data)


def plan_output(index, specs):
    planned = []
    offset = 0
    for t in sorted(index.tensors.values(), key=lambda t: t.offset):
        dest = Tensor(t.name, t.dims, t.kind if specs[t.name][1] is None else specs[t.name][1], offset)
        planned.append((t, dest))
        offset = align(offset + dest.size, index.alignment)
    return planned


def write_header(source, out, index, planned):
    source.seek(0)
    metadata = bytearray(read_exact(source, index.metadata_end))
    kv_count, = struct.unpack_from("<Q", metadata, 16)
    additions = {"general.file_type": FTYPE_IQ2_XS, "general.quantization_version": 2}
    for key, value in tuple(additions.items()):
        if key in index.metadata_offsets:
            struct.pack_into("<I", metadata, index.metadata_offsets[key], value)
            del additions[key]
    struct.pack_into("<Q", metadata, 16, kv_count + len(additions) + 1)
    out.write(metadata)
    for key, value in additions.items():
        write_string(out, key)
        out.write(struct.pack("<II", U32, value))
    write_string(out, MARKER)
    out.write(struct.pack("<I", STRING))
    write_string(out, CALIBRATION_METHOD)
    for _, t in planned:
        write_string(out, t.name)
        out.write(struct.pack("<I" + "Q" * len(t.dims) + "IQ", len(t.dims), *t.dims, t.kind, t.offset))
    out.write(b"\0" * (-out.tell() % index.alignment))
    return out.tell()


QAT_PROJECTIONS = {
    "fc.weight",
    *(f"blk.{i}.attn_{piece}.weight" for i in range(5) for piece in ("k", "v")),
}


def uniform_q4_scales(data):
    """Packed QAT86 requires one scale and minimum repeated across the block."""
    if not data or len(data) % ROW_FORMAT[Q4_K][1]:
        return False
    scale_ones = b"\x01" * 8 + b"\x11" * 4
    for block in range(0, len(data), ROW_FORMAT[Q4_K][1]):
        scales = data[block + 4:block + 16]
        if scales == scale_ones:
            continue
        scale, minimum = scales[0] & 63, scales[4] & 63
        lo = (scale & 15) | (minimum & 15) << 4
        hi_scale = scale | (scale >> 4) << 6
        hi_minimum = minimum | (minimum >> 4) << 6
        if scales != bytes((hi_scale,)) * 4 + bytes((hi_minimum,)) * 4 + bytes((lo,)) * 4:
            return False
    return True


def checked_chunks(source, tensor):
    size = tensor.size
    check_qat = tensor.kind == Q4_K and tensor.name in QAT_PROJECTIONS
    chunk = ROW_FORMAT[Q4_K][1] * 32768 if check_qat else 4 << 20
    while size:
        block = read_exact(source, min(size, chunk))
        if check_qat and not uniform_q4_scales(block):
            raise ValueError(f"Nonuniform Q4_K blocks are incompatible with the DFlash fast path in {tensor.name}")
        yield block
        size -= len(block)


def copy_tensor(source, out, tensor):
    for block in checked_chunks(source, tensor):
        out.write(block)


def quantize_tensor(source, out, src, dst, quant, importance, pool, workers):
    cols = src.dims[0]
    step = 64 if cols >= 10_000 else 192
    source_row = row_size(src.kind, cols)
    native_weights = (ctypes.c_float * cols)(*importance) if importance is not None else None
    pending = deque()
    for pos in range(0, src.rows, step):
        rows = min(src.rows - pos, step)
        data = read_exact(source, source_row * rows)
        pending.append(pool.submit(quant.chunk, src.kind, dst.kind, cols, rows, data, native_weights))
        if len(pending) >= workers:
            out.write(pending.popleft().result())
    for result in pending:
        out.write(result.result())


def build(source, out, index, quant, importance, workers, *, specs=EXPECTED):
    plan = plan_output(index, specs)
    start = write_header(source, out, index, plan)
    for typ in {dst.kind for src, dst in plan if src.kind != dst.kind}:
        quant.initialize(typ)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for src, dst in plan:
            source.seek(index.data_start + src.offset)
            if src.kind == dst.kind:
                copy_tensor(source, out, src)
            else:
                quantize_tensor(source, out, src, dst, quant, importance.get(src.name), pool, workers)
                print(f"{src.name}  {src.kind} -> {dst.kind}", flush=True)
            if start + dst.offset + dst.size != out.tell():
                raise RuntimeError(f"Output tensor size mismatch for {dst.name}")
            out.write(b"\0" * (-dst.size % index.alignment))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ggml-base", type=Path, default=os.environ.get("MUSE_GGML_BASE"),
                        help="Path to the matching ggml-base shared library")
    parser.add_argument("--imatrix", type=Path, required=True,
                        help="DFlash2 importance matrix, legacy binary or GGUF")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("source", type=Path, help="Original or prepared Muse 1.5 DFlash2 assistant GGUF")
    parser.add_argument("output", type=Path, help="New GGUF path")
    args = parser.parse_args(argv)
    if args.ggml_base is None or not 1 <= args.workers <= 16:
        parser.error("Supply --ggml-base and choose 1 to 16 workers")
    try:
        output = args.output.absolute()
        if output.suffix.lower() != ".gguf" or os.path.lexists(output):
            raise ValueError("Choose a fresh .gguf output path")
        importance = load_importance(args.imatrix)
        with args.source.open("rb") as source:
            index = read_draft(source, calibrated=False)
            quant = Quantizer(args.ggml_base)
            with tempfile.TemporaryDirectory(prefix=".muse-draft-", dir=output.parent) as directory:
                staging = Path(directory) / "draft.gguf"
                with staging.open("xb") as out:
                    build(source, out, index, quant, importance, args.workers)
                validate_calibrated_draft(staging)
                if os.name == "nt":
                    staging.rename(output)
                else:
                    os.link(staging, output)
        print(f"Calibrated draft saved to {output}")
        return 0
    except (OSError, ValueError, AttributeError, RuntimeError, struct.error) as exc:
        print(f"Draft conversion failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

