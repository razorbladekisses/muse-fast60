"""Assemble a higher-precision 38e DFlash2 draft from the two local GGUF files."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import struct
import tempfile
from dataclasses import dataclass


COMPACT_HASH = "05d1d3af64961c70d2bd11da692e7a35d0760bf11909d4d60d37c844ee316503"
PREPARED_HASH = "9702613972c227f2d0597b48967190cc1b06d5f1168b7d99a111e95047c1fbfc"
ALIGNMENT = 32
CHUNK = 8 * 1024 * 1024
# GGML type number -> (elements per block, bytes per block).
LAYOUTS = {
    0: (1, 4),     # F32
    8: (32, 34),   # Q8_0
    12: (256, 144),  # Q4_K
    18: (256, 98),   # IQ3_XXS
    22: (256, 82),   # IQ2_S
    30: (1, 2),    # BF16
}
METADATA_SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    kind: int
    offset: int
    index_position: int

    @property
    def size(self):
        elements, storage = LAYOUTS[self.kind]
        if self.shape[0] % elements:
            raise ValueError(f"Invalid row width for {self.name}")
        return math.prod(self.shape) // elements * storage


def aligned(value):
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def read_exact(file, size):
    data = file.read(size)
    if len(data) != size:
        raise ValueError("Truncated GGUF")
    return data


def read_index(file):
    def number(fmt):
        return struct.unpack(fmt, read_exact(file, struct.calcsize(fmt)))[0]

    def string():
        return read_exact(file, number("<Q"))

    def skip(kind, count=1):
        if kind == 8:
            for _ in range(count):
                file.seek(number("<Q"), os.SEEK_CUR)
        elif kind == 9 and count == 1:
            subtype, count = number("<I"), number("<Q")
            if subtype == 9:
                raise ValueError("Unexpected nested GGUF array")
            skip(subtype, count)
        else:
            file.seek(METADATA_SCALAR_BYTES[kind] * count, os.SEEK_CUR)

    if read_exact(file, 4) != b"GGUF" or number("<I") != 3:
        raise ValueError("Expected GGUF version 3, little endian")
    tensor_count, metadata_count = number("<Q"), number("<Q")
    if tensor_count != 81:
        raise ValueError("Unexpected DFlash2 tensor count")
    architecture = None
    for _ in range(metadata_count):
        key = string()
        kind = number("<I")
        if key == b"general.architecture" and kind == 8:
            architecture = string()
        elif key == b"general.alignment" and kind == 4:
            if number("<I") != ALIGNMENT:
                raise ValueError("Unexpected GGUF alignment")
        else:
            skip(kind)
    if architecture != b"dflash":
        raise ValueError("Expected a DFlash2 draft")
    metadata_end = file.tell()

    tensors = []
    cursor = 0
    for _ in range(tensor_count):
        name = string().decode("utf-8")
        shape = tuple(number("<Q") for _ in range(number("<I")))
        type_position = file.tell()
        kind, offset = number("<I"), number("<Q")
        tensor = Tensor(name, shape, kind, offset, type_position)
        if not shape or any(not n for n in shape) or offset != cursor:
            raise ValueError(f"Unexpected layout for {name}")
        cursor += aligned(tensor.size)
        tensors.append(tensor)
    if len({tensor.name for tensor in tensors}) != tensor_count:
        raise ValueError("Duplicate tensor name")
    data_start = aligned(file.tell())
    if file.seek(0, os.SEEK_END) != data_start + cursor:
        raise ValueError("GGUF tensor data size differs from its index")
    file.seek(0)
    return bytearray(read_exact(file, data_start)), metadata_end, tensors


def expected_types(name, preset):
    if re.fullmatch(r"blk\.[0-4]\.(attn|ffn)_conv_proj\.weight", name):
        return 12, 8
    if re.fullmatch(r"blk\.[0-4]\.attn_(q|output)\.weight", name):
        return 18, 12
    if preset == "balanced" and name == "blk.4.ffn_down.weight":
        return 22, 12
    return None


def copy_tensor(source, source_start, tensor, destination):
    source.seek(source_start + tensor.offset)
    remaining = tensor.size
    while remaining:
        data = read_exact(source, min(CHUNK, remaining))
        destination.write(data)
        remaining -= len(data)
    destination.write(bytes(aligned(tensor.size) - tensor.size))


def verify_tensor(source, source_start, original, result, result_start, copied):
    if original.kind != copied.kind or original.size != copied.size:
        raise ValueError(f"Output type or size differs for {original.name}")
    source.seek(source_start + original.offset)
    result.seek(result_start + copied.offset)
    remaining = original.size
    while remaining:
        count = min(CHUNK, remaining)
        if read_exact(source, count) != read_exact(result, count):
            raise ValueError(f"Output data differs for {original.name}")
        remaining -= count


def build(compact, prepared, temp_path, preset):
    compact_header, metadata_end, compact_tensors = read_index(compact)
    prepared_header, prepared_metadata_end, prepared_tensors = read_index(prepared)
    compact_start, prepared_start = len(compact_header), len(prepared_header)
    if metadata_end != prepared_metadata_end or compact_header[:metadata_end] != prepared_header[:metadata_end]:
        raise ValueError("Draft metadata differs")

    sources = []
    bytes_added = 0
    offset = 0
    restored = 0
    for small, large in zip(compact_tensors, prepared_tensors):
        if small.name != large.name or small.shape != large.shape:
            raise ValueError(f"Draft tensor mismatch for {small.name}")
        types = expected_types(small.name, preset)
        if types is not None:
            if (small.kind, large.kind) != types:
                raise ValueError(f"Unexpected source types for {small.name}")
            source, start, tensor = prepared, prepared_start, large
            bytes_added += aligned(large.size) - aligned(small.size)
            restored += 1
        else:
            source, start, tensor = compact, compact_start, small
        sources.append((source, start, tensor))
        struct.pack_into("<IQ", compact_header, small.index_position, tensor.kind, offset)
        offset += aligned(tensor.size)
    if restored != (21 if preset == "balanced" else 20) or not 80 * 2**20 <= bytes_added <= 180 * 2**20:
        raise ValueError("Unexpected number or size of precision changes")

    with temp_path.open("xb") as result:
        result.write(compact_header)
        for source, start, tensor in sources:
            copy_tensor(source, start, tensor, result)

    with temp_path.open("rb") as result:
        verified_header, _, copied_tensors = read_index(result)
        if compact_header != verified_header:
            raise ValueError("Output header differs")
        for (source, start, original), copied in zip(sources, copied_tensors):
            verify_tensor(source, start, original, result, compact_start, copied)
        result.seek(0)
        digest = hashlib.file_digest(result, "sha256").hexdigest()
    return restored, bytes_added, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact", type=Path, help="Existing mixed-IQ2_S draft")
    parser.add_argument("prepared", type=Path, help="Existing prepared Q4_K_M-conv-Q8_0 draft")
    parser.add_argument("output", type=Path, help="New GGUF file")
    parser.add_argument(
        "--preset", choices=("balanced", "attention"), default="balanced",
        help="Both restore the convolution and attention projections. Balanced also restores the last FFN down projection.",
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".gguf" or args.output.exists():
        parser.error("Output must be a new .gguf file")

    with args.compact.open("rb") as compact, args.prepared.open("rb") as prepared:
        for file, expected in ((compact, COMPACT_HASH), (prepared, PREPARED_HASH)):
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                parser.error(f"Unexpected SHA-256 for {file.name}")
            file.seek(0)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            temp_path = Path(tmp) / "draft.gguf"
            restored, bytes_added, digest = build(compact, prepared, temp_path, args.preset)
            os.link(temp_path, args.output)
    print(f"Verified {args.output}")
    print(f"SHA-256 {digest}\n{args.output.stat().st_size} bytes, +{bytes_added / 2**20:.2f} MiB, {restored} tensors restored")


if __name__ == "__main__":
    main()
