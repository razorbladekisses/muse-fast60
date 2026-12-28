"""Check the live kernel assumptions against GGUF indexes without reading weights."""
from pathlib import Path
import calibrate_draft as gguf

TARGET_METADATA = {
    "general.architecture": (gguf.STRING, "muse-glimmer"),
    "muse-glimmer.block_count": (gguf.U32, 52),
    "muse-glimmer.embedding_length": (gguf.U32, 6656),
    "muse-glimmer.feed_forward_length": (gguf.U32, 19968),
    "muse-glimmer.attention.head_count": (gguf.U32, 32),
    "muse-glimmer.attention.head_count_kv": (gguf.U32, 2),
    "muse-glimmer.attention.sliding_window": (gguf.U32, 2048),
}
NATIVE = {gguf.Q2_0, gguf.Q2_K, gguf.Q3_K, gguf.IQ1_S, gguf.IQ1_M,
          gguf.IQ2_XXS, gguf.IQ2_XS, gguf.IQ4_XS}
PROJECTION = NATIVE | {gguf.IQ2_S, gguf.IQ3_XXS, gguf.IQ3_S, gguf.Q4_K}


def target_shapes():
    yield "token_embd.weight", (6656, 202048), {gguf.BF16}
    yield "output.weight", (6656, 202048), {gguf.IQ4_XS}
    yield "output_norm.weight", (6656,), {gguf.F32}
    for layer in range(52):
        prefix = f"blk.{layer}."
        for name in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
            yield prefix + name + ".weight", (6656,), {gguf.F32}
        for name in ("attn_k_norm", "attn_q_norm"):
            yield prefix + name + ".weight", (128,), {gguf.F32}
        for name in ("attn_k", "attn_v"):
            yield prefix + name + ".weight", (6656, 256), {gguf.Q8_0}
        for name in ("attn_q", "attn_gate"):
            yield prefix + name + ".weight", (6656, 4096), PROJECTION
        yield prefix + "attn_output.weight", (4096, 6656), PROJECTION
        for name in ("ffn_gate", "ffn_up"):
            yield prefix + name + ".weight", (6656, 19968), PROJECTION
        yield prefix + "ffn_down.weight", (19968, 6656), PROJECTION


def draft_shapes():
    for name, (dims, conversion) in gguf.EXPECTED.items():
        if name.startswith("selector_"):
            kind = gguf.BF16
        elif name.endswith(("_norm.weight", "_conv_base")):
            kind = gguf.F32
        elif conversion == gguf.IQ2_XS:
            kind = gguf.IQ2_S
        elif conversion == gguf.IQ3_XXS:
            kind = gguf.IQ3_XXS
        else:
            kind = gguf.Q4_K
        yield name, dims, {kind}


def validate_index(index, *, target):
    required = TARGET_METADATA if target else gguf.MODEL_METADATA
    for key, expected in required.items():
        if index.metadata.get(key) != expected:
            raise ValueError(f"Incompatible 38k-next metadata field {key}")
    seen = set()
    native = 0
    for name, dims, kinds in target_shapes() if target else draft_shapes():
        tensor = index.tensors.get(name)
        if tensor is None or tensor.dims != dims or tensor.kind not in kinds:
            raise ValueError(f"Incompatible 38k-next tensor {name}")
        if target and name.startswith("blk.") and tensor.kind in NATIVE:
            native += 1
        seen.add(name)
    if seen != index.tensors.keys():
        raise ValueError("Unexpected tensors in 38k-next GGUF")
    result = {"tensors": len(seen), "header_bytes": index.data_start}
    if target:
        # Count only matching shapes and types, independent of live GPU placement.
        result["repack_candidates"] = native
    return result


def inspect_model(path, *, target):
    with Path(path).open("rb") as fp:
        index = gguf.read_index(fp, TARGET_METADATA if target else gguf.MODEL_METADATA)
        return validate_index(index, target=target)
