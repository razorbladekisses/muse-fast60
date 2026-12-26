"""Optional memory-saving allocation for the full synthetic IQ4_XS classifier.

The 202048 by 6656 classifier alone is about 681 MiB. Its weights can live
in a mapped CUDA buffer during parity checks, with unchanged layout, dispatch,
outputs and dimensions. Use identical allocation on both sides of a comparison.
"""
from pathlib import Path


def prepare(reference: Path, mapped: bool) -> str:
    source = reference.read_text(encoding="utf8")
    if not mapped:
        return source
    start = source.index("void run(const projection &test")
    loc = source.index("    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);", start)
    end = source.index("    ggml_backend_buffer_free(buffer);", loc)
    block = r"""    ggml_backend_buffer_t mapped_head = nullptr;
    if (weight->type == GGML_TYPE_IQ4_XS && weight->ne[0] == 6656 && weight->ne[1] == 202048) {
        auto registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        using mapped_proc = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
        auto get_mapped = reinterpret_cast<mapped_proc>(
            ggml_backend_reg_get_proc_address(registry, "muse_host_kv_type_v1"));
        require(get_mapped != nullptr, "Mapped test allocator is unavailable");
        auto buft = get_mapped(ggml_backend_cuda_buffer_type(0));
        require(buft != nullptr, "Device lacks mapped test buffers");
        mapped_head = ggml_backend_buft_alloc_buffer_n(buft, &weight, 1);
        require(mapped_head && weight->data, "Mapped classifier allocation failed");
        ggml_backend_buffer_set_usage(mapped_head, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
"""
    return (source[:loc] + block + source[loc:end] +
            "    if (mapped_head) ggml_backend_buffer_free(mapped_head);\n" + source[end:])
