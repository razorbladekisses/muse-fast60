#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static bool cache_used = false;
static bool cache_hit = false;

static void log_message(ggml_log_level, const char * text, void *) {
    if (std::strstr(text, "Muse 38g historical GPU page cache active")) cache_used = true;
    if (std::strstr(text, "Muse 38g historical GPU page cache validation found")) cache_hit = true;
    std::fputs(text, stderr);
}

int main(int argc, char **) {
    ggml_log_set(log_message, nullptr);
    static constexpr int width = 128, rows = 65792, queries = 2, heads = 32;
    static constexpr int kv_heads = 2, page_rows = 256, cold_row = 17*page_rows;
    constexpr auto dtype = GGML_TYPE_Q4_0;
    const size_t head_bytes = ggml_row_size(dtype, width);
    const size_t row_bytes = kv_heads*head_bytes;
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) return 1;
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    using buffer_type_fn = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
    using dirty_fn = void (*)(const void *, int, int, const void *);
    const auto mapped = reinterpret_cast<buffer_type_fn>(ggml_backend_reg_get_proc_address(reg, "muse_host_kv_type_v1"));
    const auto dirty = reinterpret_cast<dirty_fn>(ggml_backend_reg_get_proc_address(reg, "muse_lc_dirty_v2"));
    if (!mapped || !dirty) return 2;

    auto * host_context = ggml_init({64*1024, nullptr, true});
    auto * context = ggml_init({256*1024, nullptr, true});
    if (!host_context || !context) return 3;
    auto * k_base = ggml_new_tensor_2d(host_context, dtype, width*kv_heads, rows);
    auto * v_base = ggml_new_tensor_2d(host_context, dtype, width*kv_heads, rows);
    ggml_set_name(k_base, "blk.3.attn_k");
    ggml_set_name(v_base, "blk.3.attn_v");
    const auto pinned_type = mapped(ggml_backend_get_default_buffer_type(backend));
    if (!pinned_type) return 4;
    const auto host_buffer = ggml_backend_alloc_ctx_tensors_from_buft(host_context, pinned_type);
    if (!host_buffer) return 5;

    auto * k = ggml_view_3d(context, k_base, width, rows, kv_heads, row_bytes, head_bytes, 0);
    auto * v = ggml_view_3d(context, v_base, width, rows, kv_heads, row_bytes, head_bytes, 0);
    auto * q = ggml_new_tensor_3d(context, GGML_TYPE_F32, width, queries, heads);
    auto * mask = ggml_new_tensor_2d(context, GGML_TYPE_F16, rows, queries);
    auto * out = ggml_flash_attn_ext(context, q, k, v, mask, 1.0f/std::sqrt(float(width)), 0.0f, 0.0f);
    const auto buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (!buffer) return 6;
    auto * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, out);

    std::vector<uint8_t> keys(rows*row_bytes, 0), values(rows*row_bytes, 0);
    const auto make_page = [&](std::vector<uint8_t> & data, float first) {
        std::array<float, width*kv_heads> input{};
        input[0] = input[width] = first;
        for (int row = cold_row; row < cold_row+page_rows; ++row) {
            const size_t written = ggml_quantize_chunk(dtype, input.data(), data.data()+row*row_bytes,
                    0, 1, int64_t(input.size()), nullptr);
            if (written != row_bytes) return false;
        }
        return true;
    };
    if (!make_page(keys, 8.0f) || !make_page(values, 1.0f)) return 7;
    ggml_backend_tensor_set(k_base, keys.data(), 0, keys.size());
    ggml_backend_tensor_set(v_base, values.data(), 0, values.size());
    std::vector<uint16_t> masks(rows*queries, 0);
    ggml_backend_tensor_set(mask, masks.data(), 0, masks.size()*sizeof(uint16_t));
    std::vector<float> query(width*queries*heads), output(query.size());
    for (size_t i = 0; i < query.size(); i += width) query[i] = 64.0f;
    ggml_backend_tensor_set(q, query.data(), 0, query.size()*sizeof(float));

    const auto run = [&](float expected) {
        // The current query occupies the physical tail. The old page may have
        // changed independently between graph invocations.
        dirty(k_base->data, rows-queries, queries, k_base->data);
        dirty(v_base->data, rows-queries, queries, nullptr);
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
        ggml_backend_tensor_get(out, output.data(), 0, output.size()*sizeof(float));
        for (size_t i = 0; i < output.size(); ++i) {
            const float want = i%width == 0 ? expected : 0.0f;
            if (!std::isfinite(output[i]) || std::abs(output[i]-want) > 0.01f) {
                std::fprintf(stderr, "Unexpected attention output at %zu: %.5f, expected %.5f\n", i, output[i], want);
                return false;
            }
        }
        return cache_used;
    };

    if (!run(1.0f) || !run(1.0f) || !cache_hit) return 8;
    for (float expected : {2.0f, -3.0f}) {
        if (!make_page(values, expected)) return 9;
        ggml_backend_tensor_set(v_base, values.data()+cold_row*row_bytes, cold_row*row_bytes, page_rows*row_bytes);
        const bool full = expected < 0.0f;
        dirty(k_base->data, cold_row, full ? -1 : page_rows, k_base->data);
        dirty(v_base->data, cold_row, full ? -1 : page_rows, nullptr);
        if (!run(expected) || !run(expected)) return 10;
    }
    if (argc > 1) {
        using phase_fn = void (*)(uint64_t, int64_t, int64_t, int32_t);
        using request_fn = void (*)(uint64_t);
        using pages_fn = int (*)(const void *, int32_t *, int);
        const auto phase = reinterpret_cast<phase_fn>(ggml_backend_reg_get_proc_address(reg, "dense_attention_phase_v1"));
        const auto use_request = reinterpret_cast<request_fn>(ggml_backend_reg_get_proc_address(reg, "muse_38g_hidraft_set_request"));
        const auto pages = reinterpret_cast<pages_fn>(ggml_backend_reg_get_proc_address(reg, "muse_38g_hidraft_evidence"));
        if (!phase || !use_request || !pages) return 11;
        phase(101, queries, 0, queries);
        if (!run(-3.0f)) return 12;
        phase(0, -1, 0, 0);
        std::array<int32_t, 8> hints{};
        use_request(101);
        if (pages(k_base->data, hints.data(), int(hints.size())) <= 0 || hints[0] != cold_row) return 13;
        use_request(102);
        if (pages(k_base->data, hints.data(), int(hints.size())) != 0) return 14;
        use_request(0);

        // This write relies on the generic mapped-buffer callback, with no
        // llama-side dirty notification for the old physical row.
        constexpr float updated = 4.0f;
        if (!make_page(values, updated)) return 15;
        ggml_backend_tensor_set(v_base, values.data()+cold_row*row_bytes, cold_row*row_bytes, page_rows*row_bytes);
        if (!run(updated) || !run(updated)) return 16;
    }
    ggml_backend_buffer_free(buffer);
    ggml_backend_buffer_free(host_buffer);
    ggml_free(context);
    ggml_free(host_context);
    ggml_backend_free(backend);
    std::puts("Mapped attention page cache output passed after warm hits, range invalidation and epoch reset");
    if (argc > 1) std::puts("Generic mapped write invalidation and HiDraft request isolation passed");
}
