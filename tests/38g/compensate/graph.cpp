#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

struct dispatches {
    bool compensation = false;
    bool grouped = false;
};

static void log_message(enum ggml_log_level, const char * text, void * user) {
    auto & seen = *static_cast<dispatches *>(user);
    if (std::getenv("MUSE_COMPENSATE_TEST_TRACE")) std::fputs(text, stderr);
    if (std::string_view(text).find("Muse 38g omitted attention compensation active") != std::string_view::npos) {
        seen.compensation = true;
    }
    if (std::string_view(text).find("Muse 38g per-KV-head sparse attention enabled") != std::string_view::npos) {
        seen.grouped = true;
    }
}

int main(int argc, char **argv) {
    CHECK(argc == 2);
    const std::string_view mode = argv[1];
    CHECK(mode == "sparse" || mode == "compensated" || mode == "grouped");
    dispatches seen;
    ggml_log_set(log_message, &seen);

    constexpr int n = 66048, dim = 128, qheads = 32, kvheads = 2, nq = 3, mask_q = 8;
    constexpr int head_bytes = 72, pitch = head_bytes*kvheads;
    const ggml_init_params sizes{ggml_tensor_overhead()*16 + ggml_graph_overhead_custom(32, false), nullptr, true};
    auto * kv_context = ggml_init(sizes);
    auto * graph_context = ggml_init(sizes);
    auto backend = ggml_backend_cuda_init(0);
    CHECK(kv_context && graph_context && backend);
    auto reg = ggml_backend_cuda_reg();
    using map_func = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
    const auto map_type = reinterpret_cast<map_func>(ggml_backend_reg_get_proc_address(reg, "muse_host_kv_type_v1"));
    using dirty_func = void (*)(const void *, int, int, const void *);
    const auto dirty = reinterpret_cast<dirty_func>(ggml_backend_reg_get_proc_address(reg, "muse_lc_dirty_v2"));
    using phase_func = void (*)(uint64_t, int64_t, int64_t, int32_t);
    const auto phase = reinterpret_cast<phase_func>(ggml_backend_reg_get_proc_address(reg, "dense_attention_phase_v1"));
    CHECK(map_type && dirty && phase);
    auto mapped_type = map_type(ggml_backend_cuda_buffer_type(0));
    CHECK(mapped_type);
    auto * keys = ggml_new_tensor_2d(kv_context, GGML_TYPE_Q4_0, dim*kvheads, n);
    auto * values = ggml_new_tensor_2d(kv_context, GGML_TYPE_Q4_0, dim*kvheads, n);
    ggml_set_name(keys, "compensate_fixture_k");
    ggml_set_name(values, "compensate_fixture_v");
    auto * mapped = ggml_backend_alloc_ctx_tensors_from_buft(kv_context, mapped_type);
    CHECK(mapped);
    CHECK(ggml_nbytes(keys) == n*pitch && ggml_nbytes(values) == n*pitch);
    std::vector<uint8_t> k(n*pitch, 0), v(n*pitch, 0);
    constexpr int sink = 2048, tail = 4096;
    for (int row = sink; row < n - tail; ++row) {
        for (int block = 0; block < 8; ++block) {
            uint8_t * b = v.data() + row*pitch + block*18;
            b[1] = 0x38; // 0.5 in FP16.
            for (int j = 2; j < 18; ++j) b[j] = 0xff;
        }
    }
    ggml_backend_tensor_set(keys, k.data(), 0, k.size());
    ggml_backend_tensor_set(values, v.data(), 0, v.size());
    dirty(keys->data, n - 1, 1, keys->data);

    auto * key_view = ggml_view_3d(graph_context, keys, dim, n, kvheads, pitch, head_bytes, 0);
    auto * val_view = ggml_view_3d(graph_context, values, dim, n, kvheads, pitch, head_bytes, 0);
    auto * query = ggml_new_tensor_3d(graph_context, GGML_TYPE_F32, dim, nq, qheads);
    auto * mask = ggml_new_tensor_2d(graph_context, GGML_TYPE_F16, n, mask_q);
    auto * attention = ggml_flash_attn_ext(graph_context, query, key_view, val_view, mask, 1.0f, 0.0f, 0.0f);
    auto * graph = ggml_new_graph_custom(graph_context, 32, false);
    ggml_build_forward_expand(graph, attention);
    auto * device = ggml_backend_alloc_ctx_tensors_from_buft(graph_context, ggml_backend_cuda_buffer_type(0));
    CHECK(device);
    std::vector<float> q(dim*nq*qheads, 0.0f), out(ggml_nelements(attention));
    std::vector<uint16_t> m(n*mask_q, 0);
    m[2*n - 1] = m[3*n - 1] = m[3*n - 2] = 0xfc00; // -inf.
    ggml_backend_tensor_set(query, q.data(), 0, q.size()*sizeof(float));
    ggml_backend_tensor_set(mask, m.data(), 0, m.size()*sizeof(uint16_t));

    auto compute = [&] {
        CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(attention, out.data(), 0, out.size()*sizeof(float));
    };
    phase(1, nq, 0, nq);
    compute();
    const auto dense = out;
    phase(1, -1, 32, nq);
    compute();
    std::printf("attention sample %g, dense reference %g\n", out.front(), dense.front());
    CHECK(seen.compensation == (mode != "sparse"));
    CHECK(seen.grouped == (mode == "grouped"));
    for (size_t i = 0; i < out.size(); ++i) {
        CHECK(std::isfinite(dense[i]) && std::isfinite(out[i]));
        if (mode == "sparse") CHECK(out[i] < dense[i] - 0.5f);
        else CHECK(std::abs(dense[i] - out[i]) < 0.03f);
    }
    std::printf("ggml %.*s masked attention checked against full history\n", int(mode.size()), mode.data());
    ggml_backend_buffer_free(device);
    ggml_backend_buffer_free(mapped);
    ggml_free(graph_context);
    ggml_free(kv_context);
    ggml_backend_free(backend);
}
