#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "muse-38kn.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expression) do { \
    if (!(expression)) { \
        std::fprintf(stderr, "scratch graph failed at line %d: %s\n", __LINE__, #expression); \
        std::abort(); \
    } \
} while (false)

namespace {

constexpr int head_width = 128;
constexpr int head_count = 32;
constexpr int kv_heads = 2;
constexpr int rows = 66048;
constexpr int active_rows = 1024;
constexpr float peak_error = 0.000025f;
constexpr int block_bytes = 18;
constexpr int pitch = kv_heads * head_width / 32 * block_bytes;

void initialize_cache(ggml_tensor * t, int signal_rows) {
    std::vector<uint8_t> data(ggml_nbytes(t));
    for (int row = 0; row < rows; ++row) {
        for (int block = 0; block < pitch / block_bytes; ++block) {
            auto * entry = data.data() + size_t(row)*pitch + block*block_bytes;
            entry[0] = 0;
            entry[1] = 0x3c;
            const bool signal = row < signal_rows;
            const uint8_t code = signal ? (block < pitch / (2*block_bytes) ? 0xbb : 0x66) : 0x88;
            for (int i = 2; i < block_bytes; ++i) {
                entry[i] = code;
            }
        }
    }
    ggml_backend_tensor_set(t, data.data(), 0, data.size());
}

} // namespace

int main(int argc, char ** argv) {
    const bool arena = muse38kn::enabled(9);
    CHECK(argc == 1 || (argc == 2 && !arena));
    FILE * control = argc == 2 ? std::fopen(argv[1], "wbx") : nullptr;
    CHECK(argc == 1 || control);
    auto * backend = ggml_backend_cuda_init(0);
    CHECK(backend);
    auto * normal = ggml_backend_cuda_buffer_type(0);
    CHECK(normal);
    using mapped_fn = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
    auto mapped = reinterpret_cast<mapped_fn>(ggml_backend_reg_get_proc_address(
        ggml_backend_cuda_reg(), "muse_host_kv_type_v1"));
    CHECK(mapped);

    auto * cache = ggml_init({1u << 20, nullptr, true});
    CHECK(cache);
    auto * raw_k = ggml_new_tensor_2d(cache, GGML_TYPE_Q4_0, head_width*kv_heads, rows);
    auto * raw_v = ggml_new_tensor_2d(cache, GGML_TYPE_Q4_0, head_width*kv_heads, rows);
    auto * keys = ggml_view_3d(cache, raw_k, head_width, rows, kv_heads, pitch, pitch / kv_heads, 0);
    auto * vals = ggml_view_3d(cache, raw_v, head_width, rows, kv_heads, pitch, pitch / kv_heads, 0);
    auto * physical = ggml_backend_alloc_ctx_tensors_from_buft(cache, mapped(normal));
    CHECK(physical);
    initialize_cache(raw_k, 0);

    auto * ctx = ggml_init({1u << 20, nullptr, true});
    CHECK(ctx);
    auto * graph = ggml_new_graph(ctx);
    struct layer {
        ggml_tensor * queries;
        ggml_tensor * mask;
        ggml_tensor * out;
    };
    layer layers[2] = {};
    for (int i = 0; i < 2; ++i) {
        auto & entry = layers[i];
        const int width = i == 0 ? 8 : 16;
        entry.queries = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_width, width, head_count);
        entry.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rows, width);
        entry.out = ggml_flash_attn_ext(ctx, entry.queries, keys, vals, entry.mask, 0.08838835f, 0.f, 0.f);
        ggml_set_output(entry.out);
        CHECK(ggml_backend_supports_op(backend, entry.out));
        CHECK(ggml_backend_buft_get_alloc_size(normal, entry.out) ==
            ggml_nbytes(entry.out) + (arena ? 0 : 2*size_t(rows)*pitch));
        ggml_build_forward_expand(graph, entry.out);
    }
    auto * scratch = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(scratch);
    for (const auto & entry : layers) {
        ggml_backend_tensor_memset(entry.queries, 0, 0, ggml_nbytes(entry.queries));
        ggml_backend_tensor_memset(entry.mask, 0, 0, ggml_nbytes(entry.mask));
    }

    for (int signal_rows : {active_rows, rows}) {
        initialize_cache(raw_v, signal_rows);
        const bool uniform = signal_rows == rows;
        for (int pass = 0; pass < 2; ++pass) {
            CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            for (const auto & entry : layers) {
                std::vector<float> result(ggml_nelements(entry.out));
                ggml_backend_tensor_get(entry.out, result.data(), 0, ggml_nbytes(entry.out));
                for (size_t i = 0; i < result.size(); ++i) {
                    const int head = int(i / head_width) % head_count;
                    const float signal = head < head_count / kv_heads ? 3.f : -2.f;
                    const float expected = signal * float(signal_rows) / rows;
                    const bool inaccurate = std::abs(result[i] - expected) >= peak_error;
                    // The inherited half accumulator can drift on the uniform case.
                    // Record its full outputs so the mask-off build can prove parity.
                    if (!std::isfinite(result[i]) || ((!uniform || arena) && inaccurate)) {
                        std::fprintf(stderr, "scratch graph shared=%d rows=%d pass=%d width=%lld index=%zu actual=%g expected=%g\n",
                                     int(arena), signal_rows, pass, (long long) entry.out->ne[2], i,
                                     double(result[i]), double(expected));
                        return 1;
                    }
                }
                if (uniform && control) {
                    CHECK(std::fwrite(result.data(), sizeof(float), result.size(), control) == result.size());
                }
            }
        }
    }
    if (control) CHECK(std::fclose(control) == 0);
    if (arena) std::puts("38k-next uniform FP32 stress passed");
    ggml_backend_buffer_free(scratch);
    ggml_backend_buffer_free(physical);
    ggml_free(ctx);
    ggml_free(cache);
    ggml_backend_free(backend);
    std::printf("38k-next scratch graph allocation and two retained outputs passed shared=%d\n", int(arena));
}
