// Execute generated Q4_0 attention graphs with the real CUDA backend.
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "muse-38kn-question.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int dim = 128, heads = 32, kv_heads = 2;
constexpr int page = 256, pitch = 144;
constexpr int signal_start = 113*page, decoy_start = 904*page;
constexpr float scale = 0.08838834764831845f;
using mapped_fn = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
using phase_fn = void (*)(uint64_t, int64_t, int64_t, int32_t);
using dirty_fn = void (*)(const void *, int, int, const void *);

struct diagnostics {
    bool wide = false;
    bool triple = false;
    bool resident = false;
    bool evidence = false;
};

void log(ggml_log_level, const char * text, void * user) {
    auto & checks = *static_cast<diagnostics *>(user);
    if (const char * p = std::strstr(text, "Muse 38k-next dense KV ")) {
        int queries = 0, rows = 0, wide = 0, buffers = 0, direct = 0;
        if (std::sscanf(p, "Muse 38k-next dense KV nq=%d nkv=%d question=%d buffers=%d direct=%d",
                &queries, &rows, &wide, &buffers, &direct) == 5) {
            checks.wide |= wide && queries == 32;
            checks.triple |= buffers == 3;
            checks.resident |= direct > 0;
        }
    }
    checks.evidence |= std::strstr(text, "38k-next question evidence parity width=32") != nullptr;
    std::fputs(text, stderr);
}

template<class F> F lookup(const char * name) {
    auto * fn = ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), name);
    assert(fn);
    return reinterpret_cast<F>(fn);
}

void fill(ggml_tensor * tensor, bool key, int rows) {
    std::vector<uint8_t> values(ggml_nbytes(tensor), 0x88);
    for (int r = 0; r < rows; ++r) {
        const bool signal = r >= signal_start && r < signal_start + page;
        const bool decoy = r >= decoy_start && r < decoy_start + page;
        for (int g = 0; g < kv_heads; ++g) {
            auto * row = values.data() + r*pitch + g*pitch/kv_heads;
            for (int b = 0; b < pitch/kv_heads; b += 18) {
                row[b] = 0;
                row[b+1] = 0x3c;
                if (!key && signal) std::fill_n(row+b+2, 16, uint8_t(g ? 0x55 : 0xcc));
                if (!key && decoy) std::fill_n(row+b+2, 16, uint8_t{0xff});
                if (!key && r >= rows-page) std::fill_n(row+b+2, 16, uint8_t{0xaa});
            }
            if (key && signal) row[2] = 0x8a;
            if (key && decoy) row[2] = 0x8f;
        }
    }
    ggml_backend_tensor_set(tensor, values.data(), 0, values.size());
    lookup<dirty_fn>("muse_lc_dirty_v2")(tensor->data, 0, rows, nullptr);
}

std::vector<float> evaluate(ggml_backend_t backend, ggml_tensor * k, ggml_tensor * v,
        uint64_t request, int remaining, int start, int queries, bool rewritten = false) {
    const int n = int(k->ne[1]);
    auto * ctx = ggml_init({1u << 20, nullptr, true});
    assert(ctx);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, queries, heads);
    auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, queries);
    auto * a = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.f, 0.f);
    auto * graph = ggml_new_graph(ctx);
    ggml_set_output(a);
    ggml_build_forward_expand(graph, a);
    assert(ggml_backend_supports_op(backend, a));
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    std::vector<float> result(size_t(queries)*heads*dim);
    std::vector<uint16_t> mask(size_t(n)*queries);
    for (int i = 0; i < queries; ++i) {
        const int position = i + start;
        const float sign = (position/8)%2 ? -1.f : 1.f;
        for (int h = 0; h < heads; ++h) result[(h*queries+i)*dim] = sign;
        uint16_t * visible = mask.data() + size_t(n)*i;
        std::fill(visible+n-64+position, visible+n, uint16_t{0xfc00});
        std::fill_n(visible+decoy_start, page, uint16_t{0xfc00});
        std::fill_n(visible+signal_start, (position%3)*128, uint16_t{0xfc00});
    }
    ggml_backend_tensor_set(q, result.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    auto phase = lookup<phase_fn>("dense_attention_phase_v1");
    phase(request, remaining, 0, queries);
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    phase(0,-1,0,0);
    ggml_backend_tensor_get(a, result.data(), 0, ggml_nbytes(a));
    double peak = 0.;
    for (int i = 0; i < queries; ++i) {
        const int position = i + start;
        const int signal_visible = page - (position%3)*128;
        const int prefix = n-64+position;
        const int tail_visible = prefix - (n-page);
        const float sign = (position/8)%2 ? -1.f : 1.f;
        const double gain = std::exp(double(2.f*scale*sign))*signal_visible;
        for (int h = 0; h < heads; ++h) {
            const double signal_value = rewritten ? (h < heads/kv_heads ? 2. : -2.) : (h < heads/kv_heads ? 4. : -3.);
            const double expected = (signal_value*gain + 2.*tail_visible) / (gain + prefix - 2*page);
            for (int d = 0; d < dim; ++d) {
                const float value = result[(i*heads+h)*dim+d];
                assert(std::isfinite(value));
                peak = std::max(peak, std::abs(expected-value));
            }
        }
    }
    std::printf("38k-next mapped full attention nq=%d nkv=%d max_error=%.8g\n", queries,n,peak);
    assert(peak <= 2.e-5);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
}
} // namespace

int main(int argc, char **) {
    const int n = argc > 1 ? 1048576 : 262144 + page;
    assert(muse38kn::enabled(21) || muse38kn::enabled(28));
    diagnostics paths;
    ggml_log_set(log, &paths);
    auto * backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto * buft = lookup<mapped_fn>("muse_host_kv_type_v1")(ggml_backend_cuda_buffer_type(0));
    assert(buft);
    auto * ctx = ggml_init({1u << 20, nullptr, true});
    assert(ctx);
    auto * key = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, dim*kv_heads, n);
    auto * val = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, dim*kv_heads, n);
    ggml_set_name(key, "cache_k_l3");
    ggml_set_name(val, "cache_v_l3");
    auto * k = ggml_view_3d(ctx, key, dim, n, kv_heads, pitch, pitch/2, 0);
    auto * v = ggml_view_3d(ctx, val, dim, n, kv_heads, pitch, pitch/2, 0);
    auto * memory = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    assert(memory);
    fill(key, true, n);
    fill(val, false, n);
    auto control = evaluate(backend, k, v, 10, 32, 0, 8);
    if (muse38kn::enabled(21)) {
        const auto wide = evaluate(backend, k, v, 20, 32, 0, 32);
        for (size_t i = 0; i < control.size(); ++i) assert(std::abs(wide[i] - control[i]) <= 2.e-5f);
    }
    if (muse38kn::enabled(28)) {
        std::vector<uint8_t> changed(page*pitch);
        for (int i = 0; i < page*pitch; i += 18) {
            changed[i] = 0;
            changed[i+1] = 0x3c;
            std::fill_n(changed.data()+i+2,16,uint8_t(i%pitch < pitch/2 ? 0xaa : 0x66));
        }
        ggml_backend_tensor_set(val, changed.data(), signal_start*pitch, changed.size());
        lookup<dirty_fn>("muse_lc_dirty_v2")(val->data, signal_start, page, nullptr);
        evaluate(backend, k, v, 30, 32, 0, muse38kn::enabled(21) ? 32 : 8, true);
    }
    ggml_backend_buffer_free(memory);
    ggml_free(ctx);
    ggml_backend_free(backend);
    ggml_log_set(nullptr, nullptr);
    if (muse38kn::validate()) {
        if (muse38kn::enabled(21)) assert(paths.wide && paths.evidence);
        if (muse38kn::enabled(28)) {
            assert(paths.triple);
            const char * prefix = std::getenv("MUSE_LC_38D_PREFIX");
            if (prefix && std::strcmp(prefix, "65536") == 0) assert(paths.resident);
        }
    }
    std::puts("38k-next full question masks passed");
}
