#include "ggml-alloc.h"
#include "ggml-cuda.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace {

constexpr int width = 6656;
constexpr int query_width = 4096;
constexpr int capacity = 24;

void require(bool pass, const char * message) {
    if (!pass) {
        std::fprintf(stderr, "Cross-layer graph fixture: %s\n", message);
        std::exit(1);
    }
}

void set_env(const char * key, const char * value) {
#ifdef _WIN32
    require(_putenv_s(key, value) == 0, key);
    require(SetEnvironmentVariableA(key, value) != 0, key);
#else
    require(setenv(key, value, 1) == 0, key);
#endif
}

using context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

context make_context() {
    auto * c = ggml_init({capacity*ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false), nullptr, true});
    require(c != nullptr, "create ggml context");
    return {c, ggml_free};
}

buffer_ptr allocate(ggml_context * ctx, ggml_backend_t backend) {
    auto * memory = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(memory != nullptr, "allocate test tensor buffer");
    return {memory, ggml_backend_buffer_free};
}

void fill(ggml_tensor * weight) {
    const size_t stride = ggml_type_size(weight->type);
    constexpr uint16_t scale = 0x1800, minimum = 0x1700;
    std::mt19937 rng(13);
    std::vector<uint8_t> data(ggml_nbytes(weight));
    for (size_t i = 0; i < data.size(); i += stride) {
        for (size_t j = 0; j < stride; ++j) data[i + j] = uint8_t(rng());
        std::memcpy(data.data() + i, &scale, sizeof(scale));
        if (weight->type == GGML_TYPE_Q4_K) std::memcpy(data.data() + i + 2, &minimum, sizeof(minimum));
    }
    ggml_backend_tensor_set(weight, data.data(), 0, data.size());
}

void fill(ggml_tensor * input, int seed) {
    std::vector<float> data(ggml_nelements(input));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = float(int((i*(7 + seed) + i/31 + seed*7) % 1009) - 500) / 256.0f;
    }
    ggml_backend_tensor_set(input, data.data(), 0, data.size()*sizeof(float));
}

std::vector<float> compute(ggml_backend_t backend, ggml_tensor * weight, int tokens, bool cross_layer) {
    auto ctx = make_context();
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, tokens);
    auto * residual = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, tokens);
    auto * post = ggml_set_name(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width),
        cross_layer ? "blk.0.post_ffw_norm.weight" : "blk.11.post_ffw_norm.weight");
    auto * pre = ggml_set_name(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width), "blk.1.attn_norm.weight");
    auto * norm = ggml_rms_norm(ctx.get(), x, 1e-6f);
    auto * weighted = ggml_mul(ctx.get(), norm, post);
    auto * sum = ggml_add(ctx.get(), weighted, residual);
    auto * pre_norm = ggml_rms_norm(ctx.get(), sum, 7e-6f);
    auto * normalized = ggml_mul(ctx.get(), pre_norm, pre);
    auto * query = ggml_mul_mat(ctx.get(), weight, normalized);

    auto * graph = ggml_new_graph_custom(ctx.get(), capacity, false);
    ggml_build_forward_expand(graph, query);
    for (auto * visible : {sum, normalized, query}) ggml_set_output(visible);
    auto buffer = allocate(ctx.get(), backend);
    fill(x, 7);
    fill(residual, 13);
    fill(post, 18);
    fill(pre, 21);
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph compute");
    ggml_backend_synchronize(backend);
    std::vector<float> result(size_t(tokens)*(width*2 + query_width));
    float * dest = result.data();
    for (const auto * visible : {sum, normalized, query}) {
        ggml_backend_tensor_get(visible, dest, 0, ggml_nbytes(visible));
        dest += ggml_nelements(visible);
    }
    return result;
}

void log(ggml_log_level, const char * message, void * ptr) {
    if (std::strstr(message, "cross-layer-query")) {
        ++*static_cast<int *>(ptr);
        std::fputs(message, stderr);
    }
}

} // namespace

int main(int argc, char ** argv) {
    require(argc <= 2, "provide an optional 38k-next feature mask");
    const char * mask = argc == 2 ? argv[1] : "400000040";
    set_env("MUSE_38KN", "1");
    set_env("MUSE_38KN_MASK", mask);
    set_env("MUSE_38F_GSQ", "1");
    set_env("MUSE_38F_AUDIT", "1");
    set_env("MUSE_IQ", "27");
    set_env("MUSE_IQ2_ACCEL", "87");
    set_env("MUSE_IM", "1");
    set_env("MUSE_RESIDUAL", "1");
    const bool fused = (std::strtoull(mask, nullptr, 16) & (UINT64_C(1) << 34)) != 0;
    int routes = 0;
    ggml_log_set(log, &routes);
    using backend_ptr = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    const backend_ptr backend(ggml_backend_cuda_init(0), ggml_backend_free);
    require(backend != nullptr, "open CUDA backend");

    for (const auto type : {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q4_K}) {
        auto ctx = make_context();
        auto * weight = ggml_set_name(ggml_new_tensor_2d(ctx.get(), type, width, query_width), "blk.1.attn_q.weight");
        auto buffer = allocate(ctx.get(), backend.get());
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        fill(weight);
        for (int tokens : {8, 16}) {
            const int before = routes;
            const auto expected = compute(backend.get(), weight, tokens, false);
            require(routes == before, "fallback changed layer eligibility");
            const auto actual = compute(backend.get(), weight, tokens, true);
            require(routes == before + (fused ? 1 : 0), "missing or unexpected fused projection");
            require(expected.size() == actual.size(), "result length");
            if (std::memcmp(expected.data(), actual.data(), actual.size()*sizeof(float)) != 0) {
                for (size_t i = 0; i < actual.size(); ++i) {
                    if (std::memcmp(&expected[i], &actual[i], sizeof(float)) != 0) {
                        std::fprintf(stderr, "%s width=%d index=%zu actual=%.9g expected=%.9g\n",
                            ggml_type_name(type), tokens, i, actual[i], expected[i]);
                        break;
                    }
                }
                return 1;
            }
        }
    }
    std::printf("Muse cross-layer CUDA graph fixture passed, enabled=%d dispatches=%d\n", int(fused), routes);
}
