#include "ggml-alloc.h"
#include "ggml-cuda.h"

#ifdef _WIN32
#    define NOMINMAX
#    include <windows.h>
#endif

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {
constexpr int k = 6656;
constexpr int m = 4096;
constexpr int nodes = 16;

void require(bool ok, const char * message) {
    if (!ok) {
        std::fputs(message, stderr);
        std::fputc('\n', stderr);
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

struct log_state {
    std::atomic<bool> wide{false};
    std::atomic<bool> rotated{false};
};

void on_log(ggml_log_level level, const char * str, void * data) {
    auto & state = *static_cast<log_state *>(data);
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(str, stderr);
    if (std::strstr(str, "wide packed Tensor Core prefill active")) state.wide.store(true);
    if (std::strstr(str, "rotated INT8 IQ3 prefill active")) state.rotated.store(true);
}

uint32_t next(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

void projection(ggml_backend_t backend, int n, ggml_type type) {
    const auto ctx_size = ggml_tensor_overhead()*6 + ggml_graph_overhead_custom(nodes, false);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({ctx_size, nullptr, true}), ggml_free);
    require(bool(ctx), "graph context");
    auto * w = ggml_set_name(ggml_new_tensor_2d(ctx.get(), type, k, m), "blk.5.attn_q.weight");
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n);
    ggml_set_input(x);
    auto * y = ggml_mul_mat(ctx.get(), w, x);
    ggml_set_output(y);
    auto * g = ggml_new_graph_custom(ctx.get(), nodes, false);
    ggml_build_forward_expand(g, y);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>
        storage(ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    require(bool(storage), "CUDA graph allocation");
    ggml_backend_buffer_set_usage(storage.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    uint32_t seed = 0x927d20b3u;
    const size_t block = ggml_type_size(type);
    std::vector<uint8_t> weights(ggml_nbytes(w));
    for (size_t i = 0; i < weights.size(); i += block) {
        const uint16_t d = uint16_t(0x1800u | (next(seed) & 1023u));
        std::memcpy(weights.data()+i, &d, sizeof(d));
        size_t code_offset = sizeof(d);
        if (type == GGML_TYPE_Q4_K) {
            const uint16_t minimum = uint16_t(0x0c00u | (next(seed) & 1023u));
            std::memcpy(weights.data()+i+code_offset, &minimum, sizeof(minimum));
            code_offset += sizeof(minimum);
        }
        for (size_t j = code_offset; j < block; ++j) weights[i+j] = uint8_t(next(seed));
    }
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
    std::vector<float> values(size_t(n)*k);
    for (float & value : values) value = float(int(next(seed) & 65535u) - 32768) / 32768.0f;
    ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));

    require(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS, "CUDA graph compute");
    std::vector<float> out(size_t(n)*m);
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));

    const auto to_float = ggml_get_type_traits(type)->to_float;
    const size_t row_bytes = ggml_row_size(type, k);
    require(to_float != nullptr, "CPU dequantizer");
    std::vector<float> decoded(k);
    double err = 0.0;
    double norm = 0.0;
    for (int row = 0; row < m; row += 67) {
        to_float(weights.data() + size_t(row)*row_bytes, decoded.data(), k);
        for (int token = 0; token < n; token += 27) {
            double ref = 0.0;
            for (int i = 0; i < k; ++i) ref += double(decoded[i]) * values[size_t(token)*k + i];
            const double value = out[size_t(token)*m + row];
            require(std::isfinite(value), "nonfinite output");
            err += (value - ref) * (value - ref);
            norm += ref * ref;
        }
    }
    const double relative = std::sqrt(err/norm);
    if (!(norm > 0.0 && relative < 0.015)) {
        std::fprintf(stderr, "%s width %d relative L2 %.8g exceeds 0.015\n", ggml_type_name(type), n, relative);
        std::exit(1);
    }
}

} // namespace

int main(int argc, char ** argv) {
    require(argc == 2 && (!std::strcmp(argv[1], "wide") || !std::strcmp(argv[1], "rotated")),
            "Usage: prefill-graph.exe wide|rotated");
    const bool rotated = !std::strcmp(argv[1], "rotated");
    log_state markers;
    set_env("MUSE_38KN", "1");
    set_env("MUSE_38KN_MASK", rotated ? "100000000" : "000000080");
    set_env("MUSE_38F_GSQ", "1");
    set_env("MUSE_IM", "1");
    set_env("MUSE_IQ", "27");
    set_env("MUSE_IQ2_ACCEL", "82");
    ggml_log_set(on_log, &markers);
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_cuda_init(0), ggml_backend_free);
    require(bool(backend), "CUDA backend");
    for (int width : {256, 512}) {
        projection(backend.get(), width, GGML_TYPE_IQ3_XXS);
        projection(backend.get(), width, GGML_TYPE_IQ3_S);
        if (!rotated) {
            projection(backend.get(), width, GGML_TYPE_IQ2_S);
            projection(backend.get(), width, GGML_TYPE_Q4_K);
        }
    }
    require(rotated ? markers.rotated.load() : markers.wide.load(), "requested prefill path did not dispatch");
    backend.reset();
    ggml_log_set(nullptr, nullptr);
    std::printf("Prefill %s graph and CPU reference passed\n", argv[1]);
}
