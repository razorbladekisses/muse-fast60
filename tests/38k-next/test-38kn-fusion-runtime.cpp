// A real CUDA backend graph with generated weights and activations.
#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int graph_capacity = 48;
using ctx_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

ctx_ptr context() {
    ctx_ptr ctx(ggml_init({ggml_tensor_overhead()*graph_capacity + ggml_graph_overhead_custom(graph_capacity, false),
                           nullptr, true}), ggml_free);
    assert(ctx);
    return ctx;
}

struct graph {
    ctx_ptr ctx = context();
    ggml_cgraph * nodes = ggml_new_graph_custom(ctx.get(), graph_capacity, false);
    std::vector<std::pair<ggml_tensor *, unsigned>> inputs;

    ggml_tensor * input(int width, int tokens, unsigned seed) {
        auto * tensor = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, tokens);
        inputs.emplace_back(tensor, seed);
        return tensor;
    }

    std::vector<float> eval(ggml_backend_t backend, ggml_tensor * result, ggml_tensor * extra_output = nullptr) {
        ggml_set_output(result);
        if (extra_output) ggml_set_output(extra_output);
        ggml_build_forward_expand(nodes, result);
        auto * memory = ggml_backend_alloc_ctx_tensors(ctx.get(), backend);
        assert(memory);
        for (const auto & entry : inputs) {
            std::vector<float> data(ggml_nelements(entry.first));
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] = (int((i*(13u + entry.second) + i/47 + entry.second*9) % 113) - 56) * 0.03125f;
            }
            ggml_backend_tensor_set(entry.first, data.data(), 0, data.size()*sizeof(float));
        }
        assert(ggml_backend_graph_compute(backend, nodes) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        std::vector<float> out(ggml_nelements(result) + (extra_output ? ggml_nelements(extra_output) : 0));
        ggml_backend_tensor_get(result, out.data(), 0, ggml_nbytes(result));
        if (extra_output) {
            ggml_backend_tensor_get(extra_output, out.data() + ggml_nelements(result), 0, ggml_nbytes(extra_output));
        }
        ggml_backend_buffer_free(memory);
        return out;
    }
};

void fill_weight(ggml_tensor * weight, unsigned seed) {
    constexpr uint16_t scale = 0x1800;  // FP16 2^-9
    const auto stride = ggml_type_size(weight->type);
    const size_t bytes = ggml_nbytes(weight);
    std::mt19937 rng(seed);
    std::vector<uint8_t> data(bytes);
    for (size_t i = 0; i < bytes; i += stride) {
        std::memcpy(data.data() + i, &scale, sizeof(scale));
        for (size_t j = 2; j < stride; ++j) data[i + j] = uint8_t(rng());
    }
    ggml_backend_tensor_set(weight, data.data(), 0, bytes);
}

void same(const char * operation, int tokens, const std::vector<float> & oracle, const std::vector<float> & actual) {
    assert(oracle.size() == actual.size());
    bool nonzero = false;
    for (size_t i = 0; i < actual.size(); ++i) {
        const auto a = actual[i];
        const auto b = oracle[i];
        assert(std::isfinite(a) && std::isfinite(b));
        if (std::abs(a-b) > 3e-6f*std::max(1.0f, std::abs(b))) {
            std::fprintf(stderr, "%s width=%d element=%zu expected=%.9g actual=%.9g error=%.9g\n",
                         operation, tokens, i, b, a, std::abs(a-b));
            std::abort();
        }
        nonzero |= a != 0.0f;
    }
    assert(nonzero);
}

void norm_check(ggml_backend_t backend, int tokens) {
    graph reference, combined;
    const auto run = [&](graph & g, bool block_fusion) {
        constexpr int width = 6656;
        auto * ctx = g.ctx.get();
        auto * x = g.input(width, tokens, 3);
        auto * residual = g.input(width, tokens, 17);
        auto * p = ggml_set_name(g.input(width, 1, 9), "blk.0.attn_post_norm.weight");
        auto * q = ggml_set_name(g.input(width, 1, 7), "blk.0.ffn_norm.weight");
        auto * first = ggml_rms_norm(ctx, x, 1e-8f);
        auto * scaled = ggml_mul(ctx, first, p);
        auto * sum = ggml_add(ctx, scaled, residual);
        auto * second = ggml_rms_norm(ctx, sum, 1e-6f);
        auto * output = ggml_mul(ctx, second, q);
        if (block_fusion) ggml_set_output(scaled);
        return g.eval(backend, output, sum);
    };
    const auto expected = run(reference, true);
    same("paired RMS", tokens, expected, run(combined, false));
}

void swiglu_check(ggml_backend_t backend, ggml_type type) {
    auto weights = context();
    auto * a = ggml_set_name(ggml_new_tensor_2d(weights.get(), type, 6656, 19968),
                             "blk.0.ffn_gate.weight");
    auto * b = ggml_set_name(ggml_new_tensor_2d(weights.get(), type, 6656, 19968),
                             "blk.0.ffn_up.weight");
    auto * buffer = ggml_backend_alloc_ctx_tensors(weights.get(), backend);
    assert(buffer);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill_weight(a, 11);
    fill_weight(b, 17);
    for (int n : {8, 16}) {
        graph reference, combined;
        const auto run = [&](graph & g, bool block_fusion) {
            auto * ctx = g.ctx.get();
            auto * x = g.input(6656, n, 3);
            auto * gate = ggml_mul_mat(ctx, a, x);
            auto * up = ggml_mul_mat(ctx, b, x);
            auto * output = ggml_swiglu_split(ctx, gate, up);
            if (block_fusion) ggml_set_output(gate);
            return g.eval(backend, output);
        };
        const auto expected = run(reference, true);
        same("packed SwiGLU", n, expected, run(combined, false));
    }
    ggml_backend_buffer_free(buffer);
}

void sigmoid_check(ggml_backend_t backend) {
    auto weights = context();
    auto * w = ggml_set_name(ggml_new_tensor_2d(weights.get(), GGML_TYPE_IQ3_XXS, 4096, 6656),
                             "blk.0.attn_output.weight");
    auto * buffer = ggml_backend_alloc_ctx_tensors(weights.get(), backend);
    assert(buffer);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill_weight(w, 29);
    for (int n : {64, 256, 512}) {
        graph reference, combined;
        const auto run = [&](graph & g, bool block_fusion) {
            auto * ctx = g.ctx.get();
            auto * gate = g.input(4096, n, 3);
            auto * value = g.input(4096, n, 19);
            auto * sigmoid = ggml_sigmoid(ctx, gate);
            auto * activation = ggml_mul(ctx, value, sigmoid);
            auto * output = ggml_mul_mat(ctx, w, activation);
            if (block_fusion) ggml_set_output(sigmoid);
            return g.eval(backend, output);
        };
        const auto expected = run(reference, true);
        same("wide sigmoid", n, expected, run(combined, false));
    }
    ggml_backend_buffer_free(buffer);
}

void log(enum ggml_log_level, const char * message, void * data) {
    auto & s = *static_cast<std::string *>(data);
    s.append(message);
    if (std::strstr(message, "Muse 38k-next")) std::fputs(message, stderr);
}

} // namespace

int main(int argc, char ** argv) {
    const char * mask = argc > 1 ? argv[1] : "000000040";
    const std::pair<const char *, const char *> env[] = {
        {"MUSE_38KN", "1"}, {"MUSE_38KN_MASK", mask}, {"MUSE_IQ", "27"},
        {"MUSE_IM", "1"}, {"MUSE_IQ2_ACCEL", "87"}, {"MUSE_LC_38D_FUSED", "1"},
        {"MUSE_38F_GSQ", "1"}, {"MUSE_SHARED_GATE", "3"}, {"MUSE_VERIFY8", "1"},
        {"MUSE_ATTN_GATE", "1"}, {"MUSE_RESIDUAL", "1"}, {"MUSE_PAIR", "31"}
    };
    for (const auto & entry : env) assert(_putenv_s(entry.first, entry.second) == 0);
    std::string trace;
    ggml_log_set(log, &trace);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    norm_check(backend, 16);
    norm_check(backend, 256);
    const auto bits = std::strtoull(mask, nullptr, 16);
    swiglu_check(backend, (bits & (UINT64_C(1) << 31)) ? GGML_TYPE_IQ3_XXS : GGML_TYPE_IQ2_S);
    sigmoid_check(backend);
    ggml_backend_free(backend);

    const bool enabled = (bits & UINT64_C(64)) != 0;
    for (const auto * message : {
            "Muse 38k-next packed FFN projection and SwiGLU active",
            "Muse 38k-next wide paired residual RMS normalization active",
            "Muse 38k-next wide attention gate and projection active"}) {
        if ((trace.find(message) != std::string::npos) != enabled) {
            std::fprintf(stderr, "%s\nExpected %s marker %s\n", trace.c_str(), enabled ? "active" : "absent", message);
            return 1;
        }
    }
    std::printf("38k-next linked CUDA fusion graph fixture passed mask=%s\n", mask);
}
