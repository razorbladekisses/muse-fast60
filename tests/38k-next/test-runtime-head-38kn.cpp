#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "muse-next/verify/interface.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {
constexpr int k = 6656;
constexpr int vocab = muse_verify::vocabulary;
constexpr int weight_chunk = 2048;

void require(bool allowed, const char * reason) {
    if (!allowed) {
        std::fprintf(stderr, "38k-next output head fixture: %s\n", reason);
        std::exit(EXIT_FAILURE);
    }
}

void env(const char * key, const char * value) {
#ifdef _WIN32
    require(_putenv_s(key, value) == 0, "environment setup failed");
#else
    require(setenv(key, value, 1) == 0, "environment setup failed");
#endif
}

using context_t = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using buffer_t = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

void init_weights(ggml_tensor * weight) {
    const int units = k/QK_K;
    std::vector<block_iq4_xs> batch(size_t(weight_chunk)*units);
    for (int row = 0; row < vocab; row += weight_chunk) {
        const int count = std::min(vocab - row, weight_chunk);
        for (int r = 0; r < count; ++r) {
            const int token = row + r;
            for (int b = 0; b < units; ++b) {
                auto & block = batch[r*units + b];
                block.d = token == 123456 ? 0x3c00 : (token % 3 ? 0x1200 : 0x1600);
                block.scales_h = 0xaaaa;
                std::memset(block.scales_l, 0x11, sizeof(block.scales_l));
                for (int j = 0; j < QK_K/2; ++j) {
                    block.qs[j] = token == 123456 ? 0xff : uint8_t((token*31 + b*69 + j*7) % 256);
                }
            }
        }
        ggml_backend_tensor_set(weight, batch.data(),
            size_t(row)*units*sizeof(block_iq4_xs), size_t(count)*units*sizeof(block_iq4_xs));
    }
}
} // namespace

int main(int argc, char ** argv) {
    const bool dense = argc == 2 && std::strcmp(argv[1], "dense") == 0;
    env("MUSE_38KN", "1");
    env("MUSE_38KN_MASK", "000000008");
    env("MUSE_38KN_VALIDATE", "1");
    env("MUSE_38F_GSQ", "1");
    env("MUSE_IM", "1");
    env("MUSE_IQ2_ACCEL", "82");
    env("MUSE_GEMM0", dense ? "3" : "2");
    env("GGML_CUDA_DISABLE_GRAPHS", "1");

    bool fused = false;
    ggml_log_set([](ggml_log_level, const char * msg, void * data) {
        if (std::strstr(msg, "IQ4_XS output projection and greedy reduction active")) {
            *static_cast<bool *>(data) = true;
        }
        std::fputs(msg, stderr);
    }, &fused);

    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>
        backend(ggml_backend_cuda_init(0), ggml_backend_free);
    require(bool(backend), "CUDA backend unavailable");
    const auto registry = ggml_backend_cuda_reg();
    const auto start = reinterpret_cast<muse_verify::begin>(ggml_backend_reg_get_proc_address(registry, "muse_verify_begin"));
    const auto stop = reinterpret_cast<muse_verify::end>(ggml_backend_reg_get_proc_address(registry, "muse_verify_end"));
    const auto get = reinterpret_cast<muse_verify::get>(ggml_backend_reg_get_proc_address(registry, "muse_verify_get"));
    const auto defer = reinterpret_cast<muse_verify::defer>(ggml_backend_reg_get_proc_address(registry, "muse_verify_defer_v1"));
    require(start && stop && get && defer, "greedy verification interface unavailable");

    const context_t weights(ggml_init({ggml_tensor_overhead(), nullptr, true}), ggml_free);
    require(bool(weights), "weight metadata allocation failed");
    auto * weight = ggml_new_tensor_2d(weights.get(), GGML_TYPE_IQ4_XS, k, vocab);
    ggml_set_name(weight, "output.weight");
    const buffer_t weight_storage(ggml_backend_alloc_ctx_tensors(weights.get(), backend.get()), ggml_backend_buffer_free);
    require(bool(weight_storage), "weight storage allocation failed");
    ggml_backend_buffer_set_usage(weight_storage.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    init_weights(weight);

    for (int rows : {8, 16}) {
        const context_t ctx(ggml_init({8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}), ggml_free);
        require(bool(ctx), "graph metadata allocation failed");
        auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, rows);
        ggml_set_input(x);
        auto * raw = ggml_mul_mat(ctx.get(), weight, x);
        ggml_set_name(raw, "test_project");
        auto * scaled = ggml_scale(ctx.get(), raw, 0.196116f);
        auto * inverse = ggml_scale(ctx.get(), scaled, 0.05f);
        auto * tanh = ggml_tanh(ctx.get(), inverse);
        auto * out = ggml_scale(ctx.get(), tanh, 20.f);
        ggml_set_name(out, "result_output");
        ggml_set_output(out);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, out);

        const buffer_t buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
        require(bool(buffer), "graph storage allocation failed");
        std::vector<float> activation(size_t(k)*rows);
        for (size_t i = 0; i < activation.size(); ++i) {
            activation[i] = 0.125f + 0.0078125f*float((i*337 + i/19) % 31);
        }
        ggml_backend_tensor_set(x, activation.data(), 0, sizeof(float)*activation.size());

        std::vector<float> ordinary(size_t(vocab)*rows), transformed(ordinary.size());
        require(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS, "reference graph failed");
        ggml_backend_tensor_get(out, ordinary.data(), 0, sizeof(float)*ordinary.size());

        muse_verify::tree plan{};
        plan.size = rows;
        plan.compact = true;
        plan.recycle = true;
        plan.parent[0] = -1;
        for (int i = 0; i < rows; ++i) plan.token[i] = i + 42;
        const auto ticket = start(&plan);
        require(ticket != 0, "greedy tree could not be armed");
        require(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS, "fused graph failed");
        require(defer(backend.get(), out), "greedy results could not be deferred");
        stop(ticket);
        muse_verify::answer answer;
        require(get(ticket, &answer), "no greedy receipt");
        ggml_backend_tensor_get(out, transformed.data(), 0, sizeof(float)*transformed.size());
        require(std::memcmp(ordinary.data(), transformed.data(), ordinary.size()*sizeof(float)) == 0,
                "fused logits differ from the original output graph");

        std::vector<int> order(vocab);
        for (int id = 0; id < vocab; ++id) order[id] = id;
        std::partial_sort(order.begin(), order.begin() + 4, order.end(), [&](int a, int b) {
            return ordinary[a] > ordinary[b] || (ordinary[a] == ordinary[b] && a < b);
        });
        require(muse_verify::validate(plan, answer) && answer.token[0] == order[0], "greedy winner differs");
        require(answer.alternatives[0].count == 4, "recycle lost candidates");
        for (int i = 0; i < 4; ++i) {
            require(answer.alternatives[0].data[i].id == order[i] &&
                    answer.alternatives[0].data[i].logit == ordinary[order[i]], "recycle order differs");
        }
    }
    require(fused, "the production fusion was never dispatched");
    ggml_log_set(nullptr, nullptr);
    std::puts("38k-next output head graph and greedy receipts match original CUDA");
}
