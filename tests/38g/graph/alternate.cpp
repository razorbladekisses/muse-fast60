#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

// These four graphs intentionally share the same first operation and CUDA
// backend. A cache indexed by node alone would never replay in this sequence.
int main(int argc, char **argv) {
    assert(argc == 2);
    auto *backend = ggml_backend_cuda_init(0);
    assert(backend);
    constexpr int keys = 65792, dim = 128, heads = 2, max_q = 32;
    auto *ctx = ggml_init({1024*1024, nullptr, true});
    assert(ctx);
    auto *in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, max_q, heads);
    auto *norm = ggml_rms_norm(ctx, in, 1e-5f);
    auto *k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, keys, heads);
    auto *v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, keys, heads);
    std::array<ggml_cgraph *,4> graphs{};
    std::array<ggml_tensor *,4> outputs{}, masks{};
    for (int i = 0; i < 4; ++i) {
        const int nq = 8*(i+1);
        auto *view = ggml_view_3d(ctx, norm, dim, nq, heads, norm->nb[1], norm->nb[2], 0);
        auto *q = ggml_scale(ctx, ggml_cont(ctx, view), 0.55f);
        masks[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, keys, nq);
        auto *attention = ggml_flash_attn_ext(ctx, q, k, v, masks[i], 0.08838835f, 0.0f, 0.0f);
        outputs[i] = ggml_scale(ctx, attention, 0.125f);
        ggml_set_output(outputs[i]);
        graphs[i] = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(graphs[i], outputs[i]);
        assert(ggml_graph_node(graphs[i], 0) == norm);
    }
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    std::vector<ggml_fp16_t> weights(size_t(ggml_nelements(k)));
    std::array<ggml_fp16_t,97> codes{};
    for (int i = 0; i < 97; ++i) codes[i] = ggml_fp32_to_fp16((i - 48) * 0.021f);
    for (auto *t : {k, v}) {
        for (size_t j = 0; j < weights.size(); ++j) weights[j] = codes[(j*31 + j/73 + (t == k ? 3 : 13))%97];
        ggml_backend_tensor_set(t, weights.data(), 0, ggml_nbytes(t));
    }
    for (auto *t : masks) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
    auto *file = std::fopen(argv[1], "wb");
    assert(file);
    std::vector<float> data(size_t(ggml_nelements(in)));
    std::array<std::vector<float>,4> previous;
    for (int step = 0; step < 20; ++step) {
        const int i = step % 4;
        for (size_t j = 0; j < data.size(); ++j) data[j] = (int((j*7 + j/29 + step*7)%101) - 50)*0.013f;
        ggml_backend_tensor_set(in, data.data(), 0, ggml_nbytes(in));
        assert(ggml_backend_graph_compute(backend, graphs[i]) == GGML_STATUS_SUCCESS);
        std::vector<float> result(size_t(ggml_nelements(outputs[i])));
        ggml_backend_tensor_get(outputs[i], result.data(), 0, ggml_nbytes(outputs[i]));
        assert(std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }));
        assert(previous[i] != result);
        assert(std::fwrite(result.data(), sizeof(float), result.size(), file) == result.size());
        previous[i] = result;
    }
    assert(!std::fclose(file));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    std::puts("All four alternating widths produced finite changing outputs");
}
