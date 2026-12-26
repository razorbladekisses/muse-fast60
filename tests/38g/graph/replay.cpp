#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void require(bool ok, const char *error) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", error);
        std::exit(1);
    }
}

void set_kv(ggml_tensor *tensor, unsigned offset) {
    const size_t count = size_t(ggml_nelements(tensor));
    std::vector<float> input(count);
    std::vector<ggml_fp16_t> weights(count);
    for (size_t i = 0; i < count; ++i) {
        input[i] = 0.0125f * (int((i * 31 + i / 13 + offset) % 137) - 68);
    }
    ggml_fp32_to_fp16_row(input.data(), weights.data(), count);
    ggml_backend_tensor_set(tensor, weights.data(), 0, ggml_nbytes(tensor));
}

} // namespace

int main(int argc, char **argv) {
    require(argc == 2, "Output path required.");
    auto *backend = ggml_backend_cuda_init(0);
    require(backend != nullptr, "CUDA backend unavailable.");
    const size_t capacity = 32;
    auto *ctx = ggml_init({capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false), nullptr, true});
    require(ctx != nullptr, "GGML context allocation failed.");
    constexpr int keys = 4352;
    constexpr int queries = 8;
    auto *input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, queries, 2);
    auto *k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, keys, 2);
    auto *v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, keys, 2);
    auto *mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, keys, queries);
    auto *norm = ggml_rms_norm(ctx, input, 1e-5f);
    auto *q = ggml_scale(ctx, norm, 0.55f);
    auto *attention = ggml_flash_attn_ext(ctx, q, k, v, mask, 0.08838835f, 0.0f, 0.0f);
    auto *next_q = ggml_cont(ctx, ggml_permute(ctx, attention, 0, 2, 1, 3));
    next_q = ggml_scale(ctx, ggml_rms_norm(ctx, next_q, 1e-4f), 0.75f);
    auto *next = ggml_flash_attn_ext(ctx, next_q, k, v, mask, 0.08838835f, 0.0f, 0.0f);
    auto *out = ggml_scale(ctx, ggml_add(ctx, attention, next), 0.125f);
    ggml_set_output(out);
    auto *graph = ggml_new_graph_custom(ctx, capacity, false);
    ggml_build_forward_expand(graph, out);
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, "CUDA testing buffer allocation failed.");
    std::vector<ggml_fp16_t> zeros(size_t(keys) * queries, 0);
    ggml_backend_tensor_set(mask, zeros.data(), 0, ggml_nbytes(mask));
    set_kv(k, 13);
    set_kv(v, 41);

    std::FILE *file = std::fopen(argv[1], "wb");
    require(file != nullptr, "Cannot open output file.");
    std::vector<float> data(size_t(ggml_nelements(input)));
    std::vector<float> result(size_t(ggml_nelements(out)));
    std::vector<float> previous;
    for (int run = 0; run < 8; ++run) {
        std::fprintf(stderr, "Graph check iteration %d\n", run);
        // Mutate input each time. Change a node parameter mid-run to force recapture.
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = 0.013f * (int((i * 7 + i / 29 + run * 7) % 101) - 50);
        }
        ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
        if (run == 4) {
            const float eps = 0.25f;
            std::memcpy(norm->op_params, &eps, sizeof(eps));
        }
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "CUDA graph execution failed.");
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        require(std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }), "Non-finite result.");
        require(previous != result, "Changing the input had no effect.");
        require(std::fwrite(result.data(), sizeof(float), result.size(), file) == result.size(), "Cannot write result.");
        previous = result;
    }
    require(std::fclose(file) == 0, "Cannot close output file.");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
