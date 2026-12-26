#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(MUSE_DIRECT_TEST)
#include "muse-38g-persist.cuh"
#endif

static void check(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static void run_case(ggml_backend_t backend, int heads, int tokens, bool use_factors, bool yarn, bool padded, bool observable_norm, bool reuse_allocations = false) {
    constexpr int width = 128;
    ggml_context * ctx = ggml_init({32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true});
    check(ctx != nullptr, "ggml context allocation failed");
    ggml_tensor * storage = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width + (padded ? 4 : 0), heads, tokens);
    ggml_set_input(storage);
    ggml_tensor * input = padded ? ggml_view_3d(ctx, storage, width, heads, tokens, storage->nb[1], storage->nb[2], 0) : storage;
    ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tokens);
    ggml_tensor * factors = use_factors ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width / 2) : nullptr;
    // A second projection source keeps the Q/K chains independent.
    ggml_tensor * key_storage = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 2, tokens);
    ggml_set_input(key_storage);
    ggml_tensor * out[2][2];
    ggml_tensor * preserved[2][2];
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, input);
    for (int candidate = 0; candidate < 2; ++candidate) {
        for (int key = 0; key < 2; ++key) {
            preserved[candidate][key] = ggml_rms_norm(ctx, key ? key_storage : input, 1e-5f);
            if (observable_norm) {
                ggml_set_output(preserved[candidate][key]);
            }
            auto * mul = ggml_mul(ctx, preserved[candidate][key], weight);
            ggml_set_name(mul, candidate ? (key ? "Kcur_normed-0" : "Qcur_normed-0") : "comparison");
            out[candidate][key] = ggml_rope_ext(ctx, mul, positions, factors, width, GGML_ROPE_TYPE_NORMAL, 4096,
                                               500000.0f, yarn ? 0.25f : 1.0f, yarn ? 1.0f : 0.0f, 1.0f,
                                               32.0f, 1.0f);
            ggml_set_output(out[candidate][key]);
            ggml_build_forward_expand(graph, out[candidate][key]);
        }
    }

    ggml_backend_buffer_t buffer = nullptr;
    ggml_gallocr_t allocator = nullptr;
    if (reuse_allocations) {
        allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        check(allocator && ggml_gallocr_alloc_graph(allocator, graph), "CUDA graph allocation failed");
    } else {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        check(buffer != nullptr, "CUDA tensor allocation failed");
    }
    std::vector<float> input_data(ggml_nelements(storage));
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = float(int((i * 877) % 32749) - 16374) / 16384.0f;
    }
    std::vector<float> w(width);
    std::vector<float> ff(width / 2);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = 0.75f + float(i % 12) / 16.0f;
    }
    for (size_t i = 0; i < ff.size(); ++i) {
        ff[i] = 0.75f + float(i % 7) / 16.0f;
    }
    std::vector<int32_t> pos(tokens);
    for (int i = 0; i < tokens; ++i) {
        pos[i] = i % 3 == 0 ? i : (i % 3 == 1 ? 262144 + i : 1048000 + i);
    }
    ggml_backend_tensor_set(storage, input_data.data(), 0, ggml_nbytes(storage));
    ggml_backend_tensor_set(key_storage, input_data.data(), 0, ggml_nbytes(key_storage));
    ggml_backend_tensor_set(weight, w.data(), 0, ggml_nbytes(weight));
    ggml_backend_tensor_set(positions, pos.data(), 0, ggml_nbytes(positions));
    if (factors) {
        ggml_backend_tensor_set(factors, ff.data(), 0, ggml_nbytes(factors));
    }
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "CUDA graph execution failed");

#if defined(MUSE_DIRECT_TEST)
    // Run the candidate directly with the CUDA backend's original graph
    // allocation. This isolates arithmetic before checking live dispatch.
    if (tokens <= muse38g::persistent::max_tokens && !observable_norm && !reuse_allocations) {
        muse38g::persistent::qk_params qp, kp;
        const int n_nodes = ggml_graph_n_nodes(graph);
        check(muse38g::persistent::matches(graph, n_nodes - 6), "Query candidate is not fusible");
        check(muse38g::persistent::matches(graph, n_nodes - 3), "Key candidate is not fusible");
        check(muse38g::persistent::parameters(graph, n_nodes - 6, qp), "Invalid query parameters");
        check(muse38g::persistent::parameters(graph, n_nodes - 3, kp), "Invalid key parameters");
        muse38g::persistent::qk_norm_rope<<<4, 128>>>(qp, kp);
        check(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess, "Direct CUDA execution failed");
    }
#endif

    const auto compare = [&](ggml_tensor * lhs, ggml_tensor * rhs, int key) {
        std::vector<float> reference(ggml_nelements(lhs));
        std::vector<float> fused(reference.size());
        ggml_backend_tensor_get(lhs, reference.data(), 0, ggml_nbytes(lhs));
        ggml_backend_tensor_get(rhs, fused.data(), 0, ggml_nbytes(rhs));
        if (std::memcmp(reference.data(), fused.data(), ggml_nbytes(lhs)) != 0) {
            for (size_t i = 0; i < reference.size(); ++i) {
                if (std::memcmp(&reference[i], &fused[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "heads=%d tokens=%d factors=%d yarn=%d padded=%d observable=%d key=%d idx=%zu got=%.9g ref=%.9g\n",
                                 heads, tokens, use_factors, yarn, padded, observable_norm, key, i, fused[i], reference[i]);
                    std::exit(1);
                }
            }
        }
    };
    for (int key = 0; key < 2; ++key) {
        compare(out[0][key], out[1][key], key);
        if (observable_norm) {
            compare(preserved[0][key], preserved[1][key], key);
        }
    }
    if (allocator) {
        ggml_gallocr_free(allocator);
    } else {
        ggml_backend_buffer_free(buffer);
    }
    ggml_free(ctx);
}

int main() {
    auto * backend = ggml_backend_cuda_init(0);
    check(backend != nullptr, "CUDA device initialization failed");
    for (int heads : {2, 32}) {
        for (int tokens : {1, 8, 16, 24, 32}) {
            for (bool factors : {false, true}) {
                for (bool yarn : {false, true}) {
                    for (bool padded : {false, true}) {
                        run_case(backend, heads, tokens, factors, yarn, padded, false);
                    }
                }
            }
        }
    }
    run_case(backend, 32, 16, false, false, false, true);
    run_case(backend, 32, 33, false, false, false, false);
    run_case(backend, 32, 16, false, false, false, false, true);
    ggml_backend_free(backend);
    std::printf("Q/K RMSNorm and RoPE graph outputs are byte-exact\n");
}
