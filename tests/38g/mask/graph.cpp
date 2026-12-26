#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "muse-group-paths.h"
#include "muse-tree-visibility.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

static void check(bool ok, const char * message) {
    if (ok) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

static void fill_values(std::vector<float> & values, uint32_t seed) {
    for (auto & value : values) {
        seed = seed*1664525u + 1013904223u;
        value = (float((seed >> 16) % 201) - 100.f)*0.002f;
    }
}

static void test(ggml_backend_t backend, int rows, int keys, ggml_type quant, bool grouped, bool shared_prefix) {
    const int d = 128;
    const int nq_heads = 32;
    const int nk_heads = 2;
    const int groups = rows/2;
    const int key_prefix = keys - rows*3;
    const int anchor = keys + 100;
    std::array<int, 32> parent{}, depth{}, slots{};
    parent[0] = -1;
    for (int i = 0; i < rows; ++i) {
        if (i) {
            parent[i] = (i % 3 == 0) ? (i - 2) : (i - 1);
            depth[i] = 1 + depth[parent[i]];
        }
        slots[i] = key_prefix + 3*((i*5) % rows);
    }
    const auto paths = grouped ? muse_plan_group_paths(parent.data(), rows) : muse_group_paths{};
    check(!grouped || bool(paths), "Fixture exceeded tree group capacity");
    const muse_visibility::tree pred(parent.data(), depth.data(), rows, anchor);
    auto * ctx = ggml_init({ggml_tensor_overhead()*80 + 2*ggml_graph_overhead_custom(96, false), nullptr, true});
    check(ctx != nullptr, "Context allocation failed");
    auto * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, rows, nq_heads, 1);
    auto * k     = ggml_new_tensor_4d(ctx, quant, d, keys, nk_heads, 1);
    auto * v     = ggml_new_tensor_4d(ctx, quant, d, keys, nk_heads, 1);
    auto * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, keys, rows);
    auto * map   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, keys, groups);
    auto * query = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    auto * bounds = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    auto * meta   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, keys + 2);
    auto * old = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.f/std::sqrt(float(d)), 0.f, 0.f);
    auto * compact = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.f/std::sqrt(float(d)), 0.f, 0.f);
    for (auto * t : {old, compact}) {
        t->src[5] = grouped ? map : nullptr;
        t->src[8] = grouped ? query : nullptr;
        t->src[9] = t == compact ? meta : grouped ? bounds : nullptr;
        t->op_params[9] = grouped || t == compact ? 0x4d545245 : 0;
        t->op_params[10] = (shared_prefix ? 2 : 0) | (t == compact ? 4 : 0);
        ggml_prec_set_acc(t, GGML_PREC_F32);
        check(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), t), "CUDA rejected the descriptor");
    }
    auto * device = ggml_backend_get_device(backend);
    auto invalid = *compact;
    auto invalid_k = *k;
    invalid.src[1] = &invalid_k;
    invalid_k.type = GGML_TYPE_F16;
    check(!ggml_backend_dev_supports_op(device, &invalid), "CUDA accepted an unsupported KV format");
    invalid_k = *k;
    --invalid_k.ne[1];
    check(!ggml_backend_dev_supports_op(device, &invalid), "CUDA accepted an unpadded KV layout");
    invalid = *compact;
    auto invalid_q = *q;
    invalid.src[0] = &invalid_q;
    invalid_q.ne[2] /= 2;
    check(!ggml_backend_dev_supports_op(device, &invalid), "CUDA accepted an unsupported Q head count");
    auto * g_old = ggml_new_graph_custom(ctx, 96, false);
    auto * g_compact = ggml_new_graph_custom(ctx, 96, false);
    ggml_build_forward_expand(g_old, old);
    ggml_build_forward_expand(g_compact, compact);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "GPU allocation failed");

    std::vector<int32_t> maps(keys*groups);
    std::vector<uint32_t> packed(keys + 2);
    packed[0] = key_prefix;
    packed[1] = keys;
    for (int j = 0; j < keys; ++j) {
        packed[j + 2] = (j % 41 == 0) ? 0 : pred.history(anchor - keys + j, 1024);
    }
    for (int j = 0; j < rows; ++j) packed[slots[j] + 2] = pred.ancestors[j];
    std::vector<ggml_fp16_t> masks(keys*rows);
    for (int g = 0; grouped && g < groups; ++g) {
        auto * table = maps.data() + g*keys;
        std::iota(table, table + keys, 0);
        for (int j = 0; j < rows; ++j) table[slots[j]] = slots[paths.maps[g][j]];
    }
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < keys; ++j) {
            const int key = grouped ? maps[paths.query_group[i]*keys + j] : j;
            const auto bits = packed[key + 2];
            masks[i*keys + j] = (bits & (uint32_t(1) << i)) ? 0 : 0xfc00u;
        }
    }
    ggml_backend_tensor_set(mask, masks.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(meta, packed.data(), 0, ggml_nbytes(meta));
    ggml_backend_tensor_set(bounds, packed.data(), 0, ggml_nbytes(bounds));
    ggml_backend_tensor_set(map, maps.data(), 0, ggml_nbytes(map));
    if (grouped) ggml_backend_tensor_set(query, paths.query_group, 0, ggml_nbytes(query));

    std::vector<float> input(ggml_nelements(q));
    fill_values(input, 6);
    ggml_backend_tensor_set(q, input.data(), 0, ggml_nbytes(q));
    for (auto * t : {k, v}) {
        input.resize(ggml_nelements(t));
        fill_values(input, t == k ? 333 : 966);
        std::vector<uint8_t> quantized(ggml_nbytes(t));
        check(ggml_quantize_chunk(quant, input.data(), quantized.data(), 0, keys*nk_heads, d, nullptr) == quantized.size(),
              "Unexpected quantized size");
        ggml_backend_tensor_set(t, quantized.data(), 0, quantized.size());
    }

    for (int repeat = 0; repeat < 3; ++repeat) {
        check(ggml_backend_graph_compute(backend, g_old) == GGML_STATUS_SUCCESS, "Dense mask graph failed");
        check(ggml_backend_graph_compute(backend, g_compact) == GGML_STATUS_SUCCESS, "Compact mask graph failed");
        std::vector<float> a(ggml_nelements(old)), b(a.size());
        ggml_backend_tensor_get(old, a.data(), 0, ggml_nbytes(old));
        ggml_backend_tensor_get(compact, b.data(), 0, ggml_nbytes(compact));
        float max_difference = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            check(std::isfinite(a[i]) && std::isfinite(b[i]), "Nonfinite output");
            max_difference = std::max(max_difference, std::fabs(a[i] - b[i]));
        }
        check(max_difference <= 1e-6f, "Compact visibility changed grouped attention output");
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    auto * backend = ggml_backend_cuda_init(0);
    check(backend != nullptr, "Cannot initialize CUDA backend");
    for (const auto quant : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (const int rows : {8, 16, 24, 32}) {
            for (const int keys : {256, 2048, 4352}) {
                test(backend, rows, keys, quant, false, false);
                if (rows <= 16) {
                    test(backend, rows, keys, quant, true, false);
                    test(backend, rows, keys, quant, true, true);
                }
            }
        }
    }
    ggml_backend_free(backend);
    std::puts("Grouped CUDA tree visibility matched the dense masks");
}
