// Exercise the actual mapped CUDA backend and graph dispatch with synthetic Q4_0
// tensors. No model, sampler, cache file or timing harness is used.
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "muse-38j-mask.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
const int n_kv = std::getenv("MUSE_QA_LONG_KV") ? 1048576 : 73728;
const int history = n_kv - 64;
uint64_t request = 9;
int replacement = 0;
constexpr int dim = 128;
constexpr int kv_heads = 2;
constexpr int heads = 32;
constexpr int bytes = dim / 32 * 18;
constexpr float scale = 0.08838834764831845f;
using mapped_fn = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
using invalidate_fn = void (*)(const void *, int, int, const void *);
using phase_fn = void (*)(uint64_t, int64_t, int64_t, int32_t);
using verify_fn = void (*)(int, int32_t);
using physical_fn = void (*)(int32_t, int32_t, int32_t);
using support_fn = bool (*)(ggml_backend_dev_t);

template<class F> F lookup(const char * name) {
    auto proc = ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), name);
    if (!proc) std::fprintf(stderr, "Missing CUDA procedure %s\n", name);
    assert(proc);
    return reinterpret_cast<F>(proc);
}

// Change both K and V inside and between staging strips. Ordinary masks
// also hide interior pages, with different holes for each query.
bool varied = false;
int key_value(int head, int row) {
    if (row >= history) return 4;
    return varied ? (row/509 + row/65536 + head*3) % 7 - 3 : 0;
}
bool hidden(int row, int q) { return (row/256 + 3*q)%9 == 1; }
float query_scalar(int head, int q) {
    return varied ? float(((5*q+head)%9)-4)*0.0625f : 0.25f;
}

int v_value(int head, int row) {
    if (varied && row < history) return (row/257 + 3*(row/16384) + 2*head)%11 - 5;
    if (row < history) return (head == 0 ? -2 : 3) + replacement;
    return (row - history + 5 * head) % 11 - 5;
}

void fill(ggml_tensor * base, bool values) {
    std::vector<unsigned char> data(ggml_nbytes(base));
    for (int r = 0; r < n_kv; ++r) {
        for (int h = 0; h < kv_heads; ++h) {
            const int x = values ? v_value(h, r) : key_value(h, r);
            auto * row = data.data() + (r*kv_heads + h)*bytes;
            for (int b = 0; b < bytes; b += 18) {
                row[b] = 0; row[b + 1] = 0x3c; // half(1)
                std::fill(row + b + 2, row + b + 18, static_cast<unsigned char>((x + 8)*17));
            }
        }
    }
    ggml_backend_tensor_set(base, data.data(), 0, data.size());
}

// The selective fixture uses identical history so page identity is immaterial.
// For full-cache verification, group the visible historical rows by key and
// compute a separate double-precision softmax reference for each query head.
void check_output(const std::vector<float> & output, int width, int retained,
                  const int * parent, const uint32_t * slots, bool compact) {
    double worst = 0.;
    for (int q = 0; q < width; ++q) {
        int counts[kv_heads][7]{}, totals[kv_heads][7]{};
        if (varied) {
            assert(retained == n_kv);
            for (int row=0; row<history; ++row) {
                if (!compact && hidden(row, q)) continue;
                for (int h=0; h<kv_heads; ++h) {
                    const int group = key_value(h, row) + 3;
                    ++counts[h][group];
                    totals[h][group] += v_value(h, row);
                }
            }
        }
        for (int h = 0; h < heads; ++h) {
            const int kvh = h / (heads / kv_heads);
            const double factor = double(scale)*dim*query_scalar(h,q);
            const double w = std::exp(factor*4);
            double sum = varied ? 0 : retained - (n_kv - history);
            double product = sum * v_value(kvh, 0);
            if (varied) for (int k=0; k<7; ++k) {
                const double weight = std::exp(factor*(k-3));
                sum += counts[kvh][k]*weight;
                product += totals[kvh][k]*weight;
            }
            for (int a = q; a >= 0; a = parent[a]) {
                sum += w;
                product += w * v_value(kvh, slots[a]);
            }
            for (int d = 0; d < dim; ++d) {
                const float actual = output[(q*heads + h)*dim + d];
                assert(std::isfinite(actual));
                worst = std::max(worst, std::abs(double(actual) - product/sum));
            }
        }
    }
    std::printf("CUDA attention %d rows, %d retained, peak deviation %.7f\n", width, retained, worst);
    std::fflush(stdout);
    // Bound the varied dense result separately from the high-valued tree head.
    assert(worst < (varied ? 0.0002 : 0.015));
}

void run(ggml_backend_t device, ggml_tensor * keys, ggml_tensor * values, int width, bool compact,
         int generated, int expected_rows, bool observe = false) {
    auto * ctx = ggml_init({2u << 20, nullptr, true});
    assert(ctx);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, width, heads);
    auto * desc = compact ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, muse38j::tree_mask_words(width)) : nullptr;
    auto * mask = compact ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, width);
    auto * output = ggml_flash_attn_ext(ctx, q, keys, values, mask, scale, 0.f, 0.f);
    if (compact) {
        output->src[9] = desc;
        output->op_params[10] = muse38j::tree_mask_flag;
    }
    ggml_set_output(output);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    assert(ggml_backend_supports_op(device, output));
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, device);
    assert(buffer);
    int parent[16];
    uint32_t slots[16];
    int32_t descriptor[33] = {};
    for (int i = 0; i < width; ++i) {
        parent[i] = i ? (i-1)/2 : -1;
        slots[i] = history + (5*i + 3)%width;
    }
    assert(muse38j::plan_tree_mask(descriptor, width, history, n_kv, slots, parent));
    if (compact) {
        ggml_backend_tensor_set(desc, descriptor, 0, ggml_nbytes(desc));
    } else {
        std::vector<uint16_t> full(n_kv*width, muse38j::tree_drop);
        for (int i = 0; i < width; ++i) {
            auto * row = full.data() + n_kv*i;
            std::fill_n(row, history, uint16_t(0));
            if (varied) for (int j=0; j<history; ++j) {
                if (hidden(j, i)) row[j] = muse38j::tree_drop;
            }
            for (int a = i; a >= 0; a = parent[a]) row[slots[a]] = 0;
        }
        ggml_backend_tensor_set(mask, full.data(), 0, ggml_nbytes(mask));
    }
    std::vector<float> queries(dim*width*heads);
    for (int h=0; h<heads; ++h) for (int i=0; i<width; ++i) {
        std::fill_n(queries.data() + (h*width+i)*dim, dim, query_scalar(h, i));
    }
    ggml_backend_tensor_set(q, queries.data(), 0, ggml_nbytes(q));
    auto phase = lookup<phase_fn>("dense_attention_phase_v1");
    auto verify = lookup<verify_fn>("dense_attention_verify_v1");
    phase(request, observe ? 8 : -1, generated, width);
    if (!observe) {
        verify(1, history + 1);
        lookup<physical_fn>("dense_attention_physical_v1")(history + 1, int32_t(slots[0]) + 1, width);
    }
    assert(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(device);
    if (!observe) verify(2, 0);
    phase(0, -1, 0, 0);
    std::vector<float> answer(queries.size());
    ggml_backend_tensor_get(output, answer.data(), 0, ggml_nbytes(output));
    check_output(answer, width, expected_rows, parent, slots, compact);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
} // namespace

int main() {
    auto * device = ggml_backend_cuda_init(0);
    assert(device);
    assert(lookup<support_fn>("muse_38j_mask_v1")(ggml_backend_get_device(device)));
    auto * buft = lookup<mapped_fn>("muse_host_kv_type_v1")(ggml_backend_cuda_buffer_type(0));
    assert(buft);
    auto * ctx = ggml_init({1u << 20, nullptr, true});
    assert(ctx);
    auto * key = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, dim*kv_heads, n_kv);
    auto * val = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, dim*kv_heads, n_kv);
    ggml_set_name(key, "cache_k_l3");
    ggml_set_name(val, "cache_v_l3");
    auto * k = ggml_view_3d(ctx, key, dim, n_kv, kv_heads, bytes*kv_heads, bytes, 0);
    auto * v = ggml_view_3d(ctx, val, dim, n_kv, kv_heads, bytes*kv_heads, bytes, 0);
    auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    assert(buffer);
    fill(key, false);
    fill(val, true);
    auto dirty = lookup<invalidate_fn>("muse_lc_dirty_v2");
    dirty(key->data, history, 16, key->data);
    dirty(val->data, history, 16, key->data);
    // Seed question evidence, verify dense and sparse trees, then exercise the
    // periodic refresh with a compact mask and reuse its evidence.
    run(device, k, v, 8, false, 0, n_kv, true);
    run(device, k, v, 8, true, 1, n_kv);
    run(device, k, v, 16, false, 2, n_kv);
    run(device, k, v, 16, true, 3, n_kv);
    run(device, k, v, 16, true, 9, 24576);
    run(device, k, v, 8, true, 17, 24576);
    run(device, k, v, 16, false, 25, 24576);
    run(device, k, v, 8, false, 33, 24576);
    run(device, k, v, 16, true, 128, n_kv);
    run(device, k, v, 8, true, 136, 24576);
    if (std::getenv("MUSE_QA_REWRITE")) {
        // A new sequence installs different values into the same backing
        // store. Previously admitted history must no longer be visible.
        ++request;
        replacement = -1;
        fill(val, true);
        dirty(val->data, 0, n_kv, key->data);
        run(device, k, v, 8, false, 0, n_kv, true);
        run(device, k, v, 8, true, 1, n_kv);
        run(device, k, v, 16, true, 9, 24576);
        run(device, k, v, 16, true, 17, 24576);
        run(device, k, v, 8, true, 25, 24576);
    }
    if (std::getenv("MUSE_QA_VARIED")) {
        ++request;
        varied = true;
        fill(key, false);
        fill(val, true);
        dirty(key->data, 0, n_kv, key->data);
        dirty(val->data, 0, n_kv, key->data);
        run(device, k, v, 8, false, 0, n_kv, true);
        run(device, k, v, 8, true, 1, n_kv);
        run(device, k, v, 16, false, 2, n_kv);
        run(device, k, v, 16, true, 3, n_kv);
        std::printf("38j varied keys and interior masks verified nkv=%d\n", n_kv);
    }
    dirty(key->data, 0, -1, key->data);
    dirty(val->data, 0, -1, key->data);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(device);
    std::puts("38j mapped CUDA graph validation passed");
}
