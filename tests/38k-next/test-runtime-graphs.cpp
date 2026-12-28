#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int dim = 128;
constexpr int heads = 32;
constexpr int kv_heads = 2;
constexpr int resident_rows = 2304;
constexpr int mapped_rows = 65792;
constexpr int head_bytes = (dim / 32) * 18;

using mapped_fn = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);

struct kv_cache {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * k = nullptr;
    ggml_tensor * v = nullptr;
    int rows;

    kv_cache(ggml_backend_buffer_type_t type, int n_rows) : rows(n_rows) {
        ctx = ggml_init({1u << 20, nullptr, true});
        assert(ctx);
        auto * key = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, dim * kv_heads, rows);
        auto * val = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, dim * kv_heads, rows);
        ggml_set_name(key, "cache_k_l0");
        ggml_set_name(val, "cache_v_l0");
        k = ggml_view_3d(ctx, key, dim, rows, kv_heads, head_bytes * kv_heads, head_bytes, 0);
        v = ggml_view_3d(ctx, val, dim, rows, kv_heads, head_bytes * kv_heads, head_bytes, 0);
        buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, type);
        assert(buffer);

        std::vector<uint8_t> bytes(ggml_nbytes(key), 0);
        ggml_backend_tensor_set(key, bytes.data(), 0, bytes.size());
        for (int row = 0; row < rows; ++row) {
            for (int head = 0; head < kv_heads; ++head) {
                auto * begin = bytes.data() + (row * kv_heads + head) * head_bytes;
                const int value = (row == 0 ? 1 : 3) + head;
                for (int offset = 0; offset < head_bytes; offset += 18) {
                    begin[offset] = 0;
                    begin[offset + 1] = 0x3c;
                    std::fill_n(begin + offset + 2, 16, uint8_t((value + 8) * 17));
                }
            }
        }
        ggml_backend_tensor_set(val, bytes.data(), 0, bytes.size());
    }

    ~kv_cache() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
};

struct verification {
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * mask = nullptr;
    ggml_tensor * mapped_mask = nullptr;
    ggml_tensor * final = nullptr;
    ggml_tensor * mapped_out = nullptr;
    int width;

    verification(ggml_backend_t device, int rows, const kv_cache & resident, const kv_cache & mapped,
                 ggml_tensor * shared_op, ggml_tensor * ffn) : width(rows) {
        ctx = ggml_init({2u << 20, nullptr, true});
        assert(ctx);
        auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, width, heads);
        auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6656, width);
        mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, resident.rows, width);
        mapped_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, mapped.rows, width);
        auto * scaled = ggml_scale(ctx, q, 1.f);
        scaled = ggml_scale(ctx, scaled, 0.5f);
        scaled = ggml_scale(ctx, scaled, 2.f);
        auto * resident_out = ggml_flash_attn_ext(ctx, scaled, resident.k, resident.v, mask, 0.0883883476f, 0.f, 0.f);
        final = ggml_scale(ctx, resident_out, 2.f);
        final = ggml_scale(ctx, final, 0.5f);

        // A long mapped layer makes this a live-attention graph. It must
        // read the current mask, even while resident attention replays.
        mapped_out = ggml_flash_attn_ext(ctx, q, mapped.k, mapped.v, mapped_mask, 0.0883883476f, 0.f, 0.f);
        auto * up = ggml_mul_mat(ctx, ffn, input);
        auto * pad = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        auto * tail = pad;
        for (int i = 0; i < 510; ++i) tail = ggml_reshape_1d(ctx, tail, 1);

        graph = ggml_new_graph_custom(ctx, 1024, false);
        ggml_build_forward_expand(graph, shared_op);
        ggml_build_forward_expand(graph, final);
        ggml_build_forward_expand(graph, up);
        ggml_build_forward_expand(graph, mapped_out);
        ggml_build_forward_expand(graph, tail);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, device);
        assert(buffer);
        set_zero(q);
        set_zero(input);
        set_zero(pad);
    }

    ~verification() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    static void set_zero(ggml_tensor * tensor) {
        std::vector<uint8_t> bytes(ggml_nbytes(tensor), 0);
        ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
    }

    void update_mask(ggml_tensor * tensor, int pattern) {
        const int rows = int(tensor->ne[0]);
        std::vector<uint16_t> data(rows * width, 0xfc00);
        for (int query = 0; query < width; ++query) {
            const int visible = (query + pattern) % 2 ? rows - 1 : 0;
            data[query * rows + visible] = 0;
        }
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    }

    void check_output(ggml_tensor * tensor, int pattern) {
        std::vector<float> values(ggml_nelements(tensor));
        ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
        for (int query = 0; query < width; ++query) {
            for (int h = 0; h < heads; ++h) {
                const float expected = float(((query + pattern) % 2 ? 3 : 1) + h / (heads / kv_heads));
                for (int d = 0; d < dim; ++d) {
                    assert(std::abs(values[(query * heads + h) * dim + d] - expected) < 0.002f);
                }
            }
        }
    }

    void run(ggml_backend_t device, int pattern) {
        update_mask(mask, pattern);
        update_mask(mapped_mask, 1 - pattern);
        assert(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS);
        check_output(final, pattern);
        check_output(mapped_out, 1 - pattern);
    }
};

} // namespace

int main() {
    auto * device = ggml_backend_cuda_init(0);
    assert(device);
    const auto reg = ggml_backend_cuda_reg();
    auto mapped_buft = reinterpret_cast<mapped_fn>(ggml_backend_reg_get_proc_address(reg, "muse_host_kv_type_v1"));
    assert(mapped_buft);
    const auto type = ggml_backend_cuda_buffer_type(0);
    {
        auto * ctx = ggml_init({1u << 20, nullptr, true});
        assert(ctx);
        auto * ffn = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 6656, 19968);
        ggml_set_name(ffn, "blk.0.ffn_up.weight");
        auto * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        auto * shared_op = ggml_scale(ctx, base, 1.f);
        auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, device);
        assert(buffer);
        ggml_backend_buffer_clear(buffer, 0);
        {
            kv_cache resident(type, resident_rows);
            kv_cache mapped(mapped_buft(type), mapped_rows);
            verification narrow(device, 8, resident, mapped, shared_op, ffn);
            verification wide(device, 16, resident, mapped, shared_op, ffn);
            for (int pass = 0; pass < 4; ++pass) {
                narrow.run(device, pass % 2);
                wide.run(device, 1 - pass % 2);
            }
            verification rebound(device, 8, resident, mapped, shared_op, ffn);
            for (int pass = 0; pass < 3; ++pass) rebound.run(device, pass % 2);
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    ggml_backend_free(device);
    std::puts("38k-next resident graph and eager mapped attention parity passed at widths 8 and 16");
}
