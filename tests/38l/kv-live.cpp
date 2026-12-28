#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "muse-38j-mask.h"

#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

#define CHECK(test) do { if (!(test)) { \
    std::fprintf(stderr, "KV check failed line %d: %s\\n", __LINE__, #test); std::exit(1); \
} } while (0)

constexpr int head_dim = 128, q_heads = 32, kv_heads = 2, batch = 8;
constexpr int context = 262144;
// The first 65536 rows belong to the parent prefix, the next 27904 fit
// inside the minimum 38l budget. Give a small interior span nonzero keys
// so the selector must route some historical evidence through CUDA1.
constexpr int evidence = 72*1024;
constexpr int span = 4*256;
constexpr int row_bytes = kv_heads*head_dim/32*18;
constexpr uint64_t request = 493;
using mapped_fn = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
using dirty_fn = void (*)(const void *, int, int, const void *);
using phase_fn = void (*)(uint64_t, int64_t, int64_t, int32_t);

template<class F>
F proc(const char * name) {
    void * symbol = ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), name);
    CHECK(symbol);
    return reinterpret_cast<F>(symbol);
}

struct validation {
    bool ranked = false;
    bool reused = false;
};

void log_callback(ggml_log_level, const char * message, void * opaque) {
    auto & seen = *static_cast<validation *>(opaque);
    if (std::strstr(message, "Muse 38k-next selected page list validated reuse=0")) seen.ranked = true;
    if (std::strstr(message, "Muse 38k-next selected page list validated reuse=1")) seen.reused = true;
    std::fputs(message, stderr);
}

void write_q4(ggml_tensor * key, ggml_tensor * value) {
    std::vector<unsigned char> bytes(ggml_nbytes(key), 0x88);
    for (size_t i = 0; i < bytes.size(); i += 18) {
        bytes[i] = 0;
        bytes[i+1] = 0x3c; // FP16 scale 1.0
    }
    for (size_t i = size_t(evidence)*row_bytes; i < size_t(evidence+span)*row_bytes; i += 18) {
        std::memset(bytes.data()+i+2, 0xff, 16);
    }
    ggml_backend_tensor_set(key, bytes.data(), 0, bytes.size());
    for (size_t i = 0; i < bytes.size(); i += 18) {
        std::memset(bytes.data()+i+2, 0x99, 16);
    }
    ggml_backend_tensor_set(value, bytes.data(), 0, bytes.size());
}

void replace_evidence(ggml_tensor * value, unsigned char code) {
    std::vector<unsigned char> bytes(size_t(span)*row_bytes, code);
    for (size_t i = 0; i < bytes.size(); i += 18) {
        bytes[i] = 0;
        bytes[i+1] = 0x3c;
    }
    ggml_backend_tensor_set(value, bytes.data(), size_t(evidence)*row_bytes, bytes.size());
}

void evaluate(ggml_backend_t device, ggml_tensor * key, ggml_tensor * value, int generated, bool changed = false) {
    const bool observe = generated == 0;
    ggml_context * ctx = ggml_init({1u << 20, nullptr, true});
    CHECK(ctx);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, batch, q_heads);
    auto * mask = observe ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, context, batch) : nullptr;
    auto * tree = observe ? nullptr : ggml_new_tensor_1d(ctx, GGML_TYPE_I32, muse38j::tree_mask_words(batch));
    auto * output = ggml_flash_attn_ext(ctx, q, key, value, mask, 0.08838834764831845f, 0.f, 0.f);
    if (tree) {
        output->src[9] = tree;
        output->op_params[10] = muse38j::tree_mask_flag;
    }
    ggml_set_output(output);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    CHECK(ggml_backend_supports_op(device, output));
    auto * memory = ggml_backend_alloc_ctx_tensors(ctx, device);
    CHECK(memory);

    std::vector<float> tokens(batch*q_heads*head_dim, 0.0f);
    for (size_t i = 0; i < tokens.size(); i += head_dim) tokens[i] = 1.0f;
    ggml_backend_tensor_set(q, tokens.data(), 0, ggml_nbytes(q));

    if (observe) {
        ggml_backend_tensor_memset(mask, 0, 0, ggml_nbytes(mask));
    } else {
        int32_t desc[muse38j::tree_mask_words(batch)]{};
        int parents[batch] = {-1};
        uint32_t slots[batch]{};
        const int history = context - 128 + generated;
        for (int i = 0; i < batch; ++i) slots[i] = history + i;
        CHECK(muse38j::plan_tree_mask(desc, batch, history, context, slots, parents));
        ggml_backend_tensor_set(tree, desc, 0, ggml_nbytes(tree));
    }

    const auto phase = proc<phase_fn>("dense_attention_phase_v1");
    phase(request, observe ? batch : -1, generated, batch);
    CHECK(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(device);
    phase(0, -1, 0, 0);
    ggml_backend_tensor_get(output, tokens.data(), 0, ggml_nbytes(output));
    for (const float x : tokens) {
        CHECK(std::isfinite(x));
        if (changed) CHECK(x > 1.01f && x < 3.f);
        else CHECK(std::abs(x - 1.0f) < 2.0e-4f);
    }
    ggml_backend_buffer_free(memory);
    ggml_free(ctx);
}

} // namespace

int main() {
    validation log;
    ggml_log_set(log_callback, &log);
    auto * device = ggml_backend_cuda_init(0);
    auto * buffer_type = proc<mapped_fn>("muse_host_kv_type_v1")(ggml_backend_cuda_buffer_type(0));
    CHECK(device && buffer_type);
    ggml_context * ctx = ggml_init({1u << 20, nullptr, true});
    CHECK(ctx);
    auto * base_k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, kv_heads*head_dim, context);
    auto * base_v = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, kv_heads*head_dim, context);
    ggml_set_name(base_k, "cache_k_l3");
    ggml_set_name(base_v, "cache_v_l3");
    auto * key = ggml_view_3d(ctx, base_k, head_dim, context, kv_heads, row_bytes, row_bytes/2, 0);
    auto * value = ggml_view_3d(ctx, base_v, head_dim, context, kv_heads, row_bytes, row_bytes/2, 0);
    auto * memory = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buffer_type);
    CHECK(memory);
    write_q4(base_k, base_v);
    const auto dirty = proc<dirty_fn>("muse_lc_dirty_v2");
    evaluate(device, key, value, 0);
    for (int committed : {16, 24, 32}) {
        dirty(base_k->data, context - 128 + committed, batch, base_k->data);
        dirty(base_v->data, context - 128 + committed, batch, base_k->data);
        evaluate(device, key, value, committed);
        if (committed == 16) CHECK(log.ranked && !log.reused);
        if (committed == 24) CHECK(log.reused);
    }
    // No explicit 38l call. Generic mapped tensor writes must invalidate the
    // mirror even when both the logical tensor and its allocation stay live.
    replace_evidence(base_v, 0xbb);
    evaluate(device, key, value, 40, true);
    replace_evidence(base_v, 0x99);
    evaluate(device, key, value, 48);
    ggml_backend_buffer_free(memory);
    ggml_free(ctx);
    ggml_backend_free(device);
    ggml_log_set(nullptr, nullptr);
    std::puts("38l historical KV graph validated on synthetic input");
}
