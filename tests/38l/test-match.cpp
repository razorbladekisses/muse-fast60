#include "muse-38l-match.cuh"

#include "ggml-alloc.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { if (!(expr)) {                                      \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1);      \
} } while (0)

int main() {
    constexpr int64_t hidden = 6656;
    constexpr int64_t width = 19968;

    auto * weights = ggml_init({ggml_tensor_overhead()*6, nullptr, true});
    auto * gate_weight = ggml_new_tensor_2d(weights, GGML_TYPE_IQ1_M, hidden, width);
    auto * up_weight   = ggml_new_tensor_2d(weights, GGML_TYPE_IQ2_S, hidden, width);
    auto * down_weight = ggml_new_tensor_2d(weights, GGML_TYPE_IQ3_S, width, hidden);
    auto * q_weight    = ggml_new_tensor_2d(weights, GGML_TYPE_Q3_K, hidden, 4096);
    auto * output_weight = ggml_new_tensor_2d(weights, GGML_TYPE_IQ3_XXS, 4096, hidden);
    auto * weight_buffer = ggml_backend_alloc_ctx_tensors_from_buft(weights, ggml_backend_cpu_buffer_type());
    CHECK(weight_buffer);
    ggml_backend_buffer_set_usage(weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_set_name(gate_weight, "blk.37.ffn_gate.weight");
    ggml_set_name(up_weight, "blk.37.ffn_up.weight");
    ggml_set_name(down_weight, "blk.37.ffn_down.weight");
    ggml_set_name(q_weight, "blk.37.attn_q.weight");
    ggml_set_name(output_weight, "blk.37.attn_output.weight");
    CHECK(muse38l::ffn_weight(gate_weight));
    CHECK(muse38l::ffn_weight(up_weight));
    CHECK(muse38l::ffn_weight(down_weight));
    CHECK(muse38l::attn_weight(q_weight));
    CHECK(muse38l::attn_weight(output_weight));
    CHECK(!muse38l::attn_weight(gate_weight));

    auto shape_only = *up_weight;
    shape_only.buffer = nullptr;
    shape_only.data = nullptr;
    CHECK(muse38l::ffn_weight(&shape_only));
    ggml_set_name(&shape_only, "blk.0.ffn_up.weight");
    CHECK(!muse38l::ffn_weight(&shape_only));
    CHECK(muse38l::ffn_weight(&shape_only, true));
    for (const char * bad : {"blk.00.ffn_up.weight", "blk.52.ffn_up.weight",
                              "v.blk.7.ffn_up.weight", "blk.7.ffn_up.weight.scale",
                              "blk.7.attn_q.weight", "blk.7.ffn_down.weight"}) {
        ggml_set_name(&shape_only, bad);
        CHECK(!muse38l::ffn_weight(&shape_only, true));
        CHECK(!muse38l::attn_weight(&shape_only, true));
    }

    auto * ctx = ggml_init({8*1024*1024, nullptr, false});
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 8);
    auto * gate = ggml_mul_mat(ctx, gate_weight, x);
    auto * up = ggml_mul_mat(ctx, up_weight, x);
    auto * act = ggml_swiglu_split(ctx, gate, up);
    auto * out = ggml_mul_mat(ctx, down_weight, act);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, out);
    CHECK(graph->n_nodes == 4 && graph->nodes[0] == gate && graph->nodes[1] == up);

    muse38l::match result {};
    CHECK(muse38l::find(graph, 0, true, false, result));
    CHECK(result.input == x && result.gate == gate_weight && result.up == up_weight);
    CHECK(result.down == down_weight && result.out == out && result.skip == 3);
    CHECK(!muse38l::find(graph, -1, true, true, result));
    CHECK(!muse38l::find(graph, 1, true, true, result));
    CHECK(!muse38l::find(graph, 0, false, true, result));

    auto * reverse = ggml_new_graph_custom(ctx, 64, false);
    reverse->order = GGML_CGRAPH_EVAL_ORDER_RIGHT_TO_LEFT;
    ggml_build_forward_expand(reverse, out);
    CHECK(reverse->nodes[0] == up);
    CHECK(muse38l::find(reverse, 0, true, false, result));
    CHECK(result.gate == gate_weight && result.up == up_weight);

    const int initial_flags = up->flags;
    up->flags |= GGML_TENSOR_FLAG_OUTPUT;
    CHECK(!muse38l::find(graph, 0, true, false, result));
    up->flags = initial_flags;
    up_weight->extra = &shape_only;
    CHECK(!muse38l::find(graph, 0, true, false, result));
    up_weight->extra = nullptr;
    ggml_set_name(up_weight, "blk.36.ffn_up.weight");
    CHECK(!muse38l::find(graph, 0, true, false, result));
    ggml_set_name(up_weight, "blk.37.ffn_up.weight");
    auto * data = out->data;
    out->data = x->data;
    CHECK(!muse38l::find(graph, 0, true, false, result));
    out->data = data;
    CHECK(muse38l::find(graph, 0, true, false, result));

    ggml_build_forward_expand(graph, ggml_dup(ctx, up));
    CHECK(!muse38l::find(graph, 0, true, false, result));

    auto * q = ggml_mul_mat(ctx, q_weight, x);
    auto * attention_graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(attention_graph, q);
    CHECK(muse38l::find(attention_graph, 0, false, true, result));
    CHECK(result.input == x && result.down == q_weight && result.out == q &&
          !result.gate && !result.up && result.skip == 0);
    const int q_flags = q->flags;
    q->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    CHECK(!muse38l::find(attention_graph, 0, false, true, result));
    q->flags = q_flags;
    auto * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    q->src[2] = scale;
    CHECK(!muse38l::find(attention_graph, 0, false, true, result));
    q->src[2] = nullptr;
    ggml_prec_set_src(q, GGML_PREC_F16, 1);
    CHECK(!muse38l::find(attention_graph, 0, false, true, result));

    ggml_free(ctx);
    ggml_backend_buffer_free(weight_buffer);
    ggml_free(weights);
    std::puts("38l graph matcher passed");
}
