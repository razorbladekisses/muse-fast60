#include "ggml-alloc.h"
#include "mtmd-graph.h"
#include "mtmd-subcontext.h"
#include "muse-38l-vision.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

constexpr int n_hidden = 64;
constexpr int n_ff = 96;
constexpr int n_projected = 32;
constexpr int patch = 2;
constexpr int n_layers = 2;

void check(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

mtmd_model make_model(mtmd_backends & backends) {
    mtmd_model m{};
    m.proj_type = PROJECTOR_TYPE_MUSE_GLIMMER;
    auto & hp = m.hparams;
    hp.warmup_image_size = 8;
    hp.patch_size = patch;
    hp.n_layer = n_layers;
    hp.n_head = hp.n_head_kv = 1;
    hp.n_embd = n_hidden;
    hp.n_ff = n_ff;
    hp.n_merge = 2;
    hp.rope_theta = 10000.0f;
    hp.muse_glimmer_sparse_factor = 4;
    m.max_nodes = 1024;
    m.ctx_data.reset(ggml_init({64 * ggml_tensor_overhead(), nullptr, true}));
    check(m.ctx_data != nullptr, "fixture weight metadata allocation failed");

    struct weight_data { ggml_tensor * tensor; bool unit_scale; };
    std::vector<weight_data> weights;
    auto tensor = [&](int a, int b = 1, int c = 1, int d = 1, bool unit_scale = false) {
        auto * weight = ggml_new_tensor_4d(m.ctx_data.get(), GGML_TYPE_F32, a, b, c, d);
        weights.push_back({weight, unit_scale});
        return weight;
    };
    auto norm = [&]() { return tensor(n_hidden, 1, 1, 1, true); };

    m.patch_embeddings_0 = tensor(patch, patch, 3, n_hidden);
    m.patch_bias = tensor(n_hidden);
    m.position_embeddings = tensor(n_hidden, 4);
    m.pre_ln_w = norm();
    m.post_ln_w = norm();
    m.layers.resize(n_layers);
    for (auto & layer : m.layers) {
        layer.ln_1_w = norm();
        layer.ln_2_w = norm();
        layer.qkv_w = tensor(n_hidden, 3 * n_hidden);
        layer.o_w = tensor(n_hidden, n_hidden);
        layer.ff_up_w = tensor(n_hidden, n_ff);
        layer.ff_down_w = tensor(n_ff, n_hidden);
    }
    m.mm_0_w = tensor(4 * n_hidden, n_hidden);
    m.mm_1_w = tensor(n_hidden, n_hidden);
    m.mm_2_w = tensor(n_hidden, n_projected);

    m.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(m.ctx_data.get(),
        ggml_backend_get_default_buffer_type(backends.backend)));
    check(m.buf != nullptr, "fixture weight allocation failed");
    int seed = 1;
    for (const auto & w : weights) {
        std::vector<float> values(ggml_nelements(w.tensor));
        for (auto & value : values) {
            const float r = static_cast<float>((seed++ * 31) % 123 - 61);
            value = w.unit_scale ? 1.0f + r * 0.001f : r * 0.0009f;
        }
        ggml_backend_tensor_set(w.tensor, values.data(), 0, values.size() * sizeof(float));
    }
    return m;
}

std::vector<float> encode(ggml_backend_dev_t device, bool gpu, mtmd_flash_attn_type flash) {
    mtmd_backends backends(device, 1, 1024, nullptr, nullptr, gpu);
    const auto model = make_model(backends);
    mtmd_subcontext ctx(model, backends, { flash, true });

    mtmd_image_f32 image;
    image.set_size({8, 4}, false, false);
    std::vector<float> pixels(8 * 4 * 3);
    for (size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<float>(i % 23) / 11.0f - 1.0f;
    }
    image.cpy_buf(pixels);

    mtmd_image_f32_batch batch;
    batch.entries.push_back(image);
    auto builder = mtmd_get_graph_builder(&ctx, batch);
    auto * graph = builder->build();
    std::array<bool, 5> present{};
    int flash_local = 0;
    int flash_global = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        present[0] |= node->op == GGML_OP_CONV_2D || node->op == GGML_OP_IM2COL;
        present[1] |= node->op == GGML_OP_UPSCALE;
        present[2] |= node->op == GGML_OP_ROPE;
        present[3] |= node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_GELU_ERF;
        present[4] |= std::strcmp(node->name, "projected") == 0 && node->op == GGML_OP_MUL_MAT;
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            if (node->src[3] != nullptr) {
                ++flash_local;
            } else {
                ++flash_global;
            }
        }
    }
    if (flash == MTMD_FLASH_ATTN_TYPE_ENABLED) {
        check(flash_local == 1 && flash_global == 1, "missing sparse or global flash attention");
    } else {
        check(flash_local == 0 && flash_global == 0, "unexpected flash attention");
    }
    for (bool op : present) {
        check(op, "fixture is missing a Muse vision operator");
    }
    builder.reset();

    std::vector<float> output(2 * n_projected);
    check(ctx.encode_batch(1, &batch, output), "Muse encode failed");
    check(!gpu || backends.logged_gpu_graph, "strict CUDA1 graph did not run");
    check(output.size() == 2 * n_projected, "unexpected projected token count");
    for (float value : output) {
        check(std::isfinite(value), "nonfinite projected value");
    }
    return output;
}

} // namespace

int main() {
    try {
        ggml_backend_load_all();
        auto * gpu = ggml_backend_dev_by_name("CUDA1");
        check(muse38l_vision::is_secondary_gpu(true, gpu), "CUDA1 is not available");
        const auto cpu = encode(nullptr, false, MTMD_FLASH_ATTN_TYPE_DISABLED);
        check(!std::equal(cpu.begin(), cpu.begin() + n_projected, cpu.begin() + n_projected),
              "fixture projected both windows identically");
        for (const auto flash : { MTMD_FLASH_ATTN_TYPE_DISABLED, MTMD_FLASH_ATTN_TYPE_ENABLED }) {
            const auto result = encode(gpu, true, flash);
            float max_abs = 0.0f;
            float max_error = 0.0f;
            for (size_t i = 0; i < cpu.size(); ++i) {
                max_abs = std::max(max_abs, std::abs(cpu[i]));
                max_error = std::max(max_error, std::abs(result[i] - cpu[i]));
            }
            check(max_abs > 1e-6f, "degenerate CPU projection");
            check(max_error < 2.0e-4f + 8.0e-3f * max_abs, "CUDA projector disagrees with CPU");
            std::printf("Muse vision CUDA1 vs CPU, flash requested %d, max absolute error %g\n",
                        flash == MTMD_FLASH_ATTN_TYPE_ENABLED, max_error);
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
