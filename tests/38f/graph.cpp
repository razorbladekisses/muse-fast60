#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace {

void check(bool condition, const char *error) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", error);
        std::exit(1);
    }
}

uint32_t next(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

void set_weight(ggml_tensor *weight, uint32_t seed) {
    // These formats accept every code and sign combination. Give each
    // block a positive finite FP16 scale and varied packed codes.
    const size_t block = ggml_type_size(weight->type);
    std::vector<uint8_t> data(ggml_nbytes(weight));
    for (size_t i = 0; i < data.size(); i += block) {
        const uint16_t scale = uint16_t(0x2400u | (next(seed) & 0x03ffu));
        data[i] = uint8_t(scale);
        data[i + 1] = uint8_t(scale >> 8);
        for (size_t j = 2; j < block; ++j) {
            data[i + j] = uint8_t(next(seed));
        }
    }
    ggml_backend_tensor_set(weight, data.data(), 0, data.size());
}

std::vector<float> read_output(const ggml_tensor *tensor) {
    std::vector<float> output(size_t(ggml_nelements(tensor)));
    ggml_backend_tensor_get(tensor, output.data(), 0, ggml_nbytes(tensor));
    check(std::all_of(output.begin(), output.end(), [](float x) {
              return std::isfinite(x); }), "Non-finite graph output");
    check(std::any_of(output.begin(), output.end(), [](float x) {
              return x != 0.0f; }), "All-zero graph output");
    return output;
}

void run(int width, std::ofstream &file) {
    constexpr int input_size = 6656;
    constexpr int ffn_size = 19968;
    constexpr size_t graph_size = 32;
    auto *backend = ggml_backend_cuda_init(0);
    check(backend != nullptr, "CUDA backend initialization failed");
    auto *ctx = ggml_init({ggml_tensor_overhead()*24 + ggml_graph_overhead_custom(graph_size, false), nullptr, true});
    check(ctx != nullptr, "Context allocation failed");
    auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_size, width);
    ggml_set_input(input);
    auto *gate_w = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ2_S, input_size, ffn_size);
    auto *up_w = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ3_XXS, input_size, ffn_size);
    auto *down_w = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ3_S, ffn_size, input_size);
    // Exercise standalone IQ3_XXS even when its FFN counterpart is fused.
    auto *proj_w = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ3_XXS, input_size, 4096);
    auto *attn_w = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ2_S, 4096, input_size);
    auto *values_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, width);
    ggml_set_input(values_in);
    ggml_set_name(gate_w, "blk.5.ffn_gate.weight");
    ggml_set_name(up_w, "blk.5.ffn_up.weight");
    ggml_set_name(down_w, "blk.5.ffn_down.weight");
    ggml_set_name(proj_w, "blk.5.attn_q.weight");
    ggml_set_name(attn_w, "blk.5.attn_output.weight");

    auto *gate = ggml_mul_mat(ctx, gate_w, input);
    auto *up = ggml_mul_mat(ctx, up_w, input);
    auto *down = ggml_mul_mat(ctx, down_w, ggml_swiglu_split(ctx, gate, up));
    auto *proj = ggml_mul_mat(ctx, proj_w, input);
    auto *attn = ggml_mul_mat(ctx, attn_w, ggml_mul(ctx, ggml_sigmoid(ctx, proj), values_in));
    ggml_set_output(down);
    ggml_set_output(proj);
    ggml_set_output(attn);
    auto *graph = ggml_new_graph_custom(ctx, graph_size, false);
    ggml_build_forward_expand(graph, down);
    ggml_build_forward_expand(graph, attn);

    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "CUDA buffer allocation failed");
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    set_weight(gate_w, 0xbb9de135u);
    set_weight(up_w, 0x7e12cf45u);
    set_weight(down_w, 0x64e89a39u);
    set_weight(proj_w, 0x3cbaf73du);
    set_weight(attn_w, 0x3a33f713u);
    std::vector<float> values(size_t(input_size)*width);
    uint32_t seed = 0x03ad178cu;
    for (auto &value : values) {
        value = (int(next(seed) & 0x03ffu) - 512)/2048.0f;
    }
    ggml_backend_tensor_set(input, values.data(), 0, values.size()*sizeof(float));
    ggml_backend_tensor_set(values_in, values.data(), 0, ggml_nbytes(values_in));

    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "CUDA graph failed");
    const auto down_result = read_output(down);
    const auto proj_result = read_output(proj);
    const auto attn_result = read_output(attn);
    if (width == 16 || width == 128) {
        // Reusing the graph exercises capture and replay when supported.
        for (int pass = 0; pass < 2; ++pass) {
            check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "CUDA graph repeat failed");
            const auto repeated_down = read_output(down);
            const auto repeated_proj = read_output(proj);
            const auto repeated_attn = read_output(attn);
            check(std::memcmp(repeated_down.data(), down_result.data(), ggml_nbytes(down)) == 0,
                  "FFN output differs on repeat");
            check(std::memcmp(repeated_proj.data(), proj_result.data(), ggml_nbytes(proj)) == 0,
                  "Projection output differs on repeat");
            check(std::memcmp(repeated_attn.data(), attn_result.data(), ggml_nbytes(attn)) == 0,
                  "Attention output differs on repeat");
        }
    }
    file.write(reinterpret_cast<const char *>(down_result.data()), ggml_nbytes(down));
    file.write(reinterpret_cast<const char *>(proj_result.data()), ggml_nbytes(proj));
    file.write(reinterpret_cast<const char *>(attn_result.data()), ggml_nbytes(attn));
    check(bool(file), "Could not write graph output");
    std::printf("Width %d graph passed\n", width);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

} // namespace

int main(int argc, char **argv) {
    check(argc == 2, "Usage: graph.exe OUTPUT.bin");
    check(ggml_backend_cuda_get_device_count() > 0, "No CUDA device");
    std::ofstream file(argv[1], std::ios::binary | std::ios::trunc);
    check(bool(file), "Could not open output file");
    for (const int width : {1, 8, 9, 13, 16, 17, 64, 128}) {
        run(width, file);
    }
    file.close();
    check(bool(file), "Could not close output file");
}
