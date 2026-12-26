#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

struct projection {
    ggml_type format;
    int input;
    int output;
    const char * name;
    bool representative;
};

// Generated in a temporary directory by check.py from the checked inventory.
constexpr projection cases[] = {
#include "gsq-inventory.inc"
};
static_assert(std::size(cases) == 52*6 + 1);
constexpr std::array<int, 15> widths = {2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
constexpr std::array<int, 2> prefill = {64, 128};

void require(bool success, const char *error) {
    if (!success) {
        std::fprintf(stderr, "%s\n", error);
        std::exit(1);
    }
}

std::string lower(std::string name) {
    for (char &c : name) {
        c = char(std::tolower(static_cast<unsigned char>(c)));
    }
    return name;
}

uint32_t next(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

void write_scale(uint8_t *bytes, uint16_t bits) {
    bytes[0] = uint8_t(bits);
    bytes[1] = uint8_t(bits >> 8);
}

void set_weight(ggml_tensor *weight, uint32_t salt = 0) {
    const size_t block_size = ggml_type_size(weight->type);
    std::vector<uint8_t> bytes(ggml_nbytes(weight));
    uint32_t seed = 0xfd6175a1u ^ salt;
    // All grid indices are in range for these packed layouts. Vary every
    // code, sign and subgroup scale while bounding each block's FP16 scale.
    for (size_t i = 0; i < bytes.size(); i += block_size) {
        uint8_t *block = bytes.data() + i;
        for (size_t j = 0; j < block_size; j += 4) {
            uint32_t codes = next(seed);
            for (size_t k = 0; k < 4 && j + k < block_size; ++k) {
                block[j + k] = uint8_t(codes);
                codes >>= 8;
            }
        }
        const uint16_t d = uint16_t(0x1800u | (next(seed) & 0x03ffu));
        const uint16_t dmin = uint16_t(0x1400u | (next(seed) & 0x03ffu));
        if (weight->type == GGML_TYPE_IQ1_M) {
            require(block_size == 56, "Unexpected IQ1_M block layout");
            // The four high nibbles of the 16-bit subgroup words hold d.
            for (int j = 0; j < 4; ++j) {
                auto &hi = block[48 + 2*j + 1];
                hi = uint8_t((hi & 0x0fu) | (((d >> (4*j)) & 0x0fu) << 4));
            }
        } else if (weight->type == GGML_TYPE_Q2_K) {
            write_scale(block + block_size - 4, d);
            write_scale(block + block_size - 2, dmin);
        } else if (weight->type == GGML_TYPE_Q3_K) {
            write_scale(block + block_size - 2, d);
        } else {
            write_scale(block, d);
            if (weight->type == GGML_TYPE_Q4_K) {
                write_scale(block + 2, dmin);
            }
        }
    }
    ggml_backend_tensor_set(weight, bytes.data(), 0, bytes.size());
}

void write_output(ggml_tensor *tensor, std::ofstream &file) {
    std::vector<float> result(static_cast<size_t>(ggml_nelements(tensor)));
    const size_t size = ggml_nbytes(tensor);
    ggml_backend_tensor_get(tensor, result.data(), 0, size);
    for (int col = 0; col < tensor->ne[1]; ++col) {
        bool nonzero = false, varied = false;
        const float *row = result.data() + size_t(col)*tensor->ne[0];
        for (int j = 0; j < tensor->ne[0]; ++j) {
            require(std::isfinite(row[j]), "Non-finite projection output");
            nonzero |= row[j] != 0.0f;
            varied |= row[j] != row[0];
        }
        require(nonzero && varied, "Constant projection output");
    }
    file.write(reinterpret_cast<const char *>(result.data()), size);
    require(bool(file), "Unable to write projection output");
}

template<size_t Count>
void run(const projection &test, std::ofstream &file, const std::array<int, Count> &batches) {
    auto *backend = ggml_backend_cuda_init(0);
    require(backend != nullptr, "CUDA backend initialization failed");
    constexpr size_t graph_size = 16;
    const size_t context_size = ggml_tensor_overhead()*(1 + 2*Count)
        + Count*ggml_graph_overhead_custom(graph_size, false);
    auto *ctx = ggml_init({context_size, nullptr, true});
    require(ctx != nullptr, "Tensor context allocation failed");

    auto *weight = ggml_new_tensor_2d(ctx, test.format, test.input, test.output);
    ggml_set_name(weight, test.name);
    std::array<ggml_tensor *, Count> inputs{}, outputs{};
    std::array<ggml_cgraph *, Count> graphs{};
    for (size_t i = 0; i < Count; ++i) {
        inputs[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, test.input, batches[i]);
        ggml_set_input(inputs[i]);
        outputs[i] = ggml_mul_mat(ctx, weight, inputs[i]);
        ggml_set_output(outputs[i]);
        graphs[i] = ggml_new_graph_custom(ctx, graph_size, false);
        ggml_build_forward_expand(graphs[i], outputs[i]);
    }

    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, "CUDA tensor buffer allocation failed");
    // Model weights are immutable. Few-row MMQ uses this flag for its load path.
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    set_weight(weight);
    std::vector<float> input(size_t(test.input)*batches.back());
    uint32_t seed = 0x729f2bcdu;
    for (auto &value : input) {
        value = (int(next(seed) & 0x03ffu) - 512)/512.0f;
    }

    // Include zero scales and exact integer ties in the packed inputs.
    for (int i = 0; i < 64; ++i) input[i] = 0.0f;
    for (int i = 64; i < 128; ++i) input[i] = i%2 == 0 ? -1.0f : 0.5f;
    for (size_t i = 0; i < Count; ++i) {
        ggml_backend_tensor_set(inputs[i], input.data(), 0, ggml_nbytes(inputs[i]));
        require(ggml_backend_graph_compute(backend, graphs[i]) == GGML_STATUS_SUCCESS, "CUDA graph failed");
        write_output(outputs[i], file);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

// Build two independent projection subgraphs using one layer's six real
// names and shapes. Each layer has synthetic inputs, no KV or model state.
// The attention gate sees a second synthetic input instead of an attention op.
template<size_t Count>
void run_layer(int layer, std::ofstream &file, const std::array<int, Count> &batches) {
    constexpr size_t graph_size = 32;
    auto *backend = ggml_backend_cuda_init(0);
    require(backend != nullptr, "CUDA backend initialization failed");
    const size_t size = ggml_tensor_overhead()*(6 + 16*Count) +
                        Count*ggml_graph_overhead_custom(graph_size, false);
    auto *ctx = ggml_init({size, nullptr, true});
    require(ctx != nullptr, "Tensor context allocation failed");
    ggml_tensor *w[6];
    for (int j = 0; j < 6; ++j) {
        const auto &p = cases[6*layer + j];
        w[j] = ggml_new_tensor_2d(ctx, p.format, p.input, p.output);
        ggml_set_name(w[j], p.name);
    }
    struct batch {
        ggml_tensor *x, *v, *down, *q, *attn;
        ggml_cgraph *graph;
    };
    std::array<batch, Count> graphs{};
    for (size_t i = 0; i < Count; ++i) {
        const int n = batches[i];
        auto &b = graphs[i];
        b.x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6656, n);
        b.v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, n);
        ggml_set_input(b.x);
        ggml_set_input(b.v);
        b.q = ggml_mul_mat(ctx, w[0], b.x);
        auto *ag = ggml_mul_mat(ctx, w[1], b.x);
        b.attn = ggml_mul_mat(ctx, w[2], ggml_mul(ctx, ggml_sigmoid(ctx, ag), b.v));
        auto *gate = ggml_mul_mat(ctx, w[3], b.x);
        auto *up = ggml_mul_mat(ctx, w[4], b.x);
        b.down = ggml_mul_mat(ctx, w[5], ggml_swiglu_split(ctx, gate, up));
        b.graph = ggml_new_graph_custom(ctx, graph_size, false);
        for (auto *out : {b.q, b.attn, b.down}) {
            ggml_set_output(out);
            ggml_build_forward_expand(b.graph, out);
        }
    }
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, "CUDA layer buffer allocation failed");
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int j = 0; j < 6; ++j) set_weight(w[j], 6*layer + j + 1);
    uint32_t seed = 0x74fe15d3u ^ layer;
    std::vector<float> values(6656*batches.back());
    for (auto &v : values) v = (int(next(seed) & 0x03ffu) - 512)/4096.0f;
    for (auto &b : graphs) {
        ggml_backend_tensor_set(b.x, values.data(), 0, ggml_nbytes(b.x));
        ggml_backend_tensor_set(b.v, values.data(), 0, ggml_nbytes(b.v));
        require(ggml_backend_graph_compute(backend, b.graph) == GGML_STATUS_SUCCESS, "CUDA layer graph failed");
        for (auto *out : {b.q, b.attn, b.down}) write_output(out, file);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

// Inspect both raw projections before the SwiGLU/down path can mask a
// discrepancy. Build up first, reversing the order of the layer fixture.
template<size_t Count>
void run_pair(int gate_index, int up_index, std::ofstream &file, const std::array<int, Count> &batches,
              bool explicit_precision = false) {
    const projection &gate = cases[gate_index], &up = cases[up_index];
    constexpr size_t graph_size = 16;
    auto *backend = ggml_backend_cuda_init(0);
    require(backend != nullptr, "CUDA backend initialization failed");
    const size_t size = ggml_tensor_overhead()*(2 + 3*Count) +
                        Count*ggml_graph_overhead_custom(graph_size, false);
    auto *ctx = ggml_init({size, nullptr, true});
    require(ctx != nullptr, "Pair allocation failed");
    auto *g = ggml_new_tensor_2d(ctx, gate.format, gate.input, gate.output);
    auto *u = ggml_new_tensor_2d(ctx, up.format, up.input, up.output);
    ggml_set_name(g, gate.name);
    ggml_set_name(u, up.name);
    struct batch { ggml_tensor *x, *gate, *up; ggml_cgraph *graph; };
    std::array<batch, Count> graphs{};
    for (size_t i = 0; i < Count; ++i) {
        auto &b = graphs[i];
        b.x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gate.input, batches[i]);
        ggml_set_input(b.x);
        b.up = ggml_mul_mat(ctx, u, b.x);
        b.gate = ggml_mul_mat(ctx, g, b.x);
        if (explicit_precision) {
            const auto prec = i%2 ? GGML_PREC_BF16 : GGML_PREC_F32;
            require(ggml_prec_set_acc(b.gate, prec), "Unable to set IQ1_M accumulator");
        }
        b.graph = ggml_new_graph_custom(ctx, graph_size, false);
        for (auto *out : {b.up, b.gate}) {
            ggml_set_output(out);
            ggml_build_forward_expand(b.graph, out);
        }
    }
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, "CUDA pair buffer allocation failed");
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    set_weight(g, gate_index + 301);
    set_weight(u, up_index + 701);
    std::vector<float> values(size_t(gate.input)*batches.back());
    uint32_t seed = 0x45d9f3bu ^ gate_index;
    for (auto &v : values) v = (int(next(seed) & 0xffffu) - 32768)/57329.0f;
    for (int token = 0; token < batches.back(); ++token) {
        float *x = values.data() + size_t(token)*gate.input;
        for (int k = 0; k < 64; ++k) x[k] = 0;
        for (int k = 64; k < 128; ++k) x[k] = k%2 ? -0.5f : 1.0f;
    }
    for (const auto &b : graphs) {
        ggml_backend_tensor_set(b.x, values.data(), 0, ggml_nbytes(b.x));
        require(ggml_backend_graph_compute(backend, b.graph) == GGML_STATUS_SUCCESS, "CUDA pair graph failed");
        write_output(b.gate, file);
        write_output(b.up, file);
        // Change inputs on the same graph, then restore them. Exercise
        // activation repacking, including FP16 and Q8_1, on graph replay.
        if (gate.format == GGML_TYPE_IQ1_M && (b.x->ne[1] == 8 || b.x->ne[1] == 16 || b.x->ne[1] == 128)) {
            auto capture = [&] {
                const size_t bytes = ggml_nbytes(b.gate);
                std::vector<uint8_t> result(2*bytes);
                ggml_backend_tensor_get(b.gate, result.data(), 0, bytes);
                ggml_backend_tensor_get(b.up, result.data() + bytes, 0, bytes);
                return result;
            };
            const auto original = capture();
            std::vector<float> zero(size_t(ggml_nelements(b.x)), 0.0f);
            ggml_backend_tensor_set(b.x, zero.data(), 0, ggml_nbytes(b.x));
            require(ggml_backend_graph_compute(backend, b.graph) == GGML_STATUS_SUCCESS, "Pair zero input failed");
            for (auto *out : {b.gate, b.up}) {
                std::vector<float> result(size_t(ggml_nelements(out)));
                ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
                for (float v : result) require(v == 0, "Pair retained nonzero values on graph replay");
            }
            ggml_backend_tensor_set(b.x, values.data(), 0, ggml_nbytes(b.x));
            require(ggml_backend_graph_compute(backend, b.graph) == GGML_STATUS_SUCCESS, "Pair restore failed");
            require(capture() == original, "Pair outputs changed after restoring the input");
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

} // namespace

int main(int argc, char **argv) {
    require(argc == 2 || argc == 3, "Usage: coverage_graph.exe OUTPUT.bin [TYPE|all|layers|prefill-all|prefill-layers|pairs|controls|precision]");
    std::string filter = argc == 3 ? lower(argv[2]) : "all";
    const bool wide = filter.compare(0, 8, "prefill-") == 0;
    if (wide) filter.erase(0, 8);
    require(ggml_backend_cuda_get_device_count() > 0, "No CUDA device");
    std::ofstream file(argv[1], std::ios::binary | std::ios::trunc);
    require(bool(file), "Unable to open output file");
    if (filter == "layers") {
        for (int layer = 0; layer < 52; ++layer) {
            if (wide) run_layer(layer, file, prefill);
            else run_layer(layer, file, widths);
        }
        if (wide) run(cases[312], file, prefill);
        else run(cases[312], file, widths);
    } else if (filter == "pairs") {
        bool seen[GGML_TYPE_COUNT][GGML_TYPE_COUNT] = {};
        for (int gate = 3; gate < 312; gate += 6) {
            auto &done = seen[cases[gate].format][cases[gate+1].format];
            if (done) continue;
            done = true;
            run_pair(gate, gate+1, file, std::array<int,8>{2,3,5,8,9,16,64,128});
        }
    } else if (filter == "precision") {
        // The paired FP16 route cannot override explicit F32 or BF16 accumulation.
        for (int gate = 3; gate < 312; gate += 6) {
            if (cases[gate].format == GGML_TYPE_IQ1_M) {
                run_pair(gate, gate+1, file, std::array<int,4>{9,16,64,128}, true);
                break;
            }
        }
    } else if (filter == "controls") {
        // Boundary widths and disabled types should stay on their 38d paths.
        constexpr std::array<int,10> edges = {1,8,16,17,63,64,65,127,128,129};
        for (int i : {0, 1, 2, 3}) {
            run(cases[i], file, edges);
        }
        for (const auto &p : cases) {
            if (p.format == GGML_TYPE_Q2_K) {
                run(p, file, edges);
                break;
            }
        }
        // Excluding the IQ1_M sibling must not disable the direct Q3_K path.
        for (int gate = 3; gate < 312; gate += 6) {
            if (cases[gate].format == GGML_TYPE_IQ1_M) {
                run_pair(gate, gate+1, file, edges);
                break;
            }
        }
    } else {
        int count = 0;
        for (const auto &p : cases) {
            if (p.representative && (filter == "all" || filter == lower(ggml_type_name(p.format)))) {
                if (wide) run(p, file, prefill);
                else run(p, file, widths);
                ++count;
            }
        }
        require(count > 0, "Unknown quantization type");
    }
    file.close();
    require(bool(file), "Unable to close output file");
}
