#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>

namespace {

using backend_ptr = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using context_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

constexpr int k = 6656;
constexpr int m = 4096;
constexpr const char * weight_name = "blk.6.attn_q.weight";

void require(bool value, const char * issue) {
    if (!value) {
        std::cerr << issue << "\n";
        std::exit(1);
    }
}

context_ptr context(int capacity) {
    context_ptr ctx(ggml_init({ggml_tensor_overhead()*capacity + ggml_graph_overhead_custom(capacity, false),
                               nullptr, true}), ggml_free);
    require(bool(ctx), "ggml_init failed");
    return ctx;
}

std::vector<float> product(ggml_backend_t device, ggml_tensor * w, int columns) {
    constexpr int capacity = 16;
    auto ctx = context(capacity);
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, columns);
    auto * dst = ggml_mul_mat(ctx.get(), w, x);
    ggml_set_output(dst);
    auto * graph = ggml_new_graph_custom(ctx.get(), capacity, false);
    ggml_build_forward_expand(graph, dst);
    buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device), ggml_backend_buffer_free);
    require(bool(buffer), "allocation for product failed");

    std::vector<float> activations(size_t(k)*columns);
    for (size_t i = 0; i < activations.size(); ++i) {
        activations[i] = 0.015625f * float(int((i*97u + i/193u)%269u) - 134);
    }
    ggml_backend_tensor_set(x, activations.data(), 0, ggml_nbytes(x));
    require(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS, "CUDA graph failed");
    std::vector<float> output(size_t(m)*columns);
    ggml_backend_tensor_get(dst, output.data(), 0, ggml_nbytes(dst));
    ggml_backend_synchronize(device);
    return output;
}

template<typename Block>
void fixture(ggml_backend_t device, ggml_type type, bool expect_native) {
    auto ctx = context(16);
    auto * reference = ggml_new_tensor_2d(ctx.get(), type, k, m);
    auto * packed = ggml_new_tensor_2d(ctx.get(), type, k, m);
    ggml_set_name(reference, "canonical-control");
    ggml_set_name(packed, weight_name);
    buffer_ptr memory(ggml_backend_alloc_ctx_tensors(ctx.get(), device), ggml_backend_buffer_free);
    require(bool(memory), "weight allocation failed");
    require(reference->extra == nullptr, "control was repacked");
    require((packed->extra != nullptr) == expect_native, "wrong layout selected at buffer init");
    ggml_backend_buffer_set_usage(memory.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_set_name(reference, weight_name);

    const auto bytes = ggml_nbytes(reference);
    std::vector<Block> weights(bytes/sizeof(Block));
    auto * raw = reinterpret_cast<uint8_t *>(weights.data());
    uint32_t rng = 0x41e926cfu;
    for (size_t i = 0; i < bytes; ++i) {
        rng = rng*1664525u + 1013904223u;
        raw[i] = uint8_t(rng >> 24);
    }
    for (auto & weight : weights) {
        if constexpr (std::is_same_v<Block, block_iq1_m>) {
            uint16_t scales[4];
            std::memcpy(scales, weight.scales, sizeof(scales));
            for (int j = 0; j < 4; ++j) {
                scales[j] = (scales[j] & 0x0fffu) | (((0x2080u >> (4*j)) & 15u) << 12);
            }
            std::memcpy(weight.scales, scales, sizeof(scales));
        } else {
            weight.d = 0x2080u;
        }
    }
    ggml_backend_tensor_set(reference, raw, 0, bytes);
    ggml_backend_tensor_set(packed, raw, 0, bytes);

    // Logical reads and writes may cross K groups and output tile boundaries.
    const size_t offset = 16*ggml_row_size(type, k) - 29;
    std::vector<uint8_t> sample(382);
    ggml_backend_tensor_get(packed, sample.data(), offset, sample.size());
    require(std::memcmp(sample.data(), raw + offset, sample.size()) == 0, "logical read returned packed bytes");
    ggml_backend_tensor_set(packed, raw + offset, offset, sample.size());
    constexpr size_t segment = 61;
    constexpr size_t stride = 229;
    std::vector<uint8_t> segments(segment*2);
    ggml_backend_tensor_get_2d_async(device, packed, segments.data(), offset, segment, 2, stride, segment);
    ggml_backend_synchronize(device);
    require(std::memcmp(segments.data(), raw + offset, segment) == 0 &&
            std::memcmp(segments.data() + segment, raw + offset + stride, segment) == 0,
            "async logical 2-D read returned packed bytes");
    ggml_backend_tensor_set_2d_async(device, packed, segments.data(), offset, segment, 2, stride, segment);
    ggml_backend_synchronize(device);
    ggml_backend_tensor_copy(packed, reference);
    std::vector<uint8_t> logical(bytes);
    ggml_backend_tensor_get(reference, logical.data(), 0, bytes);
    require(std::memcmp(logical.data(), raw, bytes) == 0, "packed to canonical CUDA copy changed bytes");

    auto host_ctx = context(16);
    auto * host = ggml_new_tensor_2d(host_ctx.get(), type, k, m);
    buffer_ptr host_buffer(ggml_backend_alloc_ctx_tensors_from_buft(host_ctx.get(), ggml_backend_cpu_buffer_type()),
                           ggml_backend_buffer_free);
    require(bool(host_buffer), "CPU weight copy allocation failed");
    ggml_backend_tensor_copy(packed, host);
    require(std::memcmp(host->data, raw, bytes) == 0, "packed to CPU copy changed bytes");

    for (int n : {1, 7, 15, 17, 256}) {
        const auto oracle = product(device, reference, n);
        const auto result = product(device, packed, n);
        require(oracle.size() == result.size(), "matmul output size changed");
        bool nonzero = false;
        for (size_t i = 0; i < oracle.size(); ++i) {
            const float a = oracle[i], b = result[i];
            if (!std::isfinite(a) || !std::isfinite(b) ||
                std::abs(a-b) > 3e-6f*std::fmax(1.0f, std::abs(a))) {
                std::cerr << "type=" << int(type) << " width=" << n << " index=" << i
                          << " expected=" << a << " actual=" << b << "\n";
                std::exit(1);
            }
            nonzero = nonzero || b != 0.0f;
        }
        require(nonzero, "matmul returned zero output");
    }
}

} // namespace

int main(int argc, char ** argv) {
    const bool expect_native = argc > 1 && std::strcmp(argv[1], "native") == 0;
    backend_ptr device(ggml_backend_cuda_init(0), ggml_backend_free);
    require(bool(device), "could not initialize CUDA0");
    fixture<block_iq2_xs>(device.get(), GGML_TYPE_IQ2_XS, expect_native);
    fixture<block_iq2_xxs>(device.get(), GGML_TYPE_IQ2_XXS, expect_native);
    fixture<block_q3_K>(device.get(), GGML_TYPE_Q3_K, expect_native);
    fixture<block_iq4_xs>(device.get(), GGML_TYPE_IQ4_XS, expect_native);
    fixture<block_iq1_m>(device.get(), GGML_TYPE_IQ1_M, expect_native);
    std::cout << "Logical transfers and CUDA matmul match at widths 1, 7, 15, 17 and 256\n";
}
