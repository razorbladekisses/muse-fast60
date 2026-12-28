#include "muse-38l-shards.cuh"

#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

using context_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using backend_ptr = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

void require(bool ok, const char * text) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", text);
        std::exit(1);
    }
}

void cuda_ok(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}

void on_primary() {
    int current = -1;
    cuda_ok(cudaGetDevice(&current));
    require(current == 0, "shard cache changed the active device");
}

void check_slice(const ggml_tensor & output, const std::vector<unsigned char> & input,
        int device, size_t input_offset, size_t input_pitch) {
    cuda_ok(cudaSetDevice(device));
    const size_t width = ggml_row_size(output.type, output.ne[0]);
    const size_t height = size_t(output.ne[1]);
    std::vector<unsigned char> copied(width*height);
    cuda_ok(cudaMemcpy2D(copied.data(), width, output.data, output.nb[1], width, height,
                         cudaMemcpyDeviceToHost));
    for (size_t row = 0; row < height; ++row) {
        const auto begin = copied.begin() + row*width;
        require(std::equal(begin, begin + width, input.begin() + input_offset + row*input_pitch),
                "shard bytes differ from the canonical weight");
    }
    cuda_ok(cudaSetDevice(0));
}

void fixture(ggml_backend_t backend, int device, ggml_type type, bool columns, cudaStream_t stream) {
    context_ptr ctx(ggml_init({ggml_tensor_overhead()*2, nullptr, true}), ggml_free);
    require(bool(ctx), "ggml_init failed");
    const int64_t input_dim = columns ? 19968 : 6656;
    const int64_t output_dim = columns ? 6656 : 19968;
    auto * weight = ggml_new_tensor_2d(ctx.get(), type, input_dim, output_dim);
    require(bool(weight), "weight header allocation failed");
    buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    require(bool(buffer), "CUDA weight allocation failed");
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    require(!weight->extra && !weight->view_src, "source tensor uses an incompatible layout");

    std::vector<unsigned char> source(ggml_nbytes(weight));
    uint32_t seed = 0xabdd263fu;
    for (auto & byte : source) {
        seed = 1664525u*seed + 1013904223u;
        byte = static_cast<unsigned char>(seed >> 24);
    }
    const size_t expected_bytes = columns ? ggml_row_size(type, 8192)*size_t(output_dim)
                                          : weight->nb[1]*8192;
    ggml_tensor left{};
    ggml_tensor right{};
    {
        muse38l::shard_cache too_small(device, expected_bytes - 1);
        require(!too_small.ensure(*weight, columns, 8192, stream), "budget was not applied");
        require(!too_small.split(*weight, columns, 8192, left, right), "split returned unallocated memory");
        require(too_small.used_bytes() == 0, "failed allocation charged the budget");
    }

    // The mirror must wait for the asynchronous upload on the caller's stream.
    void * pinned = nullptr;
    cuda_ok(cudaMallocHost(&pinned, source.size()));
    std::copy(source.begin(), source.end(), static_cast<unsigned char *>(pinned));
    cuda_ok(cudaMemcpyAsync(weight->data, pinned, source.size(), cudaMemcpyHostToDevice, stream));

    {
        muse38l::shard_cache cache(device, expected_bytes);
        cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        require(!cache.ensure(*weight, columns, 8192, stream), "cold mirror allocated during capture");
        cudaGraph_t graph = nullptr;
        cuda_ok(cudaStreamEndCapture(stream, &graph));
        cuda_ok(cudaGraphDestroy(graph));
        require(!cache.ensure(*weight, columns, 8191, stream), "misaligned split was accepted");
        require(cache.ensure(*weight, columns, 8192, stream), "mirror creation failed");
        on_primary();
        require(cache.used_bytes() == expected_bytes, "wrong weight budget charge");
        require(cache.ensure(*weight, columns, 4096, stream), "existing mirror could not be used");
        require(!cache.ensure(*weight, columns, 8448, stream), "mirror unexpectedly grew");
        require(!cache.ensure(*weight, !columns, 8192, stream), "mirror orientation was ignored");

        for (const int selected : std::array<int, 3>{8192, 4096, 256}) {
            require(cache.split(*weight, columns, selected, left, right), "adaptive split failed");
            require(left.buffer == weight->buffer && right.buffer == weight->buffer,
                    "weight usage metadata missing");
            require(!left.extra && !right.extra && !left.view_src && !right.view_src,
                    "shards became packed weights or views");
            require(left.nb[1] == weight->nb[1], "primary source pitch changed");
            const int dim = columns ? 0 : 1;
            require(left.ne[dim] == weight->ne[dim] - selected && right.ne[dim] == selected,
                    "shard extent differs from request");
            const size_t suffix_offset = columns ? weight->nb[1] - ggml_row_size(type, selected)
                : size_t(output_dim - selected)*weight->nb[1];
            check_slice(left, source, 0, 0, weight->nb[1]);
            check_slice(right, source, device, suffix_offset, weight->nb[1]);
        }

        // A stale entry cannot accidentally alias a different source allocation.
        void * original = weight->data;
        weight->data = static_cast<char *>(original) + 256;
        require(!cache.split(*weight, columns, 8192, left, right), "accepted stale weight pointer");
        weight->data = original;
        weight->extra = weight;
        require(!cache.split(*weight, columns, 8192, left, right), "accepted opaque weight layout");
        weight->extra = nullptr;
    }
    on_primary();
    cuda_ok(cudaFreeHost(pinned));
}

} // namespace

int main(int argc, char **) {
    require(argc <= 2, "expected one optional secondary-device argument");
    const int device = argc == 1 ? 0 : 1;
    cuda_ok(cudaSetDevice(0));
    backend_ptr backend(ggml_backend_cuda_init(0), ggml_backend_free);
    require(bool(backend), "CUDA backend unavailable");
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    fixture(backend.get(), device, GGML_TYPE_IQ3_XXS, false, stream);
    fixture(backend.get(), device, GGML_TYPE_Q2_K, true, stream);
    cuda_ok(cudaStreamDestroy(stream));
    std::puts("38l shard cache validated");
}

