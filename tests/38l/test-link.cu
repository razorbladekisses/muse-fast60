#include "muse-38l-link.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

void check(cudaError_t status, const char * operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CUDA_OK(operation) check((operation), #operation)

void require(bool result, const char * message) {
    if (!result) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

void compare(const std::vector<float> & a, const std::vector<float> & b,
             const std::vector<float> & result, bool quant, bool add) {
    for (size_t start = 0; start < a.size(); start += muse38l::link_block) {
        float max_abs = 0;
        for (size_t i = start; i < start + muse38l::link_block; ++i) {
            if (std::isfinite(a[i])) {
                max_abs = std::max(max_abs, std::fabs(a[i]));
            }
        }
        const double quant_error = double(max_abs) * (0.5 / 126.0 + 3e-7);
        for (size_t i = start; i < start + muse38l::link_block; ++i) {
            const float x = add ? a[i] + b[i] : a[i];
            const float y = result[i];
            if (std::isnan(x)) {
                require(std::isnan(y), "NaN was lost");
            } else if (std::isinf(x)) {
                require(y == x, "Infinity was lost");
            } else if (!quant) {
                require(y == x, "Raw transfer changed a value");
            } else {
                const double rounding_error = (std::fabs(double(x)) + std::fabs(double(a[i]))) * 2e-7;
                if (std::fabs(double(y) - x) > quant_error + rounding_error || !std::isfinite(y)) {
                    std::fprintf(stderr, "Quantization error[%zu]: got %.9g, expected %.9g\n", i, y, x);
                    std::exit(1);
                }
            }
        }
    }
}

} // namespace

int main() {
    using namespace muse38l;
    constexpr int n = 6656 * 16;
    constexpr size_t bytes = n * sizeof(float);
    constexpr size_t guard_bytes = 32;
    require(wire_bytes(n, true) == size_t(n / 256 * 260), "Unexpected packet size");
    require(wire_bytes(n, false) == bytes, "Unexpected raw wire size");
    require(wire_bytes(-256, true) == 0 && wire_bytes(n - 1, true) == 0 && wire_bytes(0, true) == 0, "Invalid size accepted");

    int device = 0;
    cudaDeviceProp props{};
    CUDA_OK(cudaGetDeviceProperties(&props, device));
    require(props.canMapHostMemory == 1, "Device cannot map host memory");
    CUDA_OK(cudaSetDevice(device));
    cudaStream_t send_stream{}, receive_stream{};
    cudaEvent_t sent{}, received{};
    CUDA_OK(cudaStreamCreateWithFlags(&send_stream, cudaStreamNonBlocking));
    CUDA_OK(cudaStreamCreateWithFlags(&receive_stream, cudaStreamNonBlocking));
    CUDA_OK(cudaEventCreateWithFlags(&sent, cudaEventDisableTiming));
    CUDA_OK(cudaEventCreateWithFlags(&received, cudaEventDisableTiming));

    float * src = nullptr;
    float * dst = nullptr;
    unsigned char * host = nullptr;
    unsigned char * mapped = nullptr;
    CUDA_OK(cudaMalloc(&src, bytes));
    CUDA_OK(cudaMalloc(&dst, bytes));
    CUDA_OK(cudaHostAlloc(&host, bytes + guard_bytes, cudaHostAllocMapped));
    CUDA_OK(cudaHostGetDevicePointer(&mapped, host, 0));
    require(send(send_stream, src, mapped, 1, true, false) == cudaErrorInvalidValue, "Accepted misaligned shape");
    require(receive(receive_stream, mapped, dst + 1, n, false, false, true) == cudaErrorInvalidValue, "Accepted misaligned pointer");

    std::vector<float> a(n), b(n), actual(n);
    for (int i = 0; i < n; ++i) {
        a[i] = float(i % 719 - 359) * float(i / 256 % 11) / 31.f;
        b[i] = float(i % 31 - 15) / 61.f;
    }
    a[260] = std::numeric_limits<float>::infinity();
    a[262] = -std::numeric_limits<float>::infinity();
    a[258] = std::numeric_limits<float>::quiet_NaN();
    a[1024] = std::numeric_limits<float>::max();
    a[1025] = -std::numeric_limits<float>::max();
    a[2048] = 1e-34f;
    std::fill(a.begin() + 2049, a.begin() + 2304, 0.f);
    CUDA_OK(cudaMemcpy(src, a.data(), bytes, cudaMemcpyHostToDevice));

    for (bool quant : {false, true}) {
        for (bool persist : {false, true}) {
            for (bool add : {false, true}) {
                const size_t size = wire_bytes(n, quant);
                std::memset(host, 0xb7, bytes + guard_bytes);
                CUDA_OK(cudaMemcpyAsync(dst, b.data(), bytes, cudaMemcpyHostToDevice, receive_stream));
                CUDA_OK(cudaStreamWaitEvent(send_stream, received, 0));
                CUDA_OK(send(send_stream, src, mapped, n, quant, persist));
                CUDA_OK(cudaEventRecord(sent, send_stream));
                CUDA_OK(cudaStreamWaitEvent(receive_stream, sent, 0));
                CUDA_OK(receive(receive_stream, mapped, dst, n, quant, persist, add));
                CUDA_OK(cudaEventRecord(received, receive_stream));
                CUDA_OK(cudaMemcpyAsync(actual.data(), dst, bytes, cudaMemcpyDeviceToHost, receive_stream));
                CUDA_OK(cudaStreamSynchronize(receive_stream));
                compare(a, b, actual, quant, add);
                require(std::all_of(host + size, host + bytes + guard_bytes,
                                    [](unsigned char c) { return c == 0xb7; }), "Write past wire bounds");
            }
        }
    }

    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    CUDA_OK(cudaStreamBeginCapture(send_stream, cudaStreamCaptureModeThreadLocal));
    CUDA_OK(send(send_stream, src, mapped, n, true, true));
    CUDA_OK(receive(send_stream, mapped, dst, n, true, true, false));
    CUDA_OK(cudaStreamEndCapture(send_stream, &graph));
    CUDA_OK(cudaGraphInstantiate(&executable, graph, 0));
    for (int replay = 0; replay < 2; ++replay) {
        a[123] = float(replay + 1);
        CUDA_OK(cudaMemcpyAsync(src, a.data(), bytes, cudaMemcpyHostToDevice, send_stream));
        CUDA_OK(cudaGraphLaunch(executable, send_stream));
        CUDA_OK(cudaMemcpyAsync(actual.data(), dst, bytes, cudaMemcpyDeviceToHost, send_stream));
        CUDA_OK(cudaStreamSynchronize(send_stream));
        compare(a, b, actual, true, false);
    }
    CUDA_OK(cudaGraphExecDestroy(executable));
    CUDA_OK(cudaGraphDestroy(graph));
    CUDA_OK(cudaFreeHost(host));
    CUDA_OK(cudaFree(src));
    CUDA_OK(cudaFree(dst));
    CUDA_OK(cudaEventDestroy(sent));
    CUDA_OK(cudaEventDestroy(received));
    CUDA_OK(cudaStreamDestroy(send_stream));
    CUDA_OK(cudaStreamDestroy(receive_stream));
    std::printf("38l CUDA link validated on %s\n", props.name);
}

