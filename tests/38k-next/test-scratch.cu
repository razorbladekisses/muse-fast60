#include "muse-38kn-arena.cuh"

#include <array>
#include <cstdio>
#include <cstdlib>

#define CHECK(expression) do { \
    if (!(expression)) { \
        std::fprintf(stderr, "scratch fixture failed at line %d: %s\n", __LINE__, #expression); \
        std::abort(); \
    } \
} while (false)

#define CUDA(expression) CHECK((expression) == cudaSuccess)

int main() {
    using namespace muse38kn_scratch;
    constexpr size_t staging = 64u << 20;
    static_assert(plan(staging, 1 << 20, true).tensor_tail == (2u << 20));
    static_assert(plan(staging, 0, true).shared && plan(staging, 0, true).tensor_tail == 0);
    static_assert(plan(staging, 0, false).tensor_tail == staging);
    static_assert(!plan(min_shared_bytes - 1, 0, true).shared);
    static_assert(!plan(max_shared_bytes + 1, 0, true).shared);

    CUDA(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    cudaStream_t worker = nullptr;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking));
    cudaEvent_t ready = nullptr, copied = nullptr;
    CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    CUDA(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
    void * snapshot_mem = nullptr;
    CUDA(cudaMallocHost(&snapshot_mem, 64));
    auto * snapshot = static_cast<unsigned char *>(snapshot_mem);

    {
        arena shared, other_context;
        constexpr size_t request_bytes = min_shared_bytes;
        char * first = nullptr, * second = nullptr;
        CUDA(shared.borrow(0, stream, request_bytes, first));
        CHECK(first && reinterpret_cast<uintptr_t>(first) % 128 == 0);

        CUDA(shared.borrow(0, stream, request_bytes, second));
        CHECK(!second);
        CUDA(shared.borrow(0, worker, request_bytes, second));
        CHECK(!second);
        CUDA(other_context.borrow(0, worker, request_bytes, second));
        CHECK(second && first != second);
        CUDA(cudaMemsetAsync(second, 0x66, 32, worker));
        other_context.release();

        CUDA(cudaMemsetAsync(first, 0x22, 64, stream));
        CUDA(cudaEventRecord(ready, stream));
        CUDA(cudaStreamWaitEvent(worker, ready, 0));
        CUDA(cudaMemsetAsync(first + 32, 0x44, 32, worker));
        CUDA(cudaEventRecord(copied, worker));
        CUDA(cudaStreamWaitEvent(stream, copied, 0));
        CUDA(cudaMemcpyAsync(snapshot, first, 64, cudaMemcpyDeviceToHost, stream));
        shared.release();

        CUDA(shared.borrow(0, worker, request_bytes, second));
        CHECK(!second);
        CUDA(shared.borrow(0, stream, request_bytes / 2, second));
        CHECK(first == second);
        CUDA(cudaMemsetAsync(second, 0x11, 64, stream));
        shared.release();

        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        CUDA(shared.borrow(0, stream, request_bytes, second));
        CHECK(!second);
        cudaGraph_t captured = nullptr;
        CUDA(cudaStreamEndCapture(stream, &captured));
        CUDA(cudaGraphDestroy(captured));

        CUDA(shared.borrow(0, stream, request_bytes * 2, second));
        CHECK(second);
        CUDA(cudaMemsetAsync(second, 0x88, request_bytes * 2, stream));
        shared.release();
        CUDA(shared.borrow(0, stream, max_shared_bytes + 1, second));
        CHECK(!second);
    }
    CUDA(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < 64; ++i) {
        CHECK(snapshot[i] == (i < 32 ? 0x22 : 0x44));
    }

    CUDA(cudaFreeHost(snapshot_mem));
    CUDA(cudaEventDestroy(copied));
    CUDA(cudaEventDestroy(ready));
    CUDA(cudaStreamDestroy(worker));
    CUDA(cudaStreamDestroy(stream));
    std::puts("38k-next scratch arena ordering, growth and capture checks passed");
}
