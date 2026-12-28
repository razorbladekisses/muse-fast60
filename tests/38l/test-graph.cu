#include "muse-38l-graph.cuh"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

static void require(bool ok, const char * expression) {
    if (!ok) {
        std::fprintf(stderr, "38l graph fixture failed: %s\n", expression);
        std::abort();
    }
}

static void checked(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}

#define REQUIRE(condition) require(condition, #condition)

__global__ void add_one(int * value) {
    ++*value;
}

static void check_value(cudaStream_t stream, const int * value, int expected) {
    int host = 0;
    checked(cudaStreamSynchronize(stream));
    checked(cudaMemcpy(&host, value, sizeof(host), cudaMemcpyDeviceToHost));
    REQUIRE(host == expected);
}

int main(int argc, char ** argv) {
    int device = argc > 1 ? std::atoi(argv[1]) : 0;
    checked(cudaSetDevice(device));
    cudaStream_t stream = nullptr;
    cudaStream_t other = nullptr;
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    checked(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
    int * value = nullptr;
    checked(cudaMalloc(&value, sizeof(*value)));
    checked(cudaMemsetAsync(value, 0, sizeof(*value), stream));

    {
        // One set makes the replacement order deterministic.
        muse38l::replay_cache cache(device, 4);
        muse38l::graph_key key{};
        key.words[0] = reinterpret_cast<uint64_t>(value);

        int submissions = 0;
        const auto enqueue = [&] {
            ++submissions;
            add_one<<<1, 1, 0, stream>>>(value);
            checked(cudaPeekAtLastError());
        };

        REQUIRE(!cache.run(stream, key, enqueue));
        REQUIRE(cache.run(stream, key, enqueue));
        REQUIRE(cache.run(stream, key, enqueue));
        REQUIRE(submissions == 2);
        check_value(stream, value, 3);
        REQUIRE(cache.statistics().captures == 1);
        REQUIRE(cache.statistics().hits == 1);

        const auto enqueue_other = [&] {
            add_one<<<1, 1, 0, other>>>(value);
            checked(cudaPeekAtLastError());
        };
        REQUIRE(!cache.run(other, key, enqueue_other));
        check_value(other, value, 4);

        // Reusing the key while an outer graph records must add the operation to
        // the outer graph without recapturing or changing the cached executable.
        checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        REQUIRE(!cache.run(stream, key, enqueue));
        cudaGraph_t outer = nullptr;
        checked(cudaStreamEndCapture(stream, &outer));
        cudaGraphExec_t outer_exec = nullptr;
        checked(cudaGraphInstantiateWithFlags(&outer_exec, outer, 0));
        checked(cudaGraphLaunch(outer_exec, stream));
        check_value(stream, value, 5);
        checked(cudaGraphExecDestroy(outer_exec));
        checked(cudaGraphDestroy(outer));
        REQUIRE(cache.statistics().captures == 1);
        REQUIRE(cache.statistics().hits == 1);

        for (int n = 1; n <= 4; ++n) {
            auto changed = key;
            changed.words[23] = uint64_t(n);
            REQUIRE(!cache.run(stream, changed, enqueue));
            REQUIRE(cache.run(stream, changed, enqueue));
        }
        check_value(stream, value, 13);
        REQUIRE(cache.statistics().evictions == 1);
        REQUIRE(!cache.run(stream, key, enqueue));
        check_value(stream, value, 14);

        cache.invalidate();
        REQUIRE(!cache.run(stream, key, enqueue));
        REQUIRE(cache.run(stream, key, enqueue));
        REQUIRE(cache.run(stream, key, enqueue));
        check_value(stream, value, 17);

        auto invalid = key;
        invalid.words[23] = 9;
        int attempted_captures = 0;
        const auto invalidates_capture = [&] {
            cudaStreamCaptureStatus status{};
            checked(cudaStreamIsCapturing(stream, &status));
            if (status == cudaStreamCaptureStatusActive) {
                ++attempted_captures;
                REQUIRE(cudaStreamSynchronize(stream) == cudaErrorStreamCaptureUnsupported);
                return;
            }
            enqueue();
        };
        REQUIRE(!cache.run(stream, invalid, invalidates_capture));
        REQUIRE(!cache.run(stream, invalid, invalidates_capture));
        REQUIRE(!cache.run(stream, invalid, invalidates_capture));
        REQUIRE(attempted_captures == 1);
        REQUIRE(cache.statistics().failures == 1);
        check_value(stream, value, 20);

        // End capture on exceptions. A throw before launch cannot execute the
        // recorded node and cannot leave the stream recording.
        auto throws = key;
        throws.words[23] = 10;
        REQUIRE(!cache.run(stream, throws, enqueue));
        try {
            (void)cache.run(stream, throws, [&] {
                enqueue();
                throw std::runtime_error("injected failure");
            });
            REQUIRE(false);
        } catch (const std::runtime_error &) {
            cudaStreamCaptureStatus status{};
            checked(cudaStreamIsCapturing(stream, &status));
            REQUIRE(status == cudaStreamCaptureStatusNone);
            REQUIRE(cache.statistics().failures == 2);
        }
        REQUIRE(!cache.run(stream, throws, enqueue));
        check_value(stream, value, 22);
        REQUIRE(cache.run(stream, key, enqueue));
        check_value(stream, value, 23);
    }

    checked(cudaFree(value));
    checked(cudaStreamDestroy(other));
    checked(cudaStreamDestroy(stream));
    std::puts("38l graph cache tests passed");
    return 0;
}
