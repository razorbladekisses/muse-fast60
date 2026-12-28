#include "muse-next/verify/burst.cuh"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <limits>
#include <vector>

#ifndef MUSE_38KN_BURST_GRAPH
int main() { return 77; }
#else

#define CHECK(call) do { \
    const auto rc = (call); \
    if (rc != cudaSuccess) { \
        std::fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(rc)); \
        std::abort(); \
    } \
} while (false)

static __global__ void add(int * value, int delta) {
    *value += delta;
}

int main() {
    using namespace muse38kn_burst;
    int32_t positions[total_rows]{};
    for (int i = 0; i < total_rows; ++i) positions[i] = 300 + i;
    assert(linear(positions, total_rows, 300));
    assert(!linear(positions, rows, 300));
    ++positions[9];
    assert(!linear(positions, total_rows, 300));
    dispatch_policy policy;
    assert(!policy.prefer(300, false));
    assert(policy.prefer(300, true));
    policy.observe(300, false, 8, 106);
    assert(policy.prefer(300, false));
    policy.observe(300, true, 8, 120);
    policy.observe(300, true, 8, 140);
    assert(!policy.prefer(300, false));
    assert(!policy.prefer(8500, false));
    for (int i = 0; i < 16; ++i) policy.observe(300, false, 8, 106);
    assert(policy.prefer(300, false));
    policy.observe(300, true, 8, 22);
    policy.observe(300, true, 8, 22);
    assert(policy.prefer(300, false));

    cudaStream_t stream{};
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    float * logits = nullptr;
    const int vocab = muse_verify::vocabulary;
    constexpr int mismatch = 400;
    std::vector<float> host(size_t(rows)*vocab, 0.f);
    auto * partial = static_cast<muse_verify::winner *>(nullptr);
    auto * device = static_cast<gate *>(nullptr);
    int * value = nullptr;
    CHECK(cudaMalloc(&logits, host.size()*sizeof(float)));
    CHECK(cudaMalloc(&partial, rows*muse_verify::partitions*sizeof(*partial)));
    CHECK(cudaMalloc(&device, sizeof(*device)));
    CHECK(cudaMalloc(&value, sizeof(*value)));

    // Two separate captured model-stage bodies share the conditional edge.
    cudaGraph_t operations[2]{};
    for (int i = 0; i < 2; ++i) {
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        add<<<1, 1, 0, stream>>>(value, i == 0 ? 11 : 23);
        CHECK(cudaStreamEndCapture(stream, &operations[i]));
    }
    executable gated;
    executable eager;
    assert(gated.construct(operations, 2, device, true));
    assert(eager.construct(operations, 2, device, false));
    for (auto op : operations) CHECK(cudaGraphDestroy(op));

    choices options{};
    for (int i = 0; i < rows; ++i) {
        options.next[i] = 91 + i;
        host[size_t(i)*vocab + options.next[i]] = 6.f;
    }
    const auto run = [&](executable & program, unsigned wanted) {
        CHECK(cudaMemcpyAsync(logits, host.data(), host.size()*sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK(cudaMemsetAsync(value, 0, sizeof(int), stream));
        reduce_stage<<<dim3(muse_verify::partitions, rows), muse_verify::threads, 0, stream>>>(
                logits, vocab, options.offset, device, partial);
        CHECK(cudaGetLastError());
        decide<<<1,32,0,stream>>>(partial, options, device);
        CHECK(cudaGetLastError());
        assert(program.launch(stream));
        int total = 0;
        gate receipt{};
        CHECK(cudaMemcpyAsync(&total, value, sizeof(total), cudaMemcpyDeviceToHost, stream));
        CHECK(cudaMemcpyAsync(&receipt, device, sizeof(receipt), cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));
        assert(receipt.second_executed == wanted);
        assert(total == (wanted ? 34 : 0));
        return receipt;
    };

    assert(run(gated, 1).run == 1);
    host[size_t(7)*vocab + mismatch] = 8.f;
    assert(run(gated, 0).first_skipped == rows);
    assert(run(eager, 1).run == 0);
    options.n_suppressed = 1;
    options.suppressed[0] = mismatch;
    assert(run(gated, 1).run == 1);
    options.n_suppressed = 0;
    host[size_t(7)*vocab + mismatch] = 6.f;
    assert(run(gated, 1).run == 1);
    host[size_t(7)*vocab + mismatch] = 8.f;
    host[size_t(7)*vocab + 5] = std::numeric_limits<float>::quiet_NaN();
    assert(run(gated, 1).run == 1);
    host[size_t(7)*vocab + 5] = 0.f;
    assert(run(gated, 0).run == 0);

    options.total = 64;
    host[size_t(7)*vocab + mismatch] = 0.f;
    assert(run(gated, 1).first_skipped == 0);
    options.offset = rows;
    host[size_t(7)*vocab + mismatch] = 9.f;
    assert(run(gated, 0).first_skipped == 2*rows);
    options.offset = 2*rows;
    host[size_t(7)*vocab + mismatch] = 0.f;
    assert(run(gated, 0).first_skipped == 2*rows);

    gated.reset();
    eager.reset();
    CHECK(cudaFree(value));
    CHECK(cudaFree(device));
    CHECK(cudaFree(partial));
    CHECK(cudaFree(logits));
    CHECK(cudaStreamDestroy(stream));
    std::puts("Conditional copy burst parity and fallback passed");
}
#endif
