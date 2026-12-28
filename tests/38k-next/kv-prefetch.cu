#include <cuda_runtime.h>
#include "muse-38kn-prefetch.cuh"
#include "muse-38kn-kv-budget.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t result) {
    if (result == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(1);
}

template<class T>
static T * init(const T * host, size_t n) {
    T * result = nullptr;
    check(cudaMalloc(&result, n * sizeof(T)));
    if (host) check(cudaMemcpy(result, host, n * sizeof(T), cudaMemcpyHostToDevice));
    return result;
}

static void check_borrowed_prefix() {
    constexpr int allocated = 32768;
    constexpr size_t pitch = 144;
    const auto split = muse38kn_kv::split_prefix(allocated, 2048);
    assert(split.recent_rows == 4096);
    const size_t prefix_bytes = allocated * pitch;
    const int first = allocated + 137;
    const int end = first + split.recent_rows;
    const size_t all_bytes = end * pitch;
    char * mapped = nullptr;
    check(cudaHostAlloc(&mapped, all_bytes, cudaHostAllocMapped));
    std::vector<char> original(all_bytes);
    for (size_t i = 0; i < all_bytes; ++i) {
        original[i] = static_cast<char>(((i / pitch) * 31 ^ (i / 4096) ^ (i % pitch)) & 255);
    }
    std::memcpy(mapped, original.data(), all_bytes);
    auto * storage = init(mapped, prefix_bytes);
    auto * ring = storage + split.recent_offset(pitch);

    check(cudaMemcpy(mapped, storage, prefix_bytes, cudaMemcpyDeviceToHost));
    for (int row = first; row < end;) {
        const auto span = muse38kn_kv::ring_span(row, end, split.recent_rows);
        check(cudaMemcpy(ring + span.slot * pitch, mapped + row * pitch, span.rows * pitch,
            cudaMemcpyHostToDevice));
        row += span.rows;
    }
    std::vector<char> read(prefix_bytes);
    check(cudaMemcpy(read.data(), storage, prefix_bytes, cudaMemcpyDeviceToHost));
    assert(std::memcmp(read.data(), original.data(), split.recent_offset(pitch)) == 0);
    for (int row = first; row < end;) {
        const auto span = muse38kn_kv::ring_span(row, end, split.recent_rows);
        const size_t offset = split.recent_offset(pitch) + span.slot * pitch;
        assert(std::memcmp(read.data() + offset, original.data() + row * pitch, span.rows * pitch) == 0);
        row += span.rows;
    }
    assert(std::memcmp(mapped, original.data(), all_bytes) == 0);

    check(cudaMemcpy(storage, mapped, prefix_bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(read.data(), storage, prefix_bytes, cudaMemcpyDeviceToHost));
    assert(std::memcmp(read.data(), original.data(), prefix_bytes) == 0);

    check(cudaFree(storage));
    check(cudaFreeHost(mapped));
}

int main() {
    check_borrowed_prefix();
    using namespace muse_lc_pages;
    constexpr int pitch = 144;
    constexpr size_t bytes = page_rows * pitch;
    constexpr size_t data_bytes = 64 * bytes;
    char * mapped = nullptr;
    check(cudaHostAlloc(&mapped, 2 * data_bytes, cudaHostAllocMapped));
    for (size_t i = 0; i < 2*data_bytes; ++i) mapped[i] = static_cast<char>((i / bytes * 37 + i % bytes) & 255);
    char * device = nullptr;
    check(cudaHostGetDevicePointer(&device, mapped, 0));
    char * bank = init<char>(nullptr, 2 * ways * bytes);
    check(cudaMemset(bank, -1, 2 * ways * bytes));

    const int current[] = {3,4,7,8};
    const int previous[] = {20,30,40, -1};
    const int initial_tags[] = {3,4,40,-1};
    const int initial_hand[] = {0};
    int * ids = init(current, 4);
    int * prior = init(previous, 4);
    int * older = init(previous, 4);
    int * tags = init(initial_tags, ways);
    int * hand = init(initial_hand, 1);
    auto * moves = init<page_move>(nullptr, 4);
    auto * predictions = init<prefetch_move>(nullptr, prefetch_lanes);

    cudaStream_t main{}, worker{};
    cudaEvent_t planned{}, fetched{};
    check(cudaStreamCreateWithFlags(&main, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&planned, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&fetched, cudaEventDisableTiming));

    check(cudaMemsetAsync(moves, -1, 4*sizeof(page_move), main));
    plan_prefetch<<<1,32,0,main>>>(1, ids, 0, 4, 0, 55*page_rows, 64*page_rows, 55, {}, tags, hand,
        prior, 3, older, 3, moves, predictions, 0);
    check(cudaGetLastError());
    check(cudaEventRecord(planned, main));
    check(cudaStreamWaitEvent(worker, planned, 0));
    load_predicted_pages<<<dim3(1,2),128,0,worker>>>(device, device+data_bytes, pitch, predictions, ways, bank);
    check(cudaGetLastError());
    check(cudaEventRecord(fetched, worker));
    check(cudaStreamWaitEvent(main, fetched, 0));
    check(cudaStreamSynchronize(main));

    prefetch_move selected;
    check(cudaMemcpy(&selected, predictions, sizeof(selected), cudaMemcpyDeviceToHost));
    assert(selected.page == 30 && selected.slot == 3);
    std::array<page_move, 4> demand{};
    check(cudaMemcpy(demand.data(), moves, sizeof(demand), cudaMemcpyDeviceToHost));
    assert(demand[0].hit == 0 && demand[1].hit == 1 && demand[2].fill == -1 && demand[3].fill == -1);
    std::vector<char> bytes_read(bytes);
    for (int i = 0; i < 2; ++i) {
        check(cudaMemcpy(bytes_read.data(), bank+(i*ways+3)*bytes, bytes, cudaMemcpyDeviceToHost));
        assert(std::memcmp(bytes_read.data(), mapped+i*data_bytes+30*bytes, bytes) == 0);
        check(cudaMemcpy(bytes_read.data(), bank+(i*ways)*bytes, bytes, cudaMemcpyDeviceToHost));
        for (char value : bytes_read) assert(static_cast<unsigned char>(value) == 255);
    }

    const int next[] = {4, 30, 52, -1};
    check(cudaMemcpyAsync(ids, next, sizeof(next), cudaMemcpyHostToDevice, main));
    check(cudaMemsetAsync(moves, -1, 4*sizeof(page_move), main));
    plan_prefetch<<<1,32,0,main>>>(1, ids, 0, 4, 0, 55*page_rows, 64*page_rows, 0, {}, tags, hand,
        prior, 4, older, 3, moves, predictions, 0);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(main));
    check(cudaMemcpy(demand.data(), moves, sizeof(demand), cudaMemcpyDeviceToHost));
    assert(demand[1].hit == 3);
    dirty_range dirty;
    dirty.mark(30*page_rows + 19, 4);
    check(cudaMemsetAsync(moves, -1, 4*sizeof(page_move), main));
    plan_prefetch<<<1,32,0,main>>>(1, ids, 0, 4, 0, 55*page_rows, 64*page_rows, 0, dirty, tags, hand,
        prior, 4, older, 4, moves, predictions, 0);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(main));
    check(cudaMemcpy(demand.data(), moves, sizeof(demand), cudaMemcpyDeviceToHost));
    assert(demand[1].hit == -1 && demand[1].fill >= 0);

    check(cudaEventDestroy(planned));
    check(cudaEventDestroy(fetched));
    check(cudaStreamDestroy(main));
    check(cudaStreamDestroy(worker));
    check(cudaFree(predictions));
    check(cudaFree(moves));
    check(cudaFree(hand));
    check(cudaFree(tags));
    check(cudaFree(older));
    check(cudaFree(prior));
    check(cudaFree(ids));
    check(cudaFree(bank));
    check(cudaFreeHost(mapped));
    std::puts("Mapped KV prefetch kept demand slots and invalidated overwritten copies");
}
