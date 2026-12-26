#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#define __device__
#define __forceinline__ inline
#define GGML_ASSERT(x) assert(x)
#define GGML_LOG_WARN(...) do {} while (false)
#define GGML_LOG_INFO(...) do {} while (false)
#define CUDA_CHECK(x) assert((x) == cudaSuccess)
using cudaStream_t = int;
using cudaStreamCaptureStatus = int;
enum cudaError_t { cudaSuccess, cudaErrorMemoryAllocation };
enum cudaMemcpyKind { cudaMemcpyDefault, cudaMemcpyHostToDevice, cudaMemcpyDeviceToDevice };
constexpr int cudaStreamCaptureStatusNone = 0;
std::array<size_t, 3> transferred = {};
int allocation_fail_after = -1;
int live_allocations = 0;
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline void ggml_cuda_set_device(int) {}
inline cudaError_t cudaGetDevice(int * device) { *device = 0; return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus * s) { *s = 0; return cudaSuccess; }
inline cudaError_t cudaMalloc(void ** address, size_t size) {
    if (allocation_fail_after == 0) {
        return cudaErrorMemoryAllocation;
    }
    if (allocation_fail_after > 0) {
        --allocation_fail_after;
    }
    *address = std::malloc(size);
    assert(*address);
    ++live_allocations;
    return cudaSuccess;
}
inline cudaError_t cudaFree(void * address) {
    std::free(address);
    --live_allocations;
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void * dest, const void * src, size_t bytes,
        cudaMemcpyKind kind, cudaStream_t) {
    transferred[kind] += bytes;
    std::memcpy(dest, src, bytes);
    return cudaSuccess;
}
#include "muse-recent.cuh"

int main() {
    constexpr size_t pitch = 144;
    constexpr int capacity = 71000;
    std::vector<char> host(capacity * pitch);
    for (size_t i = 0; i < host.size(); ++i) host[i] = char((i * 17 + i / pitch) % 251);
    pool_buffer m;
    ggml_tensor base{};
    base.data = host.data();
    ggml_tensor t{host.data(), &m, &base, 0, {128, 67584, 2, 1}, {sizeof(short), pitch, pitch / 2, capacity * pitch}, GGML_TYPE_Q4_0};
    const auto prepare = [&] { muse_lc_recent_prepare(&t, 0); };
    const auto copy = [&](int row, int count, int device_rows) {
        std::vector<char> out(count * pitch);
        transferred = {};
        muse_lc_copy(&t, out.data(), row, count, 0);
        assert(std::memcmp(out.data(), host.data() + row * pitch, out.size()) == 0);
        assert(transferred[cudaMemcpyDeviceToDevice] == device_rows * pitch);
        assert(transferred[cudaMemcpyDefault] == (count - device_rows) * pitch);
    };
    if (!muse_lc_resident::prefix_rows()) {
        prepare();
        assert(live_allocations == 1);
        copy(0, 67584, 512);
        muse_lc_recent_free(host.data(), host.size());
        assert(live_allocations == 0);
        std::cout << "Verified the tail-only layout when the prefix is disabled\n";
        return 0;
    }
    prepare();
    assert(live_allocations == 2);
    prepare();
    assert(transferred[cudaMemcpyHostToDevice] == (4096 + 512) * pitch);
    copy(4000, 200, 96);
    copy(66500, 1084, 512);
    copy(0, 67584, 4096 + 512);
    t.ne[1] = 67840; // Wrap the tail ring while keeping the immutable prefix resident.
    transferred = {};
    prepare();
    assert(transferred[cudaMemcpyHostToDevice] == 256 * pitch);
    copy(67200, 512, 384);
    host[13 * pitch + 35]++;
    muse_lc_recent_dirty_bytes(host.data() + 13 * pitch + 35, 1);
    assert(muse_lc_recent_view(&t).prefix_end == 0);
    copy(0, 4096, 0);
    transferred = {};
    prepare();
    assert(transferred[cudaMemcpyHostToDevice] == pitch);
    copy(0, 4096, 4096);
    host[67584 * pitch + 13]++;
    muse_lc_recent_dirty(host.data(), 67584, 1);
    prepare();
    copy(67200, 640, 512);
    const auto view = muse_lc_recent_view(&t);
    assert(muse_lc_recent_row(view, host.data(), 13, pitch)[35] == host[13 * pitch + 35]);
    assert(muse_lc_recent_row(view, host.data(), 67584, pitch)[13] == host[67584 * pitch + 13]);
    assert(muse_lc_recent_row(view, host.data(), 10000, pitch) == host.data() + 10000 * pitch);

    muse_lc_recent_dirty(host.data(), 0, -1); // Slot restore.
    std::fill(host.begin(), host.end(), char(31));
    copy(0, 67840, 0);
    prepare();
    copy(0, 67840, 4096 + 512);
    muse_lc_reference = true;
    copy(0, 67840, 0);
    muse_lc_reference = false;
    t.ne[1] = 66560;
    prepare();
    copy(0, 66560, 4096 + 512);
    t.ne[1] = 67840;
    muse_lc_recent_free(host.data(), host.size());
    assert(live_allocations == 0);
    copy(0, 67840, 0);

    allocation_fail_after = 1;
    prepare(); // The tail can allocate but the optional prefix cannot.
    copy(0, 67840, 512);
    assert(live_allocations == 1);
    muse_lc_recent_free(host.data(), host.size());
    assert(live_allocations == 0);
    // Use the live short-window allocation as the prefix. Its owner must
    // keep it after the mapped cache is released.
    std::vector<char> local(4096 * pitch);
    allocation_fail_after = 1;
    muse_lc_resident::borrow(host.data(), local.data(), 4096, pitch);
    prepare();
    copy(0, 67840, 4096 + 512);
    assert(live_allocations == 1);
    assert(muse_lc_recent_view(&t).prefix == local.data());
    local[42] = host[42] = 17;
    muse_lc_resident::borrow(host.data(), local.data(), 4096, pitch);
    muse_lc_recent_dirty(host.data(), 0, 4096);
    prepare();
    copy(0, 4096, 4096);
    muse_lc_recent_free(host.data(), host.size());
    assert(live_allocations == 0 && local[42] == 17);
    std::cout << "Verified prefix reuse, dirty rows, restore, ring wrapping, and allocation fallback\n";
}
