#include "ggml-backend.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>

#define __device__
#define __forceinline__ inline
#undef GGML_ASSERT
#define GGML_ASSERT assert
#define GGML_LOG_INFO(...) std::printf(__VA_ARGS__)
#define GGML_LOG_WARN(...) std::printf(__VA_ARGS__)
#define CUDA_CHECK(expr) do { assert((expr) == cudaSuccess); } while (0)
using cudaStream_t = int;
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone };
enum cudaError_t { cudaSuccess, cudaErrorMemoryAllocation };
enum cudaMemcpyKind { cudaMemcpyDefault, cudaMemcpyHostToDevice, cudaMemcpyDeviceToDevice };
struct ggml_backend_buffer { bool mapped; };
struct ggml_backend_buffer_type {};
static ggml_backend_buffer_type mapped_buft, regular_buft;
ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t b) {
    return b->mapped ? &mapped_buft : &regular_buft;
}
const char * ggml_backend_buft_name(ggml_backend_buffer_type_t t) {
    return t == &mapped_buft ? "CUDA0_Mapped_KV" : "CUDA0";
}
static cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus * p) {
    *p = cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
static cudaError_t cudaGetDevice(int * p) {
    *p = 0;
    return cudaSuccess;
}
static bool oom = false;
static int allocations = 0;
static cudaError_t cudaMalloc(void ** p, size_t n) {
    if (oom) return cudaErrorMemoryAllocation;
    *p = std::malloc(n);
    ++allocations;
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
static cudaError_t cudaGetLastError() { return cudaSuccess; }
static cudaError_t cudaFree(void * p) {
    std::free(p);
    --allocations;
    return cudaSuccess;
}
static void ggml_cuda_set_device(int id) { assert(id == 0); }
static size_t upload, copy_device, copy_ram;
static cudaError_t cudaMemcpyAsync(void * d, const void * s, size_t n, cudaMemcpyKind kind, cudaStream_t) {
    std::memcpy(d, s, n);
    if (kind == cudaMemcpyHostToDevice) upload += n;
    if (kind == cudaMemcpyDeviceToDevice) copy_device += n;
    if (kind == cudaMemcpyDefault) copy_ram += n;
    return cudaSuccess;
}

#include "muse-recent.cuh"

static void run(ggml_type type, size_t pitch) {
    constexpr int total = 8192;
    ggml_backend_buffer mapped{true}, regular{false};
    ggml_tensor base{}, t{};
    std::vector<char> host(total * pitch);
    std::mt19937 random(6342);
    for (auto & x : host) x = char(random());
    t.ne[0] = 128;
    t.ne[1] = 1024;
    t.ne[2] = 2;
    t.ne[3] = 1;
    t.nb[1] = pitch;
    t.nb[2] = pitch / 2;
    t.type = type;
    t.view_src = &base;
    base.data = t.data = host.data();
    t.buffer = &regular;
    muse_lc_recent_prepare(&t, 0);
    assert(allocations == 0);
    t.buffer = &mapped;

    const int ring = muse_lc_recent_rows();
    upload = 0;
    muse_lc_recent_prepare(&t, 0);
    assert(upload == ring * pitch);
    assert(allocations == 1);
    upload = 0;
    muse_lc_recent_prepare(&t, 0);
    assert(upload == 0);
    t.ne[1] += 16;
    muse_lc_recent_prepare(&t, 0);
    assert(upload == 16 * pitch);

    const auto verify = [&] {
        int first = random() % t.ne[1];
        int count = 1 + random() % (t.ne[1] - first);
        std::vector<char> actual(count * pitch, -1);
        copy_device = copy_ram = 0;
        muse_lc_copy(&t, actual.data(), first, count, 0);
        assert(std::memcmp(actual.data(), host.data() + first * pitch, count * pitch) == 0);
        int dev_rows = std::max(0, first + count - std::max(first, int(t.ne[1]) - ring));
        assert(copy_device == dev_rows * pitch);
        assert(copy_ram == (count - dev_rows) * pitch);
        auto view = muse_lc_recent_view(&t);
        for (int i = first; i < first + count; ++i) {
            auto p = muse_lc_recent_row(view, host.data(), i, pitch);
            assert(std::memcmp(p, host.data() + i * pitch, pitch) == 0);
        }
    };
    verify();

    for (int pass = 0; pass < 800; ++pass) {
        int first = random() % total;
        int range = 1 + random() % std::min(100, total - first);
        for (size_t i = first * pitch; i < (first + range) * pitch; ++i) {
            host[i] = char(random());
        }
        if (pass % 2 == 0) {
            muse_lc_recent_dirty(t.data, first, range);
        } else {
            muse_lc_recent_dirty_bytes(host.data() + first * pitch + 1, range * pitch - 2);
        }
        switch (pass % 3) {
            case 0: t.ne[1] = std::clamp<int>(int(t.ne[1]) + int(random() % 80) - 40, 1, total); break;
            case 1: t.ne[1] = 1 + random() % total; break;
            default: break;
        }
        muse_lc_recent_prepare(&t, 0);
        verify();
    }
    muse_lc_recent_dirty(t.data, 0, -1);
    assert(muse_lc_recent_view(&t).end == 0);
    muse_lc_recent_prepare(&t, 0);
    verify();
    muse_lc_recent_free(host.data(), host.size());
    assert(allocations == 0);
    assert(!muse_lc_recent_view(&t).data);
    oom = true;
    muse_lc_recent_prepare(&t, 0);
    assert(!muse_lc_recent_view(&t).data);
    char fallback[272];
    muse_lc_copy(&t, fallback, 0, 1, 0);
    assert(std::memcmp(fallback, host.data(), pitch) == 0);
    muse_lc_recent_free(host.data(), host.size());
    oom = false;
}

int main() {
    assert(muse_lc_recent_rows() == 512);
    run(GGML_TYPE_Q4_0, 144);
    run(GGML_TYPE_Q8_0, 272);
    std::puts("Rolling cache host tests passed.");
}
