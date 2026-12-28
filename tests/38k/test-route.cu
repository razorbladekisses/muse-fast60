#include "ggml-cuda/muse-38k-tile.cuh"
#include <cassert>
#include <limits>
#include <functional>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>

#undef CUDA_CHECK
#undef GGML_ASSERT
#undef GGML_LOG_INFO
#define CUDA_CHECK(expr) do { const auto ec = (expr); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "CUDA line %d: %s\n", __LINE__, cudaGetErrorString(ec)); std::abort(); } } while (0)
#define GGML_ASSERT(expr) assert(expr)
#define GGML_LOG_INFO(...) std::printf(__VA_ARGS__)
#include "ggml-cuda/muse-38k-route.cuh"

namespace {
using namespace muse38k;
template<class T> struct allocation {
    T * ptr;
    allocation(size_t n) {
        CUDA_CHECK(cudaMalloc(&ptr, sizeof(T)*n));
        CUDA_CHECK(cudaMemset(ptr, 0, sizeof(T)*n));
    }
    ~allocation() { CUDA_CHECK(cudaFree(ptr)); }
    void put(const T * src, size_t n, size_t offset = 0) {
        CUDA_CHECK(cudaMemcpy(ptr+offset, src, n*sizeof(T), cudaMemcpyHostToDevice));
    }
};

static unsigned order(float x) {
    unsigned bits;
    std::memcpy(&bits, &x, 4);
    return ordered(bits);
}

static void run(int pages) {
    const int n = pages*page_size;
    constexpr int blocks = 8;
    constexpr int stride = 128*8;
    allocation<block_q4_0> keys(n*blocks);
    allocation<uint64_t> scores(pages);
    allocation<half> mask(n);
    allocation<float> q(32*stride);
    allocation<work> state(1);
    allocation<channels> stats(pages);
    std::vector<channels> input(pages);
    std::vector<float> query(32*stride);
    for (int h = 0; h < 32; ++h) {
        // An unused future tree row scores a different dimension strongly.
        query[h*stride + (h < 16 ? 0 : 32)] = 1.f;
        query[h*stride + 128 + 4] = 100.f;
    }
    q.put(query.data(), query.size());
    for (int i = 0; i < pages; ++i) {
        input[i] = {{order(-float(i)),order(-float(i))}, {order(-float(i)),order(-float(i))}};
    }
    input[9].upper[0] = order(11);
    input[17].upper[1] = order(14);
    input[130].middle[0] = order(6);
    input[40].middle[1] = order(9);
    input[pages-1].upper[1] = order(10000);
    input[1].upper[0] = order(10000);
    // Simulate a page omitted by the inherited candidate filter.
    input[5] = {};
    stats.put(input.data(), input.size());
    auto set = [&](int page, int pos, int group, int col, int value, float scale) {
        block_q4_0 b{};
        b.d = __float2half_rn(scale);
        std::memset(b.qs, 0x88, sizeof(b.qs));
        b.qs[col%16] = uint8_t(0x80 + value + 8);
        keys.put(&b, 1, size_t(page*page_size + pos)*blocks + group*4 + col/32);
    };
    set(130, 255, 1, 32, 7, 1.f);
    set(17, 0, 0, 0, -5, -1.f);
    set(9, 12, 1, 32, 6, 64.f);
    set(40, 210, 0, 4, 6, 512.f);
    const half neg = __float2half_rn(-std::numeric_limits<float>::infinity());
    mask.put(&neg, 1, 9*page_size + 12);

    for (int flags = 1; flags < 16; ++flags) {
        const options opts{bool(flags&1), bool(flags&2), bool(flags&4), bool(flags&8)};
        const auto p = make_plan(opts, pages, 40, 8, 8, 8, true);
        CUDA_CHECK(cudaMemset(scores.ptr, 0, pages*sizeof(uint64_t)));
        route(nullptr, stats.ptr, p, state.ptr, pages, q.ptr, stride, reinterpret_cast<const char *>(keys.ptr),
              {}, mask.ptr, scores.ptr);
        work host{};
        CUDA_CHECK(cudaMemcpy(&host, state.ptr, sizeof(host), cudaMemcpyDeviceToHost));
        std::vector<uint64_t> updated(pages);
        CUDA_CHECK(cudaMemcpy(updated.data(), scores.ptr, pages*sizeof(uint64_t), cudaMemcpyDeviceToHost));
        assert(host.input.count > 0 && host.input.count <= p.count);
        for (int i = 0; i < host.input.count; ++i) {
            const int id = host.input.ids[i];
            assert(id >= p.first && id < p.stop && id != 5);
            for (int j = 0; j < i; ++j) assert(host.input.ids[j] != id);
        }
        for (int c = 0; c < p.channels; ++c) {
            std::vector<uint64_t> ref;
            for (int i = p.first; i < p.stop; ++i) {
                const auto * a = c >= (p.groups ? 2 : 1) ? input[i].middle : input[i].upper;
                const unsigned rank = p.groups ? a[c&1] : std::max(a[0], a[1]);
                if (rank) ref.push_back(packed(rank, i));
            }
            std::sort(ref.begin(), ref.end(), std::greater<uint64_t>());
            for (int i = 0; i < p.count; ++i) assert(host.ranks.top[c][i] == ref[i]);
        }
        int seen = 0;
        for (int id = 0; id < pages; ++id) {
            if (!updated[id]) continue;
            ++seen;
            assert(id >= p.first && id < p.stop && updated[id] == packed(priority,id));
        }
        assert(seen == host.output.count && seen <= p.promote);
        if (p.rerank) {
            const int top = int((host.hits[0] >> 8) & 65535);
            assert(top < host.input.count);
            if (host.input.ids[top] != (p.dual ? 130 : 17)) {
                std::fprintf(stderr, "flags %d winner %d row %d score %u\n", flags, host.input.ids[top],
                             int(host.hits[0] & 255u), unsigned(host.hits[0] >> 32));
            }
            assert(host.input.ids[top] == (p.dual ? 130 : 17));
            assert((host.hits[0] >> 32) == order(p.dual ? 7.f : 5.f));
            assert((host.hits[0] & 255) == (p.dual ? 255 : 0));
            if (p.dual && p.span) assert(updated[130] && updated[131] && updated[17] && updated[16]);
            for (int i = 1; i < host.input.count; ++i) {
                assert(host.hits[i] <= host.hits[i-1]);
                if ((host.hits[i] >> 32) == order(0.f)) {
                    const int row = int(host.hits[i] & 255);
                    assert(row > 0 && row < page_size-4);
                }
            }
        }
    }
    std::printf("38k routing passed 15 modes at %d pages\n", pages);
}
}
int main() {
    for (int pages : {257, 1024, 1025, 2048, 2049, 4096}) run(pages);
}
