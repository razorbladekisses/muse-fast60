#include "ggml-cuda/muse-38j-paged-kernel.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <limits>
#include <vector>

#undef CUDA_CHECK
#undef GGML_ASSERT
#undef GGML_LOG_INFO
#define CUDA_CHECK(expr) do { const auto ec = (expr); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "CUDA line %d: %s\n", __LINE__, cudaGetErrorString(ec)); std::abort(); } } while (0)
#define GGML_ASSERT(expr) assert(expr)
#define GGML_LOG_INFO(...) std::printf(__VA_ARGS__)
#include "ggml-cuda/muse-38k-route.cuh"
#include "ggml-cuda/muse-38kn-select.cuh"

namespace {

template<class T> struct allocation {
    T * ptr = nullptr;
    explicit allocation(size_t n) {
        CUDA_CHECK(cudaMalloc(&ptr, n*sizeof(T)));
    }
    ~allocation() { CUDA_CHECK(cudaFree(ptr)); }
    allocation(const allocation &) = delete;
    allocation & operator=(const allocation &) = delete;
    void put(const T * data, size_t n) const {
        CUDA_CHECK(cudaMemcpy(ptr, data, n*sizeof(T), cudaMemcpyHostToDevice));
    }
    void get(T * data, size_t n) const {
        CUDA_CHECK(cudaMemcpy(data, ptr, n*sizeof(T), cudaMemcpyDeviceToHost));
    }
};

unsigned raw_bits(float x) {
    unsigned bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

template<int items>
void compare_nominations(int pages) {
    const auto p = muse38k::make_plan({true, true, false, false}, pages, 96, 16, 16, 32, true);
    assert(p.count == muse38k::capacity && p.channels == muse38k::max_channels);
    std::vector<muse38k::channels> channels(pages);
    allocation<muse38k::channels> device(pages);
    allocation<muse38k::work> old(1), selected(1);
    for (int mode = 0; mode < 5; ++mode) {
        for (int i = 0; i < pages; ++i) {
            const unsigned slope = muse38k::ordered(raw_bits(float((i*12347) % 71 - 40)/32.f));
            const unsigned tie = muse38k::ordered(raw_bits(0.f));
            const unsigned key = mode == 0 ? slope :
                                 mode == 1 ? tie : mode == 2 ? (i % 101 == 0 ? slope : 0) :
                                 mode == 3 ? (i % 137 == 0 ? slope : 0) : 0;
            channels[i] = {{key, i & 1 ? key : 0}, {i % 5 ? 0 : key, key}};
        }
        device.put(channels.data(), pages);
        muse38k::nominate<items, false><<<p.channels, 256>>>(device.ptr, p, old.ptr);
        CUDA_CHECK(cudaGetLastError());
        muse38k::nominate<items, true><<<p.channels, 256>>>(device.ptr, p, selected.ptr);
        CUDA_CHECK(cudaGetLastError());
        muse38k::work ref, actual;
        old.get(&ref, 1);
        selected.get(&actual, 1);
        for (int c = 0; c < p.channels; ++c) {
            for (int i = 0; i < p.count; ++i) {
                assert(actual.ranks.top[c][i] == ref.ranks.top[c][i]);
            }
        }
    }
}

std::vector<int32_t> reference(const std::vector<uint64_t> & scores,
        const std::vector<float> & evidence, int take, int reserve, int sinks, int stop) {
    auto ranks = scores;
    std::vector<uint64_t> protected_keys;
    for (int p = sinks; p < stop; ++p) {
        if (std::isfinite(evidence[p]) && evidence[p] > 0) {
            protected_keys.push_back(muse38k::packed(raw_bits(evidence[p]), p));
        }
    }
    std::sort(protected_keys.begin(), protected_keys.end(), std::greater<uint64_t>{});
    for (int i = 0; i < reserve && i < int(protected_keys.size()); ++i) {
        const int p = int(uint32_t(protected_keys[i]));
        ranks[p] = muse38k::packed(0xffffffffu, p);
    }
    std::sort(ranks.begin(), ranks.end(), std::greater<uint64_t>{});
    std::vector<int32_t> result;
    for (int i = 0; i < take; ++i) result.push_back(int32_t(ranks[i]));
    std::sort(result.begin(), result.end());
    return result;
}

template<int items>
void compare_selection(int pages) {
    constexpr int sinks = 16, recent = 32;
    const int stop = pages - recent;
    std::vector<uint64_t> scores(pages);
    std::vector<float> evidence(pages);
    for (int p = 0; p < pages; ++p) {
        const unsigned rank = p < sinks || p >= stop ? 0xffffffffu :
                (p % 11 == 0 ? muse38k::priority : muse38k::ordered(raw_bits(float(p%9 - 3))));
        scores[p] = muse38k::packed(rank, p);
        evidence[p] = p % 21 ? float(p%13 - 7) : std::numeric_limits<float>::infinity();
    }
    allocation<float> device_mass(pages);
    allocation<uint64_t> device_scores(pages);
    allocation<int32_t> ids(pages);
    device_scores.put(scores.data(), pages);
    for (int mode = 0; mode < 4; ++mode) {
        if (mode == 1) {
            std::fill(evidence.begin(), evidence.end(), std::numeric_limits<float>::quiet_NaN());
        } else if (mode == 2) {
            evidence[sinks + 2] = 6.f;
            evidence[sinks + 4] = 6.f;
        } else if (mode == 3) {
            std::fill(evidence.begin(), evidence.end(), 7.f);
        }
        device_mass.put(evidence.data(), pages);
        for (int take : {49, 80, 128, pages - 1}) {
            std::vector<int32_t> got(take);
            muse38kn_selection::select_bounded<items, false><<<1, 256>>>(
                    device_scores.ptr, ids.ptr, pages, take, 0, nullptr, 0, sinks, nullptr);
            CUDA_CHECK(cudaGetLastError());
            ids.get(got.data(), take);
            assert(got == reference(scores, evidence, take, 0, sinks, stop));

            for (int reserve : {1, 16, 36}) {
                if (reserve > take - sinks - recent) continue;
                muse38kn_selection::select_bounded<items, true><<<1, 256>>>(
                        device_scores.ptr, ids.ptr, pages, take, reserve, device_mass.ptr, stop, sinks, nullptr);
                CUDA_CHECK(cudaGetLastError());
                ids.get(got.data(), take);
                assert(got == reference(scores, evidence, take, reserve, sinks, stop));
            }
        }
    }
}

void compare_reuse() {
    using namespace muse38kn_selection;
    constexpr int pages = 1024, take = 128, sinks = 16, recent = 32, queries = 8;
    constexpr int stride = muse_selection::query_width*queries;
    constexpr int first_recent = (pages - recent)*muse_selection::page_rows;
    allocation<cuda_state> saved(1);
    allocation<float> query(muse_selection::query_heads*stride);
    allocation<int32_t> tree(muse38j::tree_mask_words(queries));
    allocation<int32_t> result(take);
    allocation<uint64_t> scores(pages);
    std::vector<float> q(muse_selection::query_heads*stride);
    for (int h = 0; h < muse_selection::query_heads; ++h) q[h*stride + h] = 1.f;
    query.put(q.data(), q.size());
    std::vector<uint64_t> baseline(pages), newer(pages);
    for (int p = 0; p < pages; ++p) {
        const bool pinned = p < sinks || p >= pages - recent;
        baseline[p] = muse38k::packed(pinned ? 0xffffffffu : pages - p, p);
        newer[p] = muse38k::packed(pinned ? 0xffffffffu : 1 + p, p);
    }
    int32_t desc[muse38j::tree_mask_words(queries)]{};
    const auto set_root = [&](int root, int delta = 0) {
        desc[0] = root;
        desc[1] = root + delta;
        tree.put(desc, muse38j::tree_mask_words(queries));
    };
    const auto compare_current = [&](bool allow, int progress, int expected) {
        muse38kn_selection::compare<<<1, 256>>>(
                saved.ptr, query.ptr, stride, allow, tree.ptr, pages, recent, progress);
        CUDA_CHECK(cudaGetLastError());
        int skip;
        CUDA_CHECK(cudaMemcpy(&skip, &saved.ptr->skip, sizeof(skip), cudaMemcpyDeviceToHost));
        assert(skip == expected);
    };
    const auto select = [&](const uint64_t * keys) {
        muse38kn_selection::select_bounded<4, false><<<1, 256>>>(
                keys, result.ptr, pages, take, 0, nullptr, 0, sinks, saved.ptr);
        CUDA_CHECK(cudaGetLastError());
        std::vector<int32_t> ids(take);
        result.get(ids.data(), take);
        return ids;
    };
    const auto remember_selection = [&] {
        remember<<<1, 256>>>(saved.ptr, result.ptr, query.ptr, stride, tree.ptr, pages, take, sinks, recent);
        CUDA_CHECK(cudaGetLastError());
    };
    set_root(first_recent + 32);
    compare_current(false, 0, 0);
    scores.put(baseline.data(), pages);
    const auto first = select(scores.ptr);
    remember_selection();

    set_root(first_recent + 40);
    compare_current(true, 8, 1);
    assert(select(nullptr) == first);
    remember_selection();

    set_root(first_recent + 48);
    compare_current(true, 8, 0);
    scores.put(newer.data(), pages);
    assert(select(scores.ptr) != first);
    remember_selection();

    set_root(first_recent + 56, 1);
    compare_current(true, 8, 0);
    set_root(first_recent + 56);
    compare_current(true, 7, 0);
    q[1*stride + 1] = 0.0f;
    q[1*stride + 64] = 1.0f;
    query.put(q.data(), q.size());
    compare_current(true, 8, 0);
    q[1*stride + 1] = 3.0f;
    q[1*stride + 64] = 0.0f;
    query.put(q.data(), q.size());
    compare_current(true, 8, 0);
}

} // namespace

int main() {
    int device = 0, major = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    assert(major >= 8);
    compare_nominations<4>(257);
    compare_nominations<4>(1024);
    compare_nominations<8>(1025);
    compare_nominations<8>(2048);
    compare_nominations<16>(2049);
    compare_nominations<16>(4096);
    compare_selection<4>(257);
    compare_selection<4>(1024);
    compare_selection<8>(1025);
    compare_selection<8>(2048);
    compare_selection<16>(2049);
    compare_selection<16>(4096);
    compare_reuse();
    std::puts("38k-next exact nomination and page selection passed, including cached-list reuse");
}
