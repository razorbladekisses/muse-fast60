#include "ggml-cuda/muse-38j-paged-kernel.cuh"
#include "ggml-cuda/muse-38j-split-merge.cuh"
#include "ggml-cuda/muse-38k-route.cuh"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using namespace muse38j_paged;
using muse38j_split::partition;

void check(cudaError_t err) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(err));
    std::abort();
}

template<class T> struct device {
    explicit device(size_t n) : count(n) { check(cudaMalloc(&data, count*sizeof(T))); }
    ~device() { check(cudaFree(data)); }
    device(const device &) = delete;
    device & operator=(const device &) = delete;

    void put(const T * source, size_t n) {
        assert(n <= count);
        check(cudaMemcpy(data, source, n*sizeof(T), cudaMemcpyHostToDevice));
    }

    std::vector<T> get() const {
        std::vector<T> host(count);
        check(cudaMemcpy(host.data(), data, count*sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }

    void set_byte(int pattern) { check(cudaMemset(data, pattern, count*sizeof(T))); }
    size_t count;
    T * data = nullptr;
};

constexpr int physical_pages = 11;
constexpr int rows = physical_pages*page;
constexpr int heads = kv_heads*heads_per_kv;
constexpr int blocks = pitch/sizeof(block_q4_0);
constexpr int page_blocks = page*blocks;
constexpr size_t tile_bytes = 16*heads_per_kv*row_stride*sizeof(half2);
constexpr int slots = 4;
constexpr std::array<int, 6> ids{0, 2, 3, 5, 7, 10};
constexpr int selected = int(ids.size());

template<int nq, bool fused, bool next>
void launch(source src, input in, partition part, float * states, cudaStream_t stream) {
    if constexpr (fused && nq == 16) {
        attention<false,16,true,next><<<dim3(slots,1,kv_heads), dim3(32,16), tile_bytes, stream>>>(
            src, in, selected, part, states);
    } else {
        attention<false,8,fused,next><<<dim3(slots,nq/8,kv_heads), dim3(32,8), 0, stream>>>(
            src, in, selected, part, states);
    }
    check(cudaGetLastError());
}

void exact(const std::vector<float> & a, const std::vector<float> & b) {
    assert(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::memcmp(&a[i], &b[i], sizeof(float))) {
            std::fprintf(stderr, "Output %zu: old %.9g, new %.9g\n", i, a[i], b[i]);
            std::abort();
        }
    }
}

void check_partitions(const device<page_item> & items, const device<int> & counts, bool fused) {
    const auto pages = items.get();
    const auto sizes = counts.get();
    const std::array<bool, selected> resident{true, true, !fused, true, false, false};
    for (int slot = 0; slot < slots; ++slot) {
        const int first = slot*selected/slots;
        const int end = (slot+1)*selected/slots;
        for (int side = 0; side < 2; ++side) {
            int written = 0;
            for (int i = first; i < end; ++i) {
                if (resident[i] != (side == 0)) continue;
                assert(pages[side*selected + first + written++].physical == ids[i]);
            }
            assert(sizes[side*slots + slot] == written);
        }
    }
}

template<int nq, bool fused>
void run(bool compact_mask) {
    constexpr int cache_capacity = 6;
    using move = muse_lc_pages::page_move;
    std::vector<block_q4_0> keys(rows*blocks), values(rows*blocks);
    for (int i = 0; i < int(keys.size()); ++i) {
        keys[i].d = __float2half_rn(float((i*13)%41-20)*0.01f);
        values[i].d = __float2half_rn(float((i*17)%37-18)*0.0078125f);
        for (int j = 0; j < 16; ++j) {
            keys[i].qs[j] = uint8_t((i*37 + j*123) ^ (i/13 + 3*j));
            values[i].qs[j] = uint8_t((i*53 + j*19) ^ (i/32 + 7*j));
        }
    }
    std::vector<float> query(nq*heads*width);
    std::vector<uint16_t> dense(nq*rows);
    for (int i = 0; i < int(query.size()); ++i) {
        query[i] = float((i*13+i/17)%99 - 49)*0.015625f;
    }
    for (int q = 0; q < nq; ++q) {
        for (int row = 0; row < rows; ++row) dense[q*rows + row] = (q != nq-1 && (q+row)%7) ? 0 : 0xfc00;
    }
    int parents[nq]{};
    uint32_t positions[nq]{};
    int32_t tree[muse38j::tree_mask_words(nq)]{};
    const int history = rows - nq;
    parents[0] = -1;
    for (int q = 0; q < nq; ++q) positions[q] = history + (q*5)%nq;
    assert(muse38j::plan_tree_mask(tree,nq,history,rows,positions,parents));

    device<block_q4_0> key_storage(keys.size()), val_storage(values.size());
    key_storage.put(keys.data(), keys.size());
    val_storage.put(values.data(), values.size());
    device<int> chosen(ids.size()), fixed_index(physical_pages), cache_index(physical_pages), skip(1);
    chosen.put(ids.data(), ids.size());
    const int zero = 0, one = 1;
    skip.put(&zero, 1);
    std::vector<int> fixed_ids(physical_pages,-1);
    fixed_ids[2] = 0;
    fixed_index.put(fixed_ids.data(), fixed_ids.size());
    device<block_q4_0> fixed(2*page_blocks), bank(4*page_blocks), cached_keys(cache_capacity*page_blocks);
    check(cudaMemcpy(fixed.data, key_storage.data + 2*page_blocks, page*pitch, cudaMemcpyDeviceToDevice));
    check(cudaMemcpy(fixed.data + page_blocks, val_storage.data + 2*page_blocks, page*pitch, cudaMemcpyDeviceToDevice));

    const std::array<move, selected> host_plan{{{-1,-1}, {-1,-1}, {-1,0}, {1,-1}, {-1,-1}, {-1,-1}}};
    device<move> plan(host_plan.size());
    plan.put(host_plan.data(), host_plan.size());

    auto * k = reinterpret_cast<const char *>(key_storage.data);
    auto * v = reinterpret_cast<const char *>(val_storage.data);
    const source src{k, v, chosen.data, {nullptr,0,0,0,k,page}, {nullptr,0,0,0,v,page},
        {reinterpret_cast<const char *>(fixed.data), page, fixed_index.data},
        plan.data, {reinterpret_cast<char *>(bank.data), 2*page, nullptr}};
    device<float> q(query.size());
    device<uint16_t> mask(dense.size());
    device<int> desc(muse38j::tree_mask_words(nq));
    q.put(query.data(), query.size());
    mask.put(dense.data(), dense.size());
    desc.put(tree, muse38j::tree_mask_words(nq));
    const input in{reinterpret_cast<const char *>(q.data), heads*width*sizeof(float), width*sizeof(float),
        compact_mask ? nullptr : reinterpret_cast<const half *>(mask.data), rows,
        compact_mask ? desc.data : nullptr, nq, 0.125f};

    device<muse38k::work> routing(1);
    muse38k::work host_route{};
    host_route.input = {7, {3, 7, 0, 2, 5, 8, 9}};
    routing.put(&host_route, 1);
    const auto refine = [&](bool capture) {
        if (capture) {
            muse38k::refine<true><<<muse38k::capacity,dim3(32,8)>>>(routing.data, q.data, width, src.k, src.hot_k,
                in.dense_mask, in.tree_mask, nq, skip.data,
                {reinterpret_cast<char *>(cached_keys.data), cache_index.data, cache_capacity});
        } else {
            muse38k::refine<<<muse38k::capacity,dim3(32,8)>>>(routing.data, q.data, width, src.k, src.hot_k,
                in.dense_mask, in.tree_mask, nq);
        }
        check(cudaGetLastError());
        return routing.get()[0];
    };
    const auto original_ranking = refine(false);
    cache_index.set_byte(0xff);
    skip.put(&one, 1);
    refine(true);
    for (const int slot : cache_index.get()) assert(slot == -1);
    skip.put(&zero, 1);
    const auto new_ranking = refine(true);
    assert(std::memcmp(original_ranking.hits, new_ranking.hits, sizeof(original_ranking.hits)) == 0);
    const auto map = cache_index.get();
    assert(map[0] == -1 && map[3] == 0 && map[7] == 1 && map[2] == 3 && map[5] == 4 && map[8] == 5);
    assert(map[9] == -1 && map[10] == -1);
    const auto captured = cached_keys.get();
    for (int id = 0; id < physical_pages; ++id) {
        if (map[id] >= 0) {
            assert(!std::memcmp(captured.data()+map[id]*page_blocks, keys.data()+id*page_blocks, page*pitch));
        }
    }

    device<page_item> compact(2*selected);
    device<int> counts(2*slots);
    constexpr size_t per_partition = size_t(slots)*nq*heads*(width+2);
    device<float> state(2*per_partition), out(query.size());

    cudaStream_t worker{};
    cudaEvent_t ready{}, done{};
    check(cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    if constexpr (fused && nq == 16) {
        check(cudaFuncSetAttribute(attention<false,16,true,false>, cudaFuncAttributeMaxDynamicSharedMemorySize, tile_bytes));
        check(cudaFuncSetAttribute(attention<false,16,true,true>, cudaFuncAttributeMaxDynamicSharedMemorySize, tile_bytes));
    }

    const auto execute = [&](source data, bool next, bool split) {
        // Keep the initial fill slot poisoned, and seed only the historical hit.
        bank.set_byte(0x7f);
        state.set_byte(0x7f);
        check(cudaMemcpy(bank.data + page_blocks, keys.data() + 5*page_blocks, page*pitch, cudaMemcpyHostToDevice));
        check(cudaMemcpy(bank.data + 3*page_blocks, values.data() + 5*page_blocks, page*pitch, cudaMemcpyHostToDevice));
        if constexpr (!fused) {
            if (data.reranked.data) fill_bank<true><<<dim3(selected,2),128>>>(data);
            else fill_bank<<<dim3(selected,2),128>>>(data);
            check(cudaGetLastError());
        }
        if (data.partitions.items) {
            prepare_partitions<<<1,32>>>(data, selected, slots, fused);
            check(cudaGetLastError());
        }
        const auto partial = [&](partition part, float * partial_states, cudaStream_t stream) {
            if (next) launch<nq,fused,true>(data, in, part, partial_states, stream);
            else launch<nq,fused,false>(data, in, part, partial_states, stream);
        };
        if (split) {
            check(cudaEventRecord(ready));
            check(cudaStreamWaitEvent(worker, ready, 0));
            partial(partition::mapped, state.data + per_partition, worker);
            check(cudaEventRecord(done,worker));
            partial(partition::resident, state.data, nullptr);
            check(cudaStreamWaitEvent(nullptr,done,0));
        } else {
            partial(partition::all, state.data, nullptr);
        }
        muse38j_split::merge<<<nq*heads,128>>>(state.data, out.data, width, split ? 2*slots : slots);
        check(cudaGetLastError());
        auto result = out.get();
        const auto filled = bank.get();
        assert(!std::memcmp(filled.data(), keys.data()+3*page_blocks, page*pitch));
        assert(!std::memcmp(filled.data()+2*page_blocks, values.data()+3*page_blocks, page*pitch));
        return result;
    };

    const auto reference_split = execute(src, false, true);
    const auto reference_single = execute(src, false, false);
    auto active = src;
    active.partitions = {compact.data, counts.data};
    exact(reference_split, execute(active, true, true));
    check_partitions(compact, counts, fused);
    exact(reference_single, execute(active, true, false));

    // The captured Q4 tiles must supply both the cold fused fill and the
    // uncached mapped read. Poison their originals to rule out rereads.
    for (const int id : {3,7}) check(cudaMemset(key_storage.data + id*page_blocks, 0x7f, page*pitch));
    active.reranked = {reinterpret_cast<char *>(cached_keys.data), cache_index.data, cache_capacity};
    // A hit and a fixed page must outrank the short-lived key capture even
    // when they were nominated for reranking.
    for (const int id : {2,5}) {
        check(cudaMemset(key_storage.data + id*page_blocks, 0x7f, page*pitch));
        check(cudaMemset(cached_keys.data + map[id]*page_blocks, 0x7f, page*pitch));
    }
    for (const bool combine : {true, false}) {
        if (!combine) active.partitions = {};
        exact(reference_split, execute(active, true, true));
        exact(reference_single, execute(active, true, false));
    }
    check(cudaEventDestroy(ready));
    check(cudaEventDestroy(done));
    check(cudaStreamDestroy(worker));
    std::printf("38k-next Q4 rerank and split-list parity passed, queries=%d fused=%d tree=%d\n",
        nq, int(fused), int(compact_mask));
}
}

int main() {
    run<8,false>(false);
    run<8,true>(true);
    run<16,false>(true);
    run<16,true>(false);
}
