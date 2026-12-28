#include "ggml-cuda/muse-38j-paged-kernel.cuh"
#include "ggml-cuda/muse-38j-split-merge.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace muse38j_paged;
using muse38j_split::partition;

constexpr size_t slot_words = 16*kv_heads*heads_per_kv*(width + 2);
constexpr size_t slot_bytes = slot_words*sizeof(float);
static_assert(muse38j_split::fit_slots(slot_bytes - 1, slot_words, 64, 1) == 0);
static_assert(muse38j_split::fit_slots(slot_bytes, slot_words, 64, 1) == 1);
static_assert(muse38j_split::fit_slots(slot_bytes, slot_words, 64, 2) == 0);
static_assert(muse38j_split::fit_slots(30*slot_bytes - 1, slot_words, 64, 2) == 14);
static_assert(muse38j_split::fit_slots(250*slot_bytes, slot_words, 64, 2) == 64);

static void check(cudaError_t result) {
    if (result == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(1);
}

template<class T>
struct device_buffer {
    T * data = nullptr;

    explicit device_buffer(size_t count) {
        check(cudaMalloc(&data, count*sizeof(T)));
    }
    explicit device_buffer(const std::vector<T> & values) : device_buffer(values.size()) {
        check(cudaMemcpy(data, values.data(), values.size()*sizeof(T), cudaMemcpyHostToDevice));
    }
    ~device_buffer() {
        check(cudaFree(data));
    }
};

static float value(const block_q4_0 * data, int row, int head, int col) {
    const auto & block = data[(row*kv_heads + head)*width/QK4_0 + col/QK4_0];
    const int shift = 4*((col%QK4_0)/(QK4_0/2));
    const int nibble = (block.qs[col%(QK4_0/2)] >> shift) & 15;
    return __half2float(__float2half_rn(__half2float(block.d)*(nibble - 8)));
}

static float qvalue(float value, float scale) {
    return __half2float(__float2half_rn(__half2float(__float2half_rn(value))*__half2float(__float2half_rn(scale))));
}

static void test(int queries, bool tree) {
    constexpr int slots = 2, physical_pages = 6, rows = physical_pages*page, selected = 3;
    constexpr int heads = kv_heads*heads_per_kv, history = 4*page + 1;
    constexpr int row_words = pitch/sizeof(block_q4_0);
    constexpr float scale = 0.125f;
    const std::vector<int> ids{1, 2, 4};
    std::vector<block_q4_0> k(rows*row_words), v(k.size());
    for (int i = 0; i < int(k.size()); ++i) {
        k[i].d = __float2half_rn(float((i%21) - 10)*0.014f);
        v[i].d = __float2half_rn(float(((i/2)%19) - 9)*0.027f);
        for (int j = 0; j < int(sizeof(k[i].qs)); ++j) {
            k[i].qs[j] = uint8_t((i*329 + j*137) ^ (i/17 + j*11));
            v[i].qs[j] = uint8_t((i*271 + j*233) ^ (i/11 + j*13));
        }
    }
    std::vector<float> q(queries*heads*width);
    for (int i = 0; i < int(q.size()); ++i) {
        q[i] = float((i*173 + i/21)%128 - 64)*0.028f;
    }
    std::vector<int32_t> desc(muse38j::tree_mask_words(queries));
    std::vector<uint32_t> tree_slots(queries);
    std::vector<int> parents(queries);
    for (int i = 0; i < queries; ++i) {
        tree_slots[i] = history + (i*7)%queries;
        parents[i] = i == 0 ? -1 : (i - 1)/2;
    }
    if (!muse38j::plan_tree_mask(desc.data(), queries, history, rows, tree_slots.data(), parents.data())) std::exit(1);
    const auto bias = [&](int query, int row) {
        if (tree) {
            if (row < history) return 0.0f;
            for (int node = query; node >= 0; node = parents[node]) {
                if (int(tree_slots[node]) == row) return 0.0f;
            }
            return -std::numeric_limits<float>::infinity();
        }
        if (query == queries - 1 || (row+query)%5 == 0) return -std::numeric_limits<float>::infinity();
        return float((row + query)%7 - 3)*0.125f;
    };
    std::vector<half> mask(queries*rows);
    for (int query = 0; query < queries; ++query) {
        for (int row = 0; row < rows; ++row) mask[query*rows + row] = __float2half_rn(bias(query, row));
    }

    // Pages 1 and 2 are loaded from a fixed bank and a new historical fill.
    // Page 4 reads mapped pinned memory during the concurrent partition.
    std::vector<int> fixed_index(physical_pages, -1);
    fixed_index[1] = 0;
    std::vector<block_q4_0> fixed(2*page*row_words);
    std::copy_n(k.data() + page*row_words, page*row_words, fixed.data());
    std::copy_n(v.data() + page*row_words, page*row_words, fixed.data() + page*row_words);
    const std::vector<muse_lc_pages::page_move> moves{{-1, -1}, {-1, 0}, {-1, -1}};
    void *host_k = nullptr, * host_v = nullptr, * mapped_k = nullptr, * mapped_v = nullptr;
    check(cudaHostAlloc(&host_k, k.size()*sizeof(block_q4_0), cudaHostAllocMapped));
    check(cudaHostAlloc(&host_v, v.size()*sizeof(block_q4_0), cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(&mapped_k, host_k, 0));
    check(cudaHostGetDevicePointer(&mapped_v, host_v, 0));
    std::memcpy(host_k, k.data(), k.size()*sizeof(block_q4_0));
    std::memcpy(host_v, v.data(), v.size()*sizeof(block_q4_0));
    // Poison the mapped fixed-bank page to prove we actually read the bank.
    std::memset(static_cast<char *>(host_k) + page*pitch, 0, page*pitch);
    std::memset(static_cast<char *>(host_v) + page*pitch, 0, page*pitch);

    const device_buffer<int> gpu_ids(ids), gpu_index(fixed_index);
    const device_buffer<int32_t> gpu_desc(desc);
    const device_buffer<muse_lc_pages::page_move> gpu_moves(moves);
    const device_buffer<half> gpu_mask(mask);
    const device_buffer<float> gpu_q(q), out(q.size());
    const device_buffer<block_q4_0> gpu_fixed(fixed), gpu_historical(fixed.size());
    const size_t state_count = size_t(slots)*queries*heads*(width + 2);
    const device_buffer<float> states(2*state_count);
    const source src{static_cast<const char *>(mapped_k), static_cast<const char *>(mapped_v), gpu_ids.data, {}, {},
        {reinterpret_cast<const char *>(gpu_fixed.data), page, gpu_index.data}, gpu_moves.data,
        {reinterpret_cast<const char *>(gpu_historical.data), page, nullptr}};
    const input in{reinterpret_cast<const char *>(gpu_q.data), heads*width*sizeof(float), width*sizeof(float),
                   gpu_mask.data, rows, tree ? gpu_desc.data : nullptr, queries, scale};
    fill_bank<<<dim3(selected, 2), 128>>>(src);
    check(cudaGetLastError());
    cudaStream_t worker = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    check(cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    check(cudaEventRecord(ready));

    std::vector<float> expected(q.size());
    std::vector<float> scaled_q(q.size());
    std::transform(q.begin(), q.end(), scaled_q.begin(), [scale](float x) { return qvalue(x, scale); });
    std::vector<float> decoded_k(k.size()*QK4_0), decoded_v(decoded_k.size());
    for (int row = 0; row < rows; ++row) {
        for (int head = 0; head < kv_heads; ++head) {
            for (int c = 0; c < width; ++c) {
                const int i = (row*kv_heads + head)*width + c;
                decoded_k[i] = value(k.data(), row, head, c);
                decoded_v[i] = value(v.data(), row, head, c);
            }
        }
    }
    std::vector<float> score(selected*page);
    for (int query = 0; query < queries; ++query) {
        for (int head = 0; head < heads; ++head) {
            const int kv_head = head/heads_per_kv;
            const int start = (query*heads + head)*width;
            float maximum = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < selected*page; ++i) {
                const int row = ids[i/page]*page + i%page;
                float logit = bias(query, row);
                if (std::isfinite(logit)) {
                    for (int c = 0; c < width; ++c) {
                        logit += scaled_q[start + c]*decoded_k[(row*kv_heads + kv_head)*width + c];
                    }
                }
                score[i] = logit;
                maximum = std::max(maximum, logit);
            }
            if (!std::isfinite(maximum)) continue;
            double mass = 0.0;
            for (int i = 0; i < selected*page; ++i) {
                const int row = ids[i/page]*page + i%page;
                const float weight = std::exp(score[i] - maximum);
                mass += weight;
                for (int c = 0; c < width; ++c) {
                    expected[start + c] += weight*decoded_v[(row*kv_heads + kv_head)*width + c];
                }
            }
            for (int c = 0; c < width; ++c) expected[start + c] /= float(mass);
        }
    }

    for (const bool split : {false, true}) {
        const dim3 grid(slots, queries/queries_per_block, kv_heads);
        const dim3 block(32, queries_per_block);
        const auto mode = split ? partition::resident : partition::all;
        if (split) {
            check(cudaStreamWaitEvent(worker, ready));
            attention<<<grid, block, 0, worker>>>(src, in, selected, partition::mapped, states.data + state_count);
            check(cudaGetLastError());
            check(cudaEventRecord(done, worker));
        }
        attention<<<grid, block>>>(src, in, selected, mode, states.data);
        check(cudaGetLastError());
        if (split) check(cudaStreamWaitEvent(nullptr, done));
        muse38j_split::merge<<<queries*heads, 128>>>(states.data, out.data, width, split ? 2*slots : slots);
        check(cudaGetLastError());
        std::vector<float> actual(q.size());
        check(cudaMemcpy(actual.data(), out.data, actual.size()*sizeof(float), cudaMemcpyDeviceToHost));
        float peak = 0.0f;
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(actual[i])) std::exit(1);
            peak = std::max(peak, std::abs(actual[i] - expected[i]));
        }
        std::printf("nq=%d tree=%d split=%d peak_error=%.8g\n", queries, tree, split, peak);
        if (peak > 0.00015f) std::exit(1);

        if (split) {
            attention<<<grid, block>>>(src, in, selected, partition::all, states.data);
            check(cudaGetLastError());
            float * reference = states.data + state_count;
            muse38j_split::merge<<<queries*heads, 128>>>(states.data, reference, width, slots);
            check(cudaGetLastError());
            check(cudaMemcpy(actual.data(), reference, actual.size()*sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < actual.size(); ++i) {
                if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 0.00015f) std::exit(1);
            }
        }
    }
    check(cudaEventDestroy(done));
    check(cudaEventDestroy(ready));
    check(cudaStreamDestroy(worker));
    check(cudaFreeHost(host_v));
    check(cudaFreeHost(host_k));
}

int main() {
    for (const int queries : {8, 16}) {
        test(queries, false);
        test(queries, true);
    }
}
