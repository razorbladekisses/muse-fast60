#include "muse-next/verify/renew.cuh"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_TEST(call) do { \
    const auto status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
        std::abort(); \
    } \
} while (false)

using namespace muse38kn_rounds;
using block_ids = std::array<int32_t, rows>;

static __global__ void submit_renewal(table * cache, float * ingress, int offset, int bonus, unsigned * run) {
    renew(cache, ingress, offset, bonus, *run);
}

static std::vector<float> raw_embeddings(const block_ids & ids) {
    std::vector<float> result(rows * width);
    for (int i = 0; i < rows; ++i) {
        for (int col = 0; col < width; ++col) {
            result[i * width + col] = float(ids[i] * 32) + float(col) / 1024;
        }
    }
    return result;
}

struct fixture {
    table * cache = nullptr;
    float * ingress = nullptr;
    unsigned * run = nullptr;
    session plan{};

    fixture() {
        CUDA_TEST(cudaMalloc(&cache, sizeof(*cache)));
        CUDA_TEST(cudaMalloc(&ingress, rows * width * sizeof(*ingress)));
        CUDA_TEST(cudaMalloc(&run, sizeof(*run)));
    }

    ~fixture() {
        CUDA_TEST(cudaFree(run));
        CUDA_TEST(cudaFree(ingress));
        CUDA_TEST(cudaFree(cache));
    }

    void reset(bool new_request = true) {
        receipt result{};
        std::fill_n(result.source, stages, -1);
        std::copy_n(plan.inputs, max_rows, result.inputs);
        CUDA_TEST(cudaMemcpy(&cache->plan, &plan, sizeof(plan), cudaMemcpyHostToDevice));
        CUDA_TEST(cudaMemcpy(&cache->result, &result, sizeof(result), cudaMemcpyHostToDevice));
        if (new_request) CUDA_TEST(cudaMemset(cache->tags, -1, sizeof(cache->tags)));
    }

    void stage(int offset, const block_ids & original, int bonus, unsigned initial_gate,
               const block_ids & expected, unsigned expected_gate) {
        auto input = raw_embeddings(original);
        CUDA_TEST(cudaMemcpy(ingress, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_TEST(cudaMemcpy(run, &initial_gate, sizeof(initial_gate), cudaMemcpyHostToDevice));

        submit_renewal<<<1, renew_threads>>>(cache, ingress, offset, bonus, run);
        CUDA_TEST(cudaGetLastError());
        CUDA_TEST(cudaMemcpy(input.data(), ingress, input.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_TEST(cudaMemcpy(&initial_gate, run, sizeof(initial_gate), cudaMemcpyDeviceToHost));

        assert(initial_gate == expected_gate && input == raw_embeddings(expected));
    }

    receipt outcome() const {
        receipt result{};
        CUDA_TEST(cudaMemcpy(&result, &cache->result, sizeof(result), cudaMemcpyDeviceToHost));
        return result;
    }

    void check_cached(const block_ids & ids) const {
        std::array<int32_t, capacity> tags{};
        CUDA_TEST(cudaMemcpy(tags.data(), cache->tags, tags.size() * sizeof(tags[0]), cudaMemcpyDeviceToHost));
        const auto expected = raw_embeddings(ids);
        std::vector<float> row(width);
        for (int i = 0; i < rows; ++i) {
            const auto it = std::find(tags.begin(), tags.end(), ids[i]);
            assert(it != tags.end());
            const auto slot = std::distance(tags.begin(), it);
            CUDA_TEST(cudaMemcpy(row.data(), cache->embedding[slot], row.size() * sizeof(float), cudaMemcpyDeviceToHost));
            assert(std::equal(row.begin(), row.end(), expected.begin() + i * width));
        }
    }
};

static void add_stage(session & plan, int offset, const block_ids & ids) {
    std::copy(ids.begin(), ids.end(), plan.inputs + offset);
}

static int append_match(session & plan, const block_ids & previous, const block_ids & proposed) {
    const int bonus = plan.size + match;
    assert(bonus + rows < history_size);
    for (int i = rows - match; i < rows; ++i) plan.history[plan.size++] = previous[i];
    for (const auto id : proposed) plan.history[plan.size++] = id;
    plan.history[plan.size++] = -1;
    return bonus;
}

int main() {
    fixture test;
    // Fill one set with all eight sources, then force every source slot to
    // become a destination in the same renewal.
    std::array<int32_t, 3 * rows> collision{};
    size_t found = 0;
    for (int id = 11; id < vocabulary && found < collision.size(); ++id) {
        if (cache_begin(id) == cache_begin(11)) collision[found++] = id;
    }
    assert(found == collision.size());
    block_ids first{}, staged{}, future{};
    std::copy_n(collision.begin(), rows, first.begin());
    std::copy_n(collision.begin() + rows, rows, staged.begin());
    std::copy_n(collision.begin() + 2 * rows, rows, future.begin());

    auto latest = first;
    std::reverse(latest.begin() + 1, latest.end());
    auto missing = latest;
    missing[3] = -1;

    test.plan.request = 9;
    test.plan.total = 32;
    add_stage(test.plan, 0, first);
    add_stage(test.plan, 8, staged);
    add_stage(test.plan, 16, future);
    append_match(test.plan, first, first);
    const int newest_valid = append_match(test.plan, first, latest);
    append_match(test.plan, first, missing);
    const int next_source = append_match(test.plan, latest, staged);

    test.reset();
    test.stage(0, first, -1, 1, first, 1);
    test.check_cached(first);
    test.stage(8, staged, first.front(), 0, latest, 1);
    auto result = test.outcome();
    assert(result.changed == (1u << 1) && result.source[1] == newest_valid);
    assert(std::equal(latest.begin(), latest.end(), result.inputs + 8));
    test.check_cached(staged);

    // The second search must use the changed previous inputs and the raw
    // original embeddings learned before the first replacement.
    test.stage(16, future, staged.front(), 0, staged, 1);
    result = test.outcome();
    assert(result.changed == ((1u << 1) | (1u << 2)) && result.source[2] == next_source);
    assert(std::equal(staged.begin(), staged.end(), result.inputs + 16));
    test.check_cached(future);

    // A fresh table cannot reuse the prior request's tags. Learn the raw
    // staged rows even when the proposal is rejected and the stage skips.
    test.plan.request = 10;
    test.reset();
    test.stage(8, staged, first.front(), 0, staged, 0);
    result = test.outcome();
    assert(result.changed == 0 && result.source[1] == -1);
    assert(std::equal(staged.begin(), staged.end(), result.inputs + 8));
    test.check_cached(staged);

    // Learn-only on early rejection, then keep a runnable input unchanged.
    test.reset();
    test.stage(0, first, -1, 0, first, 0);
    test.stage(8, staged, first.front(), 1, staged, 1);
    assert(test.outcome().changed == 0);
    test.check_cached(staged);

    // A stale result bit prevents an already-mutated ingress from being
    // learned under its obsolete host ids.
    test.reset();
    test.stage(0, first, -1, 1, first, 1);
    test.stage(8, staged, first.front(), 0, latest, 1);
    test.stage(8, latest, first.front(), 1, latest, 1);
    test.check_cached(staged);

    // Invalid offsets are rejected before any ingress or table access.
    test.stage(33, future, first.front(), 0, future, 0);
    assert(test.outcome().changed == (1u << 1));

    std::puts("38k-next device renewal passed exact matching, eviction overlap, request reset and second-stage learning");
}
