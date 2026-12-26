#include <cuda_runtime.h>
#include "muse-38g-page-policy.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <vector>

using namespace muse_lc_pages;

static void cuda_check(cudaError_t code) {
    if (code == cudaSuccess) return;
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(code));
    std::exit(1);
}

int main() {
    constexpr int sets = 8;
    constexpr int slots = sets*ways;
    constexpr int count = 96;
    int * d_tags, * d_hand, * d_ids;
    page_move * d_plan;
    cuda_check(cudaMalloc(&d_tags, slots*sizeof(int)));
    cuda_check(cudaMalloc(&d_hand, sets*sizeof(int)));
    cuda_check(cudaMalloc(&d_ids, count*sizeof(int)));
    cuda_check(cudaMalloc(&d_plan, count*sizeof(page_move)));
    cuda_check(cudaMemset(d_tags, -1, slots*sizeof(int)));
    cuda_check(cudaMemset(d_hand, 0, sets*sizeof(int)));

    std::array<int, slots> tags;
    std::array<int, slots> got_tags;
    std::array<int, sets> hand{};
    std::array<int, count> ids;
    std::array<page_move, count> got;
    tags.fill(-1);
    for (int step = 0; step < 120; ++step) {
        const int live = count - (step%13);
        for (int i = 0; i < count; ++i) ids[i] = i < live ? 3*i + step%7 : -1;
        dirty_range dirty;
        if (step%5 == 0) dirty.mark(75*page_rows+1, 2*page_rows);
        if (step%11 == 0) dirty.mark(0, -1);
        constexpr int start = 11;
        constexpr int cold = 51*page_rows, recent = 179*page_rows, extent = 201*page_rows;
        std::vector<page_move> expected(count, {-1,-1});
        for (int set = 0; set < sets; ++set)
            plan_set(set, sets, ids.data(), start, count, cold, recent, extent, dirty,
                tags.data(), hand.data(), expected.data());
        cuda_check(cudaMemcpy(d_ids, ids.data(), count*sizeof(int), cudaMemcpyHostToDevice));
        cuda_check(cudaMemset(d_plan, -1, count*sizeof(page_move)));
        plan_pages<<<1, 32>>>(sets, d_ids, start, count, cold, recent, extent, dirty, d_tags, d_hand, d_plan);
        cuda_check(cudaGetLastError());
        cuda_check(cudaMemcpy(got.data(), d_plan, count*sizeof(page_move), cudaMemcpyDeviceToHost));
        cuda_check(cudaMemcpy(got_tags.data(), d_tags, slots*sizeof(int), cudaMemcpyDeviceToHost));
        assert(got_tags == tags);
        for (int i = 0; i < count; ++i) {
            assert(got[i].hit == expected[i].hit);
            assert(got[i].fill == expected[i].fill);
        }
    }
    std::array<float, max_pages> mass{};
    for (int i = 101; i < 250; ++i) mass[i] = float(i*i);
    mass[0] = mass[251] = 1.e10f;
    mass[239] = std::numeric_limits<float>::quiet_NaN();
    float * d_mass;
    cuda_check(cudaMalloc(&d_mass, mass.size()*sizeof(float)));
    cuda_check(cudaMemcpy(d_mass, mass.data(), mass.size()*sizeof(float), cudaMemcpyHostToDevice));
    ranked_question_pages<<<1, 256>>>(d_mass, 101, 250, d_ids);
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemcpy(ids.data(), d_ids, question_page_count*sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0, expected = 249; i < question_page_count; ++i, --expected) {
        if (expected == 239) --expected;
        assert(ids[i] == expected);
    }
    ranked_question_pages<<<1, 256>>>(d_mass, 101, 105, d_ids);
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemcpy(ids.data(), d_ids, question_page_count*sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < question_page_count; ++i) assert(ids[i] == (i < 4 ? 104-i : -1));
    cuda_check(cudaFree(d_mass));
    cuda_check(cudaFree(d_plan));
    cuda_check(cudaFree(d_ids));
    cuda_check(cudaFree(d_hand));
    cuda_check(cudaFree(d_tags));
    std::puts("Historical page planner matches CPU across 120 rounds; ranked question pages passed");
}
