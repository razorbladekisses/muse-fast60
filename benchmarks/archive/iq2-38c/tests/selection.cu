#include "common.cuh"
#include "muse-kv-pack.cuh"
#include "muse-select.cuh"

#include <iostream>
#include <numeric>
#include <random>

template <int items>
bool check_selection(int pages, int take, int sinks, int recent, int observed, int reserve, bool finite_mass,
        int anchored = 0) {
    std::mt19937 random(8129);
    std::vector<uint64_t> scores(pages);
    std::vector<float> mass(observed);
    std::vector<int> history, by_score(pages), expected, actual(take);
    for (int i = 0; i < pages; ++i) {
        const bool mandatory = i < sinks || i >= pages - recent;
        scores[i] = (uint64_t(mandatory ? 0xffffffffu : 1u + random()%8192u) << 32) | uint32_t(i);
        if (i < observed) {
            const float choices[] = {-0.25f, 0.0f, -0.0f, 0.2f, 0.2f, 0.3f,
                INFINITY, -INFINITY, NAN};
            mass[i] = finite_mass ? choices[random() % std::size(choices)] : 0.0f;
            // The adaptive callback only changes the page ranking. Check
            // the priority sentinel and ordinary evidence in the same sort.
            if (i >= sinks + 2 && i < sinks + 2 + anchored) mass[i] = 1.e20f;
            if (!mandatory && std::isfinite(mass[i]) && mass[i] > 0) {
                history.push_back(i);
            }
        }
    }
    std::sort(history.begin(), history.end(), [&](int a, int b) {
        return mass[a] != mass[b] ? mass[a] > mass[b] : a > b;
    });
    if (int(history.size()) > reserve) {
        history.resize(reserve);
    }
    for (const int page : history) {
        scores[page] |= 0xffffffff00000000ull;
    }
    std::iota(by_score.begin(), by_score.end(), 0);
    std::sort(by_score.begin(), by_score.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    expected.assign(by_score.begin(), by_score.begin() + take);
    std::sort(expected.begin(), expected.end());
    for (const int page : history) {
        scores[page] = (uint64_t(1u + random()%8192u) << 32) | uint32_t(page);
    }
    // The scores of reserved pages may change freely.
    uint64_t * gpu_scores = nullptr;
    float * gpu_mass = nullptr;
    int * gpu_output = nullptr;
#define CHECK_CUDA(call) do { \
    const cudaError_t result = (call); \
    if (result != cudaSuccess) { \
        std::cerr << #call << ": " << cudaGetErrorString(result) << '\n'; \
        return false; \
    } \
} while (false)
    CHECK_CUDA(cudaMalloc(&gpu_scores, scores.size()*sizeof(scores[0])));
    CHECK_CUDA(cudaMalloc(&gpu_mass, mass.size()*sizeof(mass[0])));
    CHECK_CUDA(cudaMalloc(&gpu_output, actual.size()*sizeof(actual[0])));
    CHECK_CUDA(cudaMemcpy(gpu_scores, scores.data(), scores.size()*sizeof(scores[0]), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(gpu_mass, mass.data(), mass.size()*sizeof(mass[0]), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(gpu_output, 0xff, actual.size()*sizeof(actual[0])));
    muse_select::select_sorted<items, true><<<1, 256>>>(gpu_scores, gpu_output, pages, take, nullptr,
            reserve, nullptr, nullptr, gpu_mass, std::min(observed, pages - recent), sinks);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(actual.data(), gpu_output, actual.size()*sizeof(actual[0]), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(gpu_scores));
    CHECK_CUDA(cudaFree(gpu_mass));
    CHECK_CUDA(cudaFree(gpu_output));
#undef CHECK_CUDA
    if (actual != expected) {
        std::cerr << "Unexpected physical page selection at width " << pages << '\n';
        return false;
    }
    return true;
}
int main() {
    const bool passed =
        check_selection<4>(1024, 128, 16, 32, 998, 31, true) &&
        check_selection<8>(1043, 128, 16, 32, 512, 47, true) &&
        check_selection<16>(4096, 128, 16, 32, 30, 47, true) &&
        check_selection<8>(1025, 96, 16, 32, 1024, 36, true, 12) &&
        check_selection<16>(4096, 128, 16, 32, 4096, 47, false);
    if (passed) std::cout << "GPU evidence selection passed five reference cases\n";
    return passed ? 0 : 1;
}
