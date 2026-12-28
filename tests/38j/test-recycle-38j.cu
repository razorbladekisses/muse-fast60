#include "ggml/src/ggml-cuda/muse-next/verify/recycle.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
void check(bool result, const char * message) {
    if (!result) {
        std::fprintf(stderr, "Muse 38j CUDA recycling test failed: %s\n", message);
        std::exit(1);
    }
}

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "Muse 38j CUDA recycling test failed: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}
}

int main() {
    constexpr int rows = 8;
    constexpr int vocab = muse_verify::vocabulary;
    constexpr std::size_t stride = vocab + 16;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> scores(rows * stride, -inf);
    for (int id = 0; id < vocab; ++id) {
        scores[id] = float((id * 113) % 5671) / 1024.f;
    }
    scores[17] = 9.f;
    scores[64429] = 9.f;
    scores[128407] = 9.f;
    scores[vocab - 1] = 9.f;
    scores[stride + 33] = -4.f;
    scores[stride + vocab - 2] = -2.f;
    scores[2 * stride + 1922] = nan;
    scores[3 * stride + 2902] = inf;
    scores[5 * stride + 66] = 2.f;
    scores[5 * stride + 162732] = 3.f;
    scores[6 * stride + 85] = 0.f;
    scores[6 * stride + 192] = 1.f;
    scores[7 * stride + vocab - 2] = -1.f;
    scores[7 * stride + vocab - 1] = -2.f;
    scores[7 * stride + vocab] = inf; // Padding is outside the vocabulary.

    float * device_scores = nullptr;
    muse_recycle::top_row * scratch = nullptr;
    muse_recycle::top_row * device_rows = nullptr;
    cuda_check(cudaMalloc(&device_scores, scores.size() * sizeof(float)));
    cuda_check(cudaMalloc(&scratch, muse_recycle::scratch_rows(rows) * sizeof(*scratch)));
    cuda_check(cudaMalloc(&device_rows, rows * sizeof(*device_rows)));
    cuda_check(cudaMemcpy(device_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice));
    cuda_check(muse_recycle::launch(device_scores, stride, rows, scratch, device_rows, nullptr));
    muse_recycle::top_row actual[rows]{};
    cuda_check(cudaMemcpy(actual, device_rows, sizeof(actual), cudaMemcpyDeviceToHost));

    for (int r = 0; r < rows; ++r) {
        const float * row = scores.data() + r * stride;
        std::vector<muse_recycle::item> expected;
        for (int id = 0; id < vocab; ++id) {
            if (std::isfinite(row[id])) {
                expected.push_back({id, row[id]});
            } else if (row[id] != -inf) {
                expected.clear();
                break;
            }
        }
        std::sort(expected.begin(), expected.end(), [](auto a, auto b) {
            return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
        });
        const int count = std::min(muse_recycle::top_k, int(expected.size()));
        check(count == actual[r].count, "row count matches CPU reference");
        for (int i = 0; i < count; ++i) {
            check(expected[i].id == actual[r].data[i].id && expected[i].logit == actual[r].data[i].logit,
                  "top-four score and ID match CPU reference");
        }
    }

    cuda_check(cudaFree(device_rows));
    cuda_check(cudaFree(scratch));
    cuda_check(cudaFree(device_scores));
}
