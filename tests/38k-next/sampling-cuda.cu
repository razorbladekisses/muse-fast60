#include "muse-38kn-sampling-kernel.cuh"
#include "muse-38kn-sampling.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace sample = muse38kn_sampling;

static void result(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "sampling CUDA test failed on line %d\n", line);
        std::abort();
    }
}

static void cuda_result(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "sampling CUDA test line %d failed: %s\n", line, cudaGetErrorString(status));
        std::abort();
    }
}
#define CHECK(ok) result(bool(ok), __LINE__)
#define CUDA_CHECK_LOCAL(code) cuda_result((code), __LINE__)

static int32_t reference(const sample::plan & p, const float * logits, int row) {
    std::vector<sample::candidate> ranked(p.vocab);
    for (int i = 0; i < p.vocab; ++i) ranked[i] = {logits[i], i};
    const auto & penalty = p.penalties[row];
    for (int j = 0; j < penalty.size; ++j) {
        const auto i = penalty.ids[j];
        ranked[i].logit = sample::penalize(ranked[i].logit, penalty.counts[j], p.sampler);
    }
    for (int i = 0; i < p.num_suppressed; ++i) {
        ranked[p.suppressed[i]].logit = -std::numeric_limits<float>::infinity();
    }
    std::partial_sort(ranked.begin(), ranked.begin() + p.sampler.top_k + 1, ranked.end(),
            [](const auto & a, const auto & b) { return a.logit > b.logit; });
    return sample::choose(ranked.data(), p.sampler, p.race, p.key, p.pos + p.depth[row], p.uniform);
}

static void check_path(int rows) {
    constexpr int vocab = 70001;
    const size_t stride = vocab + 5;
    sample::plan p{};
    p.width = rows;
    p.vocab = vocab;
    p.race = rows > 1;
    p.key = 51523;
    p.pos = 1044103;
    p.parent[0] = -1;
    p.uniform = 0.313128;
    p.num_suppressed = 1;
    p.suppressed[0] = vocab - 2;
    p.feature = rows > 1 ? 16 : 20;
    p.sampler.top_k = rows == 16 ? 128 : 64;
    p.sampler.temperature = 0.79f;
    p.sampler.min_keep = 2;
    p.sampler.top_p = 0.97f;
    p.sampler.min_logit_delta = std::log(0.02f);
    p.sampler.repeat = 1.13f;
    p.sampler.frequency = 0.04f;
    p.sampler.presence = -0.24f;
    p.sampler.stages[0] = sample::stage::top_p;
    p.sampler.stages[1] = sample::stage::min_p;
    p.sampler.stages[2] = sample::stage::temperature;
    p.sampler.num_stages = 3;

    std::vector<float> logits(stride * rows, -std::numeric_limits<float>::infinity());
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < vocab; ++i) {
            const uint32_t word = uint32_t(i) * 1664525U + 1013904223U + uint32_t(r) * 2531011U;
            logits[stride * r + i] = float(word >> 11) * 0x1p-15f - 43.0f;
        }
        logits[stride * r + vocab - 2] = 200.0f;
    }

    int32_t expected[sample::max_rows]{};
    constexpr int32_t history[] = {89, 17, 89};
    for (int r = 0; r < rows; ++r) {
        if (r) {
            p.parent[r] = (r % 3 == 2) ? r - 2 : r - 1;
            p.depth[r] = p.depth[p.parent[r]] + 1;
            p.token[r] = expected[p.parent[r]];
            if (r % 3 == 2) p.token[r] = (p.token[r] + 1) % vocab;
        }
        const int width = p.width;
        p.width = r + 1;
        CHECK(sample::build_penalty_counts(p, history, 3, 3));
        p.width = width;
        expected[r] = reference(p, logits.data() + r * stride, r);
        CHECK(expected[r] >= 0);
    }
    sample::receipt ref{};
    sample::walk(p, expected, ref);
    CHECK(sample::valid_plan(p));
    CHECK(sample::valid_receipt(p, ref));

    sample::plan * device_p;
    float * device_logits;
    sample::rank_key * scratch;
    int32_t * row_workspace;
    sample::receipt * device_answer;
    cudaStream_t stream;
    const auto keys = sample::work_keys(p);
    CUDA_CHECK_LOCAL(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK_LOCAL(cudaMalloc(&device_p, sizeof(p)));
    CUDA_CHECK_LOCAL(cudaMalloc(&device_logits, sizeof(float) * logits.size()));
    CUDA_CHECK_LOCAL(cudaMalloc(&scratch, 2 * keys * sizeof(*scratch)));
    CUDA_CHECK_LOCAL(cudaMalloc(&row_workspace, 2 * sample::max_rows * sizeof(*row_workspace)));
    CUDA_CHECK_LOCAL(cudaMalloc(&device_answer, sizeof(*device_answer)));
    CUDA_CHECK_LOCAL(cudaMemcpyAsync(device_p, &p, sizeof(p), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK_LOCAL(cudaMemcpyAsync(device_logits, logits.data(), sizeof(float)*logits.size(), cudaMemcpyHostToDevice, stream));

    sample::receipt answer{};
    CUDA_CHECK_LOCAL(sample::launch(p, device_p, device_logits, stride, scratch, scratch+keys, row_workspace, device_answer, stream));
    CUDA_CHECK_LOCAL(cudaMemcpyAsync(&answer, device_answer, sizeof(answer), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK_LOCAL(cudaStreamSynchronize(stream));
    CHECK(sample::valid_receipt(p, answer));
    CHECK(answer.count == ref.count);
    for (int i = 0; i < answer.count; ++i) {
        CHECK(answer.row[i] == ref.row[i]);
        CHECK(answer.token[i] == ref.token[i]);
    }

    logits[1] = std::numeric_limits<float>::quiet_NaN();
    CUDA_CHECK_LOCAL(cudaMemcpyAsync(device_logits + 1, logits.data() + 1, sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK_LOCAL(sample::launch(p, device_p, device_logits, stride, scratch, scratch+keys, row_workspace, device_answer, stream));
    CUDA_CHECK_LOCAL(cudaMemcpyAsync(&answer, device_answer, sizeof(answer), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK_LOCAL(cudaStreamSynchronize(stream));
    CHECK(answer.count == 0);

    CUDA_CHECK_LOCAL(cudaFree(device_answer));
    CUDA_CHECK_LOCAL(cudaFree(row_workspace));
    CUDA_CHECK_LOCAL(cudaFree(scratch));
    CUDA_CHECK_LOCAL(cudaFree(device_logits));
    CUDA_CHECK_LOCAL(cudaFree(device_p));
    CUDA_CHECK_LOCAL(cudaStreamDestroy(stream));
}

int main() {
    check_path(1);
    check_path(8);
    check_path(16);
    std::puts("38k-next CUDA sampling matches CPU path and rejects invalid logits");
}
