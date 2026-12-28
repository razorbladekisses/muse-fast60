#include "ggml/src/ggml-cuda/muse-next/verify/commit.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace muse_verify;

void check(bool condition, const char * message) {
    if (condition) return;
    std::fprintf(stderr, "Muse 38j commit test failed: %s\n", message);
    std::exit(1);
}

void cuda_check(cudaError_t status) {
    check(status == cudaSuccess, cudaGetErrorString(status));
}

struct fixture {
    static constexpr int width = 8;
    static constexpr int cache_rows = 16;
    tree plan{};
    commit_layout layout{};
    std::vector<float> logits = std::vector<float>(size_t(width)*vocabulary, -8.0f);
    std::vector<uint4> before[2];
    float * device_logits = nullptr;
    winner * scratch = nullptr;
    commit_receipt * result = nullptr;
    tree * device_tree = nullptr;

    fixture() {
        plan.size = width;
        plan.compact = true;
        plan.device_commit = true;
        const int parent[width] = {-1, 0, 0, 1, 2, 4, 4, 2};
        for (int row = 0; row < width; ++row) {
            plan.parent[row] = parent[row];
            plan.token[row] = 10 + row;
            score(row, 100 + row) = 1.0f;
        }
        score(0, plan.token[2]) = 9.0f;
        score(2, plan.token[4]) = 8.0f;
        score(4, plan.token[5]) = 7.0f;
        score(5, 99) = 6.0f;
        score(1, 1) = std::numeric_limits<float>::infinity();
        cuda_check(cudaMalloc(&device_logits, logits.size()*sizeof(float)));
        cuda_check(cudaMalloc(&scratch, width*partitions*sizeof(winner)));
        cuda_check(cudaMalloc(&result, sizeof(commit_receipt)));
        cuda_check(cudaMalloc(&device_tree, sizeof(tree)));
        layout.n_tensors = 2;
        for (int cache = 0; cache < 2; ++cache) {
            const uint32_t stride = cache == 0 ? 17 : 137;
            auto & rows = layout.tensors[cache];
            rows.stride = stride;
            rows.cache = uint8_t(cache);
            before[cache].resize(size_t(cache_rows)*stride);
            for (unsigned int i = 0; i < before[cache].size(); ++i) {
                before[cache][i] = make_uint4(i, i*7, i*11, i*13);
            }
            for (int row = 0; row < width; ++row) {
                layout.slots[cache][row] = (row*(cache == 0 ? 5 : 3) + cache) % cache_rows;
            }
            cuda_check(cudaMalloc(&rows.data, before[cache].size()*sizeof(uint4)));
        }
    }

    ~fixture() {
        cuda_check(cudaFree(device_logits));
        cuda_check(cudaFree(scratch));
        cuda_check(cudaFree(result));
        cuda_check(cudaFree(device_tree));
        for (const auto & rows : layout.tensors) {
            if (rows.data) cuda_check(cudaFree(rows.data));
        }
    }

    float & score(int row, int token) {
        return logits[size_t(row)*vocabulary + token];
    }

    answer run(bool resident_tree, bool shadow, const commit_policy & policy, const int * expected_path, int path_size) {
        plan.shadow_commit = shadow;
        cuda_check(cudaMemcpy(device_logits, logits.data(), logits.size()*sizeof(float), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(device_tree, &plan, sizeof(tree), cudaMemcpyHostToDevice));
        for (int cache = 0; cache < 2; ++cache) {
            cuda_check(cudaMemcpy(layout.tensors[cache].data, before[cache].data(),
                before[cache].size()*sizeof(uint4), cudaMemcpyHostToDevice));
        }
        reduce_logits<true><<<dim3(partitions, width), threads>>>(device_logits, vocabulary, scratch);
        walk_commit<<<1, 32>>>(plan, resident_tree ? device_tree : nullptr, policy, scratch, result);
        commit_selected_rows<<<layout.n_tensors, 128>>>(layout, result);
        cuda_check(cudaGetLastError());
        commit_receipt receipt{};
        cuda_check(cudaMemcpy(&receipt, result, sizeof(receipt), cudaMemcpyDeviceToHost));
        answer verified{};
        expand_receipt(plan, receipt, verified);
        check(verified.size == path_size, "receipt path length");
        check(verified.committed == (path_size > 0 && !shadow), "commit status");
        check(validate(plan, verified) == (path_size > 0), "receipt topology");
        for (int i = 0; i < path_size; ++i) {
            check(verified.row[i] == expected_path[i], "selected row");
        }
        for (int cache = 0; cache < 2; ++cache) {
            const auto & rows = layout.tensors[cache];
            auto expected = before[cache];
            if (verified.committed) {
                for (int i = 1; i < path_size; ++i) {
                    const size_t dst = size_t(layout.slots[cache][i])*rows.stride;
                    const size_t src = size_t(layout.slots[cache][expected_path[i]])*rows.stride;
                    std::memcpy(expected.data() + dst, before[cache].data() + src, rows.stride*sizeof(uint4));
                }
            }
            std::vector<uint4> actual(expected.size());
            cuda_check(cudaMemcpy(actual.data(), rows.data, actual.size()*sizeof(uint4), cudaMemcpyDeviceToHost));
            check(std::memcmp(actual.data(), expected.data(), expected.size()*sizeof(uint4)) == 0, "both cache byte images");
        }
        return verified;
    }
};

void check_mapped_commit() {
    constexpr int backing_rows = 16;
    constexpr int first = int(max_mapped_rows) - backing_rows;
    constexpr size_t bytes = max_mapped_rows*sizeof(uint4);
    uint4 * host = nullptr;
    uint4 * alias = nullptr;
    uint4 * device = nullptr;
    commit_receipt * device_receipt = nullptr;
    commit_receipt * host_receipt = nullptr;
    cudaStream_t stream;
    cudaEvent_t ready;

    cuda_check(cudaHostAlloc(&host, bytes, cudaHostAllocMapped));
    cuda_check(cudaHostGetDevicePointer(&alias, host, 0));
    check(alias == host, "mapped KV uses one UVA alias");
    check(mapped_rows_fit(host, bytes, alias, sizeof(uint4), max_mapped_rows), "1M mapped rows admitted");
    check(!mapped_rows_fit(host, bytes - 1, alias, sizeof(uint4), max_mapped_rows), "short mapped span rejected");
    check(!mapped_rows_fit(host, bytes, alias + 1, sizeof(uint4), max_mapped_rows), "overrunning view rejected");
    check(!mapped_rows_fit(host, bytes, alias, sizeof(uint4), max_mapped_rows + 1), "1M row limit");
    check(mapped_rows_fit(host, bytes, alias + first, sizeof(uint4), backing_rows), "tail tensor admitted");

    cuda_check(cudaMalloc(&device, backing_rows*sizeof(uint4)));
    cuda_check(cudaMalloc(&device_receipt, sizeof(commit_receipt)));
    cuda_check(cudaMallocHost(&host_receipt, sizeof(commit_receipt)));
    cuda_check(cudaStreamCreate(&stream));
    cuda_check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));

    commit_layout layout{};
    layout.n_tensors = 2;
    layout.tensors[0] = {alias, 1, 0};
    layout.tensors[1] = {device, 1, 1};
    const int slots[2][4] = {{3, 5, 11, 2}, {2, 8, 1, 0}};
    for (int i = 0; i < 4; ++i) {
        layout.slots[0][i] = first + slots[0][i];
        layout.slots[1][i] = slots[1][i];
    }
    const uint8_t path[] = {0, 2, 3};
    uint4 before[2][backing_rows];
    uint4 cpu_reference[2][backing_rows];
    for (int cache = 0; cache < 2; ++cache) {
        for (int row = 0; row < backing_rows; ++row) {
            before[cache][row] = make_uint4(row, row*7, cache*11, 13);
        }
        std::memcpy(cpu_reference[cache], before[cache], sizeof(before[cache]));
        for (size_t i = 1; i < sizeof(path); ++i) {
            cpu_reference[cache][slots[cache][i]] = cpu_reference[cache][slots[cache][path[i]]];
        }
    }

    for (bool commit : {false, true}) {
        std::memcpy(host + first, before[0], sizeof(before[0]));
        cuda_check(cudaMemcpy(device, before[1], sizeof(before[1]), cudaMemcpyHostToDevice));
        commit_receipt selected{};
        selected.size = sizeof(path);
        selected.next_token = 99;
        selected.committed = commit;
        std::memcpy(selected.row, path, sizeof(path));
        cuda_check(cudaMemcpy(device_receipt, &selected, sizeof(selected), cudaMemcpyHostToDevice));
        commit_selected_rows<<<layout.n_tensors, 128, 0, stream>>>(layout, device_receipt);
        cuda_check(cudaGetLastError());
        cuda_check(cudaMemcpyAsync(host_receipt, device_receipt, sizeof(*host_receipt), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaEventRecord(ready, stream));
        cuda_check(cudaEventSynchronize(ready));
        check(host_receipt->committed == commit, "mixed-cache receipt status");

        uint4 actual[backing_rows];
        cuda_check(cudaMemcpy(actual, device, sizeof(actual), cudaMemcpyDeviceToHost));
        const auto & expected = commit ? cpu_reference : before;
        check(std::memcmp(host + first, expected[0], sizeof(expected[0])) == 0, "mapped bytes after completion event");
        check(std::memcmp(actual, expected[1], sizeof(expected[1])) == 0, "device bytes match CPU fallback");
    }

    cuda_check(cudaEventDestroy(ready));
    cuda_check(cudaStreamDestroy(stream));
    cuda_check(cudaFreeHost(host_receipt));
    cuda_check(cudaFree(device_receipt));
    cuda_check(cudaFree(device));
    cuda_check(cudaFreeHost(host));
}

} // namespace

int main() {
    fixture f;
    commit_policy policy{};
    const int branch[] = {0, 2, 4, 5};
    const auto normal = f.run(false, false, policy, branch, 4);
    check(normal.input[0] == 10 && normal.token[0] == 12 && normal.next_token == 99, "token receipt");
    f.run(true, false, policy, branch, 4);
    f.run(true, true, policy, branch, 4);

    policy.suppressed[0] = f.plan.token[5];
    policy.n_suppressed = 1;
    f.run(false, false, policy, nullptr, 0);
    policy.n_suppressed = 0;

    f.score(4, 1000) = f.score(4, f.plan.token[5]);
    f.run(false, false, policy, nullptr, 0);
    f.score(4, 1000) = std::numeric_limits<float>::quiet_NaN();
    f.run(false, false, policy, nullptr, 0);
    f.score(4, 1000) = -8.0f;

    const int root[] = {0};
    f.score(0, 123) = 10.0f;
    check(f.run(false, false, policy, root, 1).next_token == 123, "root exit");
    check_mapped_commit();
    std::puts("Muse 38j greedy commit checks passed");
}
