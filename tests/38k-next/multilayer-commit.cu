#include "ggml-muse-38j.h"
#include "ggml/src/ggml-cuda/muse-next/verify/commit.cuh"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace muse_verify;

constexpr int cache_rows = 32;

void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "Multi-layer commit: %s\n", what);
        std::exit(1);
    }
}

void check_cuda(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}

struct storage {
    std::vector<uint4> initial;
    uint4 * host = nullptr;
    uint4 * device = nullptr;

    void alloc(int index, uint32_t stride, bool mapped) {
        const uint32_t size = cache_rows*stride;
        initial.resize(size);
        for (uint32_t i = 0; i < size; ++i) {
            initial[i] = make_uint4(i, i*3, index*7, index*13 + i*17);
        }
        if (mapped) {
            check_cuda(cudaHostAlloc(&host, bytes(), cudaHostAllocMapped));
            check_cuda(cudaHostGetDevicePointer(&device, host, 0));
        } else {
            check_cuda(cudaMalloc(&device, bytes()));
        }
    }

    size_t bytes() const {
        return initial.size()*sizeof(uint4);
    }

    void reset(cudaStream_t stream) {
        if (host) {
            std::memcpy(host, initial.data(), bytes());
        } else {
            check_cuda(cudaMemcpyAsync(device, initial.data(), bytes(), cudaMemcpyHostToDevice, stream));
        }
    }

    std::vector<uint4> read() const {
        std::vector<uint4> values(initial.size());
        if (host) {
            std::memcpy(values.data(), host, bytes());
        } else {
            check_cuda(cudaMemcpy(values.data(), device, bytes(), cudaMemcpyDeviceToHost));
        }
        return values;
    }

    ~storage() {
        if (host) {
            check_cuda(cudaFreeHost(host));
        } else if (device) {
            check_cuda(cudaFree(device));
        }
    }
};

struct fixture {
    commit_layout layout{};
    winner * partial = nullptr;
    ggml_muse_38j_tree_result * device_tree = nullptr;
    commit_receipt * receipt = nullptr;
    commit_receipt * receipt_host = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t complete = nullptr;
    std::array<storage, max_cache_tensors> volumes;

    fixture() {
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check_cuda(cudaEventCreateWithFlags(&complete, cudaEventDisableTiming));
        check_cuda(cudaMalloc(&partial, max_path*partitions*sizeof(winner)));
        check_cuda(cudaMalloc(&device_tree, sizeof(*device_tree)));
        check_cuda(cudaMalloc(&receipt, sizeof(commit_receipt)));
        check_cuda(cudaMallocHost(&receipt_host, sizeof(commit_receipt)));
        layout.n_tensors = max_cache_tensors;
        constexpr uint32_t strides[] = {9, 17, 28, 137};
        for (uint32_t t = 0; t < layout.n_tensors; ++t) {
            const int layer = t/2;
            const uint8_t cache = layer < 13 ? 0 : 1;
            const uint32_t stride = strides[layer%4];
            volumes[t].alloc(t, stride, cache == 0);
            layout.tensors[t] = {volumes[t].device, stride, cache};
        }
        for (int i = 0; i < cache_rows; ++i) {
            layout.slots[0][i] = (i*11 + 3) % cache_rows;
            layout.slots[1][i] = (i*13 + 7) % cache_rows;
        }
    }

    ~fixture() {
        check_cuda(cudaFreeHost(receipt_host));
        check_cuda(cudaFree(receipt));
        check_cuda(cudaFree(device_tree));
        check_cuda(cudaFree(partial));
        check_cuda(cudaEventDestroy(complete));
        check_cuda(cudaStreamDestroy(stream));
    }

    commit_receipt run(const tree & plan, const commit_policy & policy, const std::vector<winner> & logits,
                       bool resident, int blocks) {
        auto * topology = resident ? device_tree : nullptr;
        check_cuda(cudaMemcpyAsync(partial, logits.data(), logits.size()*sizeof(winner), cudaMemcpyHostToDevice, stream));
        ggml_muse_38j_tree_result resident_plan{};
        if (resident) {
            resident_plan.rows = plan.size;
            for (int i = 0; i < plan.size; ++i) {
                resident_plan.parent[i] = plan.parent[i];
                resident_plan.token[i] = plan.token[i];
            }
            check_cuda(cudaMemcpyAsync(topology, &resident_plan, sizeof(resident_plan), cudaMemcpyHostToDevice, stream));
        }
        for (auto & tensor : volumes) tensor.reset(stream);

        if (blocks > 0) {
            walk_commit_multilayer<<<blocks, commit_block_size, 0, stream>>>(plan, topology, policy, partial, layout, receipt);
        } else {
            walk_commit<<<1, 32, 0, stream>>>(plan, topology, policy, partial, receipt);
            check_cuda(cudaPeekAtLastError());
            if (!plan.shadow_commit) {
                commit_selected_rows<<<layout.n_tensors, commit_block_size, 0, stream>>>(layout, receipt);
            }
        }
        check_cuda(cudaPeekAtLastError());
        check_cuda(cudaMemcpyAsync(receipt_host, receipt, sizeof(*receipt), cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaEventRecord(complete, stream));
        check_cuda(cudaEventSynchronize(complete));
        return *receipt_host;
    }

    void rows_match(const std::vector<uint8_t> & path, bool committed) const {
        for (uint32_t t = 0; t < layout.n_tensors; ++t) {
            const auto & tensor = layout.tensors[t];
            const auto * slots = layout.slots[tensor.cache];
            auto expected = volumes[t].initial;
            if (committed) {
                for (size_t i = 1; i < path.size(); ++i) {
                    if (path[i] == i) continue;
                    std::memcpy(expected.data() + size_t(slots[i])*tensor.stride,
                        volumes[t].initial.data() + size_t(slots[path[i]])*tensor.stride,
                        tensor.stride*sizeof(uint4));
                }
            }
            const auto actual = volumes[t].read();
            require(std::memcmp(actual.data(), expected.data(), volumes[t].bytes()) == 0,
                "K/V differs on a native or mapped layer");
        }
    }

    void verify(const tree & plan, const commit_policy & policy, const std::vector<winner> & logits,
                const std::vector<uint8_t> & path, int next_token, bool resident, int sm_count) {
        require(valid_tree(plan), "fixture tree is valid");
        const auto baseline = run(plan, policy, logits, resident, 0);
        const int blocks = multilayer_commit_blocks(plan.size, layout.n_tensors, sm_count, false);
        require(blocks > 0 && blocks <= sm_count, "fixture launch grid");
        const auto actual = run(plan, policy, logits, resident, blocks);
        require(actual.size == baseline.size && actual.size == path.size(), "path length");
        require(actual.next_token == baseline.next_token && actual.next_token == next_token, "next token");
        require(actual.committed == baseline.committed && actual.committed == (!path.empty() && !plan.shadow_commit),
            "commit flag");
        require(std::memcmp(actual.row, baseline.row, actual.size) == 0, "receipt row parity");
        for (size_t i = 0; i < path.size(); ++i) {
            require(actual.row[i] == path[i], "selected row");
        }
        rows_match(path, actual.committed);
    }
};

void exercise(fixture & buffers, int width) {
    tree plan{};
    plan.size = width;
    plan.compact = true;
    plan.device_commit = true;
    for (int row = 0; row < width; ++row) {
        plan.parent[row] = row < 3 ? (row == 0 ? -1 : 0) : row - 1;
        plan.token[row] = 10 + row;
    }
    std::vector<winner> logits(size_t(width)*partitions, winner{0.f, -1, 0, 0});
    auto put = [&](int row, int part, int id, float score) {
        logits[row*partitions + part] = {score, id, 0, 0};
    };
    // The chain excludes row 1, causing every later move to reuse the previous source slot.
    put(0, partitions - 1, plan.token[2], 9.f);
    logits[1*partitions + 17].invalid = 1;
    for (int row = 2; row < width - 1; ++row) {
        put(row, row, plan.token[row + 1], 9.f);
        put(row, partitions - 1, plan.token[1], 6.f);
    }
    put(width - 1, partitions - 1, 99, 9.f);
    std::vector<uint8_t> path{0};
    for (int row = 2; row < width; ++row) path.push_back(uint8_t(row));

    commit_policy policy{};
    buffers.verify(plan, policy, logits, path, 99, false, 28);
    buffers.verify(plan, policy, logits, path, 99, true, 3);

    plan.shadow_commit = true;
    buffers.verify(plan, policy, logits, path, 99, true, 3);
    plan.shadow_commit = false;

    policy.n_suppressed = 1;
    policy.suppressed[0] = plan.token[width - 1];
    buffers.verify(plan, policy, logits, {}, -1, false, 28);
    policy.n_suppressed = 0;

    put(2, partitions - 1, 97, 9.f);
    buffers.verify(plan, policy, logits, {}, -1, true, 28);
    put(2, partitions - 1, 97, 6.f);

    logits[2*partitions + 2].ties = 1;
    buffers.verify(plan, policy, logits, {}, -1, false, 28);
    logits[2*partitions + 2].ties = 0;

    logits[2*partitions + 17].invalid = 1;
    buffers.verify(plan, policy, logits, {}, -1, true, 28);
    logits[2*partitions + 17].invalid = 0;

    put(0, 0, 100, 10.f);
    buffers.verify(plan, policy, logits, {0}, 100, false, 28);
}

} // namespace

int main(int argc, char ** argv) {
    require(multilayer_commit_blocks(8, 104, 28, false) == 26, "grid covers 52 layers");
    require(multilayer_commit_blocks(16, 103, 3, false) == 3, "grid bounded by SM count");
    require(multilayer_commit_blocks(8, 7, 28, false) == 0, "small layout fallback");
    require(multilayer_commit_blocks(8, 105, 28, false) == 0, "large layout fallback");
    require(multilayer_commit_blocks(8, 104, 0, false) == 0, "missing device info fallback");
    require(multilayer_commit_blocks(32, 104, 28, false) == 0, "wide query fallback");
    require(multilayer_commit_blocks(8, 104, 28, true) == 0, "shadow verification fallback");
    if (argc == 2 && std::strcmp(argv[1], "--plan-only") == 0) {
        std::puts("Muse multi-layer commit launch policy validation passed");
        return 0;
    }
    require(argc == 1, "expected --plan-only or no arguments");
    fixture buffers;
    exercise(buffers, 8);
    exercise(buffers, 16);
    std::puts("Muse multi-layer commit validation passed");
}
