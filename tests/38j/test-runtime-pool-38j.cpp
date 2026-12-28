#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-cpu.h"
#include "models/muse-38j-pool-host.h"
#include "muse-38j-pool.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using namespace muse38j_pool;
constexpr int stride = 6656;
constexpr int vocabulary = 8192;
constexpr int rank = 256;
constexpr int anchor_id = 29;
constexpr float cap = 3.0f;

float unary(int id) {
    return float((vocabulary - 1 - id) / 3) / 4096.0f;
}

float previous_weight(int id) {
    return float(id % 8) / 32.0f;
}

float next_weight(int id) {
    return float((id + 2) % 7) / 32.0f;
}

float gate_value(int depth) {
    return float(16 + depth) / 32.0f;
}

void test_graph(ggml_backend_t backend, int rows, bool all_narrow, ggml_backend_t host = nullptr) {
    auto * ctx = ggml_init({1 << 19, nullptr, true});
    assert(ctx);
    auto * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, vocabulary, rows);
    auto * legacy = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, narrow_values, rows);
    auto * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, rows);
    auto * anchor = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    auto * previous = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, rank, vocabulary);
    auto * next = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, rank, vocabulary);
    auto * expand = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_input(expand);
    ggml_tensor * top_args[] = {logits, legacy, expand};
    auto * shortlist = ggml_custom_4d(ctx, GGML_TYPE_F32, shortlist_values, rows, 1, 1,
            top_args, 3, nullptr, GGML_N_TASKS_MAX, (void *) "ggml_internal_muse_38j_pool_top_k");
    ggml_tensor * score_args[] = {legacy, shortlist, gate, anchor, previous, next};
    auto * result = ggml_custom_4d(ctx, GGML_TYPE_F32, stride, rows, 1, 1,
            score_args, 6, host ? dflash2_pool_scores_host : nullptr, GGML_N_TASKS_MAX,
            host ? nullptr : (void *) "ggml_internal_muse_38j_pool_scores");
    std::memcpy(result->op_params + GGML_INTERNAL_OP_PARAMS, &cap, sizeof(cap));

    assert(ggml_backend_supports_op(backend, shortlist));
    assert(ggml_backend_supports_op(host ? host : backend, result));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_sched_t sched = nullptr;
    if (host) {
        // The shipped profile keeps BF16 selector tables on CPU. Exercise
        // the graph split and the actual CPU callback as well as GPU scoring.
        ggml_backend_t backends[] = {backend, host};
        sched = ggml_backend_sched_new(backends, nullptr, 2, 2048, false, false);
        assert(sched);
        for (auto * input : {logits, legacy, gate, anchor, expand}) {
            ggml_set_input(input);
            ggml_backend_sched_set_tensor_backend(sched, input, backend);
        }
        ggml_backend_sched_set_tensor_backend(sched, previous, host);
        ggml_backend_sched_set_tensor_backend(sched, next, host);
        ggml_backend_sched_set_tensor_backend(sched, shortlist, backend);
        ggml_backend_sched_set_tensor_backend(sched, result, host);
        ggml_set_output(result);
        assert(ggml_backend_sched_alloc_graph(sched, graph));
        assert(dflash2_host_score_weight(previous) && dflash2_host_score_weight(next));
        assert(ggml_backend_sched_get_tensor_backend(sched, result) == host);
    } else {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buffer);
    }
    const auto run = [&]() {
        return sched ? ggml_backend_sched_graph_compute(sched, graph) : ggml_backend_graph_compute(backend, graph);
    };

    std::vector<float> full_logits(vocabulary * rows);
    std::vector<float> narrow(narrow_values * rows);
    std::vector<float> gate_values(rank * rows);
    std::vector<ggml_bf16_t> previous_values(vocabulary * rank), next_values(vocabulary * rank);
    for (int depth = 0; depth < rows; ++depth) {
        const bool uncertain = !all_narrow && (depth == 1 || depth == 4 || depth == 5);
        for (int token = 0; token < vocabulary; ++token) {
            full_logits[depth * vocabulary + token] = unary(token);
        }
        for (int k = 0; k < rank; ++k) {
            gate_values[depth * rank + k] = gate_value(depth);
        }
        if (depth == 0) {
            continue;
        }
        float * row = narrow.data() + depth * narrow_values;
        for (int i = 0; i < narrow_width; ++i) {
            row[i] = float(narrow_width - 1 - i);
            for (int j = 0; j < narrow_width; ++j) {
                row[narrow_width + i * narrow_width + j] = (j == 0 ? 2.0f : (uncertain ? 1.75f : 0.5f));
            }
        }
    }
    for (int id = 0; id < vocabulary; ++id) {
        for (int k = 0; k < rank; ++k) {
            previous_values[id * rank + k] = ggml_fp32_to_bf16(previous_weight(id));
            next_values[id * rank + k] = ggml_fp32_to_bf16(next_weight(id));
        }
    }
    ggml_backend_tensor_set(logits, full_logits.data(), 0, ggml_nbytes(logits));
    ggml_backend_tensor_set(legacy, narrow.data(), 0, ggml_nbytes(legacy));
    ggml_backend_tensor_set(gate, gate_values.data(), 0, ggml_nbytes(gate));
    ggml_backend_tensor_set(anchor, &anchor_id, 0, ggml_nbytes(anchor));
    ggml_backend_tensor_set(previous, previous_values.data(), 0, ggml_nbytes(previous));
    ggml_backend_tensor_set(next, next_values.data(), 0, ggml_nbytes(next));

    int32_t allow_expansion = 1;
    ggml_backend_tensor_set(expand, &allow_expansion, 0, sizeof(allow_expansion));
    assert(run() == GGML_STATUS_SUCCESS);
    std::vector<float> lattice(stride * rows);
    ggml_backend_tensor_get(result, lattice.data(), 0, ggml_nbytes(result));
    const auto counts = measure(lattice.data(), stride, rows);
    assert(counts.valid && counts.active && counts.wide == (all_narrow ? 0 : 3));
    assert(counts.predecessor_only == (all_narrow ? 0 : 2));
    for (int depth = 1; depth < rows; ++depth) {
        const auto * row = lattice.data() + depth * stride;
        const auto * original = narrow.data() + depth * narrow_values;
        assert(!std::memcmp(row, original, narrow_values * sizeof(float)));
        const auto layout = read_row(row, stride);
        if (!layout.extended) {
            continue;
        }
        const auto preceding = read_row(row - stride, stride);
        for (int pred = 0; pred < layout.predecessors; ++pred) {
            const int prev = depth == 1 ? anchor_id : int(preceding.ids[pred]);
            for (int cand = 0; cand < layout.width; ++cand) {
                const int id = int(layout.ids[cand]);
                assert(id == (cand < narrow_width ? narrow_width - 1 - cand : cand));
                if (pred < narrow_width && cand < narrow_width) {
                    continue;
                }
                const float raw = rank * previous_weight(prev) * gate_value(depth) * next_weight(id) + unary(id);
                const float expected = cap * std::tanh(raw / cap);
                assert(std::abs(layout.scores[pred * layout.width + cand] - expected) < 1e-5f);
            }
        }
    }

    const auto primary = lattice;
    allow_expansion = 0;
    ggml_backend_tensor_set(expand, &allow_expansion, 0, sizeof(allow_expansion));
    assert(run() == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(result, lattice.data(), 0, ggml_nbytes(result));
    const auto narrowed = measure(lattice.data(), stride, rows);
    assert(narrowed.valid && narrowed.active && narrowed.wide == 0 && narrowed.predecessor_only == 0);
    for (int depth = 1; depth < rows; ++depth) {
        assert(!std::memcmp(lattice.data() + depth * stride, narrow.data() + depth * narrow_values,
                            narrow_values * sizeof(float)));
    }

    allow_expansion = 1;
    ggml_backend_tensor_set(expand, &allow_expansion, 0, sizeof(allow_expansion));
    assert(run() == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(result, lattice.data(), 0, ggml_nbytes(result));
    assert(lattice == primary);

    if (sched) ggml_backend_sched_free(sched);
    if (buffer) ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
}

int main() {
    auto * backend = ggml_backend_cuda_init(0);
    auto * host = ggml_backend_cpu_init();
    assert(backend && host);
    ggml_backend_cpu_set_n_threads(host, 1);
    for (int rows : {8, 16}) {
        test_graph(backend, rows, true);
        test_graph(backend, rows, false);
        test_graph(backend, rows, true, host);
        test_graph(backend, rows, false, host);
    }
    ggml_backend_free(host);
    ggml_backend_free(backend);
    std::puts("Selective DFlash2 CUDA and CPU BF16 rank-256 pool passed mixed and all-narrow 8/16 fixtures");
}
