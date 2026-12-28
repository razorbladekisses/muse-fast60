#include "muse-38kn-selector.h"

#include <array>
#include <cassert>
#include <cstdio>

using namespace muse38kn::selector;

static int collider(unsigned token) {
    for (unsigned i = token + 1; i < 16384; ++i) {
        if (slot_for(i) == slot_for(token)) {
            return int(i);
        }
    }
    return -1;
}

static void check_layout() {
    alignas(alignment) static std::array<unsigned char, cache_bytes> buffer{};
    const auto previous = make_view(buffer.data(), 0);
    const auto next = make_view(buffer.data(), 1);
    assert(previous.tags == reinterpret_cast<uint32_t *>(buffer.data()));
    assert(next.tags == previous.tags + slots);
    assert(previous.rows == buffer.data() + 2 * tag_bytes);
    assert(next.rows == buffer.data() + 2 * tag_bytes + table_bytes);
    assert(reinterpret_cast<uintptr_t>(previous.rows) % alignment == 0);
    assert(reinterpret_cast<uintptr_t>(next.rows) % alignment == 0);
    assert(!make_view(nullptr, 0).tags && !make_view(buffer.data(), -1).rows);
    assert(!make_view(buffer.data(), 2).rows);
    assert(table_index(predecessor) == 0 && table_index(successor) == 1);
    assert(table_index("selector_hidden.weight") == -1);
    const int other = collider(811);
    assert(other > 811 && slot_for(other) == slot_for(811));
    assert(slot_for(UINT32_MAX) < slots);
}

#ifdef MUSE_SELECTOR_RUNTIME
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "muse-38j-pool.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int vocabulary = 16384;
constexpr int selection = 32;
constexpr int row = 811;

float value(int id, int column, int table, int revision = 0) {
    return float((id * 11 + column * 3 + table * 37) % 251 - 125) / 8.f + revision * 16.f;
}

std::vector<ggml_bf16_t> make_weights(int table) {
    std::vector<float> floats(size_t(vocabulary) * rank);
    for (int id = 0; id < vocabulary; ++id) {
        for (int column = 0; column < rank; ++column) {
            floats[size_t(id) * rank + column] = value(id, column, table);
        }
    }
    std::vector<ggml_bf16_t> result(floats.size());
    ggml_fp32_to_bf16_row(floats.data(), result.data(), int64_t(floats.size()));
    return result;
}

static void check_pool(ggml_backend_t cuda, ggml_backend_t cpu, const ggml_tensor * previous,
        const ggml_tensor * next, int rows, bool gpu_cache, bool (*cached)(const ggml_tensor *, int32_t)) {
    using namespace muse38j_pool;
    constexpr int stride = 6656;
    constexpr int previous_anchor = 7321;
    constexpr float gate_scale = 0.0625f;
    constexpr float cap = 3.0f;
    auto * ctx = ggml_init({1u << 16, nullptr, true});
    auto * narrow = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, narrow_values, rows);
    auto * shortlist = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shortlist_values, rows);
    auto * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, rows);
    auto * anchor = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    for (auto * input : {narrow, shortlist, gate, anchor}) {
        ggml_set_input(input);
    }
    ggml_tensor * args[] = {narrow, shortlist, gate, anchor,
        const_cast<ggml_tensor *>(previous), const_cast<ggml_tensor *>(next)};
    auto * result = ggml_custom_4d(ctx, GGML_TYPE_F32, stride, rows, 1, 1, args, 6,
            nullptr, GGML_N_TASKS_MAX, (void *) "ggml_internal_muse_38j_pool_scores");
    std::memcpy(result->op_params + GGML_INTERNAL_OP_PARAMS, &cap, sizeof(cap));
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_set_output(result);
    ggml_build_forward_expand(graph, result);
    ggml_backend_t backends[] = {cuda, cpu};
    auto * sched = ggml_backend_sched_new(backends, nullptr, 2, 32, false, false);
    ggml_backend_sched_set_tensor_backend(sched, result, cuda);
    assert(ggml_backend_sched_alloc_graph(sched, graph));

    std::vector<float> shortlist_values_host(shortlist_values * rows);
    std::vector<float> narrow_values_host(narrow_values * rows);
    std::vector<float> gates(rank * rows, gate_scale);
    ggml_backend_tensor_set(gate, gates.data(), 0, ggml_nbytes(gate));
    ggml_backend_tensor_set(anchor, &previous_anchor, 0, sizeof(previous_anchor));

    for (int pass = 0; pass < 4; ++pass) {
        for (int r = 0; r < rows; ++r) {
            const bool wide = pass != 2 && (r == 1 || r == 3 || r == 4);
            auto * current = shortlist_values_host.data() + r * shortlist_values;
            auto * original = narrow_values_host.data() + r * narrow_values;
            current[2 * wide_width] = wide ? 1.f : 0.f;
            for (int i = 0; i < wide_width; ++i) {
                current[i] = float(100 + r * wide_width + i);
                current[wide_width + i] = float(i) / 64.f;
            }
            for (int i = 0; i < narrow_values; ++i) {
                original[i] = i < narrow_width ? current[i] : float(i) / 2048.f;
            }
        }
        ggml_backend_tensor_set(narrow, narrow_values_host.data(), 0, ggml_nbytes(narrow));
        ggml_backend_tensor_set(shortlist, shortlist_values_host.data(), 0, ggml_nbytes(shortlist));
        assert(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
        std::vector<float> lattice(rows * stride);
        ggml_backend_tensor_get(result, lattice.data(), 0, ggml_nbytes(result));
        const auto counts = measure(lattice.data(), stride, rows);
        assert(counts.valid && counts.active && counts.wide == (pass == 2 ? 0 : 3));
        for (int r = 1; r < rows; ++r) {
            const auto * output = lattice.data() + r * stride;
            const auto * original = narrow_values_host.data() + r * narrow_values;
            assert(std::memcmp(output, original, sizeof(float) * narrow_values) == 0);
            const auto layout = read_row(output, stride);
            if (!layout.extended) {
                continue;
            }
            const auto * current = shortlist_values_host.data() + r * shortlist_values;
            const auto * preceding = current - shortlist_values;
            for (int pred = 0; pred < layout.predecessors; ++pred) {
                const int pred_id = r == 1 ? previous_anchor : int(preceding[pred]);
                for (int cand = 0; cand < layout.width; ++cand) {
                    assert(layout.ids[cand] == current[cand]);
                    const float actual = layout.scores[pred * layout.width + cand];
                    if (pred < narrow_width && cand < narrow_width) {
                        assert(actual == original[narrow_width + pred * narrow_width + cand]);
                        continue;
                    }
                    float dot = 0.f;
                    for (int k = 0; k < rank; ++k) {
                        dot = std::fma(value(int(current[cand]), k, 1), value(pred_id, k, 0) * gate_scale, dot);
                    }
                    const float expected = cap * std::tanh((dot + current[wide_width + cand]) / cap);
                    assert(std::fabs(actual - expected) < 2e-5f);
                }
            }
        }
        if (pass != 2) {
            assert(cached(previous, previous_anchor) == gpu_cache);
        }
    }
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
}

void runtime(bool mapped, bool fallback) {
    auto * cuda = ggml_backend_cuda_init(0);
    auto * cpu = ggml_backend_cpu_init();
    assert(cuda && cpu);
    using find_buffer = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t);
    auto find = reinterpret_cast<find_buffer>(ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), buffer_symbol));
    assert(find);
    using contains = bool (*)(const ggml_tensor *, int32_t);
    auto cached = reinterpret_cast<contains>(ggml_backend_reg_get_proc_address(
            ggml_backend_cuda_reg(), "muse_38kn_selector_cached_v1"));
    assert(cached);
    auto * default_cuda = ggml_backend_get_default_buffer_type(cuda);
    auto * table_buft = mapped ? find(default_cuda) : default_cuda;
    assert(table_buft);
    auto * weights = ggml_init({1u << 16, nullptr, true});
    auto * previous = ggml_new_tensor_2d(weights, GGML_TYPE_BF16, rank, vocabulary);
    auto * next = ggml_new_tensor_2d(weights, GGML_TYPE_BF16, rank, vocabulary);
    ggml_set_name(previous, predecessor);
    ggml_set_name(next, successor);
    auto * model_buf = ggml_backend_alloc_ctx_tensors_from_buft(weights, table_buft);
    assert(model_buf);
    assert(ggml_backend_buft_is_host(ggml_backend_buffer_get_type(model_buf)) == fallback);
    ggml_backend_buffer_set_usage(model_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const auto src_previous = make_weights(0);
    const auto src_next = make_weights(1);
    ggml_backend_tensor_set(previous, src_previous.data(), 0, ggml_nbytes(previous));
    ggml_backend_tensor_set(next, src_next.data(), 0, ggml_nbytes(next));

    auto * ctx = ggml_init({1u << 16, nullptr, true});
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, selection);
    ggml_set_input(ids);
    auto * get_previous = ggml_get_rows(ctx, previous, ids);
    auto * get_next = ggml_get_rows(ctx, next, ids);
    ggml_set_output(get_previous);
    ggml_set_output(get_next);
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, get_previous);
    ggml_build_forward_expand(graph, get_next);
    ggml_backend_t backends[] = {cuda, cpu};
    auto * sched = ggml_backend_sched_new(backends, nullptr, 2, 32, false, false);
    assert(sched && ggml_backend_sched_alloc_graph(sched, graph));

    auto check = [&](const std::array<int32_t, selection> & indices, int changed) {
        ggml_backend_tensor_set(ids, indices.data(), 0, sizeof(indices));
        assert(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
        auto * expected = fallback ? cpu : cuda;
        assert(ggml_backend_sched_get_tensor_backend(sched, get_previous) == expected);
        assert(ggml_backend_sched_get_tensor_backend(sched, get_next) == expected);
        std::array<float, selection * rank> values{};
        for (int table = 0; table < 2; ++table) {
            ggml_backend_tensor_get(table == 0 ? get_previous : get_next, values.data(), 0, sizeof(values));
            for (int item = 0; item < selection; ++item) {
                for (int column = 0; column < rank; ++column) {
                    const int revision = table == 0 && indices[item] == row ? changed : 0;
                    assert(values[item * rank + column] == value(indices[item], column, table, revision));
                }
            }
        }
    };

    std::array<int32_t, selection> indices{};
    indices.fill(row);
    check(indices, 0);
    const bool gpu_cache = mapped && !fallback;
    assert(cached(previous, row) == gpu_cache && cached(next, row) == gpu_cache);
    for (int item = 1; item < selection; item += 2) {
        indices[item] = collider(row);
    }
    for (int pass = 0; pass < 4; ++pass) {
        check(indices, 0);
        std::rotate(indices.begin(), indices.begin() + 1, indices.end());
    }

    indices.fill(row);
    check(indices, 0);
    std::array<float, rank> replacement{};
    for (int column = 0; column < rank; ++column) {
        replacement[column] = value(row, column, 0, 1);
    }
    std::array<ggml_bf16_t, rank> converted{};
    ggml_fp32_to_bf16_row(replacement.data(), converted.data(), rank);
    const size_t offset = size_t(row) * sizeof(converted);
    if (fallback) {
        ggml_backend_tensor_set(previous, converted.data(), offset, sizeof(converted));
    } else {
        ggml_backend_tensor_set_async(cuda, previous, converted.data(), offset, sizeof(converted));
        ggml_backend_synchronize(cuda);
    }
    assert(!cached(previous, row));
    check(indices, 1);
    assert(cached(previous, row) == gpu_cache && cached(next, row) == gpu_cache);

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    if (!fallback) {
        for (int rows : {8, 16}) {
            check_pool(cuda, cpu, previous, next, rows, gpu_cache, cached);
        }
    }
    ggml_backend_buffer_free(model_buf);
    ggml_free(weights);
    ggml_backend_free(cpu);
    ggml_backend_free(cuda);
}
} // namespace
#endif

int main(int argc, char ** argv) {
    check_layout();
#ifdef MUSE_SELECTOR_RUNTIME
    const bool mapped = argc > 1 && std::strcmp(argv[1], "resident") != 0;
    const bool fallback = mapped && std::strcmp(argv[1], "cpu") == 0;
    runtime(mapped, fallback);
#else
    (void) argc;
    (void) argv;
#endif
    std::puts("Selector correctness checks passed");
}
