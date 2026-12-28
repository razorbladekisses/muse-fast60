#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-muse-38j.h"
#include "muse-38j-tree-core.h"
#include "muse-branch-pick.h"

// Only the vocabulary is synthetic. All server proposal, embedded CPU
// reference, device registry and graph code is the shipping implementation.
int32_t llama_vocab_n_tokens(const llama_vocab *) { return 202048; }
bool llama_vocab_is_eog(const llama_vocab *, llama_token token) { return token == 202047; }

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

constexpr int stride = 6656;
constexpr int rows = GGML_MUSE_38J_TREE_ROWS;
constexpr int vocabulary = 202048;
constexpr int anchor = 42;

void require(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "38j runtime tree: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

std::vector<float> lattice(bool wide, int token_base) {
    std::vector<float> data(rows * stride);
    if (wide) {
        data[muse38j_pool::marker_offset] = muse38j_pool::active_marker;
    }

    int previous = 1;
    for (int depth = 1; depth < rows; ++depth) {
        auto * row = data.data() + depth * stride;
        const int width = wide && depth % 3 != 0 ? 64 : 16;
        const auto score = [depth](int predecessor, int candidate, int count) {
            const int best = depth == 1 && count == 64 ? 52 : (depth + predecessor) % 16;
            return candidate == best ? 0.0f : -3.0f - 0.125f * float(candidate);
        };
        for (int j = 0; j < 16; ++j) {
            row[j] = float(token_base + depth * 100 + j);
            for (int p = 0; p < 16; ++p) {
                row[16 + p * 16 + j] = score(p, j, 16);
            }
        }
        if (wide) {
            row[muse38j_pool::marker_offset] = muse38j_pool::row_marker(width, previous);
        }
        if (wide && (width == 64 || previous == 64)) {
            auto * trailer = row + muse38j_pool::narrow_values;
            for (int j = 0; j < width; ++j) {
                trailer[j] = float(token_base + depth * 100 + j);
                for (int p = 0; p < previous; ++p) {
                    trailer[width + p * width + j] = j < 16 ? score(p, j, 16) : score(p, j, width);
                }
            }
        }
        previous = width;
    }
    return data;
}

muse38j_tree::settings cpu_settings(const ggml_muse_38j_tree_request & req) {
    muse38j_tree::settings input{};
    input.lattice_rows = req.lattice_rows;
    input.rows = req.rows;
    input.anchor = req.anchor;
    input.vocabulary = req.vocabulary;
    input.leaf_cap = req.leaf_cap;
    input.eog_count = req.eog_count;
    input.second_count = req.second_count;
    input.recycle_count = req.recycle_count;
    std::copy_n(req.eog, req.eog_count, input.eog);
    std::copy_n(req.second, req.second_count, input.second);
    if (req.recycle_count) {
        std::copy_n(req.recycle, req.recycle_count, input.recycle);
    }
    if (req.fork_profile) {
        input.fork = *static_cast<const muse38j::fork_profile *>(req.fork_profile);
    }
    return input;
}

ggml_muse_38j_tree_result cpu_expected(const ggml_muse_38j_tree_request & req, const std::vector<float> & data) {
    auto input = cpu_settings(req);
    muse38j_tree::scratch work{};
    ggml_muse_38j_tree_result best{};
    if (!req.shape_count) {
        require(muse38j_tree::build(input, data.data(), stride, best, work), "single CPU tree failed");
        return best;
    }

    double best_rate = -1;
    for (int i = 0; i < req.shape_count; ++i) {
        const auto & shape = req.shape[i];
        input.rows = shape.rows;
        input.leaf_cap = shape.leaf_cap;
        ggml_muse_38j_tree_result candidate{};
        if (muse38j_tree::build(input, data.data(), stride, candidate, work)) {
            const double rate = muse38j_tree::rate(shape, candidate);
            if (rate > best_rate) {
                best_rate = rate;
                best = candidate;
                best.shape_index = i;
            }
        }
    }
    require(best_rate >= 0, "no CPU candidate for adaptive tree");
    return best;
}

void compare(const ggml_muse_38j_tree_result & expected, const ggml_muse_38j_tree_result & actual) {
    require(actual.rows == expected.rows && actual.leaves == expected.leaves &&
            actual.deepest == expected.deepest && actual.shape_index == expected.shape_index,
            "GPU adaptive shape or topology differs from CPU");
    for (int i = 0; i < actual.rows; ++i) {
        require(actual.parent[i] == expected.parent[i] && actual.depth[i] == expected.depth[i] &&
                actual.pred[i] == expected.pred[i] && actual.token[i] == expected.token[i],
                "GPU token, predecessor, parent, or depth differs from CPU");
        require(std::isfinite(actual.score[i]) && std::abs(actual.score[i] - expected.score[i]) <= 1e-10,
                "GPU score differs from CPU");
    }
}

ggml_muse_38j_tree_result check(ggml_muse_38j_tree_build_fn build, const ggml_muse_38j_tree_request & req,
        const std::vector<float> & data, int shape_index, int expected_rows) {
    const auto expected = cpu_expected(req, data);
    require(expected.shape_index == shape_index && expected.rows == expected_rows, "unexpected CPU fixture winner");
    ggml_muse_38j_tree_result actual{};
    require(build(&req, &actual), "CUDA registry tree build failed");
    compare(expected, actual);
    return actual;
}

} // namespace

int main() {
    require(ggml_backend_cuda_get_device_count() > 0, "CUDA device 0 is unavailable");
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>
            backend(ggml_backend_cuda_init(0), ggml_backend_free);
    require(backend && ggml_backend_is_cuda(backend.get()), "initializing CUDA backend failed");

    auto registry = ggml_backend_cuda_reg();
    require(registry && registry == ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get())),
            "CUDA device does not use the registered CUDA backend");
    const auto capture = reinterpret_cast<ggml_muse_38j_lattice_capture_fn>(
            ggml_backend_reg_get_proc_address(registry, "muse_38j_lattice_capture_v1"));
    const auto build = reinterpret_cast<ggml_muse_38j_tree_build_fn>(
            ggml_backend_reg_get_proc_address(registry, "muse_38j_tree_build_v1"));
    require(capture && build, "38j registry procedures are unavailable");

    const std::unique_ptr<ggml_context, decltype(&ggml_free)>
            context(ggml_init({ggml_tensor_overhead(), nullptr, true}), ggml_free);
    require(bool(context), "creating tensor context failed");
    auto * tensor = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, stride, rows);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>
            buffer(ggml_backend_alloc_ctx_tensors(context.get(), backend.get()), ggml_backend_buffer_free);
    require(buffer && ggml_backend_buffer_get_type(buffer.get()) == ggml_backend_cuda_buffer_type(0),
            "lattice tensor is missing its CUDA buffer");

    constexpr int wide_base = 1000;
    auto wide = lattice(true, wide_base);
    auto narrow = lattice(false, 3000);
    const auto metadata = muse38j_pool::measure(wide.data(), stride, rows);
    require(metadata.active && metadata.valid && metadata.wide && metadata.predecessor_only,
            "invalid mixed-width lattice fixture");

    int wide_owner = 0;
    int narrow_owner = 0;
    ggml_muse_38j_tree_request req{};
    req.draft_context = &wide_owner;
    req.row_stride = stride;
    req.lattice_rows = rows;
    req.rows = rows;
    req.anchor = anchor;
    req.vocabulary = vocabulary;
    req.leaf_cap = 4;
    req.eog_count = 1;
    req.eog[0] = wide_base + 101;

    ggml_muse_38j_tree_result ignored{};
    require(!build(&req, &ignored), "uncaptured device-only request succeeded");

    ggml_backend_tensor_set_async(backend.get(), tensor, wide.data(), 0, ggml_nbytes(tensor));
    require(capture(backend.get(), tensor, &wide_owner), "mixed-width device capture failed");
    // Overwriting the source tensor must preserve the captured snapshot.
    ggml_backend_tensor_set_async(backend.get(), tensor, narrow.data(), 0, ggml_nbytes(tensor));
    const auto wide_tree = check(build, req, wide, -1, rows);
    require(wide_tree.token[1] == wide_base + 152 && wide_tree.pred[1] == 52,
            "wide-only candidate missing from captured tree");

    req.shape_count = 4;
    req.shape[0] = {8, 2, 100, 0};
    req.shape[1] = {8, 4, 1, 0};
    req.shape[2] = {16, 4, 100, 0};
    req.shape[3] = {16, 8, 100, 0};
    const auto first = check(build, req, wide, 1, 8);
    compare(first, check(build, req, wide, 1, 8));

    req.shape[1].verifier_us = 100;
    req.shape[3].verifier_us = 1;
    check(build, req, wide, 3, 16);
    req.shape[0].verifier_us = 0;
    req.shape[1].verifier_us = 0;
    req.shape[2].verifier_us = 0;
    req.shape[3].verifier_us = 0;
    check(build, req, wide, 0, 8);

    req.shape_count = 2;
    req.shape[0] = {8, 4, 10, -100};
    req.shape[1] = {16, 8, 10, 100};
    check(build, req, wide, 1, 16);

    --req.row_stride;
    require(!build(&req, &ignored), "mismatched row stride reused a GPU lattice");
    ++req.row_stride;
    req.draft_context = &narrow_owner;
    require(!build(&req, &ignored), "wrong draft context reused a GPU lattice");
    require(capture(backend.get(), tensor, &narrow_owner), "narrow recapture failed");
    req.draft_context = &wide_owner;
    require(!build(&req, &ignored), "previous draft context reused a new GPU lattice");
    req.draft_context = &narrow_owner;
    req.shape_count = 0;
    req.rows = 8;
    req.leaf_cap = 1;
    req.eog[0] = 3101;
    const auto narrow_tree = check(build, req, narrow, -1, 8);
    require(narrow_tree.pred[1] >= 0 && narrow_tree.pred[1] < 16 &&
            narrow_tree.token[1] >= 3100 && narrow_tree.token[1] < 3116 && narrow_tree.token[1] != req.eog[0],
            "narrow replay retained wide trailer or included an invalid root child");

    muse38j::fork_profile fork{};
    fork.anchor = anchor;
    fork.size = 1;
    fork.entries[0] = {{1, {3100}, 3202}, 1.25f};
    req.fork_profile = &fork;
    const auto profiled = check(build, req, narrow, -1, 8);
    require(narrow_tree.token[1] == 3100 && narrow_tree.token[2] == 3202 &&
            profiled.token[2] == 3202 && profiled.score[2] > narrow_tree.score[2],
            "fork evidence did not increase the selected continuation score");
    req.fork_profile = nullptr;

    const ggml_muse_38j_recycle_entry recycle[] = {{anchor, 1, {17}, {.75}}};
    req.recycle = recycle;
    req.recycle_count = 1;
    req.second_count = 2;
    req.second[0] = 17;
    req.second[1] = 19;
    req.leaf_cap = 4;
    const auto hinted = check(build, req, narrow, -1, 8);
    require(hinted.token[1] == 17 && hinted.pred[1] == -1, "recycled out-of-pool successor missing");

    // Reusing the very same context for a new proposal must also invalidate
    // the old capture when the new selector finishes on the CPU.
    require(!capture(nullptr, nullptr, &narrow_owner), "begin-round invalidation returned success");
    require(!build(&req, &ignored), "same-context previous round survived invalidation");
    req.host_lattice = wide.data();
    check(build, req, wide, -1, 8);
    req.host_lattice = nullptr;
    require(!build(&req, &ignored), "host-only proposal reactivated stale resident data");
    auto malformed = narrow;
    malformed[15 * stride + 1] = malformed[15 * stride];
    ggml_backend_tensor_set_async(backend.get(), tensor, malformed.data(), 0, ggml_nbytes(tensor));
    require(capture(backend.get(), tensor, &narrow_owner), "malformed device capture failed");
    require(!build(&req, &ignored), "invalid device lattice returned a tree");
    req.host_lattice = narrow.data();
    req.draft_context = nullptr;
    check(build, req, narrow, -1, 8);
    req.host_lattice = nullptr;
    req.draft_context = &narrow_owner;
    require(!build(&req, &ignored), "host fallback returned a stale device tree");

    require(ggml_backend_reg_by_name("CUDA") == registry, "CUDA lookup mismatch in server");
    muse_race random;
    muse_branch_plan branch;
    muse38j::tree_budget budget;
    muse38j::fork_history history;
    muse38j::recycle_cache cache;
    const int32_t verified[] = {1101, 1202, 1303, anchor, 1101, 1202, 1303, anchor};
    for (int i=0; i<8; ++i) history.update(i, verified[i]);
    const llama_tokens second = {1101, 1202, 19};
    const muse_recycle::top_row alternatives = {4, {{1100, 4.f}, {957, 3.95f}, {1101, 3.5f}, {1102, 3.f}}};
    cache.observe(anchor, 1100, alternatives, vocabulary);
    const auto * vocab = reinterpret_cast<const llama_vocab *>(&wide_owner);
    const muse38j::tree_round round{&budget, 262144, false, &second, &history, &cache, -1, &wide_owner};
    int seen = 0;
    for (int pass=0; pass<18; ++pass) {
        require(!capture(nullptr, nullptr, &wide_owner), "capture invalidation failed");
        const auto & input = pass % 3 == 0 ? narrow : wide;
        if (pass % 2 == 0) {
            ggml_backend_tensor_set_async(backend.get(), tensor, input.data(), 0, ggml_nbytes(tensor));
            require(capture(backend.get(), tensor, &wide_owner), "server lattice capture failed");
        }
        require(branch.build(input.data(), stride, rows, 8, 0.f, random, vocab, anchor, rows, &round)
                && branch.built_38j, "server declined a valid 38j proposal");
        require(branch.width == 8 || branch.width == 16, "bad width");
        seen |= branch.width;
        // Deterministic calibration inputs only. No elapsed-time measurements.
        branch.observe_38j(branch.width == 8 ? 100 : 150, 3);
    }
    require(seen == 24, "server did not exercise both verification widths");
    ggml_backend_synchronize(backend.get());
    std::puts("38j CUDA registry validated device capture, tree parity, adaptive shapes, replay, and stale rejection");
}
