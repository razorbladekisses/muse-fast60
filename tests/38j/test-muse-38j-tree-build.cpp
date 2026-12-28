#include "tools/server/muse-branch-pick.h"
#include "muse-38j-tree-core.h"

#include <array>
#include <cassert>
#include <cstdio>

int32_t llama_vocab_n_tokens(const llama_vocab *) {
    return 2048;
}

bool llama_vocab_is_eog(const llama_vocab *, llama_token id) {
    return id == 2047;
}

static int attempted_gpu = 0;
static bool valid_gpu = false;
static bool force_first_shape = false;
static int requested_shapes = 0;

static bool mock_tree(const ggml_muse_38j_tree_request * request, ggml_muse_38j_tree_result * result) {
    ++attempted_gpu;
    if (!valid_gpu) {
        result->rows = request->rows;
        result->parent[0] = 0;
        return true;
    }

    requested_shapes = request->shape_count;
    muse38j_tree::settings input{};
    input.lattice_rows = request->lattice_rows;
    input.anchor = request->anchor;
    input.vocabulary = request->vocabulary;
    input.eog_count = request->eog_count;
    std::copy_n(request->eog, input.eog_count, input.eog);
    input.second_count = request->second_count;
    std::copy_n(request->second, input.second_count, input.second);
    double best_rate = -1.;
    for (int index = 0; index < request->shape_count; ++index) {
        const auto & shape = request->shape[index];
        input.rows = shape.rows;
        input.leaf_cap = shape.leaf_cap;
        ggml_muse_38j_tree_result candidate{};
        muse38j_tree::scratch work{};
        if (!muse38j_tree::build(input, request->host_lattice, request->row_stride, candidate, work)) continue;
        const double expected = std::accumulate(candidate.score, candidate.score + candidate.rows, 0.);
        const double rate = shape.verifier_us > 0. ? std::clamp(expected + shape.correction, 1.,
                                  double(candidate.deepest + 1)) / shape.verifier_us : 0.;
        if (rate > best_rate) {
            best_rate = rate;
            *result = candidate;
            result->shape_index = index;
            if (force_first_shape) break;
        }
    }
    return best_rate >= 0.;
}

ggml_backend_reg_t ggml_backend_reg_by_name(const char *) {
    return reinterpret_cast<ggml_backend_reg_t>(1);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t, const char * name) {
    return std::strcmp(name, "muse_38j_tree_build_v1") == 0 ? reinterpret_cast<void *>(mock_tree) : nullptr;
}

int main() {
#ifdef _WIN32
    _putenv_s("MUSE_38J", "1");
    _putenv_s("MUSE_38J_GPU", "1");
    _putenv_s("MUSE_38J_BUDGET", "1");
    _putenv_s("MUSE_38J_VALIDATE", "1");
#else
    setenv("MUSE_38J", "1", 1);
    setenv("MUSE_38J_GPU", "1", 1);
    setenv("MUSE_38J_BUDGET", "1", 1);
    setenv("MUSE_38J_VALIDATE", "1", 1);
#endif

    constexpr int n = 16;
    constexpr int k = muse_branch_plan::k;
    constexpr int stride = k * (k + 1);
    std::array<float, n * stride> lattice{};
    for (int d = 1; d < n; ++d) {
        float * row = lattice.data() + d * stride;
        for (int j = 0; j < k; ++j) row[j] = float(d * 32 + j);
        for (int predecessor = 0; predecessor < k; ++predecessor) {
            for (int j = 0; j < k; ++j) row[k * (1 + predecessor) + j] = j == 0 ? 8.f : -8.f;
        }
    }

    const auto * vocab = reinterpret_cast<llama_vocab *>(1);
    muse_race random;
    muse_branch_plan branch;
    muse38j::tree_budget budget;
    const llama_tokens second = {33, 65, 97};
    const muse38j::tree_round round{&budget, 512, false, &second};
    assert(branch.build(lattice.data(), stride, n, 0, 0.f, random, vocab, 5));
    assert(!branch.built_38j && attempted_gpu == 0);
    for (int i = 0; i < 3; ++i) {
        assert(branch.build(lattice.data(), stride, n, 0, 0.f, random, vocab, 5, n, &round));
        assert(branch.built_38j && branch.width == 16 && branch.parent[0] == -1);
        branch.observe_38j(200, 3);
    }
    assert(attempted_gpu == 3);

    // A real 8-row tree can consume a 16-row lattice after the first width's probe.
    assert(branch.build(lattice.data(), stride, n, 0, 0.f, random, vocab, 5, n, &round));
    assert(branch.width == 8 && branch.lattice_width == 16 && branch.leaves <= 4);
    assert(attempted_gpu == 4);
    branch.observe_38j(100, 3);
    for (int row = 1; row < branch.width; ++row) {
        assert(branch.parent[row] < row && branch.depth[row] == branch.depth[branch.parent[row]] + 1);
        assert(branch.score[row] > 0 && branch.score[row] <= branch.score[branch.parent[row]]);
    }

    auto capped = round;
    capped.remaining = 7;
    assert(branch.build(lattice.data(), stride, n, 0, 0.f, random, vocab, 5, n, &capped));
    assert(branch.width == 16);

    for (int i = 0; i < 8; ++i) {
        assert(branch.build(lattice.data(), stride, n, 0, 0.f, random, vocab, 5, n, &round));
        const bool wide_depth_probe = i >= 2 && i < 5;
        assert(branch.width == (wide_depth_probe ? 16 : 8));
        branch.observe_38j(wide_depth_probe ? 50 : 100, 3);
    }

    // A warm GPU decision compares all shapes in one request. A valid result
    // from the wrong shape still fails validation and falls back to the CPU choice.
    valid_gpu = true;
    int before = attempted_gpu;
    assert(branch.build(lattice.data(), stride, n, 0, 0.f, random, vocab, 5, n, &round));
    assert(branch.width == 16 && requested_shapes == 4 && attempted_gpu == before + 1);
    force_first_shape = true;
    before = attempted_gpu;
    assert(branch.build(lattice.data(), stride, n, 0, 0.f, random, vocab, 5, n, &round));
    assert(branch.width == 16 && requested_shapes == 4 && attempted_gpu == before + 1);

    std::puts("Muse 38j tree integration tests passed");
}
