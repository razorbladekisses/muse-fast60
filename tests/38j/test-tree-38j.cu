#include "muse-38j-tree-kernel.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

void require(bool ok, const char * reason) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", reason);
        std::exit(1);
    }
}

void checked(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

constexpr int pitch = muse38j_tree_cuda::compact_stride;
constexpr int rows = GGML_MUSE_38J_TREE_ROWS;

std::vector<float> lattice(bool wide) {
    std::vector<float> data(rows * pitch);
    if (wide) data[muse38j_pool::marker_offset] = muse38j_pool::active_marker;
    int previous_width = 1;
    for (int d = 1; d < rows; ++d) {
        float * row = data.data() + d * pitch;
        const int count = wide && d % 3 != 0 ? 64 : 16;
        for (int j = 0; j < 16; ++j) row[j] = float(d * 100 + j);
        for (int p = 0; p < 16; ++p) {
            for (int j = 0; j < 16; ++j) {
                row[16 + p * 16 + j] = -0.18f * float((j + p + d) % 16);
            }
        }
        if (wide) row[muse38j_pool::marker_offset] = muse38j_pool::row_marker(count, previous_width);
        if (wide && (count == 64 || previous_width == 64)) {
            auto * trailer = row + muse38j_pool::narrow_values;
            for (int j = 0; j < count; ++j) trailer[j] = float(d * 100 + j);
            for (int p = 0; p < previous_width; ++p) {
                for (int j = 0; j < count; ++j) {
                    trailer[count + p * count + j] = -0.2f * float((j + p + 12) % count);
                }
            }
        }
        previous_width = count;
    }
    return data;
}

bool same(const ggml_muse_38j_tree_result & expected, const ggml_muse_38j_tree_result & got) {
    if (expected.rows != got.rows || expected.leaves != got.leaves || expected.deepest != got.deepest || expected.shape_index != got.shape_index) return false;
    for (int i = 0; i < expected.rows; ++i) {
        if (expected.parent[i] != got.parent[i] || expected.depth[i] != got.depth[i] ||
            expected.pred[i] != got.pred[i] || expected.token[i] != got.token[i] ||
            std::abs(expected.score[i] - got.score[i]) > 1.e-10) return false;
    }
    return true;
}

void invariant(const ggml_muse_38j_tree_result & out, const muse38j_tree::settings & options) {
    int children[rows]{};
    int leaves = 1;
    int deepest = 0;
    require(out.rows == options.rows && out.parent[0] == -1 && out.token[0] == options.anchor, "invalid root");
    for (int i = 1; i < out.rows; ++i) {
        const int p = out.parent[i];
        require(p >= 0 && p < i && out.depth[i] == out.depth[p] + 1, "tree must be prefix-closed");
        require(out.score[i] > 0 && out.score[i] <= out.score[p], "reach probability increased");
        require(muse38j_tree::eligible(options, out.token[i]), "tree included an EOG");
        leaves += children[p]++ > 0;
        if (out.depth[i] > deepest) deepest = out.depth[i];
    }
    require(out.leaves == leaves && out.leaves <= options.leaf_cap && out.deepest == deepest, "invalid leaf count");
}

ggml_muse_38j_tree_result replay(muse38j_tree_cuda::resources & resources,
        const muse38j_tree::settings & options, const std::vector<float> & data, int width, bool valid,
        const ggml_muse_38j_tree_shape * shapes = nullptr, int shape_count = 0) {
    ggml_muse_38j_tree_result expected{};
    muse38j_tree::scratch work{};
    auto selected = options;
    *resources.host_input = {};
    resources.host_input->options = options;
    resources.host_input->stride = width;
    resources.host_input->shape_count = shape_count;
    if (!shape_count) {
        require(muse38j_tree::build(options, data.data(), pitch, expected, work) == valid, "unexpected CPU result");
    }
    double best_rate = -1;
    for (int i = 0; i < shape_count; ++i) {
        resources.host_input->shapes[i] = shapes[i];
        auto candidate_settings = options;
        candidate_settings.rows = shapes[i].rows;
        candidate_settings.leaf_cap = shapes[i].leaf_cap;
        ggml_muse_38j_tree_result candidate{};
        if (!muse38j_tree::build(candidate_settings, data.data(), pitch, candidate, work)) continue;
        double expected_commits = 0;
        for (int j = 0; j < candidate.rows; ++j) expected_commits += candidate.score[j];
        const double clamped = std::fmin(candidate.deepest + 1, std::fmax(1, expected_commits + shapes[i].correction));
        const double rate = shapes[i].verifier_us > 0 ? clamped / shapes[i].verifier_us : 0;
        if (rate > best_rate) {
            best_rate = rate;
            expected = candidate;
            expected.shape_index = i;
            selected = candidate_settings;
        }
    }
    checked(cudaMemcpy2DAsync(resources.device_lattice, pitch * sizeof(float), data.data(), pitch * sizeof(float),
            width * sizeof(float), options.lattice_rows, cudaMemcpyHostToDevice, resources.stream));
    checked(cudaGraphLaunch(resources.exec, resources.stream));
    checked(cudaStreamSynchronize(resources.stream));
    if (valid) {
        require(same(expected, *resources.host_result), "CUDA and CPU tree differ");
        invariant(*resources.host_result, selected);
    } else {
        require(resources.host_result->rows == 0, "CUDA returned an invalid partial tree");
    }
    return *resources.host_result;
}

} // namespace

int main() {
    muse38j_tree_cuda::resources resources;
    checked(cudaSetDevice(0));
    require(resources.allocate(), "could not create CUDA tree graph");

    muse38j_tree::settings input{};
    input.lattice_rows = 8;
    input.rows = 8;
    input.vocabulary = 202048;
    input.anchor = 42;
    input.leaf_cap = 1;
    input.eog_count = 1;
    input.eog[0] = 100;

    auto narrow = lattice(false);
    for (int j = 0; j < 16; ++j) narrow[pitch + 16 + j] = 0;
    const auto first = replay(resources, input, narrow, muse38j_pool::narrow_values, true);
    require(first.token[1] == 101 && first.deepest == 7, "token tie or single path ordering");

    input.lattice_rows = 16;
    input.rows = 16;
    input.leaf_cap = 8;
    auto wide = lattice(true);
    const auto mixed = replay(resources, input, wide, pitch, true);
    require(mixed.pred[1] == 52, "wider shortlist did not admit tail argmax");
    require(same(mixed, replay(resources, input, wide, pitch, true)), "replay changed deterministic tree");

    input.second_count = 2;
    input.second[0] = 17;
    input.second[1] = 19;
    input.recycle_count = 1;
    input.recycle[0] = {input.anchor, 1, {17}, {.5}};
    const auto mixed_hints = replay(resources, input, wide, pitch, true);
    require(mixed_hints.token[1] == 17 && mixed_hints.pred[1] == -1, "recycled second candidate not injected");

    input.second[0] = 102;
    input.second[1] = 251;
    input.recycle[0].token[0] = 102;
    const auto before_fork = replay(resources, input, wide, pitch, true);
    input.fork.anchor = input.anchor;
    input.fork.size = 1;
    input.fork.entries[0] = {{2, {42, 102}, 251}, 1.2f};
    const auto with_fork = replay(resources, input, wide, pitch, true);
    require(!same(before_fork, with_fork), "local fork scoring did not affect joint reach");

    ggml_muse_38j_tree_shape shapes[] = {{8, 4, 200, 0}, {8, 2, 160, -.2}, {16, 8, 180, .3}, {16, 4, 10, 1}};
    require(replay(resources, input, wide, pitch, true, shapes, 4).shape_index == 3,
            "adaptive GPU winner did not use measured cost");
    shapes[3].verifier_us = 900;
    shapes[1].verifier_us = 1;
    require(replay(resources, input, wide, pitch, true, shapes, 4).shape_index == 1,
            "adaptive GPU replay did not change to the efficiently measured shape");
    for (auto & shape : shapes) shape.verifier_us = 0;
    require(replay(resources, input, wide, pitch, true, shapes, 4).shape_index == 0,
            "adaptive GPU ties did not prefer the earliest shape");
    wide[15 * pitch + muse38j_pool::narrow_values + 1] = wide[15 * pitch + muse38j_pool::narrow_values];
    replay(resources, input, wide, pitch, false);
    input.lattice_rows = 8;
    input.rows = 8;
    input.leaf_cap = 1;
    input.second_count = 0;
    input.recycle_count = 0;
    require(same(first, replay(resources, input, narrow, muse38j_pool::narrow_values, true)),
            "narrow replay read stale wide trailers");
    std::puts("38j CUDA tree graph parity, mixed widths, hints, adaptive selection and replay: passed");
}
