#include "muse-38j-tree-kernel.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace muse38j_tree_cuda;

void require(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "38k-next fused tree: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void checked(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}

std::vector<float> make_lattice(int depth, bool wide) {
    const auto format = [wide](int r) { return r == 0 ? 1 : wide && r % 3 != 0 ? 64 : 16; };
    std::vector<float> data(depth * compact_stride);
    if (wide) data[muse38j_pool::marker_offset] = muse38j_pool::active_marker;
    for (int r = 1; r < depth; ++r) {
        auto * row = data.data() + r * compact_stride;
        const int width = format(r);
        const int predecessors = format(r - 1);
        const float marker = muse38j_pool::row_marker(width, predecessors);
        auto pack = [r](float * out, int cols, int prev) {
            for (int i = 0; i < cols; ++i) {
                out[i] = float(100 * r + i);
                for (int p = 0; p < prev; ++p) {
                    out[cols + p * cols + i] = 0.25f * ((i + 2 * p + r) % 7);
                }
            }
        };
        pack(row, 16, 16);
        if (wide && marker != 0.f) {
            row[muse38j_pool::marker_offset] = marker;
            pack(row + muse38j_pool::narrow_values, width, predecessors);
        }
    }
    return data;
}

void same(const ggml_muse_38j_tree_result & ref, const ggml_muse_38j_tree_result & got) {
    require(ref.rows == got.rows, "length");
    if (!ref.rows) return;
    require(ref.leaves == got.leaves && ref.deepest == got.deepest && ref.shape_index == got.shape_index,
            "shape selection");
    for (int i = 0; i < ref.rows; ++i) {
        require(ref.parent[i] == got.parent[i] && ref.depth[i] == got.depth[i] &&
                ref.pred[i] == got.pred[i] && ref.token[i] == got.token[i] &&
                std::abs(ref.score[i] - got.score[i]) < 1.e-10, "candidate selection");
    }
}

void build(resources & r, const packet & input, const std::vector<float> & lattice) {
    *r.host_input = input;
    checked(cudaMemcpyAsync(r.device_lattice, lattice.data(), lattice.size() * sizeof(float),
                           cudaMemcpyHostToDevice, r.stream));
    checked(cudaGraphLaunch(r.exec, r.stream));
    checked(cudaStreamSynchronize(r.stream));
}

} // namespace

int main() {
    checked(cudaSetDevice(0));
    resources ordinary{}, fused{};
    require(ordinary.allocate(false) && !ordinary.fused_graph, "ordinary graph setup");
    require(fused.allocate(true) && fused.fused_graph, "fused graph setup");

    for (const int n : {8, 16}) {
        for (const bool wide : {false, true}) {
            auto lattice = make_lattice(n, wide);
            packet input{};
            input.stride = wide ? compact_stride : muse38j_pool::narrow_values;
            auto & options = input.options;
            options.lattice_rows = options.rows = n;
            options.vocabulary = 202048;
            options.anchor = 42;
            options.leaf_cap = 1;
            options.eog_count = 1;
            options.eog[0] = 102;
            options.second_count = 2;
            options.second[0] = 101;
            options.second[1] = 201;
            options.recycle_count = 1;
            options.recycle[0] = {42, 2, {101, 104}, {.35, .125}};

            build(ordinary, input, lattice);
            build(fused, input, lattice);
            require(ordinary.host_result->rows == n, "fixture failed to build a chain");
            same(*ordinary.host_result, *fused.host_result);

            for (const int count : {1, 2, 3, 4}) {
                input.shape_count = count;
                input.shapes[0] = {8, 1, 95, 0.0};
                input.shapes[1] = {8, 3, 80, 0.2};
                input.shapes[2] = {n, n / 2, 70, 0.1};
                input.shapes[3] = {n, n / 4, 80, -0.1};
                build(ordinary, input, lattice);
                require(ordinary.host_result->rows != 0, "fixture failed to build a tree");
                for (int j = 0; j < 3; ++j) {
                    build(fused, input, lattice);
                    same(*ordinary.host_result, *fused.host_result);
                }
            }
            const int at = compact_stride + (wide ? muse38j_pool::narrow_values : 0);
            lattice[at + 1] = lattice[at];
            build(fused, input, lattice);
            require(fused.host_result->rows == 0, "malformed lattice returned a stale result");
        }
    }

    std::puts("38k-next fused tree graph matches the ordinary tree across widths, shapes and replay");
}
