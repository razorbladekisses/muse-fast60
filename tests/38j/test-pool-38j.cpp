#include "muse-38j-pool.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <vector>

namespace {
using namespace muse38j_pool;
constexpr int stride = 6656;

void set_row(float * row, int width, int predecessors) {
    std::fill_n(row, stride, 0.0f);
    for (int i = 0; i < narrow_width; ++i) {
        row[i] = float(i + 50);
    }
    for (int i = narrow_width; i < narrow_values; ++i) {
        row[i] = float(i) / 16.0f;
    }
    const float marker = row_marker(width, predecessors);
    if (marker == 0.0f) {
        return;
    }
    row[marker_offset] = marker;
    float * ids = row + narrow_values;
    for (int i = 0; i < width; ++i) {
        ids[i] = float(i + 50);
    }
    float * scores = ids + width;
    for (int pred = 0; pred < predecessors; ++pred) {
        for (int j = 0; j < width; ++j) {
            scores[pred * width + j] = pred < narrow_width && j < narrow_width ?
                row[narrow_width + pred * narrow_width + j] : float(1 + pred + j) / 8.0f;
        }
    }
}

void test_block(int rows) {
    std::vector<float> lattice(stride * rows);
    for (int depth = 1; depth < rows; ++depth) {
        set_row(lattice.data() + depth * stride, narrow_width, narrow_width);
    }
    auto stats = measure(lattice.data(), stride, rows);
    assert(!stats.active && stats.valid);

    lattice[marker_offset] = active_marker;
    stats = measure(lattice.data(), stride, rows);
    assert(stats.active && stats.valid && stats.narrow == rows - 1 && stats.wide == 0);

    // Exercise all combinations, including extra parents at a confident position.
    set_row(lattice.data() + stride, wide_width, 1);
    set_row(lattice.data() + 2 * stride, narrow_width, wide_width);
    set_row(lattice.data() + 4 * stride, wide_width, narrow_width);
    set_row(lattice.data() + 5 * stride, wide_width, wide_width);
    set_row(lattice.data() + 6 * stride, narrow_width, wide_width);
    stats = measure(lattice.data(), stride, rows);
    assert(stats.valid && stats.wide == 3 && stats.narrow == rows - 4 && stats.predecessor_only == 2);

    const auto * row = lattice.data() + 2 * stride;
    const auto layout = read_row(row, stride);
    assert(layout.width == narrow_width && layout.predecessors == wide_width && layout.extended);
    assert(layout.scores[63 * layout.width + 15] == 79.0f / 8.0f);

    lattice[stride + narrow_values + wide_width] += 1.0f;
    assert(!measure(lattice.data(), stride, rows).valid);
    lattice[stride + narrow_values + wide_width] -= 1.0f;
    lattice[stride + narrow_values + narrow_width] = lattice[stride + narrow_values];
    assert(!measure(lattice.data(), stride, rows).valid);
    lattice[stride + narrow_values + narrow_width] = 66.0f;
    lattice[2 * stride + marker_offset] = 0.0f;
    assert(!measure(lattice.data(), stride, rows).valid);

    const auto legacy = read_row(row, narrow_values);
    assert(legacy.ids == row && legacy.scores == row + narrow_width && !legacy.extended);
}
}

int main() {
    std::array<float, narrow_width> logits{};
    logits[4] = 2.0f;
    assert(walk_narrow(logits.data()).candidate == 4 && !walk_narrow(logits.data()).uncertain);
    logits[7] = 1.25f;
    assert(walk_narrow(logits.data()).uncertain);
    logits[2] = 2.0f;
    assert(walk_narrow(logits.data()).candidate == 2 && walk_narrow(logits.data()).uncertain);
    logits[2] = std::numeric_limits<float>::quiet_NaN();
    assert(!walk_narrow(logits.data()).uncertain);

    test_block(8);
    test_block(16);
}
