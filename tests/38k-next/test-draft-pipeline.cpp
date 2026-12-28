#include "muse-38kn-pipeline.h"
#include "muse-38j-draft-kv.h"

#include <cassert>
#include <limits>

namespace pipe = muse38kn::pipeline;

int main() {
    constexpr int capacity = 64;
    constexpr int floor = 48;
    llama_kv_cells cells;
    cells.resize(capacity);
    for (int i = 0; i < 30; ++i) {
        cells.pos_set(i, i);
        cells.seq_add(i, 0);
    }
    assert(pipe::reserve(cells, floor, 30, 33, 8));
    assert(pipe::reserve(cells, floor, 30, 38, 16));
    assert(!pipe::reserve(cells, floor, 30, 30, 8));
    assert(!pipe::reserve(cells, floor, 29, 33, 8));
    assert(!pipe::reserve(cells, floor, 30, 33, 9));
    assert(!pipe::reserve(cells, floor, 30, 47, 8));
    assert(!pipe::reserve(cells, capacity - 3, 30, 33, 8));
    assert(!pipe::scratch_range(INT32_MAX - 18, INT32_MAX - 14, 16));

    // The same scratch rows may be used repeatedly without moving the committed prefix.
    const auto saved_prefix = cells.seq_pos_get(0);
    for (int trial = 0; trial < 2; ++trial) {
        assert(pipe::reserve(cells, floor, 30, 33, 8));
        for (int i = 0; i < 8; ++i) {
            cells.pos_set(floor + i, 33 + i);
            cells.seq_add(floor + i, 0);
        }
        assert(!pipe::reserve(cells, floor, 30, 33, 8));
        muse38j::draft::release_primary(cells, 33);
        assert(cells.seq_pos_get(0) == saved_prefix);
        assert(cells.seq_pos_get(1).empty());
    }
    cells.pos_set(floor, 43);
    cells.seq_add(floor, 1);
    assert(!pipe::reserve(cells, floor, 30, 33, 8));
    cells.seq_rm(floor, 1);

    constexpr int rows = 8;
    constexpr int stride = muse38j_pool::narrow_values;
    constexpr int k = muse38j_pool::narrow_width;
    std::array<float, rows * stride> lattice{};
    for (int row = 0; row < rows; ++row) {
        for (int j = 0; j < k; ++j) lattice[size_t(row) * stride + j] = float(100 * row + j);
        for (int j = k; j < stride; ++j) lattice[size_t(row) * stride + j] = -18.f;
    }
    // Row 3 has the highest reachable exit at depth 3, token 302.
    // Token 300 is higher scoring but exists as a verified child, so it is not an exit.
    lattice[3 * stride + k + 1 * k + 0] = 1.f;
    lattice[3 * stride + k + 1 * k + 2] = 0.f;
    const int parents[rows] = {-1, 0, 0, 1, 2, 1, 3, 4};
    const int depths[rows] = {0, 1, 1, 2, 2, 2, 3, 3};
    int predecessors[rows] = {0, 0, 1, 1, 2, 3, 0, 2};
    const llama_token tree_tokens[rows] = {7, 100, 101, 201, 202, 203, 300, 302};
    const double reach[rows] = {1., .72, .15, .62, .05, .05, .08, .04};

    const auto plan = [&]() {
        return pipe::predict(30, rows, parents, depths, predecessors, tree_tokens, reach,
                lattice.data(), rows, stride, 1000, [](llama_token t) { return t != 301; });
    };
    const auto next = plan();
    assert(next && next.next == 33 && next.count == 3);
    assert(next.expected[0] == 100 && next.expected[1] == 201 && next.expected[2] == 302);

    auto & score = lattice[3 * stride + k + k + 3];
    const float before = score;
    score = std::numeric_limits<float>::quiet_NaN();
    assert(!plan());
    score = before;
    predecessors[3] = k;
    assert(!plan());
    predecessors[3] = 1;

    auto queue = [&](pipe::state & packet, uint64_t request) {
        assert(packet.begin(request, next, rows, stride));
        packet.lattice.front() = 19.f;
        packet.queued();
    };
    const llama_token exact[] = {100, 201, 302};
    const llama_token wrong_prefix[] = {101, 201, 302};

    pipe::state valid;
    const int draft_context = 0;
    valid.start_round();
    assert(valid.isolated_cost());
    queue(valid, 17);
    assert(!valid.isolated_cost());
    assert(valid.device_lattice_owner(&draft_context) == &draft_context);
    assert(!valid.claim(33, 302, rows, stride));
    valid.finish(17, 33, exact, 3);
    valid.start_round();
    assert(valid.isolated_cost());
    const auto * used = valid.claim(33, 302, rows, stride);
    assert(!valid.isolated_cost());
    assert(used && *used == 19.f);
    assert(valid.hits == 1 && valid.probes == 1 && valid.consumed() == used);
    assert(valid.device_lattice_owner(&draft_context) == nullptr);
    assert(!valid.claim(33, 302, rows, stride));
    valid.finish(17, 33, exact, 3);
    assert(!valid.consumed());
    assert(valid.device_lattice_owner(&draft_context) == &draft_context);

    assert(!valid.isolated_cost());
    valid.start_round();
    assert(valid.isolated_cost());
    pipe::state wrong;
    queue(wrong, 18);
    wrong.finish(18, 33, wrong_prefix, 3);
    assert(!wrong.claim(33, 302, rows, stride));
    assert(wrong.ready_for_probe());
    queue(wrong, 18);
    wrong.finish(99, 33, exact, 3);
    assert(!wrong.claim(33, 302, rows, stride));
    assert(!wrong.ready_for_probe());
    for (int i = 0; i < 12; ++i) wrong.finish(18, 33, exact, 3);
    assert(wrong.ready_for_probe());

    pipe::state changed_shape;
    queue(changed_shape, 19);
    changed_shape.finish(19, 33, exact, 3);
    assert(!changed_shape.claim(33, 302, 16, stride));
    assert(!changed_shape.claim(33, 302, 8, stride));

    pipe::state changed_pos;
    queue(changed_pos, 20);
    changed_pos.finish(20, 33, exact, 3);
    assert(!changed_pos.claim(34, 302, rows, stride));

    pipe::state failed;
    failed.start_round();
    failed.failed();
    assert(!failed.isolated_cost());
    failed.start_round();
    assert(failed.isolated_cost());

    pipe::state reset;
    queue(reset, 21);
    reset = {};
    reset.finish(21, 33, exact, 3);
    assert(!reset.claim(33, 302, rows, stride));
}
