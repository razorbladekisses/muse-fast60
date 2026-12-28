#include "muse-38i-draft-mask.h"
#include "muse-38j-draft-kv.h"
#include "muse-38j-draft-policy.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
void check(bool success, const char * detail) {
    if (!success) {
        std::fprintf(stderr, "%s\n", detail);
        std::exit(1);
    }
}

void set_row(llama_kv_cells & cells, uint32_t row, llama_pos position, llama_token id, llama_seq_id seq = 0) {
    cells.pos_set(row, position);
    llama_kv_cell_ext ext;
    ext.tok = id;
    cells.ext_set(row, ext);
    cells.seq_add(row, seq);
}
}

int main() {
    using namespace muse38j::draft;
    constexpr uint32_t scratch_floor = 2304;
    check(noise_key_extent(scratch_floor, 8, true) == 2560 &&
          noise_key_extent(scratch_floor, 16, true) == 2560, "noise blocks share stable padded KV extent");
    check(noise_key_extent(0, 8, true) == 0 &&
          noise_key_extent(scratch_floor, 8, false) == 0 &&
          noise_key_extent(scratch_floor, 7, true) == 0, "ordinary KV sizing stays in effect");
    constexpr int width = 6;
    constexpr int k = 2;
    constexpr int stride = 6;
    std::array<float, (width + 1) * stride> lattice{};
    for (int row = 1; row <= width; ++row) {
        auto * p = lattice.data() + row * stride;
        p[0] = 10.f + row;
        p[1] = 20.f + row;
        p[2] = 1.f;
        p[3] = 3.f; // row one picks predecessor one
        p[4] = 0.f;
        p[5] = 2.f;
    }
    check(!uncertain_fork(lattice.data(), stride, k, width), "confident legacy lattice");
    lattice[2 * stride + 4] = 1.75f;
    check(uncertain_fork(lattice.data(), stride, k, width), "close conditioned early fork");
    check(!uncertain_fork(lattice.data(), stride, k, 2), "verification reaches only first row");
    lattice[2 * stride + 4] = 0.f;
    lattice[5 * stride + 4] = 1.75f;
    check(!uncertain_fork(lattice.data(), stride, k, width), "late fork misses branch budget");

    int predecessor = 0;
    int token = -1;
    check(greedy_token(lattice.data() + stride, k, predecessor, 0.75f, 100, token) &&
            predecessor == 1 && token == 21, "greedy candidate and next predecessor");
    check(!greedy_token(lattice.data() + stride, k, predecessor, 0.99f, 100, token), "min confidence");
    lattice[stride + 1] = std::numeric_limits<float>::quiet_NaN();
    check(!greedy_token(lattice.data() + stride, k, predecessor, 0.f, 100, token), "invalid IDs");

    const std::vector<int> main{1, 2, 3};
    check(!distinct_path(main, std::vector<int>{1, 2, 3}), "duplicate path");
    check(!distinct_path(main, std::vector<int>{1, 2}), "alternate is a strict prefix");
    check(!distinct_path(main, std::vector<int>{1, 2, 3, 4}), "primary is a strict prefix");
    check(distinct_path(main, std::vector<int>{1, 2, 9}), "distinct prefix-matched branch");

    llama_kv_cells cells;
    cells.resize(40);
    constexpr uint32_t floor = 24;
    constexpr llama_pos anchor = 65800;
    set_row(cells, 7, anchor - 2, 11);
    set_row(cells, 8, anchor - 1, 12);
    set_row(cells, 21, anchor, 42);
    set_row(cells, 3, anchor + 1, 43); // Wrapped primary physical layout.
    set_row(cells, floor, anchor, 50, 2);
    const auto primary = cells.seq_pos_get(0);
    check(!hold_primary(cells, floor, anchor, 2) && primary == cells.seq_pos_get(0), "occupied scratch leaves primary intact");
    cells.rm(floor);
    check(!hold_primary(cells, floor, anchor, 1) && primary == cells.seq_pos_get(0), "bad suffix leaves primary intact");
    check(hold_primary(cells, floor, anchor, 2), "hold wrapped primary");
    check(cells.seq_pos_max(0) == anchor - 1 && cells.seq_pos_max(1) == anchor + 1, "scratch sees committed history only");
    check(!hold_primary(cells, floor, anchor, 2), "scratch rejects nested use");
    set_row(cells, floor, anchor, 52);
    set_row(cells, floor + 1, anchor + 1, 53);
    release_primary(cells, anchor);
    check(primary == cells.seq_pos_get(0) && cells.seq_n_cells(1) == 0, "restored primary physical rows");
    check(cells.is_empty(floor) && cells.is_empty(floor + 1), "scratch rows cleared");
    check(cells.seq_pos_tok_le(0, anchor + 1) == 43 && cells.seq_pos_tok_le(0, anchor - 1) == 12, "token metadata preserved");
    check(hold_primary(cells, floor, anchor, 2), "can start another round");
    release_primary(cells, anchor);
    check(primary == cells.seq_pos_get(0), "early failure restores primary");
    return 0;
}
