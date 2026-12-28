// Upstream cell accessors implicitly narrow their size_t return values.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4244 4267)
#endif
#include "llama-kv-cells.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#include "muse-38i-prefill.h"

#include <cassert>
#include <limits>
#include <random>
#include <vector>

static void occupy(llama_kv_cells & cells, uint32_t row, llama_pos pos, llama_seq_id seq) {
    cells.pos_set(row, pos);
    cells.seq_add(row, seq);
}

static bool reference(const llama_kv_cells & cells, uint32_t end) {
    if (end > cells.size()) return false;
    for (uint32_t row = 0; row < cells.size(); ++row) {
        const bool visible = !cells.is_empty(row) && cells.seq_has(row, 0);
        if (visible != (row < end)) return false;
        if (visible && cells.pos_get(row) != llama_pos(row)) return false;
    }
    return true;
}

static void check_prefixes(const llama_kv_cells & cells) {
    for (uint32_t end = 0; end <= cells.size() + 1; ++end) {
        assert(cells.seq_zero_is_identity_prefix(end) == reference(cells, end));
    }
}

int main() {
    using muse38i::long_prefill_256;
    static_assert(long_prefill_256(262144, 256, true));
    static_assert(long_prefill_256(1048064, 512, true));
    static_assert(long_prefill_256(1048320, 256, true));
    static_assert(!long_prefill_256(1048320, 512, true));
    static_assert(!long_prefill_256(262144, 256, false));
    static_assert(!long_prefill_256(262144, 64, true));
    static_assert(!long_prefill_256(262144, 257, true));
    static_assert(!long_prefill_256(262143, 256, true));
    static_assert(!long_prefill_256(std::numeric_limits<int64_t>::max(), 256, true));

    llama_kv_cells cells;
    cells.resize(32);
    for (uint32_t row = 0; row < 24; ++row) occupy(cells, row, row, 0);
    check_prefixes(cells);
    assert(cells.seq_zero_is_identity_prefix(24));

    // Simulate a branch rollback through the snapshot/restore interface.
    const std::vector<uint32_t> rows{1, 7, 9, 15, 18, 31};
    const auto saved = cells.cp(rows);
    for (const auto row : rows) {
        if (cells.is_empty(row)) occupy(cells, row, 2, 0);
        else cells.pos_add(row, 1);
    }
    check_prefixes(cells);
    cells.reset_shift();
    cells.set(rows, saved);
    check_prefixes(cells);
    assert(cells.seq_zero_is_identity_prefix(24));

    // Holes and foreign cells invalidate a causal limit only when one of
    // the cells needed for sequence 0 is absent or at a different position.
    cells.rm(18);
    occupy(cells, 18, 18, 1);
    assert(!cells.seq_zero_is_identity_prefix(24));
    cells.seq_add(18, 0);
    assert(cells.seq_zero_is_identity_prefix(24));
    occupy(cells, 30, 1, 1);
    assert(cells.seq_zero_is_identity_prefix(24));
    check_prefixes(cells);

    // Validate metadata maintained through shifts, deletion, compaction,
    // sharing, sparse backups and cache resets.
    std::mt19937 rng(2136);
    for (int round = 0; round < 2048; ++round) {
        uint32_t row = rng() % cells.size();
        switch (rng() % 7) {
            case 0:
                if (cells.is_empty(row)) occupy(cells, row, rng() % 2 ? row : rng() % cells.size(), rng() % 2);
                break;
            case 1:
                if (!cells.is_empty(row)) cells.rm(row);
                break;
            case 2:
                if (!cells.is_empty(row) && !cells.seq_has(row, 0)) cells.seq_add(row, 0);
                break;
            case 3:
                if (!cells.is_empty(row) && cells.seq_has(row, 0)) cells.seq_rm(row, 0);
                break;
            case 4:
                if (!cells.is_empty(row)) cells.pos_add(row, int(rng() % 5) - 2);
                break;
            case 5:
                if (!cells.is_empty(row)) cells.pos_div(row, 2);
                break;
            default:
                cells.seq_keep(row, rng() % 2);
                break;
        }
        if (round % 61 == 0) cells.reset();
        else if (round % 17 == 0) cells.reset_shift();
        check_prefixes(cells);
    }
}
