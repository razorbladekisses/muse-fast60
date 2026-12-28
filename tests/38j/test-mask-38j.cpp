#include "ggml/src/muse-38j-mask.h"
#include "src/llama-kv-cells.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <numeric>

static void test_masks(int width, int history, const std::array<uint32_t, 16> & slots,
                       const std::array<int, 16> & parent) {
    constexpr int keys = 1 << 20;
    constexpr int page = 256;
    int32_t desc[muse38j::tree_mask_words(16)] = {};
    assert(muse38j::plan_tree_mask(desc, width, history, keys, slots.data(), parent.data()));
    for (int q = 0; q < width; ++q) {
        auto expected = [&](int row) {
            if (row >= 0 && row < history) return uint16_t(0);
            for (int node = q; node >= 0; node = parent[node]) {
                if (row == int(slots[node])) return uint16_t(0);
            }
            return muse38j::tree_drop;
        };
        // A dense strip keeps a separate logical offset for its backing rows.
        for (int base : {0, 768 * 1024, keys - 4096}) {
            for (int i = 0; i < 4096; ++i) {
                assert(muse38j::tree_mask_bits(desc, width, base + i, q) == expected(base + i));
            }
        }
        // Sparse selected pages use original physical IDs and need not be adjacent.
        for (int id : {0, 11, 3073, int(slots[0])/page, keys/page - 1}) {
            for (int i = 0; i < page; ++i) {
                const int row = id*page + i;
                assert(muse38j::tree_mask_bits(desc, width, row, q) == expected(row));
            }
        }
        assert(muse38j::tree_mask_bits(desc, width, -1, q) == muse38j::tree_drop);
    }

    auto bad_slots = slots;
    bad_slots[1] = bad_slots[0];
    assert(!muse38j::plan_tree_mask(desc, width, history, keys, bad_slots.data(), parent.data()));
    bad_slots[1] = uint32_t(history - 1);
    assert(!muse38j::plan_tree_mask(desc, width, history, keys, bad_slots.data(), parent.data()));
    bad_slots[1] = uint32_t(keys);
    assert(!muse38j::plan_tree_mask(desc, width, history, keys, bad_slots.data(), parent.data()));
    auto bad_parent = parent;
    bad_parent[1] = 1;
    assert(!muse38j::plan_tree_mask(desc, width, history, keys, slots.data(), bad_parent.data()));
    assert(!muse38j::plan_tree_mask(desc, 24, history, keys, slots.data(), parent.data()));
}

static void test_cache_proof() {
    constexpr uint32_t history = 64;
    constexpr uint32_t width = 8;
    constexpr uint32_t keys = 128;
    const uint32_t slots[width] = { 67, 65, 71, 66, 76, 78, 70, 97 };

    llama_kv_cells cells;
    cells.resize(keys);
    auto put = [&](uint32_t row, llama_pos position) {
        cells.pos_set(row, position);
        cells.seq_add(row, 0);
    };
    for (uint32_t i = 0; i < history; ++i) put(i, i);
    for (uint32_t i = 0; i < width; ++i) put(slots[i], history+i);
    assert(cells.seq_zero_has_identity_history(history, slots, width));

    cells.rm(11);
    put(98, 11);
    assert(!cells.seq_zero_has_identity_history(history, slots, width));
    cells.rm(98);
    put(11, 11);
    assert(cells.seq_zero_has_identity_history(history, slots, width));

    cells.rm(11);
    put(history, history);
    assert(!cells.seq_zero_has_identity_history(history, slots, width));
    cells.rm(history);
    put(99, 99);
    assert(!cells.seq_zero_has_identity_history(history, slots, width));
    cells.rm(99);
    put(11, 11);

    cells.rm(slots[1]);
    put(slots[1], history + 2);
    assert(!cells.seq_zero_has_identity_history(history, slots, width));
    cells.rm(slots[1]);
    put(slots[1], history + 1);
    assert(cells.seq_zero_has_identity_history(history, slots, width));

    put(99, 99);
    assert(!cells.seq_zero_has_identity_history(history, slots, width));
    cells.rm(99);
    cells.pos_set(99, 99);
    cells.seq_add(99, 1);
    assert(cells.seq_zero_has_identity_history(history, slots, width));
}

int main() {
    constexpr int history = (1 << 20) - 2048;
    const std::array<int, 16> tree = {-1,0,0,1,1,2,3,2,5,6,2,10,10,4,0,14};
    std::array<uint32_t, 16> slots;
    std::iota(slots.begin(), slots.end(), history);
    test_masks(8, history, slots, tree);
    for (unsigned int i = 0; i < slots.size(); ++i) slots[i] = history + (i*53 + 701)%1024;
    test_masks(16, history, slots, tree);
    test_cache_proof();
    std::puts("38j compact verification mask tests passed for 8/16 rows and nonidentity fallback.");
}
