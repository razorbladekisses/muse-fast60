#include "muse-38kn-kv-budget.h"
#include "muse-38kn-prefetch.cuh"
#include "muse-lc-prefix.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>

static void allocation() {
    using namespace muse38kn_kv;
    const size_t row = 2 * full_layers * 144;
    assert(prefix_rows(65536, 0, row) == 0);
    assert(prefix_rows(65536, initial_reserve + row * 255, row) == 0);
    assert(prefix_rows(65536, initial_reserve + row * 16891, row) == 16896 - 256);
    assert(prefix_rows(65536, initial_reserve + row * 65536, row) == 65536);
    assert(prefix_rows(65536, initial_reserve + row * 1048576, row) == 65536);

    const auto roomy = mapped_budget(3 * 1024 * mib, 144, 8192, 60);
    assert(roomy.recent_rows == 16384 && roomy.historical_slots == 120);
    auto previous = placement{};
    for (size_t free = 0; free <= 640 * mib; free += mib) {
        const auto selected = mapped_budget(free, 144, 8192, 60);
        assert(selected.recent_rows % rows_per_page == 0);
        assert(selected.historical_slots % bank_ways == 0);
        assert(selected.recent_rows >= previous.recent_rows);
        assert(selected.historical_slots >= previous.historical_slots);
        const size_t committed = row * (selected.recent_rows + selected.historical_slots * rows_per_page);
        assert(committed <= (free > mapped_reserve ? free - mapped_reserve : 0));
        assert(committed <= mapped_limit);
        previous = selected;
    }
    assert(mapped_budget(640 * mib, 144, 8192, 0).historical_slots == 0);
    assert(mapped_budget(640 * mib, 144, 0, 60).recent_rows == 0);
    assert(mapped_budget(640 * mib, 0, 8192, 60).recent_rows == 0);

    auto split = split_prefix(65536, 8192);
    assert(split.head_rows == 49152 && split.recent_rows == 16384);
    assert(split.recent_offset(144) == size_t(split.head_rows) * 144);
    split = split_prefix(17280, 4096);
    assert(split.head_rows == 16512 && split.recent_rows == 768);
    split = split_prefix(8192, 8192);
    assert(split.head_rows == 8192 && split.recent_rows == 0);
    split = split_prefix(65536, 0);
    assert(split.head_rows == 65536 && split.recent_rows == 0);
    constexpr int wrap = 16384;
    const auto tail = ring_span(4 * wrap - 128, 5 * wrap - 128, wrap);
    const auto head = ring_span(4 * wrap, 5 * wrap - 128, wrap);
    assert(tail.slot == wrap - 128 && tail.rows == 128);
    assert(head.slot == 0 && head.rows == wrap - 128);
    const auto before = mapped_budget(340 * mib, 144, 8192, 60);
    const auto after = mapped_budget(340 * mib, 144, 0, 60);
    assert(after.recent_rows == 0 && after.historical_slots > before.historical_slots);
}

static void reuse_prefix() {
    using muse_lc_resident::prefix_validity;
    prefix_validity valid;
    int copied = 0;
    valid.prepare(16384, [&](int row, int count) {
        assert(row == 0 && count == 16384);
        copied += count;
    });
    valid.invalidate(16380, 17000);
    assert(valid.clean_end() == 0);
    valid.prepare(16384, [&](int row, int count) {
        assert(row == 16380 && count == 4);
        copied += count;
    });
    assert(copied == 16388 && valid.clean_end() == 16384);
}

static void prediction() {
    using namespace muse_lc_pages;
    const int ids[] = {3, 4, 7, 8};
    const int past[] = {20, 30, 40};
    const int older[] = {20, 30, 31, 40};
    std::array<int, ways> tags{3,4,40,-1};
    prefetch_move decision = predict_set(0, 1, ids, 0, 4, past, 3, older, 4, 0, 50*page_rows,
            80*page_rows, 50, {}, tags.data());
    assert(decision.page == 30 && decision.slot == 3);
    assert((tags == std::array<int, ways>{3,4,40,30}));

    dirty_range dirty;
    dirty.mark(30*page_rows + 1, 1);
    tags = {3,4,40,8};
    decision = predict_set(0, 1, ids, 0, 4, past, 3, older, 4, 0, 50*page_rows,
            80*page_rows, 50, dirty, tags.data());
    assert(decision.slot == -1);
    tags = {3,4,7,-1};
    decision = predict_set(0, 1, ids, 0, 4, past, 3, older, 4, 21*page_rows, 50*page_rows,
            80*page_rows, 40, dirty, tags.data());
    assert(decision.slot == -1);
    decision = predict_set(0, 1, ids, 0, 4, past, 3, older, 4, 0, 50*page_rows,
            80*page_rows, 40, dirty, tags.data());
    assert(decision.page == 20 && decision.slot == 3);
}

static void preserve_demand() {
    using namespace muse_lc_pages;
    constexpr int tests = 128;
    static constexpr int pages = 112;
    static constexpr int count = 29;
    uint32_t rng = 2048;
    auto random = [&] {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    const auto ids = [&] {
        std::array<bool, pages> selected{};
        for (int i = 0; i < count;) {
            const int page = int(random() % pages);
            if (!selected[page]) {
                selected[page] = true;
                ++i;
            }
        }
        std::array<int, count> result{};
        int i = 0;
        for (int page = 0; page < pages; ++page) {
            if (selected[page]) result[i++] = page;
        }
        return result;
    };
    for (int iteration = 0; iteration < tests; ++iteration) {
        constexpr int prefix = 2 * page_rows;
        constexpr int recent = 94 * page_rows;
        constexpr int total = 112 * page_rows;
        const int sets = iteration % 7 + 1;
        const auto current = ids(), previous = ids(), older = ids();
        std::array<int, 32> tags;
        tags.fill(-1);
        for (int key : ids()) {
            const int start = int(hash_page(static_cast<unsigned>(key)) % static_cast<unsigned>(sets)) * ways;
            for (int slot = start; slot < start + ways; ++slot) {
                if (tags[slot] >= 0) continue;
                tags[slot] = key;
                break;
            }
        }
        std::array<int, 8> hand{};
        dirty_range dirty;
        dirty.mark(int(random() % pages) * page_rows, page_rows);
        std::array<page_move, count> moves;
        moves.fill({-1, -1});
        for (int set = 0; set < sets; ++set) {
            plan_repeated_set(set, sets, current.data(), 0, count, prefix, recent, total,
                dirty, tags.data(), hand.data(), previous.data(), count, moves.data());
        }
        std::array<int, 32> demand = tags;
        for (int set = 0; set < sets; ++set) {
            const auto move = predict_set(set, sets, current.data(), 0, count, previous.data(), count,
                older.data(), count, prefix, recent, total, 92, dirty, tags.data());
            if (move.slot < 0) continue;
            assert(move.page >= 0 && move.page < 92 && move.slot / ways == set);
            assert(eligible(move.page, prefix, recent, total));
            assert(move.page < dirty.begin || move.page >= dirty.end);
            assert(find_page(current.data(), 0, count, move.page) < 0);
            assert(find_page(previous.data(), 0, count, move.page) >= 0);
            assert(find_page(older.data(), 0, count, move.page) >= 0);
            assert(tags[move.slot] == move.page);
        }
        for (int i = 0; i < count; ++i) {
            if (moves[i].hit >= 0) assert(tags[moves[i].hit] == demand[moves[i].hit]);
            if (moves[i].fill >= 0) assert(tags[moves[i].fill] == demand[moves[i].fill]);
        }
    }
}

int main() {
    allocation();
    reuse_prefix();
    prediction();
    preserve_demand();
    std::cout << "KV memory budget, borrowed prefix invalidation and prefetch planner passed\n";
}
