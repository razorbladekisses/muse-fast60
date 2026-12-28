#include "muse-38i-selection.h"

#include <array>
#include <cassert>
#include <cstdio>

using namespace muse_selection;

int main() {
    cycle life;
    auto step = [&](int64_t generated, uint64_t id = 9, uint64_t epoch = 0,
                    int pages = 4096, int take = 96, int protected_pages = 36,
                    int stop = 1000) {
        return life.next(id, epoch, generated, pages, 16, 32, take, protected_pages, stop);
    };
    assert(!step(40));
    assert(step(43));
    life.dirty((4096 - 32)*page_rows, 1);
    assert(step(47));
    assert(step(56));
    assert(!step(57)); // Force a full sweep after the bounded interval.
    assert(!step(57)); // A replay at the same position must score every page.
    assert(step(60));
    assert(!step(59)); // Rollback.
    assert(!step(63, 10));
    assert(step(64, 10));
    assert(!step(65, 10, 1)); // Full refresh.
    assert(step(66, 10, 1));
    life.dirty((4096 - 32)*page_rows - 1, 1); // First byte before tail.
    assert(!step(67, 10, 1));
    life.dirty(0, -1); // Restore or reset.
    assert(!step(68, 10, 1));
    assert(step(69, 10, 1));
    assert(!step(70, 10, 1, 4095)); // Cache view grew/wrapped or changed shape.
    assert(!step(71, 10, 1, 4095, 128));
    assert(!step(72, 10, 1, 4095, 128, 40));
    assert(!step(73, 10, 1, 4095, 128, 40, 1001));
    assert(step(74, 10, 1, 4095, 128, 40, 1001));
    assert(!step(75, 0, 1, 4095, 128, 40, 1001));
    assert(!step(76, 0, 1, 4095, 128, 40, 1001));

    // Even with no challengers there are enough eligible candidates to
    // preserve the fixed budget and current question's reservation.
    std::array<unsigned, maximum_pages/32> bitmap{};
    for (int p = 2048; p < 2144; ++p) bitmap[p/32] |= 1u << (p%32);
    for (int stripe = 0; stripe < 8; ++stripe) {
        int count = 0;
        for (int page = 16; page < 4064; ++page) {
            const bool yes = candidate(page, stripe, bitmap[page/32]);
            if (page >= 2048 && page < 2144) assert(yes);
            count += yes;
        }
        assert(count >= 96 && count < 632);
    }
    assert(worth_reusing(253952 / page_rows, 96));
    assert(worth_reusing(516096 / page_rows, 128));
    assert(worth_reusing(1040384 / page_rows, 96));
    assert(!worth_reusing(256, 96));
    assert(!worth_reusing(1024, 257));
    assert(!worth_reusing(4097, 96));
    unsigned seen = 0;
    for (int pos = 0; pos < 160; pos += 8) {
        if (step(pos, 77)) seen |= 1u << life.stripe;
    }
    assert(seen == 255u);
    assert(stable(0.85f, 4));
    assert(!stable(0.84f, 4));
    assert(!stable(1.f, 5));
    std::puts("38i selector reuse policy passed");
}
