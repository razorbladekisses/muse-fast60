#include "muse-hidraft-pages.h"

#include <cassert>
#include <cstdint>

int main() {
    using namespace muse_hidraft;
    archive history(sizeof(uint32_t));
    archive::positions positions{};
    archive::rows rows{};
    const auto write_row = [&](int position, uint8_t payload) {
        auto * row = history.acquire(position);
        assert(row);
        assert(!history.lookup(position));
        row[0] = payload;
        history.publish(position);
    };
    assert(!history.acquire(-1));
    assert(!history.acquire(1));
    assert(!history.acquire(max_positions));
    assert(!history.lookup(256));

    write_row(16, 12);
    write_row(32, 34);
    write_row(256, 56);
    write_row(496, 78);
    write_row(512, 90);
    write_row(max_positions - sample_stride, 99);
    const int32_t starts[]{256, -256, 1, 256, 512, max_positions - page_rows};
    // No future rows, no duplicates, and a partially overlapping physical page.
    assert(history.select(starts, 6, 500, positions, rows) == 4);
    assert(positions[0] == 256 && rows[0][0] == 56);
    assert(positions[1] == 496 && rows[1][0] == 78);
    assert(positions[2] == 16 && rows[2][0] == 12);
    assert(positions[3] == 32 && rows[3][0] == 34);

    // Partial rollback removes only positions at or after the rollback point.
    history.erase(32, 500);
    assert(history.lookup(16) && *history.lookup(16) == 12);
    assert(!history.lookup(32));
    assert(!history.lookup(256));
    assert(!history.lookup(496));
    assert(history.lookup(512) && *history.lookup(512) == 90);
    write_row(256, 43);
    assert(history.lookup(256) && *history.lookup(256) == 43);

    history.clear();
    assert(history.select(starts, 6, max_positions, positions, rows) == 0);

    // The resident page budget caps every staging request.
    int32_t many[32];
    for (int i = 0; i < 32; ++i) {
        many[i] = i * page_rows;
    }
    for (int p = 0; p < 32 * page_rows; p += sample_stride) {
        write_row(p, uint8_t(p));
    }
    assert(history.select(many, 32, max_positions, positions, rows) == stage_rows);
    assert(positions.front() == 0 && positions.back() == (32 * samples - 2) * sample_stride);

    archive over_budget(max_host_bytes);
    assert(!over_budget.acquire(0));
    return 0;
}
