#include "muse-draft.h"
#include <cassert>
#include <cstdio>

int main() {
    using muse_draft::policy;

    policy width;
    assert(width.depth(15, 0, 128) == 7);
    for (int i = 0; i < policy::probe_rounds; ++i) {
        width.observe(7, 7, 6, 15, 700);
    }
    assert(width.depth(15, 0, 128) == 15);
    assert(width.depth(15, 0, 14) == 7);
    assert(width.depth(15, 0, 4) == 4);
    assert(width.depth(15, 0, 3) == 0);

    for (int i = 0; i < 16; ++i) {
        width.observe(15, 15, 12, 15, 1100);
    }
    assert(width.depth(15, 0, 128) == 15);
    for (int i = 0; i < 16; ++i) {
        width.observe(15, 15, 3, 15, 1100);
    }
    assert(width.depth(15, 0, 128) == 7);
    width = {};
    assert(width.depth(15, 0, 128) == 7);

    for (int i = 0; i < policy::probe_rounds; ++i) {
        width.observe(7, 7, 1, 15, 700);
    }
    assert(width.depth(15, 0, 128) == 3);

    for (int i = 0; i < policy::probe_rounds; ++i) {
        width.observe(3, 3, 1, 15, 750);
    }
    assert(width.depth(15, 0, 128) == 7);

    policy short_path;
    for (int i = 0; i < policy::probe_rounds; ++i) {
        short_path.observe(7, 7, 1, 15, 700);
    }
    for (int i = 0; i < policy::probe_rounds; ++i) {
        short_path.observe(3, 3, 1, 15, 450);
    }
    assert(short_path.depth(15, 0, 128) == 3);

    policy resident;
    for (int i = 0; i < policy::probe_rounds; ++i) {
        resident.observe(7, 7, 1, 15, 700, false);
    }
    assert(resident.depth(15, 0, 128) == 7);
    // Identical 47-commit traces with 15 extra commits over depth 3.
    policy longer;
    for (int i = 0; i < policy::probe_rounds; ++i) {
        const int accepted = i == 0 ? 4 : 5;
        resident.observe(7, 7, accepted, 15, 700, false);
        longer.observe(7, 7, accepted, 15, 700);
    }
    assert(resident.depth(15, 0, 128) == 7);
    assert(longer.depth(15, 0, 128) == 15);
    for (int i = 0; i < policy::probe_rounds; ++i) {
        resident.observe(7, 7, 5, 15, 700, false);
    }
    assert(resident.depth(15, 0, 128) == 15);

    policy old_max;
    for (int i = 0; i < policy::probe_rounds; ++i) {
        old_max.observe(7, 7, 7, 7, 700);
    }
    assert(old_max.depth(7, 0, 128) == 7);
    std::puts("sampled DFlash2 width policy passed");
}
