#include "muse-tree-visibility.h"

#include <array>
#include <cstdint>
#include <cstdio>

int main() {
    int checks = 0;
    for (const int count : {8, 16, 24, 32}) {
        for (int seed = 0; seed < 100; ++seed) {
            std::array<int, 32> parents{}, depths{};
            uint32_t rng = seed + 1;
            parents[0] = -1;
            for (int row = 1; row < count; ++row) {
                rng = rng*1664525u + 1013904223u;
                int p = rng % row;
                if (depths[p] == muse_visibility::tree::max_depth) p = 0;
                parents[row] = p;
                depths[row] = 1 + depths[p];
            }
            const int anchor = 1 << 20;
            const muse_visibility::tree actual(parents.data(), depths.data(), count, anchor);
            for (const uint32_t window : {0u, 4u, 2048u}) {
                for (const int center : {anchor, anchor - int(window)}) {
                    for (int pos = center - 32; pos <= center + 32; ++pos) {
                        for (int row = 0; row < count; ++row) {
                            const auto query = anchor + depths[row];
                            const bool expected = pos <= query && (window == 0 || query - pos < int(window));
                            if (bool(actual.history(pos, window) & (uint32_t(1) << row)) != expected) return 1;
                            ++checks;
                        }
                    }
                }
            }
            for (int row = 0; row < count; ++row) {
                uint32_t expected = 0;
                for (int p = row; p >= 0; p = parents[p]) expected |= uint32_t(1) << p;
                for (int key = 0; key < count; ++key) {
                    if (bool(actual.ancestors[key] & (uint32_t(1) << row)) != bool(expected & (uint32_t(1) << key))) return 2;
                    ++checks;
                }
            }
        }
    }
    std::printf("muse tree visibility predicate passed %d checks\n", checks);
}
